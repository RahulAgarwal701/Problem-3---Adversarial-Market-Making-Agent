# YUBI — Adversarial Market-Making Agent: Design Document

Status: **v0.7** · Owner: Rahul Agarwal · Date: 2026-12-06 · Problem 3

v0.7 changes: overfitting/hardcoding audit and out-of-sample stress tests (`docs/OOS_AUDIT.md`). AS horizon is now rolling; the price band bounds aggressiveness only; the defense exempts the inventory-reducing side; fair value has a bounded fallback that trades never feed. §3.6 numbers re-measured.

v0.6 changes: metrics (exact PnL decomposition, Sharpe, drawdown, fill ratio, markout curves, latency, throughput) and the benchmark grid (§3.8, §8); committed results in `benchmarks/results/`.

v0.5 changes: order-level pre-trade risk gate and kill switch (§3.7); invariants I-4, I-9, I-11, I-12 now enforced by it; I-15, I-16 added; §3.6 numbers re-measured after the adapter orphan fix.

v0.4 changes: toxicity model, defense overlay and market-maker adapter implemented with measured results (§3.6); jump-pull flag dropped; ADR-4 amended.

v0.2 changes: adopted the challenge's suggested package layout (§3.1); config moved to pydantic (A-5); VPIN added as a toxicity input (ADR-4); Protocol signatures now live in code (§4).

Conventions in this doc: **[A-n]** = assumption we are proceeding on, **[U-n]** = open question / "I'm unsure", **[I-n]** = invariant, **ADR-n** = architecture decision record.

---

## 0. Scope, assumptions, open questions

The challenge brief we have is the evaluation rubric and the SUBMISSION.md schema. The concrete problem statement (problem number, title, any provided simulator or data) has not been supplied, so this design is built around assumptions that are each cheap to change.

| ID | Assumption | Impact if wrong |
|----|-----------|-----------------|
| A-1 | Single instrument, continuous double auction, price-time priority. | Multi-asset would add a portfolio risk layer; core ports unchanged. |
| A-2 | "Adversarial" = our agent must survive counterparties that exploit market makers (informed traders, latency snipers, spoofers, inventory pushers). We build these adversaries ourselves inside the simulator. | If a grader-provided simulator exists, we write one adapter implementing `MarketDataSource` + `OrderEntry`; agent code is untouched. |
| A-3 | Primary data = **synthetic, seeded** (gives ground-truth labels for toxic flow). Secondary = real L1/L2 replay (LOBSTER sample, Binance bookTicker) for "unseen inputs". See §11. | — |
| A-4 | Prices are integer ticks; quantities are integer lots; time is integer nanoseconds. | — |
| A-5 | **(revised v0.2)** Runtime dependencies are stdlib plus **pydantic** (config validation only, confined to `mm.config` by an architecture test). Dev: pytest, pytest-cov, mypy, ruff, pre-commit. All direct deps are pinned exactly; transitive deps are pinned in `uv.lock`. | Docker build needs PyPI access once; the runtime itself still makes no network calls. |
| A-6 | Grading weights given in the rubric (35/25/20/20) drive priorities: invariants and tests first, performance and statistics second. | — |

| ID | Open question |
|----|---------------|
| U-1 | ~~Problem number and title~~ Resolved: Problem 3, "Adversarial Market-Making Agent". |
| U-2 | Whether graders inject their own data or constraint changes during the defense ("adapt live"). We design for it anyway: every parameter in config, every behaviour behind a port. |
| U-3 | Exact GLFT closed-form constants (§10, ADR-3) — I will verify against Guéant (2017) before implementing and unit-test against hand-computed values; I won't rely on memory. |
| U-4 | Python-level throughput of the event loop. My guess is order 10⁵ events/s, but I'm unsure; it will be measured, not claimed. |

**Verification environment (honest status).** The build workspace has no PyPI or Docker Hub access and no running Docker daemon. pytest and mypy are installed there only for Python 3.13. What is verified there: pytest (Python 3.13), `mypy --strict` targeting 3.11, ruff, and `compileall` plus an import check on real Python 3.11 for every module that doesn't need pydantic. What has to run on a machine with network access: `uv lock`, `make pin-images`, `docker build`, `make run` in Docker, pytest-cov and pre-commit. Every reported result says where it ran.

---

## 1. Problem framing

### 1.1 Market making
A market maker continuously posts a bid at `b` and an ask at `a` around its estimate of fair value `S`. Revenue comes from earning the half-spread on round trips (plus maker rebates); cost comes from **inventory risk** (holding a position while `S` moves) and **adverse selection** (being filled precisely when the counterparty knows `S` is about to move against us).

PnL decomposes, per fill `f` with side sign `ε` (+1 we bought, −1 we sold), fill price `p_f`, quantity `q_f`, fair value at fill `S_f` and at horizon `S_{f+h}`:

```
spread capture      = ε · (S_f − p_f) · q_f            (≥ 0 if we quoted on the right side of fair)
adverse selection   = ε · (S_{f+h} − S_f) · q_f         (the h-markout; negative = we were picked off)
inventory PnL       = Σ_t position_t · (S_{t+1} − S_t)  (residual after the markout window)
fees/rebates        = −Σ fee_f
total PnL           = cash + position · mark  (identity checked to the integer unit, see I-10)
```

### 1.2 Adverse selection and toxic flow
Glosten–Milgrom intuition: if a fraction `π` of arriving traders is informed, the zero-profit spread must widen with `π`. Flow is **toxic** when the direction of an aggressor's trade predicts the next price move. We cannot see who is informed, so we estimate toxicity online from:

1. **Fill markouts** — EWMA of `ε·(S_{f+h} − S_f)` at several horizons `h`. Persistent negative markouts = we are being picked off.
2. **Order-flow imbalance** — signed aggressor volume over a decaying window; one-sided bursts precede moves.
3. **Quote staleness at fill** — fills that arrive within `latency` of a fair-value jump are sniper fills.

The defence is to make the quote a function of toxicity: widen spreads, shrink size, skew away from the toxic side, and pull quotes entirely during detected jumps or stale data.

### 1.3 Adversaries we model (all seeded, all configurable, all toggleable)

| Adversary | What it knows | What it does | What it attacks |
|-----------|--------------|--------------|-----------------|
| Noise trader | Nothing | Poisson market orders, random side | Baseline uninformed flow (our revenue source) |
| Informed trader | Noisy look-ahead of latent fair `S_{t+H}` | Trades when signal clears our quote by `θ` ticks | Spread vs adverse selection |
| Latency sniper | Latent fair with lower latency than us | On a jump > `J` ticks, hits our stale quote before we refresh | Our latency / quote-refresh logic |
| Spoofer | Our fair-value model is book-imbalance sensitive | Posts and cancels large fake depth on one side, then trades on the other | Microprice-based fair value |
| Inventory pusher | Our position (inferred from our skew) | Persistent one-sided flow to push us to the limit, then reverses | Risk limits and skew |

Synthetic mode labels every aggressive order with its originating adversary class → **ground truth** for toxicity-detector precision/recall.

---

## 2. Domain model

All domain types are **frozen dataclasses with `slots=True`**, no behaviour beyond validation in `__post_init__`.

```
Tick      = NewType("Tick", int)       # price in ticks; only TickRounder creates Ticks from floats
Qty       = NewType("Qty", int)        # lots, > 0 for orders
Nanos     = NewType("Nanos", int)      # simulated time
Money     = NewType("Money", int)      # fixed-point: 1 unit = 1/CASH_SCALE tick·lot (CASH_SCALE even, from config)
OrderId   = NewType("OrderId", int)
AgentId   = NewType("AgentId", str)

Side(Enum): BID=+1, ASK=-1
FlowLabel(Enum): NOISE, INFORMED, SNIPER, SPOOFER, PUSHER, EXOGENOUS   # ground truth, never visible to the agent

Instrument(symbol, tick_size_display: str, lot_size: int, cash_scale: int)
BookTop(ts, bid_px, bid_qty, ask_px, ask_qty)            # exogenous L1 (L2 = tuple of levels, optional)
Trade(ts, px, qty, aggressor: Side, label: FlowLabel)
Order(id, owner, side, px, qty, ts_sent, kind: LIMIT|IOC, label)
Quote(bid_px, bid_qty, ask_px, ask_qty)                  # desired two-sided state, integer
QuoteIntent(bid: float, ask: float, bid_qty, ask_qty)    # model-space, float; pre-rounding
Fill(ts, order_id, owner, side, px, qty, fee: Money, counterparty_label: FlowLabel)
Markout(fill_id, horizon_ns, value_ticks: float)
ToxicityScore(level: float ∈ [0,1], bias: float ∈ [-1,1])  # bias>0 = buy-side toxic
RiskView(position, resting: Quote|None, pnl: Money, peak_pnl: Money, last_md_ts, now)
PnLSnapshot(ts, position, cash: Money, mark_x2: int, realized, unrealized, fees, spread_capture, adverse_sel)
RunReport(config_hash, seed, metrics..., invariant_violations, determinism_hash, perf: PerfSection)
```

Integer mid: `mark_x2 = bid_px + ask_px` (twice the mid, always an integer). Unrealized PnL in `Money` = `position · mark_x2 · CASH_SCALE / 2` — exact because `CASH_SCALE` is even (validated at config load).

---

## 3. Component diagram

```mermaid
flowchart LR
  subgraph Infra
    CFG[Config loader<br/>TOML → frozen dataclasses]
    RNG[RngFactory<br/>string-seeded per component]
    CLK[SimClock]
    IDS[IdGenerator]
  end

  subgraph Data
    SYN[SyntheticSource<br/>latent jump-diffusion + background book]
    CSV[CanonicalCsvSource]
    LOB[LobsterAdapter]
    VAL[EventValidator<br/>quarantine bad rows]
  end

  subgraph Simulator
    Q[EventScheduler<br/>heapq keyed ts,seq]
    LAT[LatencyModel]
    VEN[SimVenue<br/>price-time matching]
    RVEN[ReplayVenue<br/>trade-through fills]
    ADV[Adversaries<br/>noise/informed/sniper/spoofer/pusher]
    ORA[LatentPriceOracle<br/>adversaries + markouts only]
  end

  subgraph Agent
    FV[FairValueModel]
    VOL[VolatilityEstimator]
    INT[IntensityEstimator A,k]
    TOX[ToxicityModel]
    STR[QuotingStrategy<br/>GLFT / AS / Fixed]
    OVL[ToxicityOverlay<br/>decorator]
    RND[TickRounder<br/>only float→Tick]
    RISK[RiskGate<br/>chain of RiskRules]
    KILL[KillSwitch]
  end

  subgraph Accounting
    LED[Ledger<br/>integer cash/position]
    MKO[MarkoutTracker]
    INV[InvariantMonitor]
    MET[MetricsCollector]
    REP[ReportWriter<br/>JSON + Markdown + HTML/SVG]
  end

  CFG --> COMP[Composition root<br/>app/compose.py]
  COMP -.builds.-> Data & Simulator & Agent & Accounting
  SYN & CSV & LOB --> VAL --> Q
  Q --> VEN & RVEN & ADV
  ORA --> ADV & MKO
  Q -->|md after latency| FV --> VOL & STR
  INT & VOL & TOX --> STR --> OVL --> RND --> RISK --> KILL
  RISK -->|quote after latency| Q
  ADV -->|orders after latency| Q
  VEN & RVEN -->|fills| LED & TOX & MKO & INV & MET
  MKO --> TOX
  LED --> RISK
  MET --> REP
```

Dependency rule: arrows point from concrete modules to **ports** (Protocols in each package's `base.py`). Only `composition_root.py` imports concrete classes, and only `cli.py` imports the composition root. The agent packages (`strategy`, `signals`, `risk`) never import `sim`, `book` or `metrics`. `tests/invariants/test_architecture.py` enforces these rules by parsing imports.

> v0.2 naming: the diagram's "Data" group lives in `sim/sources/`, "Accounting" in `metrics/` (ledger = `metrics/pnl.py`) and `risk/invariants.py`, the agent models in `signals/`, and the toxicity overlay in `strategy/adaptive.py`.

### 3.1 Package layout (challenge's suggested structure, v0.2)

```
src/mm/
  domain/      types events orders state errors protocols      # pure; stdlib only
  book/        base order_book matching                        # LOB + matching engine
  sim/         base clock rng ids scheduler latency venue replay_venue oracle loop
    sources/   synthetic canonical_csv lobster validation
    adversaries/ noise informed sniper spoofer pusher
  strategy/    base naive avellaneda_stoikov glft adaptive rounding agent
  signals/     base fair_value volatility intensity vpin ofi markout toxicity
  risk/        base limits pretrade kill_switch gate invariants
  metrics/     base pnl adverse_selection stats collector report
  config/      schema (pydantic) loader (tomllib + overlays + hash)
  cli.py  composition_root.py  __main__.py
config/        default.toml  scenarios/{calm,toxic,sniper,spoof,push,stress,replay_lobster}.toml
tests/         unit/ property/ invariants/ adversarial/ stress/ support/
data/sample/   benchmarks/   docs/
```
Strategy naming: `naive` = fixed spread baseline; `avellaneda_stoikov` = AS benchmark; `adaptive` = GLFT (`glft.py`, pure formulas) + online σ/(A,k) + toxicity overlay. Property tests use seeded stdlib generators rather than Hypothesis: they are deterministic, need no extra dependency, and I could run them in the build workspace. The trade-off is that failing cases are not automatically shrunk.

### 3.2 SOLID mapping (for the defense)
- **S** — each module owns one concern; e.g. `TickRounder` is the single float→int boundary, `Ledger` the single cash mutator.
- **O** — new strategies, risk rules, adversaries, data formats are new classes registered in the composition root; no edits to the loop.
- **L** — all `QuotingStrategy` implementations are tested by one shared contract-test suite (parametrised over implementations).
- **I** — the venue is split into `OrderEntry`, `AggressorSink`, `TradePrintSink`, `LiquidityFeed`; replay mode never sees `AggressorSink`.
- **D** — the agent depends on Protocols only; all collaborators injected via constructors. No DI framework, no globals, no module-level RNG.

### 3.3 Order book and matching engine (implemented)

**Split.** `LimitOrderBook` is storage only: levels, FIFO queues, indexes and self-audit. `PriceTimeMatchingEngine` holds the rules: price-time priority, IOC, post-only, self-trade prevention, modify semantics and fees via an injected `FeeSchedule`. Each is tested on its own, and the engine depends on the `OrderBook` Protocol, not on the class.

**Data structures and costs** (L = active price levels on a side, k = orders at a level):

| Need | Structure | Cost | Why not the alternative |
|------|-----------|------|-------------------------|
| Ordered price levels | `dict[px, Level]` plus a sorted `list` of keys `px × side.sign` (bisect) | best level O(1); remove exhausted best O(1) (`list.pop`); insert/remove interior O(log L) search + O(L) memmove | `sortedcontainers.SortedDict` is third-party (the architecture test forbids it outside `mm.config`). A heap needs lazy deletion and gives no ordered depth. With L in the tens to hundreds, a C memmove beats a pure-Python tree. |
| Time priority in a level | `OrderedDict[order_id, RestingOrder]` | append O(1), head O(1), cancel-by-id O(1), FIFO iteration | `deque`: cancel-by-id is O(k), and market makers cancel constantly. Tombstones would corrupt level quantity and `queue_ahead`. Plain `dict`: `next(iter(d))` slows down after many head deletions (dead slots). |
| Top-of-book size | level quantity kept incrementally | O(1) | Summing the queue costs O(k) per quote. |
| Cancel / modify lookup | `dict[order_id, RestingOrder]` | O(1) | — |
| Self-trade check and agent's own orders | `dict[owner, dict[order_id, None]]` (ordered set) | O(1) update, O(n_owner) list | — |
| Order state | immutable `RestingOrder` snapshots. A partial fill replaces the value under the same key, which keeps its FIFO position. | one allocation per partial fill | Mutable records could be changed through a reference held elsewhere; immutable snapshots rule that out. |

**Semantics.** Trades print at the resting price. A same-price size cut keeps priority; any other modify re-enters the queue as a new arrival and may trade. Order ids are single-use. STP is set in config (`[book] self_trade_prevention`).

**Verification.** The engine and a naive reference book (a flat list, re-sorted on every match) must emit identical event streams for random operation sequences. After every step an event ledger checks: no double fill, per-call and global quantity conservation, book never crossed, replayed state equals the book, and a clean structural audit. Drivers: seeded stdlib (runs everywhere) and Hypothesis (derandomized, shrinks counterexamples). Mutation check: 8 injected bugs (trade at the taker's price, LIFO queue, stale level quantity, size-up keeps priority, IOC rests, no STP, overfilled maker, worst level first) were all caught by the seeded property tests.

**Measured (indicative only):** about 5 µs/op median (~200k ops/s), engine alone, random mix of submit/cancel/modify, CPython 3.13 in the build workspace. Part of that cost is validation in every event and fill constructor, a deliberate trade of speed for safety. Formal benchmarks come in Phase 7.

### 3.4 Exchange simulator (implemented)

**Loop.** One binary heap of future events keyed by `(ts, seq)`: price steps, latent-feed deliveries, wakeups, order arrivals, market-data deliveries and exec-report deliveries. Each event is processed to completion before the next. There is no wall clock, no threading and no global randomness, so a run is a pure function of config and seed (ADR-5, I-8).

**Latency.** Every message between a participant and the exchange goes through `FifoLatencyModel`: `arrival = sent + base + U{0..jitter}`, raised to the previous arrival on the same (agent, channel). Like a TCP session, jitter can delay a message but never reorder it, so a cancel can't overtake its order. Jitter comes from a separate stream per agent.

**True price.** Log-space GBM plus Merton jumps, with continuous-time Markov regime switching sampled on a 10 ms grid. Per step: possibly switch regime (probability `1 - e^(-q·dt)`), add `(μ - σ²/2)dt + σ√dt·Z`, add `Poisson(λ·dt)` normal log-jumps. Diffusion, jumps and regime switches use three independent streams. The path is pre-generated, which is what makes the informed trader's look-ahead possible.

**Participants** (each implements only the capability ports it needs):

| Agent | Sees | Does | Ports |
|-------|------|------|-------|
| Background maker | true price (privileged) | POST_ONLY ladder; re-quotes on moves ≥ threshold by **modifying each slot in place**, moving the side the price is heading towards first so it never crosses itself | Latent, ExecReport |
| Noise | public book | Poisson arrivals, random side/size, marketable IOC | Wakeup, MarketData |
| Informed | true price at `t + H` + N(0, σ²) | IOC when the signal clears the touch by ≥ threshold; limit capped at its edge | Wakeup, MarketData |
| Momentum | public book | fast/slow time-decayed EWMA crossover of the mid, cooldown | Wakeup, MarketData |
| Sniper | true price (privileged, 50 µs) | lifts/hits quotes stale by ≥ edge; fires once per book update | Latent, MarketData |

**Information barrier (I-14).** Participants get public `MarketUpdate`s and their *own* fills, with counterparty labels masked. Observers (recorder, evaluation) get the labelled truth. A participant cannot cancel or modify another participant's order, and a foreign order id is answered exactly like an unknown one.

**Measured (build workspace, CPython 3.13, indicative):** the default 600 s market (~318k events, ~3.2k trades) runs in about 2 s, far inside the `make run` budget.

**Verification.**
- Determinism: same seed gives byte-identical output, for 5 scenarios.
- A different seed changes the output.
- Separate processes with different `PYTHONHASHSEED` give byte-identical files.
- Toggling or retuning participants leaves the price path unchanged.
- Changing jump parameters moves neither the regime timing nor the non-jump diffusion steps.
- Python 3.11 and 3.13 produce the same digest.
- Every exchange operation in 5 scenarios × 2 STP policies passes the book audit, the never-crossed check and the event ledger, and no fill reaches a participant with an unmasked label.
- Mutation check: 8 injected bugs (global RNG, shared jump/diffusion stream, seed ignoring the stream name, non-FIFO latency, unmasked labels, maker moving the wrong side first, informed ignoring the horizon, orders skipping latency) were all caught.

### 3.5 Quoting strategies and volatility (implemented)

**Contract (`QuotingStrategy`).** A pure function of `QuoteContext`. It outputs float ticks (rounding is elsewhere, I-1). It's inventory-safe: a full fill of either side can never push `|q|` past the limit, and at the limit the inventory-adding side is absent. It's well-formed: a side has a price iff it has a size, and `bid < ask`. One contract suite checks every implementation on 3,000 random contexts each (Liskov).

**Implementations.**
- `NaiveSymmetricQuoter`: `fair ± h`, constant size, no skew. The baseline.
- `AvellanedaStoikovQuoter`: centre `r = s − qγσ²τ`, width `Δ = γσ²τ + (2/γ)ln(1+γ/k)`, half-width floored at `min_half_spread_ticks`, `τ = max(T_end − t, 0)`. The docstring derives it in four steps: the frozen-inventory value, indifference prices, the HJB first-order condition, and the closed form. Two tests check the derivation numerically rather than trusting the algebra: (a) `r^b`, `r^a` leave the frozen-inventory value unchanged; (b) the optimal distance matches a brute-force maximisation of the HJB term.
- `capped_sizes`: bid ≤ `Q − q`, ask ≤ `Q + q`, with `Q = risk.max_position`.

**Edge cases (tested):**
- σ = 0: `r = s` for every q, width `(2/γ)ln(1+γ/k)`. A known AS limitation; the inventory cap is what protects the book.
- At max inventory: the inventory-adding side is dropped, and a partial size is quoted near the limit.
- τ→0 and after the horizon: skew and width converge continuously to the intensity-only spread; τ is clamped at 0.
- γ→0: width → `2/k` (`log1p` keeps precision).
- The min-spread floor binds around `r`, not around `s`.

**Volatility (`EwmaVolatility`).** EWMA of the variance rate `(ΔS)²/Δt`, weighted by elapsed time (`α = 1 − 2^(−Δt/H)`). Bias-corrected by the accumulated weight (exact on a constant-rate tape after a single sample), floored, and safe with same-timestamp updates and irregular sampling. Tests: recovers σ = 2.5 within 3% from irregular samples; tracks a 1→4 ticks/√s shift within 20% after ten half-lives.

**Mutation check (4a):** 10 injected bugs (skew sign, `ln(1+k/γ)`, unsquared σ, floor as min, τ ignoring the horizon, off-by-one inventory cap, no bias correction, decay ignoring Δt, rate not divided by Δt, same-timestamp overwrite) were all caught.

### 3.6 Toxicity model, defense and the adverse-selection proof (implemented)

**Signals** (`signals/`, each behind `FlowSignal`: `magnitude()` in [0,1], `direction()` in [−1,1]):
- `Vpin`: trades split exactly across fixed-volume buckets; `|B−S|/V` averaged over the last `n` buckets. It uses the venue's exact aggressor flag, so there's no bulk-volume classification error.
- `OrderFlowImbalance`: the Cont–Kukanov–Stoikov best-level event `e = 1[b'≥b]q_b' − 1[b'≤b]q_b − 1[a'≤a]q_a' + 1[a'≥a]q_a`, time-decayed; `direction = Σe/Σ|e|`. One-sided books reset the reference.
- `FifoMarkoutTracker`: one FIFO per horizon (100 ms, 1 s, 5 s). It records the edge `s(f₀−p)` and the move `s(f_h−f₀)` separately.

**Composite** (`CompositeToxicity`): `z = w_m·max(0,−m̄) + w_v·VPIN + w_o·|OFI|`, mapped by a logistic rebased so that z=0 gives level 0. `m̄` is the decayed mean **net** markout (edge+move). The raw move is negative for every market maker, so using it would flag all flow as toxic (measured, audit #17). All markout sums decay on every clock tick and are shrunk by a prior of `n₀` lots: `m̄ = Σw·m / (Σw + n₀)`. Without this the score latched (audit #24).

**Defense** (`ToxicityOverlay`, a decorator on any `QuotingStrategy`, identity at level 0): each side moves *outward* by `(W−1)·l·h`, both shift by `K·b·l`, size becomes `max(1, round(n(1−S·l)))`, and at `l ≥ pull_level` it pulls the side at risk (or both if `|b|` is small). Then a conservative rounder (bid floor, ask ceil, post-only clamp) applies, followed by the venue adapter. The adapter removes our own resting size from the book the agent sees, including in-flight modifies (audit #18–20), and enforces I-11 (`max_quotes_per_s`).

**Proof** (`tests/adversarial/test_toxicity_defense.py`). Scenario `informed_attack`, 20 seeds × 300 s, identical AS strategy in both arms, the only difference being `defense.enabled`. It uses common random numbers and paired bootstrap. Ground truth comes from the latent price and the true counterparty labels, neither of which the agent sees. Parameters were tuned on seeds 1000–1009 and evaluated on seeds 1–20 only.

| Metric (eval seeds 1–20, h = 5 s) | Baseline | Defended |
|---|---|---|
| Informed adverse-selection loss / seed (ticks·lots) | 1161.4 | 758.9 |
| Paired difference, 95% CI | | −402.6 [−505.6, −303.6], 19/20 seeds |
| Aggregate AS per lot (all flow) | −0.230 | −0.206 |
| Lots traded vs informed / vs uninformed | | −50% / −39% |
| Total volume share; 5 s markout PnL (20 seeds) | 12,312 | 66%; 23,069 |

(Re-measured in v0.7 after the out-of-sample fixes: rolling AS horizon, aggressiveness-only band, stale-inventory exemption (`docs/OOS_AUDIT.md`). The informed-vs-uninformed shedding margin is 50/39%. The total-volume and PnL row below is from v0.5. Earlier: re-measured in v0.5, with the risk gate in front of both arms and the adapter's orphan-order fix (§3.7). The fix mostly helped the *baseline*: its markout PnL went from 6,674 to 12,312. The v0.4 figures were −347.6 [−516.3, −194.7], 17/20.)

Anti-gaming checks in the test: the defended arm keeps ≥50% of the baseline volume, earns no less markout PnL, and sheds informed flow *faster* than uninformed flow (the Glosten–Milgrom mechanism, not withdrawal).

**Ablation (tuning seeds 1000–1009; informed-AS loss, baseline 1598.7):**

| Variant | Defended | Reading |
|---|---|---|
| Full defense | 1140.1 | — |
| No widening (`W=1`) | 1648.4 (4/10 wins) | widening is the effect |
| No size shrink | 1190.5 | small contribution |
| No pull (`pull_level=1`) | identical to full | level never reaches 0.8 in this scenario; pull fires only in tail events (seed 1002, default market) |
| Skew 0 | 1205.1 | skew contributes ~4% |

**Honest findings.**
- *Informed AS per informed lot rises* with the defense (5.42 → 6.3–6.8 ticks). This is a selection effect: the fills that remain are the ones that crossed a wider quote, so they carry bigger moves. The total and aggregate per-lot numbers above are the right measures.
- *The skew is not validated economically.* Measured against the true 5 s move, the composite bias has correlation +0.02 (sign hit rate 50%). Only OFI carries signal (+0.12). The markout direction is slightly anti-predictive (−0.03) because it lags by a horizon. A wrong-way skew mutant **survives the proof**, and the unit test `test_skews_away_from_informed_side` is what catches it. The defaults were kept as tuned rather than changed after looking at eval seeds. Next step: drive the bias from OFI only with its own weights, and re-tune on 1000–1009.
- *The informed trader is easy to see in aggregate but hard to time per quote*: it trades at Poisson times on a noisy 5 s look-ahead. Level-based defenses (widen, shrink) exploit the former; direction-based ones (skew) would need the latter.

**Mutation check (5a):** 18 unit-level mutants (VPIN/OFI/markout/bias signs, raw vs net markout, overlay skew and pull side, rounding into the market, adapter own-size and rate limit, inventory sign, evaluator sign, latch decay, prior, late-markout weight, bias evidence) were all caught by the intended test, verified by failure reason. Proof-level mutants: "defense is identity" was caught by all 3 proof tests; "skew wrong way" survived (see above).

### 3.7 Pre-trade risk gate and kill switch (implemented)

**Placement.** `RiskGatedParticipant` (in `mm.sim`) is a decorator between *any* participant and the venue; the rule logic (`mm.risk`) uses domain types only. Every `Submit`/`Modify` goes through `RiskManager`. An approval is reserved in the ledger before the operation is sent. A denied submit never leaves the participant; the inner participant gets an asynchronous `OrderRejected(RISK_LIMIT)` via a same-timestamp `Wakeup`, so its own state stays consistent. A denied modify becomes a `Cancel`. Cancels always pass.

**Worst-case ledger (`ExposureLedger`).** A venue modify sets *absolute* leaves, so an order with unacknowledged modifies can fill up to the *sum* of its unacked versions, each at its own price. The ledger keeps every version: fills hit the oldest, a modify ack pops it, and a reject resolves the oldest outstanding request (a rejected submit removes the order; a rejected modify drops only that version; `UNKNOWN_ORDER` means gone). Reports arrive FIFO, so this is exact. Cash and equity are integer Money.

**Rules** (first denial wins): kill switch → duplicate/not-open → stale data → order size → price band on aggressiveness only (`side·(2px − mark_x2) ≤ 2·band`: no bid far above or ask far below the mid; deep passive quotes are harmless, see `docs/OOS_AUDIT.md` F1) → self-cross (against *every* price an opposite order may rest at, pending ones included) → position (`side·pos + worst(side) + qty ≤ max`) → notional (held position at mid plus every open version at its own price) → rate (submits + modifies per sliding second).

**Kill switch.** Drawdown from peak equity (mark = mid), checked on every fill and book update. It is absorbing, cancels all open orders in the same step, and denies all new risk afterwards. It cannot prevent a gap loss that has already happened; it guarantees no new risk once a breach is observed.

**Evidence** (`tests/invariants/test_risk_episodes.py`): 2,000 random episodes (~36 s). Each is a real simulation (latency, jitter, background liquidity, noise traders) with random limits and a reckless `ChaoticTrader` (every order kind, oversized, off-band, crossing its own orders, modifying and cancelling ids it never sent, ordering before any data, reacting to its own rejects). Checked from three independent places:
- the venue's book events and book: `|position|` and `side·pos + resting` ≤ limit after *every* exchange operation, no self-match or self-trade cancel, and no denied order id in any book event;
- the wire: size, band, staleness, sliding-second rate, nothing risk-adding after the kill, forwarded operations equal to approved operations;
- an independent reference model (`tests/support/reference_risk.py`, written with indices rather than deque mutation): worst-case position and notional at each send, self-cross, and the kill switch tripping at exactly the first reference breach. Episodes where the kill switch tripped more than 1 s before the end must finish with no orders of ours resting.

Result: zero breaches. Every rule denied tens of thousands of operations, and the kill switch tripped in 534 of 2,000 episodes (coverage test).

**Mutation check (5b):** 16 injected gate bugs, all caught by unit tests and 14 by the episode suite. The two the episodes miss are explained:
- "stale passes when there is no data": masked by the price band, which also denies without a two-sided book (defense in depth);
- "kill switch uses > instead of ≥": only differs at an exact-equality drawdown, which random Money values almost never hit.

**Found while building it: orphan orders (fixed).** A venue reject of a market-maker *modify* (post-only would cross) leaves the order resting, but the adapter forgot it: 12 of 20 default runs had orphan orders, and one was still resting at the end. The ledger counts such orders regardless, and the adapter now cancels on a post-only reject of an order it holds (0 orphans in 20 runs, regression test).

**Interaction with the defense.** In stressed regimes the toxicity overlay can widen a quote beyond the 50-tick band. The gate then pulls that side (seed 7: 538 band denials over ~40 s). This is the intended precedence: risk limits beat strategy intent.

### 3.8 Metrics and benchmarks (implemented)

**PnL decomposition** (`metrics/pnl.py`), with the public mid `m`: spread `s(m_t⁻ − p)q`, adverse selection `s(m_{t+h} − m_t⁻)q`, inventory `s(m_T − m_{t+h})q`, and fees. The terms telescope to `cash + position·m_T`, exactly in integer Money (`mark_x2`, even `cash_scale`). This is I-10, tested with `==` on 200 random fill sequences and checked in every benchmark run. Only public data is used (so it works on replay); ground-truth adverse selection against the latent price stays separate and evaluation-only.

**Performance** (`metrics/performance.py`):
- Sharpe on 10 s buckets, scaled to 1 h and never annualized. It is n/a below `min_sharpe_buckets`: two buckets once produced a "Sharpe" of −357,766.
- Max drawdown on the 1 s equity curve.
- Fill ratio = lots filled / lots posted.
- Markout curves with censoring (fills whose horizon passes the run end are excluded), split by true counterparty.

**Latency and throughput** (`metrics/collector.py`, the only wall-clock module): an injected `EventProfiler` times every dispatched event, keyed by type and recipient. A run with and without it produces the identical tape digest (tested). Percentiles use nearest rank. Throughput comes from separate unprofiled serial runs.

**Grid** (`mm bench`, `metrics/experiment.py`, `metrics/report.py`):
- scenarios × arms × seeds from `[bench]`, with arms as overlays in `config/arms/`;
- the grid runs in parallel processes, and results are byte-identical for any worker count (tested);
- bootstrap CIs per cell, plus differences paired against the baseline arm on identical seeds;
- output is CSVs, `results.md`, and dependency-free SVG charts with a validated colour-vision-deficiency-safe palette, light and dark variants, and a tooltip per mark. There is no `var()`, because librsvg and many viewers render CSS variables as black.

**Findings worth defending** (details: `benchmarks/README.md`):
- The defense beats undefended AS on total PnL in 5 of 6 scenarios, with intervals clear of zero, and lowers max drawdown everywhere there is toxic flow.
- Naive quoting is ruined by snipers and informed traders but wins under pure uninformed load (`stress`).
- The calm-market gain is a **queue-position artifact** of the deep background ladder, not adverse-selection protection. It was diagnosed on the tuning seeds and is reported rather than tuned away.

---

## 4. Abstract interfaces (Protocols)

**v0.2: the code is now the source of truth for signatures.** Protocols live next to the package that owns them, and `mypy --strict` checks hand-written fakes against them (`tests/support/fakes.py`). Use the files below; the v0.1 listing that used to be here is superseded.

| File | Protocols / contracts |
|------|-----------------------|
| `domain/protocols.py` | `RandomSource`, `RngFactory`, `Clock`, `IdGenerator` |
| `book/base.py` | `OrderBook`, `MatchingEngine`, `MatchResult` |
| `sim/base.py` | `RawEventSource`, `EventValidator` (`Accepted`/`Rejected`), `MarketDataSource`, `LatentPriceOracle`, `EventScheduler` + `SimEvent` variants, `LatencyModel`, `LiquidityFeed`, `OrderEntry`, `AggressorSink`, `TradePrintSink`, `Adversary` + `AdversaryView`, `Simulation` |
| `strategy/base.py` | `QuotingStrategy`, `TickRounder`, `TradingAgent` |
| `signals/base.py` | `FairValueModel`, `VolatilityEstimator`, `IntensityEstimator`, `FlowSignal` (VPIN, OFI), `MarkoutTracker`, `ToxicityModel` |
| `risk/base.py` | `RiskRule` (`Allow`/`Amend`/`Reject`), `RiskGate` + `GateResult`, `KillSwitch`, `InvariantMonitor` |
| `metrics/base.py` | `FillListener`, `Ledger`, `MetricsSink`, `ReportWriter` |

Changes from v0.1 worth defending:
- `Quote` and `BookTop` hold optional `PriceLevel`s, so one-sided quotes (side dropped at the position limit) and one-sided books can be represented, while crossed or locked states can't be constructed at all.
- Raw input (`RawEvent`) is separated from validated domain events. Only `EventValidator` turns rows into `MarketEvent`s, so a domain object is always valid.
- `AggressorSink.submit` and `InvariantMonitor.check_fill` take the order's arrival time explicitly, so latency causality (I-5) can be checked.

### 4.1 Configuration schema (`config/default.toml`, validated by `config/schema.py`)
Pydantic v2 models: frozen, `extra="forbid"` (typos are errors), strict (a string is never coerced into a number), and **no field has a default**, so every parameter must appear in the TOML. Cross-field rules: `cash_scale` even, `max_order_qty ≤ max_position`, markout horizons strictly increasing, adversaries only with synthetic data. Discriminated unions on `kind` cover `data` and `strategy`. Scenario overlays deep-merge onto the base, and a table whose `kind` changes is replaced whole. `config_hash` is the SHA-256 of canonical JSON and is checked to be independent of `PYTHONHASHSEED`. Magic numbers in comparisons are flagged by ruff `PLR2004`. An AST test for numeric literals in implementation modules is planned for Phase 1 and is not in place yet.

The key list below is v0.1; the authoritative list is `config/default.toml`.

```
[run]        seed, duration_s, mode = "synthetic"|"replay", out_dir
[instrument] symbol, tick_size_display, lot_size, cash_scale (even)
[data.synthetic] s0_ticks, sigma_ticks_sqrt_s, jump_rate_hz, jump_mean_ticks, book_update_hz,
                 base_spread_ticks, background_qty
[data.replay]  path, format = "canonical"|"lobster", price_divisor, max_rows
[latency]    agent_md_ns, agent_order_ns, sniper_ns, informed_ns, noise_ns, jitter_ns
[adversary.<name>] enabled, rate_hz, size, + per-type params (horizon_s, signal_noise, threshold_ticks, jump_ticks, layer_qty…)
[model.fair]     kind = "microprice"|"ewma_mid", halflife_ms, imbalance_clip
[model.vol]      halflife_s, floor_ticks_sqrt_s
[model.intensity] prior_A, prior_k, min_fills, halflife_s
[signals.toxicity] weight_markout/vpin/ofi, logistic_slope, logistic_midpoint, halflife_s, markout_prior_lots
[strategy]   kind = "glft"|"as"|"fixed", gamma, base_qty, min_half_spread_ticks, horizon_s (AS only)
[defense]    enabled, widen_max_mult, size_shrink_max, skew_per_bias_ticks, pull_level, pull_side_bias
[risk]       max_position, max_order_qty, max_notional_money, max_drawdown_money, max_quotes_per_s, stale_ns,
             price_band_ticks, post_only
[metrics]    snapshot_ms, markout_horizons_ms, sharpe_bucket_s
[bench]      seeds, bootstrap_samples, ci_level
```

---

## 5. Event flow

Discrete-event simulation (ADR-1). One `EventScheduler` holds every future event; one loop pops in `(ts, seq)` order and dispatches. There are no threads in the core loop (ADR-5).

```mermaid
sequenceDiagram
  autonumber
  participant L as Loop / Scheduler
  participant S as Source (+Oracle)
  participant V as Venue
  participant X as Adversaries
  participant A as Agent (FV→Tox→Strategy→Overlay→Rounder→Risk)
  participant K as Ledger / Markout / Invariants / Metrics

  S->>L: BookTop/Trade @t (validated)
  L->>V: on_book(book) @t
  L->>X: AdversaryView(book, our resting quote, latent fair*) @t
  X-->>L: schedule Order @t+lat_adv
  L->>A: on_market_data(event) @t+lat_md
  A->>A: fair, σ, (A,k), tox → QuoteIntent → Quote (ticks) → RiskGate
  A-->>L: schedule Replace/Pull @t+lat_md+lat_order
  L->>V: Order arrives → submit() matches vs resting (price-time)
  V-->>K: Fill(s) → Ledger, MarkoutTracker, InvariantMonitor.check_fill
  L->>A: on_fill @t_fill+lat_md
  A->>A: ToxicityModel.on_fill
  L->>V: Replace arrives → replace_quote() (old quote live until here!)
  L->>K: Timer @snapshot_ms → Ledger.snapshot, Markout.due → Tox.on_markout, Metrics
  Note over A,K: Any InvariantViolation or drawdown breach → KillSwitch.trip → reduce-only for rest of run
```
`*` latent fair is only in the view for privileged adversaries (informed, sniper), as configured.

Key timing property: our quote change is **not** effective until `t + lat_md + lat_order`. Fills against the old quote in that window are exactly what the sniper exploits and what the tests assert.

**Replay mode** differs only in wiring: `ReplayVenue` replaces `SimVenue`; no adversaries; our resting order fills when a historical trade prints *through* our price, or *at* our price after the estimated queue ahead (displayed qty at our level when we joined) is consumed. This fill model is conservative and is documented as a limitation.

---

## 6. Invariants

Each invariant has (a) a design mechanism that makes it hold, (b) a runtime check in `InvariantMonitor` (always on in tests, configurable in runs), and (c) named tests.

| ID | Invariant | Mechanism | Tested by |
|----|-----------|-----------|-----------|
| I-1 | All order/quote/fill prices are `int` ticks; floats never reach the venue. | `TickRounder` is the only float→`Tick` conversion; mypy `NewType`; runtime `type(px) is int`. | arch test greps for `Tick(` outside rounding.py; property tests |
| I-2 | Own quote never crossed or locked: `bid_px < ask_px`, `bid_px ≥ 1`. | Rounder: bid = floor, ask = ceil, then enforce min width; risk rule `QuoteSanity`. | property: random intents ⇒ valid quotes |
| I-3 | Post-only: `bid_px < best_ask`, `ask_px > best_bid` (if `post_only`). | Rounder clamps against book. | unit + property |
| I-4 | **Worst-case exposure ceiling**: `position + resting_bid_qty ≤ max_position` and `position − resting_ask_qty ≥ −max_position` at all times (no double-allocation of risk). | `PositionLimit` over the worst-case ledger: every unacked version of every order (§3.7). | venue truth after every operation in 2,000 random episodes |
| I-5 | Fill legality: buy fill `px ≤ limit`, sell `px ≥ limit`; fill at resting price; `Σ fill qty ≤ order qty`; no fill on cancelled order; no fill with `ts < arrival ts`. | Matching engine; orders carry arrival ts. | matching unit + property tests |
| I-6 | Conservation: every fill has equal and opposite quantity and cash on both sides; `Σ` over participants = 0 (fees excluded, accounted separately). | Venue emits paired fills. | property test over random order streams |
| I-7 | Monotonic time; deterministic tie-breaking by `seq`. | `SimClock.advance_to` raises on regression; scheduler key `(ts, seq)`. | unit |
| I-8 | **Determinism**: same config + seed ⇒ byte-identical `RunReport` (perf section excluded) and identical `determinism_hash`. | String-seeded per-component RNG; no wall-clock in logic; sorted dict iteration. | integration: run twice, compare hash; run with different `PYTHONHASHSEED` |
| I-9 | Kill switch is absorbing: once tripped, all open orders are cancelled and no new risk is sent. | `DrawdownKillSwitch` checked first in `RiskManager`; the gate cancels in the same step. | episodes: trips exactly at the reference breach, nothing after, book empty |
| I-10 | PnL identity: `cash + position·mark` = `realized + unrealized` = `spread_capture + adverse_sel + inventory + fees`, exact in `Money` at final mark. | Integer `Money`, `mark_x2`, even `CASH_SCALE`; attribution computed from the same fill log. | unit + property |
| I-11 | Order-rate ceiling: ≤ `max_quotes_per_s` submits + modifies per sliding second. | Adapter self-throttles (keeps its order); `OrderRateLimit` in the gate is the hard limit. | unit + episodes (wire) |
| I-12 | Stale-data guard: no new risk if `now − last_md_ts > stale_ns`. | `StaleDataGuard` rule. | unit + episodes (wire) |
| I-13 | Bad input never crashes or propagates: crossed books, qty ≤ 0, non-monotonic ts, price not on tick grid, NaN → quarantined + counted. | `EventValidator` in front of the scheduler. | fuzz test with corrupted CSV rows |
| I-15 | No self-cross: our orders never meet each other (no self-match, no self-trade-prevention cancel). | `SelfCrossPrevention` against every possible opposite price; FIFO message order. | episodes (venue truth) |
| I-16 | A denied operation never reaches the venue. | Decorator forwards approved operations only; a denied modify becomes a cancel. | episodes: no denied id in any book event; forwarded = approved |
| I-14 | Information barrier: the agent never sees the latent price or flow labels. | Oracle/labels not injected into agent; `FlowLabel` stripped from agent-side `Trade` view. | arch test on imports + unit on views |

### 6.1 Concurrency
Core simulation is single-threaded by design (ADR-5): no shared mutable state, no locks, no race-induced nondeterminism. Parallelism happens only *across* independent runs (Monte Carlo seeds) via `multiprocessing` with results re-sorted by seed before aggregation, so the aggregate is deterministic too.

### 6.2 Edge and adversarial scenarios in the test suite
Empty data; single event; one-sided book (no bid); crossed/locked input book; zero/negative qty; duplicate timestamps; time gap (halt) → stale guard; 50-tick jump → sniper; price near zero (bid clamps to ≥ 1 tick); position at limit (only the reducing side quoted); drawdown → kill switch; quote-rate saturation; informed-flow burst; spoofing layers against microprice; inventory pusher reversal; latency change mid-run (config scenario); malformed CSV rows; replay with trades but no book updates.

---

## 7. Quantitative core (summary; details in ADR-3/4)

- **Fair value**: microprice `S = (bid·Qa + ask·Qb)/(Qa+Qb)` with imbalance clipped (anti-spoof), smoothed by EWMA with half-life from config. Fallback EWMA-mid.
- **Volatility**: EWMA of squared fair-value increments normalised by `dt`, in ticks/√s, floored.
- **Fill intensity**: `λ(δ) = A·e^{−kδ}` calibrated online from exposure time at each half-spread vs fills (Poisson MLE on buckets), with config priors until `min_fills`.
- **Quoting**: GLFT closed-form (ADR-3); AS and fixed-spread as benchmarks behind the same Protocol.
- **Toxicity overlay** (decorator on any strategy): half-spread × `(1 + (widen_max_mult−1)·level)`, size × `(1 − size_shrink_max·level)`, extra skew `skew_per_bias_ticks·bias` away from the toxic side; pull the side at risk (or both) above `pull_level`. As implemented and measured: §3.6.

---

## 8. Performance and statistical validation plan

| Measurement | Method | Reported as |
|-------------|--------|-------------|
| Decision latency (md → quote) | Injected `EventProfiler` around every dispatch, keyed by event type and recipient; out of the determinism hash | p50/p90/p99/p99.9 per event type ✅ |
| Throughput | events/s of unprofiled serial runs (`bench.perf_seeds` per cell) | median [IQR], hardware stated ✅ |
| Strategy quality | `bench.seeds` = 20 × {naive, AS, AS + defense} × 6 scenarios, 180 s each | mean PnL decomposition, Sharpe, max DD, fill ratio, markout curves, with 95% bootstrap CIs ✅ |
| Strategy comparison | **Common random numbers**: same seeds across strategies ⇒ paired differences, lower variance | paired bootstrap CI on ΔPnL and ΔSharpe |
| Toxicity detector | vs ground-truth labels in synthetic mode | precision, recall, F1 at chosen threshold; reliability (calibration) table by score decile |
| Robustness | sweep latency and informed-fraction | PnL surface table |

`make run` budget (< 3 min total): Docker build ≈ 30–60 s with a stdlib-only runtime image (to be measured), simulation + report ≤ 60 s on sample data, full Monte Carlo is `make bench` (not part of `make run`).

---

## 9. Trade-offs and 10× scaling (preview for SUBMISSION §7)

- **Python object-per-event loop** is the bottleneck at 10×. Remediation path: (1) `__slots__` + preallocated event pools; (2) vectorised pre-generation of exogenous paths (hybrid sim, the agent loop stays event-driven); (3) port matching engine + ledger to Rust/Cython behind the same Protocols; (4) shard Monte Carlo across processes/machines (already embarrassingly parallel).
- **heapq scheduler** is O(log n) per event; at 10× pending events a calendar queue/timing wheel gives amortised O(1).
- **Markout tracker** holds pending fills per horizon in deques: O(1) per fill, memory O(fills within the longest horizon).
- **Replay** at 10× data: stream rows lazily (already an iterator), never load into memory.

---

## 10. Architecture Decision Records

### ADR-1 — Event-driven discrete-event simulation (vs vectorised backtest)
- **Context.** Market making is path-dependent: our quotes change which orders fill, fills change inventory, inventory changes quotes, and adversaries react to our resting quotes with their own latency.
- **Options.** (a) Vectorised (NumPy/pandas) backtest over bars or ticks. (b) Event-driven simulation with a priority queue and explicit latencies. (c) Hybrid.
- **Decision.** (b) for the agent/venue loop, with (c) as the scaling path (pre-generate exogenous paths in bulk).
- **Rationale.** Vectorised backtests cannot express feedback (fills depend on our previous decisions), latency races, or queue position without look-ahead bias. The sniper adversary exists *only* because of the latency window, which a vectorised model erases.
- **Consequences.** Lower raw throughput in Python (measured, see U-4); much higher fidelity; every event is unit-testable in isolation; determinism is easy (single ordered queue).

### ADR-2 — Integer ticks and fixed-point integer cash (vs `Decimal` vs `float`)
- **Context.** Rubric explicitly scores "strict financial math conventions"; hard rule says integer-tick prices.
- **Options.** (a) `float` everywhere. (b) `decimal.Decimal`. (c) `int` ticks + `int` fixed-point `Money`; floats only inside models.
- **Decision.** (c).
- **Rationale.** `float` breaks associativity, so PnL depends on summation order and equality checks are unreliable — fatal for the determinism and PnL-identity invariants. `Decimal` is exact but slower, and its rounding mode lives in a thread-local *context* — hidden global state that violates DI and can silently differ between call sites. Python `int` is exact, unbounded (no overflow) and fastest. Models legitimately need continuous math (σ, log-intensities), so floats are allowed *only* in model space, with `TickRounder` as the single, tested, conservative (bid↓/ask↑) boundary.
- **Consequences.** Mid is represented as `mark_x2`; `CASH_SCALE` must be even; fees configured in `Money` units. A port to C/Rust would need explicit 64-bit overflow checks (noted for §7).

### ADR-3 — GLFT as primary quoting model (vs Avellaneda–Stoikov)
- **Context.** Need inventory-aware optimal quotes with risk limits.
- **AS (2008).** Reservation price `r = S − q·γ·σ²·(T−t)`; total spread `γσ²(T−t) + (2/γ)·ln(1 + γ/k)`. Requires a terminal horizon `T`: quotes depend on time-to-close. As `t→T` the inventory-risk term `γσ²(T−t)` and the skew vanish, so the spread shrinks to the intensity term `(2/γ)·ln(1+γ/k)` (it does **not** collapse to zero; corrected in v0.3). There is no inventory bound in the solution, and with `σ = 0` there is no skew at all. Implemented in `strategy/avellaneda_stoikov.py`, with the full HJB derivation in its docstring.
- **GLFT (Guéant–Lehalle–Fernandez-Tapia 2013; closed-form approximation Guéant 2017).** Infinite-horizon, stationary quotes with explicit inventory constraints. Approximate form with unit lot (to be verified, U-3):
  `c1 = (1/γ)·ln(1 + γ/k)`, `c2 = sqrt( (γσ²)/(2Ak) · (1 + γ/k)^(1 + k/γ) )`,
  `δ_bid(q) = c1 + (q + ½)·c2`, `δ_ask(q) = c1 − (q − ½)·c2` ⇒ half-spread `c1 + c2/2`, skew `−q·c2`.
- **Decision.** GLFT primary; AS and fixed-spread implemented behind the same `QuotingStrategy` Protocol as benchmarks.
- **Rationale.** Our agent runs continuously with no natural close; GLFT is time-stationary (no artificial end-of-horizon behaviour), its skew is linear in inventory (easy to reason about and to test), and it uses the same `(A, k)` intensity model we calibrate online. Inventory limits are enforced *both* by the model (side dropped at ±max_position) and independently by the risk gate (defence in depth).
- **Consequences.** Needs online `(A, k)` and σ estimates; mis-calibration is bounded by config floors/caps and by the toxicity overlay. Comparing AS vs GLFT on common random numbers gives a defensible empirical result for SUBMISSION §6.

### ADR-4 — Online interpretable toxicity model (vs VPIN vs ML classifier)
- **Options.** (a) VPIN (volume-bucketed order imbalance). (b) Supervised ML classifier on flow features. (c) Online score combining multi-horizon fill markouts, decayed signed order-flow imbalance and jump/staleness flags, squashed through a logistic with config coefficients.
- **Decision.** (c), as a decorator (`ToxicityOverlay`) applicable to any strategy.
- **Rationale.** O(1) per event, no training phase (no train/test leakage risk on synthetic data generated by our own adversaries), every coefficient is explainable in the defense, and its quality is measurable against synthetic ground truth (precision/recall/calibration). VPIN needs volume bucketing and its predictive power is disputed in the literature; ML adds dependencies and risks overfitting to our own simulator.
- **Consequences.** Coefficients are tuned on a separate seed range from evaluation seeds (documented split). An ML model can be added later behind the same `ToxicityModel` Protocol without touching the strategy.
- **Amendment (v0.2).** The challenge's suggested structure lists VPIN, so VPIN becomes **one input** to the composite score (`signals/vpin.py`, `weight_vpin` in config) next to markouts and OFI, all behind the same `FlowSignal` Protocol. This makes VPIN's disputed predictive power testable instead of assumed: Phase 5 reports detector precision/recall with and without it, on the same seeds.
- **Amendment (v0.4).** The jump/staleness pull flag was dropped. The level-triggered pull covers it, and the ablation shows pull is a tail-event lever. Measured: VPIN *direction* has almost no predictive power on our tape (corr +0.04 with the 5 s latent move), OFI has some (+0.12). VPIN still contributes through the *level*. Details and the skew caveat: §3.6.

### ADR-5 — Determinism and concurrency model
- **Options.** (a) asyncio/threads mirroring a live system. (b) Single-threaded event loop; per-component RNG streams; process-level parallelism across seeds only.
- **Decision.** (b). RNG: `random.Random(f"{root_seed}:{component_name}")` per component, created by `RngFactory` and injected. Python seeds `str` via SHA-512, so streams do not depend on `PYTHONHASHSEED` or platform.
- **Rationale.** Thread scheduling is a source of nondeterminism; simulated latency is modelled explicitly in the scheduler, so real concurrency adds risk without fidelity. Per-component streams mean adding an adversary doesn't perturb the noise trader's sequence — experiments stay comparable (needed for common random numbers).
- **Consequences.** The loop itself is not parallel; scaling is across runs (ADR-1 consequences, §9). Wall-clock measurements are segregated into `PerfSection`, excluded from the determinism hash.

---

## 11. Data plan

**Recommendation: synthetic first, real replay second.**

1. **Synthetic (default for `make run`, generated from seed, nothing to download).** Latent fair = arithmetic Brownian motion in ticks + compound-Poisson jumps (optionally regime-switching σ); background book around latent fair with configurable spread/depth; adversary flow on top. Only synthetic data gives ground truth for toxicity precision/recall and adverse-selection attribution. A small committed fixture (`data/sample/`) keeps tests hermetic.
2. **LOBSTER sample files (NASDAQ, reconstructed from TotalView-ITCH).** Each ticker-day ships as a `message` file and an `orderbook` file; prices are integers in dollars × 10,000, so conversion to $0.01 ticks is exact integer division by 100. Free sample days exist for a few large-cap tickers (e.g. AAPL/AMZN/GOOG/INTC/MSFT, 2012-06-21) on lobsterdata.com's sample-data page — I'm not certain whether download needs a sign-up, so please check. Use: replay "unseen input" robustness tests via `LobsterAdapter`.
3. **Binance public data (data.binance.vision).** USD-M futures `bookTicker` (best bid/ask updates) and `trades` daily files, e.g. BTCUSDT. Large, free, no account. Use: stress/throughput tests on real crypto microstructure.

If you download any of these, put them under `YUBI/data/raw/` (git-ignored) and tell me the file names; the adapters will be built against the actual files, not my recollection of their format.

---

## 12. How this maps to SUBMISSION.md

| SUBMISSION section | Source in this doc |
|--------------------|--------------------|
| 1 Problem Definition | §1 |
| 2 Solution Approach / trade-offs | §5 (user view = CLI run), ADR summaries |
| 3 UI | CLI (`mm run`, `mm bench`) + generated `report.md` / self-contained `report.html` (inline SVG, stdlib only) |
| 4 Architecture & formulation | §2–4, §7, ADR-1/2/3 |
| 5 Invariants & edge cases | §6 |
| 6 Benchmarks | §8 (filled with measured numbers only) |
| 7 Trade-offs & 10× | §9, ADR consequences |
| 8 AI audit log | running log in `docs/AI_AUDIT.md`, starting with: the earlier tooling claim corrected in §0 (Docker/pytest availability was overstated, then verified and corrected) |

## 13. Phase plan

| Phase | Deliverable | Gate |
|-------|------------|------|
| 0.5 ✅ | repo skeleton, tooling, domain types, all Protocols, pydantic config + loader + CLI | 222 tests pass; mypy --strict and ruff clean (build workspace) |
| 1 | RNG/clock/ids, scheduler | unit tests, mypy --strict clean |
| 2a ✅ | book events, limit order book, matching engine, fees, STP config | 306 tests + Hypothesis suite; 8/8 mutants caught |
| 2b ✅ | event-driven exchange simulator, latency, regime-switching jump GBM, noise/informed/momentum/sniper + background maker, sample data | 425 tests; determinism and per-operation invariants; 8/8 mutants caught |
| 2c | canonical CSV + LOBSTER replay sources, validator, replay venue | property tests for I-13 |
| 4a ✅ | QuotingStrategy contract, naive quoter, Avellaneda–Stoikov, EWMA volatility | 475 tests; 10/10 mutants caught |
| 7a ✅ | Overfitting/hardcoding audit; 6 out-of-sample regimes + 10× stress; 5 failures fixed (`docs/OOS_AUDIT.md`) | 618 tests; 6/6 reverted fixes caught; proof and risk episodes re-validated |
| 6b ✅ | Metrics (exact PnL decomposition, Sharpe, DD, fill ratio, markouts, latency, throughput), `mm bench` grid, committed results + SVG charts | 590+ tests; grid digest reproducible across worker counts |
| 5b ✅ | Pre-trade risk gate (worst-case ledger, 7 rules, drawdown kill switch), gate decorator, adapter orphan fix | 569 tests; 2,000-episode invariant suite; 16/16 mutants caught |
| 5a ✅ | VPIN, OFI, markout tracker, composite toxicity, defense overlay, rounder, MM agent + venue adapter, ground-truth AS evaluator, paired bootstrap | 533 tests; adversarial proof (§3.6); 18/18 unit mutants caught |
| 3 | ledger, markouts, attribution, invariant monitor | property tests for I-4/I-10 |
| 4 | fair value, vol, intensity, GLFT/AS/fixed, rounder, risk gate, kill switch | contract tests, I-1/2/3/9/11/12 |
| 5 | adversaries, toxicity model + overlay, scenarios | scenario tests, detector precision/recall |
| 6 | loop, composition root, CLI, reports, Dockerfile, Makefile | `make run` < 3 min, determinism test (I-8) |
| 7 | bench + Monte Carlo, README, SUBMISSION.md | numbers reproduced from a clean checkout |
