# Overfitting / hardcoding audit and out-of-sample stress tests

Status: Phase 7a · Date: 2026-12-06. Reproduce: `pytest tests/adversarial/test_oos_regimes.py` and
`mm bench --config config/default.toml --scenario config/bench/oos.toml` (results: `benchmarks/oos/`).

## 1. Hardcoding audit

**Method.** An AST scan of every numeric literal in `src/` (anything other than 0, ±1, 2, 0.5), plus every module-level constant and default argument.

**Result.** There are **no tuning literals in agent, risk or simulator logic**. The literals that remain are:
- unit conversions (`NANOS_PER_SECOND`, 3600 s/h);
- representation limits (2⁵³ for float ticks, 127 regimes in a signed byte, Knuth's λ ≤ 30 for the Poisson sampler);
- report and SVG layout constants.

**One behavioural constant was found and moved to config:** `noise._BUY_PROBABILITY = 0.5`. The noise trader was balanced by construction, so the simulator could not produce one-sided *uninformed* flow, and nothing could be tested against it. It is now `adversaries.noise.buy_probability`.

## 2. Overfitting inventory

Every value that was chosen by looking at simulated data, and what out-of-sample testing said about it:

| Value | How it was chosen | Out-of-sample verdict |
|---|---|---|
| `defense.*` (widen 5, shrink 0.5, skew 5, pull 0.8 / 0.5) | Tuned on `informed_attack`, seeds 1000–1009 | Generalises on risk: the defended arm has lower drawdown than undefended AS in every OOS regime with flow (`benchmarks/oos/`). The skew's economic value is still unproven (DESIGN §3.6). One structural flaw was found and fixed: F3 below. |
| `signals.toxicity.markout_prior_lots = 4` | Tuned on 1000–1009 | No OOS failure attributable to it. |
| Toxicity weights and logistic | Hand-set, not searched | No OOS failure; not validated beyond that. |
| `strategy.gamma = 0.0005` | Set so that `γσ²τ ≈ 1.2` ticks **at σ ≈ 2** (the config comment says so) | **Overfit to the default volatility.** The quoted spread grows with σ²: at the OOS σ ≈ 22 it is a 67-tick half-spread. That is a legitimate model output; the failure was the risk band refusing it (F1). Gamma was **not** re-tuned. |
| `strategy.horizon_s = 600` as an *absolute* session end | Textbook AS | **Latent defect** (F2): past t = 600 s the inventory control vanished. |
| `risk.price_band_ticks = 50`, symmetric | Design choice | **Wrong semantics** (F1). |
| `signals.volatility.sample_interval_ms = 1000` | Set after seeing microstructure noise inflate σ in the default market | No OOS failure. |
| `signals.fair_value.fallback_max_age_ms = 5000` | Introduced in this audit; untuned (= the longest markout horizon) | See F4. |
| Thresholds in `tests/adversarial/test_toxicity_defense.py` (15% reduction, 70% wins, 50% volume) | Set during development | **I'm unsure** whether early evaluation runs informed them; treat them as not blind. |
| Simulator: background maker anchored to the latent price; noise traders price off the touch | Simulator design | Produces the calm-market queue artifact (`benchmarks/README.md`). It also let a broken fallback create a price spiral that noise traders paid into (F4). |

## 3. Out-of-sample regimes

None of these were ever used to tune anything. Seeds 2001+ are disjoint from tuning (1000–1009) and evaluation (1–20).

| Scenario | What it stresses |
|---|---|
| `oos_high_vol` | ~15 ticks/√s plus frequent 0.3% jumps (measured σ ≈ 22): 7.5× calm, 2.5× volatile |
| `oos_flash_crash` | Calm, then a crash (−0.4%/s drift, frequent negative jumps), then recovery |
| `oos_one_sided_toxic` | A persistent uptrend with heavy informed buying and 80/20 buy-skewed noise |
| `oos_no_liquidity` | No background liquidity at all |
| `oos_liquidity_withdrawal` | The background maker cancels everything and leaves at t = 30 s |
| `oos_stress_10x` | 10× every order-flow rate, volatile regime |

## 4. Failures found and fixed

Values are means over 6 OOS seeds, 180 s each. Every run goes through `CheckedExchange` (book invariants after every operation).

**Safety held throughout:** zero crashes, zero book-invariant breaches, zero position-limit breaches and zero self-trades, before *and* after the fixes.

| # | Failure | Root cause | Fix | Before → after (OOS seeds 2001–2006) |
|---|---|---|---|---|
| F1 | `high_vol`: market maker **absent 80–91%** of the time, 7,242 risk denials per run | The symmetric price band refused *wide passive* quotes, which can't trade at a bad price. In a crash it also refused a long agent's urgent sell, priced far below mid by its inventory skew. | The band bounds **aggressiveness only** (bid ≤ mid + band, ask ≥ mid − band). The rounder caps aggressive sides at the band, moving them away from the market, so the gate never has to refuse. | Undefended AS present 18% → 96%, denials 7,242 → ~2. Defended: −109 → −1, drawdown 339 → 55. |
| F2 | **Time bomb:** past t = 600 s, inventory ran to the 50-lot limit and stayed (0 fills for 300 s on one seed) | Absolute AS horizon: τ = T − t → 0 removes the inventory skew | `strategy.horizon_mode = "rolling"`: τ constant, so quotes depend on state, never on the clock (session mode kept for T → 0 analysis) | Long-run test: worst \|position\| after 600 s < 25 (it was pinned at 50) |
| F3 | `one_sided_toxic`: the **defense lost more than no defense** (−148 vs −102) | Widening both sides ~5× pushed the inventory-*reducing* quote out of reach. The agent carried a short against a 2 ticks/s trend. | Once a position has kept its sign for `exempt_reducing_after_ms` (5 s = the longest markout horizon, not searched), its reducing side is exempt from widening, shrinking and pulling (still skewed) | Defended −148 → **−11**, drawdown 152 → 15 |
| F6 | *Introduced by my first F3 fix*, caught when the **in-sample** benchmark was re-run: the defense's PnL edge over undefended AS collapsed (sniper +349 → +34 n.s.); one evaluation seed lost −4,399 | An *immediate* exemption: inventory flipping around ±2 lots made one side "reducing" after every fill, which switched the defense off (1,417 fills instead of 35) | Age, not size, separates stuck inventory (old) from churn (young): exempt only stale inventory. Chosen on principle; checked on tuning seeds 1000–1009 (sniper −8 vs −6 for no exemption, toxic +19 vs +41, informed_attack +895 vs +891). | Proof −365.5 → **−402.6** [−505.6, −303.6], 19/20 seeds |
| F4 | `liquidity_withdrawal` / `no_liquidity`: agent never quotes once others' book is one-sided or empty | Fair value was `None` on any one-sided book | Bounded fallback: the last *two-sided* fair value, clamped by the visible side, for ≤ 5 s. **Trade prints never set it** (see F5). | The agent bridges brief gaps, then stands aside. With *no* liquidity ever, silence is correct: there is no reference price anywhere, and quoting blind would be the bug. |
| F5 | *Introduced by my first F4 fix*, caught by the 10× stress test: defended +971 → −296, kill switch 3/6 seeds; then a **price spiral** (mid 10,000 → 100,314) | Version 1 let sweep prints set the reference on a one-sided book. Version 2 let trades move it on an empty book, so our own fills moved our reference: self-exciting. | Trade prints never set the reference (unit regression test). The OOS suite now checks that the mid stays within 500 ticks of the true price. | `stress_10x` defended +971 (pre-fix) → **+3,213**, no kill-switch trips |
| — | Tried and rejected for F1: clipping quotes *toward* the market to the band edge, and dropping out-of-band sides | Clipping overrides the model's own risk assessment (−505 vs −148). Dropping removed the unwind side in a crash (−2,239, kill-switch trips). | — | Rejected. **Bias disclosure:** I saw these OOS numbers before choosing the final design, so the OOS set is no longer fully blind for F1. The chosen rule is the one argued from principle (fat-finger = aggressiveness). |

Each fix has a regression test that fails when the fix is reverted (9/9 reverted fixes caught, verified by mutation). In-sample evidence was re-validated after all fixes: the adversarial proof passes and is stronger than before the audit (−402.6 [−505.6, −303.6], 19/20 seeds; informed lots cut 50% vs 39% for uninformed), and the 2,000 random risk episodes pass under the new band rule.

**Final out-of-sample grid** (`benchmarks/oos/`, 10 seeds × 180 s, paired vs undefended AS): the defended agent's total PnL is higher in **all five** regimes with trading, every interval clear of zero (high vol +501, flash crash +260, one-sided toxic +124, liquidity withdrawal +61, 10× flow +1,676). Drawdown is lower in all five.

## 5. What is still open (stated, not hidden)

- **AS is σ²-sensitive by design.** In `high_vol` the *undefended* AS arm loses money while quoting wide. The production configuration (defended) stands aside most of the time instead. A GLFT-style quoter, whose spread scales with σ rather than σ²τ, would be the principled next step (ADR-3).
- **No external reference price** means no market making after a full liquidity withdrawal (≤ 5 s bridge). Real desks use index or futures references; the simulator has none the agent may see (I-14).
- **Simulator realism:** the background maker knows the true price, and noise traders pay whatever the touch is. Both make some failure modes milder (an anchor) or stranger (paying into a spiral) than a real market would.
- **10× stress throughput** is about 90k events/s with full invariant auditing on 2 vCPUs. That is not a production latency claim.
