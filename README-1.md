<div align="center">

# YUBI · Adversarial Market-Making Agent

**A market maker that earns the spread from ordinary traders, spots informed and predatory flow while it happens, and defends itself without ever breaking a risk limit.**

Built on a deterministic, event-driven exchange simulator with integer-tick prices and seeded randomness. Every number in this README comes from a committed benchmark you can reproduce with one command.

[![CI](https://github.com/RahulAgarwal701/Problem-3---Adversarial-Market-Making-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/RahulAgarwal701/Problem-3---Adversarial-Market-Making-Agent/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![mypy strict](https://img.shields.io/badge/mypy-strict-2a6db2)
![ruff](https://img.shields.io/badge/lint-ruff-d7ff64?logo=ruff&logoColor=black)
![Docker](https://img.shields.io/badge/make%20run-Docker%20%3C%203%20min-2496ED?logo=docker&logoColor=white)
![Deterministic](https://img.shields.io/badge/runs-bit--for--bit%20reproducible-6f42c1)

*Problem 3 — IIT Madras × Yubi challenge · Rahul Agarwal, VIT Bhopal University*

</div>

---

## At a glance

| | Result | Evidence |
|---|---|---|
| 🛡️ **Toxic-flow defense** | **35% less** lost to informed traders (1,161 → 759 ticks·lots per run), paired 95% CI [−506, −304], better on **19 of 20** held-out seeds, while still trading 59% of the volume | [`docs/DESIGN.md` §3.6](docs/DESIGN.md) |
| 📈 **Profit, in-sample** | Defended agent beats the same agent without the defense in **5 of 6** scenarios with CIs clear of zero (e.g. sniper +311, default +298 ticks·lots per run) | [`benchmarks/results/`](benchmarks/results/results.md) |
| 🌪️ **Profit, out-of-sample** | Beats it in **all 5** unseen regimes that have trading: high volatility, flash crash, one-sided toxic flow, liquidity withdrawal, 10× load | [`benchmarks/oos/`](benchmarks/oos/results.md) |
| 🚧 **Risk** | **0** limit breaches in 2,000 random adversarial episodes; a denied order never reaches the book | [`tests/invariants/test_risk_episodes.py`](tests/invariants/test_risk_episodes.py) |
| ⚡ **Speed** | 110k–163k events/s on 2 cores of pure Python; tick-to-decision p50 ≈ 31 µs, p99 ≈ 76 µs | [latency chart](#performance-and-the-10-bottleneck) |
| 🔍 **Honesty** | 51 AI mistakes logged with how each was caught, including 4 fixes that made things worse | [`docs/AI_AUDIT.md`](docs/AI_AUDIT.md) |

<p align="center">
  <img src="screenshots/make_run.svg" alt="Terminal output of make run: 586 tests passed, sample tape digest matches, PnL decomposition, latency percentiles and benchmark confidence intervals" width="860">
  <br><sub><code>make run</code> on a Mac: tests, sample simulation and metrics in 13 s once the image is built.</sub>
</p>

## Contents

1. [Quick start](#quick-start)
2. [Results](#results)
3. [Architecture (interactive diagrams)](#architecture)
4. [How the defense works](#how-the-defense-works)
5. [Detailed instructions](#detailed-instructions)
6. [Correctness: invariants and tests](#correctness-invariants-and-tests)
7. [Performance and the 10× bottleneck](#performance-and-the-10-bottleneck)
8. [Repository layout](#repository-layout)
9. [Limitations](#limitations)
10. [Documentation](#documentation)

---

## Quick start

You need **Docker** (running) and **[uv](https://docs.astral.sh/uv/) 0.11.32**.

```bash
git clone https://github.com/RahulAgarwal701/Problem-3---Adversarial-Market-Making-Agent.git
cd Problem-3---Adversarial-Market-Making-Agent
make run
```

That single command:

1. builds the Docker image (base images pinned by digest, dependencies from `uv.lock`);
2. runs the fast test gate (unit, property, invariant tests) and prints a summary;
3. simulates 60 s of the committed sample market, and **fails if the result is not bit-for-bit identical** to `data/sample/manifest.json`;
4. prints the PnL decomposition, risk status, markout curve, per-event latency and throughput;
5. quotes the committed benchmark results with their confidence intervals.

The exit code is non-zero if any test fails or the sample doesn't reproduce. No Docker? `make install && make run-local` does the same from a local virtual environment.

---

## Results

All runs pair the strategies on **identical markets** (same seeds, common random numbers), so differences come from the strategy alone. Intervals are 95% bootstrap CIs over seeds. Units: ticks × lots per run.

### Defended vs undefended, paired on the same markets

<p align="center">
  <img src="screenshots/vs_baseline_as_defended.svg" alt="Forest plot: defended minus undefended Avellaneda-Stoikov, change in total PnL, Sharpe, max drawdown and loss to informed traders, per scenario" width="100%">
</p>

Read it as: a dot right of zero in **Δ total PnL** or **Δ Sharpe** is good; left of zero in **Δ max DD** or **Δ loss to informed** is good. An interval that doesn't cross zero is a real difference. 20 seeds × 180 s per scenario.

| Scenario | Δ total PnL [95% CI] | Seeds better |
|---|---|---|
| default | **+298** [143, 477] | 19/20 |
| calm | **+212** [174, 246] | 19/20 |
| toxic | **+194** [90, 320] | 17/20 |
| informed attack | **+248** [142, 348] | 17/20 |
| sniper | **+311** [137, 527] | 19/20 |
| stress | +215 [−49, 467] *(not significant)* | 13/20 |

### Where the money comes from

<p align="center">
  <img src="screenshots/pnl_decomposition.svg" alt="Stacked bars: spread capture, adverse selection, inventory and fees for naive, Avellaneda-Stoikov and defended strategies in six scenarios" width="100%">
</p>

Total PnL splits **exactly** (integer arithmetic, no residual) into spread capture + adverse selection + inventory − fees. The naive quoter earns spread and gives it all back to informed traders and snipers; the defended agent gives back far less.

### What a fill is worth afterwards

<p align="center">
  <img src="screenshots/markout_curves.svg" alt="Markout curves from 0 to 30 seconds after each fill, per strategy and scenario, with confidence bands" width="100%">
</p>

A markout is how much a filled lot is worth *h* seconds later. A curve that sinks means the counterparty knew something. Under the sniper and toxic flow the naive quoter's fills decay to −5 ticks per lot; the defended agent's stay near zero.

### Out-of-sample stress: regimes never used for tuning

<table>
<tr>
<td width="50%"><img src="screenshots/oos_vs_baseline_as_defended.svg" alt="Out-of-sample forest plot: defended minus undefended across six unseen regimes" width="100%"></td>
<td width="50%"><img src="screenshots/oos_pnl_decomposition.svg" alt="Out-of-sample PnL decomposition across six unseen regimes" width="100%"></td>
</tr>
</table>

Seeds 2001–2010, six regimes that were designed after tuning was finished:

| Regime | Δ total PnL [95% CI] | What happens to the naive quoter |
|---|---|---|
| High volatility (≈10× σ) | **+501** [3, 1168] | −1,163 per run |
| Flash crash | **+260** [21, 571] | −3,806 per run |
| One-sided toxic flow | **+124** [37, 227] | −11,081 per run |
| Liquidity withdrawal | **+61** [7, 131] | |
| 10× event rate | **+1,676** [957, 2,332] | |
| No liquidity at all | 0 (nobody can trade) | |

Getting here took six fixes, each with a regression test. Four attempted fixes made things worse before the right one was found; all are documented in [`docs/OOS_AUDIT.md`](docs/OOS_AUDIT.md).

---

## Architecture

> 💡 The diagrams below are Mermaid. On GitHub, hover over one to **zoom, pan or open it full screen**.

### System overview

```mermaid
flowchart LR
    subgraph SIM["🏛️ Simulator · event heap · seeded RNG streams"]
        direction TB
        P["Price process<br/>regime-switching jump GBM"] --> L["Latent true price<br/><i>hidden from the agent</i>"]
        L --> A["Adversaries<br/>informed · sniper · momentum<br/>spoofer · inventory pusher"]
        N["Noise traders ·<br/>background makers"]
        A --> LAT1["Latency<br/>FIFO per channel"]
        N --> LAT1
        LAT1 --> V["Venue<br/>price-time matching engine"]
        V --> LAT2["Latency<br/>FIFO per channel"]
    end

    subgraph AGENT["🤖 Market maker · sees only delayed public data + its own reports"]
        direction TB
        FV["Fair value<br/>microprice + EWMA volatility"] --> Q["Avellaneda–Stoikov<br/>quoter"]
        TOX["Toxicity score<br/>VPIN · order-flow imbalance · markouts"] --> OV
        Q --> OV["Toxicity overlay<br/>widen · skew · shrink · pull"]
        OV --> R["Conservative tick rounder<br/>post-only · aggressiveness cap"]
        R --> G["🚧 Pre-trade risk gate<br/>+ drawdown kill switch"]
    end

    LAT2 -->|"market data ·<br/>execution reports"| FV
    LAT2 --> TOX
    G -->|"approved orders only"| LAT1
    V -.->|"tape · fills"| M["📊 Metrics<br/>PnL decomposition · markouts<br/>Sharpe · drawdown · latency"]
    L -.-> M

    classDef sim fill:#e8f1fb,stroke:#2f6fb3,color:#0b2540
    classDef agent fill:#eaf7ef,stroke:#2e8b57,color:#0d2a1a
    classDef gate fill:#fff4e5,stroke:#d9822b,color:#3d2400
    classDef metrics fill:#f3ecfb,stroke:#7b4bb7,color:#24123d
    class P,L,A,N,LAT1,V,LAT2 sim
    class FV,Q,TOX,OV,R agent
    class G gate
    class M metrics
```

The **information barrier** is enforced, not promised: the agent packages (`mm.strategy`, `mm.signals`, `mm.risk`) are forbidden by an architecture test from importing the simulator, the oracle or the metrics, so the agent cannot peek at the true price or at who is informed.

<details>
<summary><b>🔁 One quote cycle, end to end (sequence diagram)</b></summary>

```mermaid
sequenceDiagram
    autonumber
    participant Ven as Venue (matching engine)
    participant Lat as Latency model
    participant Ag as Agent (signals + strategy)
    participant Gate as Risk gate
    participant Led as Exposure ledger

    Ven->>Lat: book update / trade
    Lat-->>Ag: market data (delayed, FIFO)
    Ag->>Ag: update fair value, volatility, VPIN, OFI, markouts
    Ag->>Ag: A–S quote → toxicity overlay → tick rounding
    Ag->>Gate: new / modify / cancel
    Gate->>Led: worst-case exposure over all unacknowledged versions
    alt every rule passes
        Gate->>Led: record pending version
        Gate->>Lat: forward order
        Lat-->>Ven: order arrives (delayed)
        Ven-->>Lat: ack / fill / reject
        Lat-->>Ag: execution report (delayed)
        Ag->>Led: settle version, update position and cash
    else a rule denies
        Gate-->>Ag: synthetic reject (never reaches the venue)
    end
```

Orders, fills and cancels cross in flight, exactly as on a real exchange: a fill can arrive after we sent a cancel. The ledger therefore counts the **worst case across every version of an order the venue might still act on**, which is why no limit can be breached even mid-race.

</details>

<details>
<summary><b>🚧 Risk gate: the order a request is checked in</b></summary>

```mermaid
flowchart TD
    Req([Order request]) --> D{"Duplicate id /<br/>order not open?"}
    D -- yes --> X1[Deny]
    D -- no --> K{"Kill switch<br/>tripped?"}
    K -- yes --> X2[Deny]
    K -- no --> S{"Market data<br/>stale?"}
    S -- yes --> X3[Deny]
    S -- no --> Z{"Order size<br/>over limit?"}
    Z -- yes --> X4[Deny]
    Z -- no --> B{"More aggressive than<br/>the price band?"}
    B -- yes --> X5[Deny]
    B -- no --> C{"Could cross one of<br/>our own resting orders?"}
    C -- yes --> X6[Deny]
    C -- no --> PS{"Worst-case position<br/>over limit?"}
    PS -- yes --> X7[Deny]
    PS -- no --> NT{"Worst-case notional<br/>over limit?"}
    NT -- yes --> X8[Deny]
    NT -- no --> RT{"Order rate<br/>over limit?"}
    RT -- yes --> X9[Deny]
    RT -- no --> OK([✅ Approve and record])

    classDef deny fill:#fde8e8,stroke:#c0392b,color:#4a0d0d
    classDef ok fill:#e6f6ea,stroke:#2e8b57,color:#0d2a1a
    class X1,X2,X3,X4,X5,X6,X7,X8,X9 deny
    class OK ok
```

Cheapest and most fundamental checks first. The drawdown kill switch is **absorbing**: once tripped it cancels every open order and denies everything for the rest of the session. All limits live in `config/default.toml` under `[risk]`.

</details>

<details>
<summary><b>🧩 Package dependencies and the composition root</b></summary>

```mermaid
flowchart TB
    CLI["mm.cli<br/>validate · run · report · bench · generate-data"] --> CR["mm.composition_root<br/><i>the only place objects are wired</i>"]
    CR --> SIM2["mm.sim<br/>loop · venue · latency · adversaries · recording"]
    CR --> STR["mm.strategy<br/>A–S · naive · overlay · rounding · agent"]
    CR --> SIG["mm.signals<br/>fair value · volatility · VPIN · OFI · markouts · toxicity"]
    CR --> RSK["mm.risk<br/>gate · ledger · limits · kill switch"]
    CR --> MET["mm.metrics<br/>PnL · performance · experiment · report · svg"]
    CR --> CFG["mm.config<br/>pydantic schema, strict, no defaults"]
    SIM2 --> BOOK["mm.book<br/>order book · matching · fees"]
    STR --> DOM["mm.domain<br/>types · events · protocols<br/><i>standard library only</i>"]
    SIG --> DOM
    RSK --> DOM
    SIM2 --> DOM
    BOOK --> DOM
    MET --> DOM
    STR -.->|"❌ forbidden by test"| SIM2
    SIG -.->|"❌ forbidden by test"| MET

    classDef wiring fill:#fff4e5,stroke:#d9822b,color:#3d2400
    classDef agent fill:#eaf7ef,stroke:#2e8b57,color:#0d2a1a
    classDef venue fill:#e8f1fb,stroke:#2f6fb3,color:#0b2540
    class CLI,CR,CFG wiring
    class STR,SIG,RSK agent
    class SIM2,BOOK,MET venue
```

Every component depends on `Protocol` interfaces from `mm.domain`; concrete classes are chosen and injected in one place. Swapping the quoter (naive or Avellaneda–Stoikov) or a whole adversary mix is a config change, not a code change.

</details>

---

## How the defense works

The agent never sees who it trades with. It infers toxicity from public data and its own fills:

| Signal | What it measures | Why it predicts trouble |
|---|---|---|
| **VPIN** | Buy/sell imbalance over fixed-volume buckets | Informed traders cluster on one side |
| **Order-flow imbalance** | Signed aggressive volume, exponentially decayed | One-sided bursts come before moves |
| **Post-fill markouts** | Our fills' value 100 ms / 1 s / 5 s later | Directly measures being picked off |

They combine into a **level** *l* ∈ [0, 1] (how toxic) and a **bias** *b* ∈ [−1, 1] (which side is informed). The overlay then wraps any quoter:

```mermaid
flowchart LR
    T["toxicity level l,<br/>bias b"] --> W["Widen<br/>half-spread × (1 + 4·l)"]
    T --> SK["Skew<br/>centre + 5·b·l ticks"]
    T --> SH["Shrink<br/>size × (1 − 0.5·l)"]
    T --> PL{"l ≥ 0.8?"}
    PL -->|"yes, abs(b) ≥ 0.5"| P1["Pull only the side at risk"]
    PL -->|"yes, otherwise"| P2["Pull both sides"]
    E["Inventory held one way ≥ 5 s"] --> EX["Reducing side exempt from<br/>widen / shrink / pull,<br/>so the agent can always unwind"]
```

The coefficients come from `[defense]` in `config/default.toml`, tuned on seeds 1000–1009 only and evaluated on seeds 1–20 and 2001–2010. The stale-inventory exemption exists because two simpler rules measurably failed (see the overlay docstring and audit entries #43 and #47).

---

## Detailed instructions

<details open>
<summary><b>1. Prerequisites</b></summary>

| Tool | Version | Install |
|---|---|---|
| Docker | any recent (BuildKit) | [Docker Desktop](https://www.docker.com/products/docker-desktop/) — make sure it is running |
| uv | **exactly 0.11.32** (enforced by `pyproject.toml`) | `curl -LsSf https://astral.sh/uv/0.11.32/install.sh \| sh` |
| make | GNU make | preinstalled on macOS / Linux |

Python 3.11 is installed by uv inside the project environment; you don't need it system-wide.

</details>

<details>
<summary><b>2. First-time setup (only for a fresh fork without lock files)</b></summary>

The repo commits both lock artifacts, so normally you skip this. If you ever need to regenerate them:

```bash
make lock          # re-resolve uv.lock (needs network)
make pin-images    # resolve base-image tags to sha256 digests into docker/images.env
```

| Artifact | Command | Guard |
|---|---|---|
| `uv.lock` (transitive pins + hashes) | `make lock` | CI runs `uv lock --check`; Docker installs with `--locked` |
| Base-image digests in `docker/images.env` | `make pin-images` | `make docker-guard` refuses to build while they read `UNPINNED` |

GitHub Actions and pre-commit hooks are pinned by commit SHA as well.

</details>

<details open>
<summary><b>3. Every command</b></summary>

| Command | What it does | Time (2-core x86) |
|---|---|---|
| `make run` | Docker: build, fast test gate, digest-checked sample simulation, metrics, benchmark CIs | ~15 s after the build ¹ |
| `docker run --rm yubi-mm-demo` | The same from an already built image (`demo` is the Dockerfile's default target) | ~15 s |
| `make install` | Create `.venv` from `uv.lock` and install git hooks | |
| `make run-local` | `make run` without Docker | ~15 s |
| `make test` | Full suite except stress: includes the adversarial proof and 2,000 risk episodes, with coverage | ~2 min |
| `make test-all` / `make stress` | Everything / stress tests only | |
| `make lint` | `ruff format --check`, `ruff check`, `mypy --strict` | |
| `make bench` | In-sample grid: 6 scenarios × 3 strategies × 20 seeds × 180 s → `benchmarks/results/` | ~3 min |
| `make bench-oos` | Out-of-sample regimes + 10× load, seeds 2001–2010 → `benchmarks/oos/` | ~2 min |
| `make simulate SCENARIO=…` | Minimal runtime image: one simulation, tape written to `./out` | |
| `make sample-data` | Regenerate `data/sample/` (then commit it) | |
| `make help` | List all targets | |

¹ The image build (dependency install) is not included; it depends on your machine and network. `make run` prints its in-container time.

</details>

<details>
<summary><b>4. Scenarios and configuration</b></summary>

Everything tunable lives in **`config/default.toml`**: market, agents, latency, signals, strategy, defense, risk, metrics and benchmark grid. The pydantic schema has **no defaults**, rejects unknown keys and never coerces types, so a typo fails loudly. Scenarios are small TOML overlays applied on top:

```bash
uv run mm validate --config config/default.toml --scenario config/scenarios/toxic.toml   # prints the config hash
make simulate SCENARIO=config/scenarios/sniper.toml
uv run mm report --config config/default.toml --scenario config/scenarios/informed_attack.toml
```

| Scenario | Market |
|---|---|
| `calm` | Uninformed flow only, no jumps, one low-volatility regime |
| `toxic` | Heavy informed flow |
| `informed_attack` | Our agent is the main liquidity provider facing heavy informed flow (used for the defense proof) |
| `sniper` | Frequent price jumps and a very fast sniper picking off stale quotes |
| `spoof` · `push` | Spoofer layering fake depth · inventory pusher |
| `stress` | Every simulated agent on at high rates, in the volatile regime |
| `oos_*` | Out-of-sample regimes: high vol, flash crash, one-sided toxic, no liquidity, liquidity withdrawal, 10× rate |
| `replay_lobster` | Replay a LOBSTER-format order book file (bring your own data) |
| `sample_data` | The 60 s run that produced `data/sample/` |

Strategy arms for benchmarks are overlays too: `config/arms/{naive,avellaneda_stoikov,as_defended}.toml`.

</details>

<details>
<summary><b>5. What gets written where</b></summary>

| Path | Contents |
|---|---|
| `data/sample/` | Committed sample tape (market data, true price, labelled trades) + `manifest.json` with its SHA-256 digest |
| `out/` | Output of `make simulate`: tape CSVs and `run_manifest.json` |
| `benchmarks/results/` | `results.md`, `summary.csv`, per-run `runs.csv`, markouts, latency, environment info, SVG charts |
| `benchmarks/oos/` | The same for the out-of-sample grid |

Benchmark output includes a **grid digest**: rerunning `make bench` on any machine gives the same digest (`dec73ea04476fe97` for the committed grid), only the wall-clock columns differ.

</details>

<details>
<summary><b>6. Troubleshooting</b></summary>

| Symptom | Fix |
|---|---|
| `Required uv version ==0.11.32 does not match` | Install that exact version (see Prerequisites) |
| `failed to connect to the docker API` | Start Docker Desktop |
| `Base images are not pinned` | Run `make pin-images`, then commit `docker/images.env` |
| `uv.lock missing` | Run `make lock`, then commit `uv.lock` |
| `tape digest … DIFFERS FROM the committed sample` | You changed something that affects the simulation: run `make sample-data` and commit, or revert the change |

</details>

---

## Correctness: invariants and tests

631 tests across five layers, plus mutation checks that inject known bugs and confirm a test catches them.

| Layer | Examples |
|---|---|
| **Unit** | Matching priority, fee math, every risk rule, every signal, chart rendering |
| **Property** (seeded, Hypothesis) | Random order streams vs a reference order book |
| **Invariant** | 2,000 random adversarial episodes against the risk gate; exact PnL identity; determinism; architecture rules |
| **Adversarial** | Defense proof on 20 held-out seeds; out-of-sample regime checks |
| **Stress** | Long runs at high event rates |

| Invariant | Enforced by |
|---|---|
| No position, notional, rate, size, price-band or self-cross limit is ever breached, counting every in-flight order version | Random-episode invariant test against an independent reference implementation |
| A denied order never reaches the book | The same random-episode test |
| Book is never crossed; prices are integer ticks | Domain constructors + property tests |
| spread + adverse selection + inventory − fees = cash + position × mid, exactly | Integer-arithmetic unit and random tests |
| Same seed → same tape, bit for bit, regardless of `PYTHONHASHSEED` | Determinism tests + `make run` digest check |
| Agent cannot import the simulator, oracle or metrics | `tests/invariants/test_architecture.py` (static import scan) |
| Randomness only through named seeded streams; no wall clock in simulation logic | Architecture tests |
| `pydantic` confined to `mm.config`; `mypy --strict` clean | Architecture test, `make lint`, CI |

---

## Performance and the 10× bottleneck

<p align="center">
  <img src="screenshots/latency.svg" alt="Dumbbell chart of p50 and p99 wall-clock processing time per event type and scenario, log scale" width="80%">
</p>

`MarketDataDelivery:mm` is our agent's full tick-to-decision path including the risk gate: **p50 ≈ 31 µs, p99 ≈ 76 µs**. Throughput is 110k–163k events/s on 2 cores (single-threaded CPython).

**At 10× order rate:** events per run grow 2.1×, market-data updates per order go from 2.7 to 3.7, throughput drops from 157k to 112k events/s, and p99 rises to 87 µs (order arrival) and 104 µs (our handler). A profile splits the time into venue handling 40% (matching 26%), our risk gate plus strategy 32% (toxicity signals 20%), and the latency model 15%. Everything runs in one Python thread, so our decision path saturates around 25k updates/s per core.

Next steps, in order of payoff: conflate market data so the agent decides once per batch, keep toxicity state incremental, move matching to compiled code, and shard instruments across processes (the benchmark already parallelises across seeds).

---

## Repository layout

```
.
├── src/mm/
│   ├── domain/            # types, events, Protocol interfaces (standard library only)
│   ├── book/              # order book, price-time matching, fees
│   ├── sim/               # event loop, venue, latency, price process, adversaries, recording
│   ├── signals/           # fair value, volatility, VPIN, OFI, markouts, toxicity
│   ├── strategy/          # naive, Avellaneda–Stoikov, toxicity overlay, tick rounding
│   ├── risk/              # pre-trade gate, exposure ledger, limits, kill switch
│   ├── metrics/           # PnL decomposition, performance, experiments, report, SVG charts
│   ├── config/            # strict pydantic schema + TOML loader
│   ├── composition_root.py
│   └── cli.py
├── config/                # default.toml, scenarios/, arms/, bench/
├── tests/                 # unit/ property/ invariants/ adversarial/ stress/ support/
├── benchmarks/            # results/ (in-sample) and oos/ (out-of-sample), committed
├── data/sample/           # committed sample tape + manifest
├── docs/                  # DESIGN.md, OOS_AUDIT.md, AI_AUDIT.md
├── screenshots/           # images used in this README
├── scripts/               # run_all.sh (make run), pin_images.sh
├── docker/images.env      # pinned base-image digests
├── Dockerfile             # base → builder → test → runtime / demo (default)
├── Makefile
└── SUBMISSION.md
```

---

## Limitations

Stated plainly, because they matter:

- **Simulated markets only.** The adversaries are models; real informed flow is subtler. A LOBSTER replay path exists but no real data is committed.
- **One instrument**, a simple latency model, no queue-position modelling beyond price-time priority.
- **The `stress` scenario** improvement is not statistically significant (CI crosses zero).
- **An open test gap:** a deliberately wrong-way skew mutant still passes the adversarial proof (audit #25).
- **GLFT is not wired in.** Its closed-form quotes exist in `strategy/glft.py`, but the `adaptive` strategy kind that would use them raises `NotImplementedError`.
- **Pure Python** limits throughput; see the bottleneck analysis above.

---

## Documentation

| Document | What's in it |
|---|---|
| [`docs/DESIGN.md`](docs/DESIGN.md) | Assumptions, interfaces, models, the defense proof and its ablations, invariant list |
| [`docs/OOS_AUDIT.md`](docs/OOS_AUDIT.md) | Overfitting/hardcoding audit, out-of-sample failures and their fixes |
| [`docs/AI_AUDIT.md`](docs/AI_AUDIT.md) | Every AI mistake found during the build, how it was caught, how it was fixed |
| [`benchmarks/README.md`](benchmarks/README.md) | How the benchmark grid works and how to read it |
| [`SUBMISSION.md`](SUBMISSION.md) | The 800-word submission write-up |

<div align="center">
<sub>Built by <b>Rahul Agarwal</b> · VIT Bhopal University · with AI assistance, audited in <a href="docs/AI_AUDIT.md">docs/AI_AUDIT.md</a></sub>
</div>
