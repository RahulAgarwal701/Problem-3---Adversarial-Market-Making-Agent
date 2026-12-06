# YUBI: Adversarial Market-Making Agent (Problem 3)

An automated market maker that earns the spread on uninformed flow while staying resilient to adverse selection and toxic order flow: informed traders, latency snipers, spoofers and inventory pushers. Built as an event-driven simulator with integer-tick prices, seeded determinism and strict SOLID/dependency injection.

> **Status: Phase 7b (submission).** Done and tested: order book and matching engine; deterministic event-driven simulator (latency, regime-switching jump GBM, noise / informed / momentum / sniper traders); naive and Avellaneda–Stoikov quoters with EWMA volatility; VPIN, order-flow imbalance and post-fill markouts composed into a toxicity score that widens, skews, shrinks or pulls quotes; an order-level pre-trade risk gate (worst-case position, notional, rate, self-cross, price band, stale data, drawdown kill switch) that 2,000 random adversarial episodes never got past. Full benchmark (`make bench`, 6 scenarios × 3 strategies × 20 seeds, results committed in [`benchmarks/`](benchmarks/README.md)): exact PnL decomposition, Sharpe, drawdown, fill ratio, markout curves, latency percentiles and throughput, with bootstrap CIs. **Adversarial result** (20 held-out seeds, ground-truth prices): against the informed trader, the defended agent loses **35% less to adverse selection** than the identical undefended one (paired 95% CI −506 to −304 ticks·lots per seed, 19/20 seeds), while still trading 59% of the volume, with 2.4× the 5 s markout PnL. Caveats and ablation: [`docs/DESIGN.md` §3.6](docs/DESIGN.md). Overfitting/hardcoding audit plus 6 out-of-sample regimes (high vol, flash crash, one-sided toxic flow, no liquidity, liquidity withdrawal, 10× load): zero safety breaches throughout; 6 failures found and fixed (two of them introduced by my own first fixes), each with a regression test; out of sample the defended agent beats the undefended one on PnL in all 5 regimes with trading ([`benchmarks/oos/`](benchmarks/oos/results.md)) ([`docs/OOS_AUDIT.md`](docs/OOS_AUDIT.md)).

## Run it

Requires Docker and `uv` 0.11.32. First time only: `make lock` and `make pin-images` (see below), then commit `uv.lock` and `docker/images.env`.

| Command | What it does | Time (2-core x86) |
|---|---|---|
| `make run` | Builds the `demo` image, runs the fast test gate (unit, property, invariant), simulates the committed sample data, checks its tape digest against `data/sample/manifest.json`, prints the metrics and the committed benchmark CIs. Exit code is non-zero if any test fails or the sample does not reproduce. | ~15 s after the build ¹ |
| `docker run --rm yubi-mm-demo` | The same, from an already built image (`demo` is the Dockerfile's default target). | ~15 s |
| `make run-local` | The same without Docker, from the uv environment. | ~15 s |
| `make test` | Full suite except stress (incl. adversarial proof, 2,000 risk episodes), with coverage. | ~2 min |
| `make lint` | `ruff` + `mypy --strict`. | |
| `make bench` | In-sample grid: 6 scenarios × 3 strategies × 20 seeds × 180 s → `benchmarks/results/`. | ~3 min |
| `make bench-oos` | Out-of-sample regimes and the 10× load test, seeds 2001–2010 → `benchmarks/oos/`. | ~2 min |
| `make simulate SCENARIO=config/scenarios/sniper.toml` | Minimal runtime image: one simulation, tape written to `./out`. | |

¹ Measured natively with the same script the image runs; the image build itself (dependency install) is not included and depends on the machine and network. `make run` prints the in-container time.

Example output (trimmed):

```
== [1/2] tests: fast gate (pytest -m 'not stress and not adversarial') ==
582 passed, 45 deselected in 14.08s
== [2/2] simulation on sample data ==
  tape digest 854d41f559c75337 MATCHES the committed sample (854d41f559c75337)
  29,456 events in 0.16 s wall = 182,320 events/s
PnL decomposition (tick*lots, exact: total = spread + adverse + inventory - fees)
  total +30.0 = spread capture +65.5  adverse selection -51.0  inventory +15.5  fees -0.0
Latency, wall clock per event (us)
  OrderArrival             p50   30.3  p99   62.9  p99.9   81.0  (n=2,032)
  MarketDataDelivery:mm    p50   32.2  p99   75.1  p99.9   98.0  (n=1,065)
Committed benchmark benchmarks/results/summary.csv (not re-run here): as_defended minus avellaneda_stoikov ...
  toxic                        +193.5  95% CI [+89.9, +319.9]  (17/20 seeds higher)
```

The 60 s sample is too short for a Sharpe ratio (needs 10 buckets of 10 s), so it prints `n/a`; the benchmark runs are 180 s.

## Architecture

```mermaid
flowchart LR
    subgraph SIM["Simulator (event heap, seeded RNG streams)"]
        P["Price process<br/>regime-switching jump GBM"] --> L["Latent true price"]
        L --> A["Adversaries: informed, sniper,<br/>momentum, spoofer, pusher"]
        N["Noise traders,<br/>background makers"]
        A --> LAT1["Latency (FIFO per channel)"]
        N --> LAT1
        LAT1 --> V["Venue: price-time matching engine"]
        V --> LAT2["Latency (FIFO per channel)"]
    end
    subgraph AGENT["Market maker (sees delayed public data + own reports only)"]
        FV["Microprice fair value<br/>EWMA volatility"] --> Q["Avellaneda–Stoikov quoter"]
        TOX["Toxicity: VPIN, OFI, markouts"] --> OV["Toxicity overlay<br/>widen / skew / shrink / pull"]
        Q --> OV --> R["Conservative tick rounder<br/>post-only, band cap"]
        R --> G["Pre-trade risk gate<br/>position, notional, rate, band,<br/>self-cross, stale, kill switch"]
    end
    LAT2 -- "market data, exec reports" --> FV
    LAT2 --> TOX
    G -- "approved orders" --> LAT1
    V -. "tape, fills, true price" .-> M["Metrics: PnL decomposition, markouts,<br/>Sharpe, drawdown, latency, throughput"]
```

Plain text, for viewers without Mermaid:

```
price process -> latent price -> adversaries / noise / background makers
      -> latency -> VENUE (matching) -> latency -> market data + exec reports
      -> [fair value + vol] -> A-S quoter -> toxicity overlay -> tick rounder -> RISK GATE -> latency -> VENUE
observers (metrics, tape recorder) watch the venue and the true price; the agent never does.
```

Everything is wired in one place, `src/mm/composition_root.py`, against Protocol interfaces; the agent package is barred from importing simulator internals by an architecture test. Design detail: [`docs/DESIGN.md`](docs/DESIGN.md).

## One-time pinning (why two steps are manual)

The repo pins every direct dependency exactly in `pyproject.toml`, GitHub Actions by commit SHA, and pre-commit hooks by commit SHA. Two artifacts must be generated on a machine with network access, because they can't be written by hand without guessing:

| Artifact | Command | Guard |
|----------|---------|-------|
| `uv.lock` (transitive pins + hashes) | `make lock` | CI runs `uv lock --check`; Docker uses `--locked` |
| Base-image digests in `docker/images.env` | `make pin-images` | `make docker-guard` refuses to build while `UNPINNED` |

## Layout

```
src/mm/        domain/ book/ sim/ strategy/ signals/ risk/ metrics/ config/ cli.py composition_root.py
config/        default.toml + scenarios/ (calm, toxic, sniper, spoof, push, stress, replay_lobster)
tests/         unit/ property/ invariants/ adversarial/ stress/ support/
data/sample/   benchmarks/   docs/   scripts/ (run_all.sh, pin_images.sh)   docker/
```

## Configuration

Everything tunable lives in `config/default.toml`. The pydantic schema has **no defaults**, rejects unknown keys and never coerces types. Scenarios are overlays:

```bash
uv run mm validate --config config/default.toml --scenario config/scenarios/toxic.toml
make simulate SCENARIO=config/scenarios/sniper.toml
```

## Engineering rules (enforced, not aspirational)

| Rule | Enforced by |
|------|-------------|
| `mypy --strict` | `make lint`, pre-commit, CI |
| Prices are `int` ticks; crossed/locked quotes and books can't be constructed | domain `__post_init__` checks + property tests |
| Agent can't see simulator internals (oracle, flow labels) | `tests/invariants/test_architecture.py` |
| Randomness only via injected, string-seeded streams | architecture test: `random` allowed only in `mm/sim/rng.py` |
| No wall clock in simulation logic | architecture test |
| Third-party code confined (`pydantic` only in `mm.config`) | architecture test |
| Config hash independent of `PYTHONHASHSEED` | `tests/invariants/test_determinism.py` |
| SUBMISSION.md ≤ 800 words, follows schema | `tests/invariants/test_deliverables.py` |
