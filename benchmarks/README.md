# Benchmarks

```bash
make bench                      # = mm bench --config config/default.toml
```

The command runs the `[bench]` grid in `config/default.toml`: **6 scenarios × 3 strategy arms × 20 seeds × 180 s** of simulated market (360 runs). It then runs a serial performance pass and writes everything to `benchmarks/results/`. Results are committed so they can be reviewed without re-running anything.

| File | Contents | Deterministic? |
|---|---|---|
| `results.md` | All tables (decomposition, risk/return, paired differences, markouts, perf) with the charts inline | yes, except section 4 |
| `runs.csv` | Every run: every metric plus a per-run digest | yes |
| `summary.csv` | Mean and CI per scenario × arm × metric; paired difference vs the baseline arm | yes |
| `markouts.csv` | Markout curves with CIs, all flow / informed / uninformed | yes |
| `perf.csv`, `latency.csv` | Throughput per run; latency percentiles per event type | no (wall clock) |
| `environment.json` | Machine, Python, grid definition, `grid_digest` | digest yes |
| `*.svg` | Markout curves, PnL decomposition, paired differences per arm, latency | yes, except latency |

The same set of files for the out-of-sample regimes is in `benchmarks/oos/`.

**Reproducibility.** Same config gives the same `grid_digest`, for any number of worker processes (tested in `tests/unit/test_bench.py`). Measured on the build machine (2 CPUs): grid 177 s with 2 workers, then about 3 min for the perf pass. On a machine with more cores the grid scales with `bench.workers` (0 = one process per CPU). The perf pass is deliberately serial.

## What is measured (definitions)

- **PnL decomposition** (`metrics/pnl.py`, against the public mid `m`, horizon `h` = 5 s):
  - spread capture `s(m_t⁻ − p)q`;
  - adverse selection `s(m_{t+h} − m_t⁻)q`;
  - inventory `s(m_T − m_{t+h})q`;
  - fees.

  The parts sum **exactly** (integer Money) to `cash + position·m_T`; the identity is tested with `==`, and also checked in every benchmark run.
- **Loss to informed (true):** adverse selection against the simulator's *latent* price, on fills against *truly* informed counterparties. This is evaluation-only ground truth that the agent never sees.
- **Sharpe:** mean / standard deviation of 10 s PnL changes, scaled to one hour. **Not annualized**: a few simulated minutes say nothing about a year. It is reported as n/a below `metrics.min_sharpe_buckets` buckets.
- **Max drawdown:** peak-to-trough of the 1 s mark-to-market equity curve.
- **Fill ratio:** lots filled ÷ lots posted (every time one of our order versions rests).
- **Markout curves:** qty-weighted `s(m_{t+h} − p)` per lot at h = 0 … 30 s. The value at h = 0 is the edge; the decay is adverse selection. Fills whose horizon runs past the end of the run are excluded, not truncated.
- **Latency:** wall time per dispatched event, nearest-rank p50/p90/p99/p99.9. `MarketDataDelivery:mm` is our agent's tick-to-decision time, risk gate included.
- **Throughput:** events/s of unprofiled serial runs, median and IQR.
- **Confidence intervals:** 95% percentile bootstrap across seeds (2,000 resamples). Arm comparisons are **paired** on identical seeds (common random numbers), so market noise cancels.

## Headline results (from `results/results.md`)

**Defended Avellaneda–Stoikov vs undefended, paired on 20 evaluation seeds** (after the out-of-sample fixes, `docs/OOS_AUDIT.md`):

| Scenario | Total PnL | Max DD | Loss to informed |
|---|---|---|---|
| default | +298 [143, 477] | −214 [−400, −61] | n.s. |
| toxic | +194 [90, 320] | −188 [−320, −85] | −126 [−196, −63] |
| informed_attack | +248 [142, 348] | −88 [−160, −27] | −253 [−352, −159] |
| sniper | +311 [137, 527], 19/20 seeds | −301 [−515, −138] | n.s. |
| stress | +215 [−49, 467], n.s. | −410 [−563, −268] | −274 [−348, −199] |

- **Naive fixed-spread quoter.** It is ruined by fast and informed flow, but wins under pure uninformed load (`stress`): a tight constant quote is right when nobody is informed.

## Out of sample (`oos/results.md`)

These regimes and seeds (2001–2010) were never used to tune anything. Command: `mm bench --config config/default.toml --scenario config/bench/oos.toml`.

| Regime | Defended vs undefended: Δ total PnL | Δ max DD |
|---|---|---|
| high volatility (σ ≈ 22 ticks/√s) | +501 [3, 1,168] | −475 [−1,164, 40] |
| flash crash | +260 [21, 571] | −165 [−498, 74] |
| one-sided toxic flow | +124 [37, 227] | −134 [−228, −52] |
| liquidity withdrawal | +61 [7, 131] | n.s. |
| 10× order flow | +1,676 [957, 2,332] | −618 [−980, −252] |

- **No liquidity at all:** no quotes, no trades. With no price reference anywhere, silence is the correct behaviour.
- **The naive quoter has no inventory control** and is destroyed out of sample: −11,081 per run in the one-sided trend, drawdown 26,161 in the flash crash.

## Caveats (read before quoting a number)

- **The calm-market gain is mostly a simulator artifact.** In `calm` (no informed traders) the defended arm earns about +200 more than undefended AS and fills 2.5× as often, which an *adverse-selection* defense should not do. I diagnosed this on the tuning seeds, not the evaluation seeds.
  - Each lever alone was tested: widening alone, or skew alone, reproduces it; shrink and pull have no effect.
  - All levers off gives results identical to undefended.
  - With a thin background queue (2 lots per level instead of 20) the gap disappears: 139 vs 149 fills/min.
  - The cause is queue position: undefended AS quotes sit inside the background maker's deep 20-lot queues at the touch, and small noise orders (1–5 lots) rarely reach them. Widening moves our order to the front of a queue elsewhere in the ladder.
  - Config was left unchanged; changing it on the basis of evaluation results would be tuning on the test set.
- **180 s runs.** Inventory and drawdown statistics come from short runs. Seeds and duration are config values.
- **Latency and throughput are this machine only** (pure Python, 2 vCPUs). They measure the simulator plus our agent, not a production gateway.
