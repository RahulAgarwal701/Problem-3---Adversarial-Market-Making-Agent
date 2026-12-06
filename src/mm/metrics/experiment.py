"""Benchmark grid results and their statistical summary.

A grid is scenarios x arms x seeds. Every arm sees the *same* seeds, so for one scenario and seed
the market (latent path, other participants' randomness) is identical across arms: per-seed
differences against the baseline arm cancel market noise (common random numbers). The summary
reports, per scenario x arm x metric:

* the mean across seeds with a percentile-bootstrap CI (``metrics.stats``);
* the paired mean difference versus the baseline arm, its CI, and how many seeds it won.

Undefined values (e.g. Sharpe with zero variance, a markout with no complete horizon) are
``None`` and are dropped per metric; ``n`` records how many seeds remained. A paired difference
needs both arms defined on the same seed. Resampling draws from a stream keyed by
(scenario, arm, metric), so the summary is reproducible and independent of evaluation order.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from mm.domain.protocols import RngFactory
from mm.metrics.stats import paired_bootstrap_ci

_MIN_SEEDS = 2


@dataclass(frozen=True)
class RunMetrics:
    """Deterministic outcome of one run (no wall-clock data)."""

    scenario: str
    arm: str
    seed: int
    metrics: Mapping[str, float | None]
    curves: Mapping[str, Mapping[int, float | None]] = field(default_factory=dict)

    def digest(self) -> str:
        payload = {
            "scenario": self.scenario,
            "arm": self.arm,
            "seed": self.seed,
            "metrics": dict(sorted(self.metrics.items())),
            "curves": {
                k: {str(h): v for h, v in c.items()} for k, c in sorted(self.curves.items())
            },
        }
        blob = json.dumps(payload, sort_keys=True, allow_nan=False)
        return hashlib.sha256(blob.encode()).hexdigest()


@dataclass(frozen=True)
class PerfMeasurement:
    """Wall-clock measurement of one run: throughput unprofiled, latency profiled."""

    scenario: str
    arm: str
    seed: int
    events: int
    wall_ns: int
    profiled: bool

    @property
    def events_per_s(self) -> float:
        return self.events / (self.wall_ns / 1e9) if self.wall_ns else 0.0


@dataclass(frozen=True)
class Estimate:
    n: int
    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class SummaryRow:
    scenario: str
    arm: str
    metric: str
    estimate: Estimate | None
    vs_baseline: Estimate | None
    wins: int | None
    """Seeds where this arm's value was strictly *above* the baseline's."""


def grid_digest(runs: Sequence[RunMetrics]) -> str:
    joined = "".join(r.digest() for r in sorted(runs, key=lambda r: (r.scenario, r.arm, r.seed)))
    return hashlib.sha256(joined.encode()).hexdigest()


def _estimate(
    values: Sequence[float], rngs: RngFactory, key: str, samples: int, level: float
) -> Estimate | None:
    if len(values) < _MIN_SEEDS:
        return None
    if len(set(values)) == 1:
        return Estimate(len(values), values[0], values[0], values[0])
    result = paired_bootstrap_ci(values, rngs.for_component(key), samples=samples, level=level)
    return Estimate(result.n, result.mean_diff, result.ci_low, result.ci_high)


def summarize(
    runs: Sequence[RunMetrics],
    *,
    baseline_arm: str,
    rngs: RngFactory,
    samples: int,
    level: float,
) -> list[SummaryRow]:
    by_cell: dict[tuple[str, str], dict[int, RunMetrics]] = defaultdict(dict)
    for run in runs:
        if run.seed in by_cell[(run.scenario, run.arm)]:
            raise ValueError(f"duplicate run {run.scenario}/{run.arm}/{run.seed}")
        by_cell[(run.scenario, run.arm)][run.seed] = run
    metric_names = sorted({name for run in runs for name in run.metrics})
    rows: list[SummaryRow] = []
    for (scenario, arm), cell in sorted(by_cell.items()):
        base = by_cell.get((scenario, baseline_arm), {})
        for name in metric_names:
            values = [v for r in cell.values() if (v := r.metrics.get(name)) is not None]
            key = f"bench.{scenario}.{arm}.{name}"
            estimate = _estimate(values, rngs, key, samples, level)
            diff: Estimate | None = None
            wins: int | None = None
            if arm != baseline_arm and base:
                diffs = []
                for seed, run in sorted(cell.items()):
                    mine = run.metrics.get(name)
                    other = base[seed].metrics.get(name) if seed in base else None
                    if mine is not None and other is not None:
                        diffs.append(mine - other)
                diff = _estimate(diffs, rngs, key + ".diff", samples, level)
                wins = sum(1 for d in diffs if d > 0) if diffs else None
            rows.append(SummaryRow(scenario, arm, name, estimate, diff, wins))
    return rows


def curve_estimates(
    runs: Sequence[RunMetrics],
    curve: str,
    *,
    rngs: RngFactory,
    samples: int,
    level: float,
) -> dict[tuple[str, str], dict[int, Estimate | None]]:
    """Per scenario x arm, the across-seed mean markout (with CI) at each horizon."""
    grouped: dict[tuple[str, str], list[RunMetrics]] = defaultdict(list)
    for run in runs:
        grouped[(run.scenario, run.arm)].append(run)
    out: dict[tuple[str, str], dict[int, Estimate | None]] = {}
    for (scenario, arm), cell in sorted(grouped.items()):
        horizons = sorted({h for r in cell for h in r.curves.get(curve, {})})
        out[(scenario, arm)] = {}
        for h in horizons:
            values = [v for r in cell if (v := r.curves.get(curve, {}).get(h)) is not None]
            key = f"bench.curve.{curve}.{scenario}.{arm}.{h}"
            out[(scenario, arm)][h] = _estimate(values, rngs, key, samples, level)
    return out


def median_iqr(values: Sequence[float]) -> tuple[float, float, float]:
    """Median and the 25th/75th percentiles (inclusive method)."""
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q2, q1, q3
