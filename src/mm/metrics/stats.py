r"""Statistics for paired A/B comparisons (common random numbers).

When two strategies run on the same seeds, per-seed differences ``d_i = y^B_i - y^A_i`` cancel
the shared market randomness, so the paired comparison is far more powerful than comparing two
independent means.

``paired_bootstrap_ci`` is the percentile bootstrap of the mean difference: resample the ``n``
differences with replacement ``B`` times, take each resample's mean, and report the
``(1 - level)/2`` and ``(1 + level)/2`` empirical quantiles. It makes no normality assumption
(per-seed PnL is heavy-tailed). The resampling draws from an injected ``RandomSource``, so a
reported interval is reproducible (determinism rule; ``random`` is never imported here).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from mm.domain.protocols import RandomSource
from mm.domain.types import require_int

_MIN_PAIRS = 2


@dataclass(frozen=True, slots=True)
class PairedComparison:
    mean_diff: float
    ci_low: float
    ci_high: float
    level: float
    wins: int
    """Pairs where the difference is strictly negative (B below A)."""
    n: int


def paired_bootstrap_ci(
    diffs: Sequence[float], rng: RandomSource, *, samples: int, level: float
) -> PairedComparison:
    """Percentile-bootstrap CI for the mean of paired differences ``diffs``."""
    if len(diffs) < _MIN_PAIRS:
        raise ValueError("need at least two paired differences")
    if not all(math.isfinite(d) for d in diffs):
        raise ValueError("differences must be finite")
    require_int("samples", samples, minimum=100)
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    n = len(diffs)
    means = sorted(
        statistics.fmean(diffs[rng.randint(0, n - 1)] for _ in range(n)) for _ in range(samples)
    )
    tail = (1.0 - level) / 2.0
    low = means[math.floor(tail * (samples - 1))]
    high = means[math.ceil((1.0 - tail) * (samples - 1))]
    return PairedComparison(
        statistics.fmean(diffs), low, high, level, sum(1 for d in diffs if d < 0), n
    )
