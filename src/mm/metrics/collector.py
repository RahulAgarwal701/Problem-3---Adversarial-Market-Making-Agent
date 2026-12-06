"""Wall-clock performance probes: per-event latency profiler, stopwatch and percentiles.

The only module allowed to read a clock (architecture test). Nothing here feeds back into the
simulation: the event loop calls ``measure`` around each dispatch only when a profiler is
injected, and results go to the report's ``perf`` section, which is excluded from the
determinism hash (I-8). ``time.perf_counter_ns`` is monotonic and integer.

Percentiles use the **nearest-rank** definition: ``p_q = x_(ceil(q n))`` of the sorted sample.
It always returns an observed value and needs no interpolation choice, so two tools that agree
on the definition agree on the number.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

PERCENTILES: tuple[float, ...] = (0.5, 0.9, 0.99, 0.999)


def percentile(values: Sequence[int], q: float) -> int:
    """Nearest-rank percentile of an unsorted sample (``0 < q <= 1``)."""
    if not values:
        raise ValueError("percentile of an empty sample")
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q * len(ordered))) - 1]


@dataclass(frozen=True, slots=True)
class LatencySummary:
    count: int
    mean_ns: float
    p50_ns: int
    p90_ns: int
    p99_ns: int
    p999_ns: int

    @classmethod
    def of(cls, values: Sequence[int]) -> LatencySummary:
        p50, p90, p99, p999 = (percentile(values, q) for q in PERCENTILES)
        return cls(len(values), sum(values) / len(values), p50, p90, p99, p999)


class WallClockProfiler:
    """Implements ``sim.base.EventProfiler``: wall time per dispatched event, keyed by kind."""

    def __init__(self) -> None:
        self._samples: defaultdict[str, list[int]] = defaultdict(list)

    @contextmanager
    def measure(self, kind: str) -> Iterator[None]:
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self._samples[kind].append(time.perf_counter_ns() - start)

    def samples(self) -> Mapping[str, Sequence[int]]:
        return dict(self._samples)

    def summary(self) -> dict[str, LatencySummary]:
        return {kind: LatencySummary.of(v) for kind, v in sorted(self._samples.items()) if v}


class Stopwatch:
    """Elapsed wall time of a block, in nanoseconds."""

    def __init__(self) -> None:
        self.elapsed_ns = 0

    @contextmanager
    def running(self) -> Iterator[None]:
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self.elapsed_ns = time.perf_counter_ns() - start
