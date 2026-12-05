"""Binary-heap event scheduler keyed by ``(ts, seq)``. Implements ``sim.base.EventScheduler``.

``seq`` is a global insertion counter, so events at the same timestamp are processed in the
order they were scheduled: deterministic, and never comparing event payloads. O(log n) push/pop.
"""

from __future__ import annotations

import heapq

from mm.domain.errors import ClockRegressionError
from mm.domain.types import Nanos, require_int
from mm.sim.base import SimEvent


class HeapScheduler:
    def __init__(self) -> None:
        self._heap: list[tuple[int, int, SimEvent]] = []
        self._seq = 0
        self._last_popped = 0

    def schedule(self, ts: Nanos, event: SimEvent) -> None:
        require_int("ts", ts, minimum=0)
        if ts < self._last_popped:
            raise ClockRegressionError(f"cannot schedule at {ts}, already at {self._last_popped}")
        heapq.heappush(self._heap, (ts, self._seq, event))
        self._seq += 1

    def pop(self) -> tuple[Nanos, SimEvent] | None:
        if not self._heap:
            return None
        ts, _, event = heapq.heappop(self._heap)
        self._last_popped = ts
        return Nanos(ts), event

    def __len__(self) -> int:
        return len(self._heap)
