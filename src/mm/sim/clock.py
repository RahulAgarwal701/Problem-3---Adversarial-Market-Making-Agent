"""Monotonic simulated clock. Implements ``domain.protocols.Clock`` (invariant I-7)."""

from __future__ import annotations

from mm.domain.errors import ClockRegressionError
from mm.domain.types import Nanos, require_int


class SimClock:
    def __init__(self, start: Nanos) -> None:
        require_int("start", start, minimum=0)
        self._now = start

    def now(self) -> Nanos:
        return self._now

    def advance_to(self, ts: Nanos) -> None:
        if ts < self._now:
            raise ClockRegressionError(f"clock cannot move back from {self._now} to {ts}")
        self._now = ts
