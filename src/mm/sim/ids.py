"""Deterministic, monotonically increasing order ids. Implements ``IdGenerator``."""

from __future__ import annotations

from mm.domain.types import OrderId, require_int


class SequentialIds:
    """One instance is shared by every participant, so ids are unique venue-wide."""

    def __init__(self, start: int) -> None:
        require_int("start", start, minimum=0)
        self._next = start

    def next_id(self) -> OrderId:
        value = self._next
        self._next += 1
        return OrderId(value)
