"""Cross-cutting ports: randomness, time and identifiers. Implementations live in ``mm.sim``."""

from __future__ import annotations

from typing import Protocol

from mm.domain.types import Nanos, OrderId


class RandomSource(Protocol):
    """A deterministic random stream. Never use the ``random`` module directly elsewhere."""

    def random(self) -> float:
        """Uniform draw in [0, 1)."""
        ...

    def gauss(self, mu: float, sigma: float) -> float: ...

    def expovariate(self, rate: float) -> float: ...

    def poisson(self, lam: float) -> int: ...

    def randint(self, low: int, high: int) -> int:
        """Uniform integer in [low, high], both inclusive."""
        ...


class RngFactory(Protocol):
    def for_component(self, name: str) -> RandomSource:
        """The same (root seed, name) always yields the same stream (ADR-5)."""
        ...


class Clock(Protocol):
    def now(self) -> Nanos: ...

    def advance_to(self, ts: Nanos) -> None:
        """Move time forward; raises ClockRegressionError if ``ts < now()`` (I-7)."""
        ...


class IdGenerator(Protocol):
    def next_id(self) -> OrderId: ...
