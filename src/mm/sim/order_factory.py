"""Order construction for simulated participants, and the last public book they have seen."""

from __future__ import annotations

from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import Order
from mm.domain.protocols import IdGenerator, RandomSource
from mm.domain.types import NANOS_PER_SECOND, AgentId, FlowLabel, Nanos, OrderKind, Qty, Side, Tick

MIN_PRICE = 1


def next_poisson_arrival(rng: RandomSource, rate_hz: float, now: Nanos) -> Nanos:
    """Next event of a Poisson process: exponential gap, at least 1 ns so time always advances."""
    gap = int(rng.expovariate(rate_hz) * NANOS_PER_SECOND)
    return Nanos(now + max(gap, 1))


class OrderFactory:
    """Stamps owner, ground-truth label and a venue-unique id on every order an agent sends."""

    def __init__(self, agent_id: AgentId, label: FlowLabel, ids: IdGenerator) -> None:
        self._agent_id = agent_id
        self._label = label
        self._ids = ids

    @property
    def agent_id(self) -> AgentId:
        return self._agent_id

    def make(self, side: Side, px: int, qty: int, kind: OrderKind, now: Nanos) -> Order:
        return Order(
            self._ids.next_id(),
            self._agent_id,
            side,
            Tick(max(px, MIN_PRICE)),
            Qty(qty),
            kind,
            now,
            self._label,
        )


class LastBook:
    """The most recent top of book a participant has received (its possibly stale view)."""

    def __init__(self) -> None:
        self.book: BookTop | None = None

    def contra(self, side: Side) -> PriceLevel | None:
        """Best level an order on ``side`` would trade against."""
        if self.book is None:
            return None
        return self.book.ask if side is Side.BID else self.book.bid

    def mid(self) -> float | None:
        if self.book is None or self.book.mark_x2 is None:
            return None
        return self.book.mark_x2 / 2
