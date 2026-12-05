"""Ports for the limit order book and matching engine (venue side; never imported by the agent).

Storage (``OrderBook``) and rules (``MatchingEngine``) are separate: the book knows price levels
and FIFO queues; the engine knows priority, order kinds, self-trade prevention, modify
semantics and fees.
"""

from __future__ import annotations

from typing import Protocol

from mm.domain.book_events import BookEvent
from mm.domain.events import PriceLevel
from mm.domain.orders import Order, RestingOrder
from mm.domain.types import AgentId, Liquidity, Money, Nanos, OrderId, Qty, Side, Tick


class FeeSchedule(Protocol):
    def fee(self, liquidity: Liquidity, qty: Qty) -> Money:
        """Fee charged for ``qty`` lots; negative means a rebate."""
        ...


class OrderBookView(Protocol):
    """Read-only view handed to anything outside the engine."""

    def best_bid(self) -> PriceLevel | None: ...

    def best_ask(self) -> PriceLevel | None: ...

    def depth(self, side: Side, max_levels: int) -> tuple[PriceLevel, ...]:
        """Aggregated levels from best outward."""
        ...

    def get(self, order_id: OrderId) -> RestingOrder | None: ...

    def queue_ahead(self, order_id: OrderId) -> Qty:
        """Quantity ahead of this order at its price level. Raises BookError if not resting."""
        ...

    def orders_of(self, owner: AgentId) -> tuple[RestingOrder, ...]:
        """Resting orders of ``owner`` in the order they (re)joined the book."""
        ...

    def __len__(self) -> int:
        """Number of resting orders."""
        ...


class OrderBook(OrderBookView, Protocol):
    """Mutable storage. Callers (the engine) are responsible for matching rules."""

    def rest(self, order: RestingOrder) -> None:
        """Append to the back of its price level. Raises BookError on a duplicate id or if
        the order would cross the opposite side (defence in depth for "never crossed")."""
        ...

    def remove(self, order_id: OrderId) -> RestingOrder | None:
        """Remove and return the order, or None if it is not resting."""
        ...

    def reduce_to(self, order_id: OrderId, leaves: Qty) -> RestingOrder:
        """Lower an order's leaves in place, keeping time priority (1 <= leaves < current)."""
        ...

    def best_order(self, side: Side) -> RestingOrder | None:
        """Highest-priority order on ``side``: best price, then earliest arrival."""
        ...

    def invariant_violations(self) -> tuple[str, ...]:
        """Full structural self-audit; empty when consistent. O(orders)."""
        ...


class MatchingEngine(Protocol):
    @property
    def book(self) -> OrderBookView: ...

    def submit(self, order: Order, ts: Nanos) -> tuple[BookEvent, ...]: ...

    def cancel(self, order_id: OrderId, ts: Nanos) -> tuple[BookEvent, ...]: ...

    def modify(
        self, order_id: OrderId, new_px: Tick, new_qty: Qty, ts: Nanos
    ) -> tuple[BookEvent, ...]: ...
