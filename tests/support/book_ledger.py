"""Event-sourced ledger that checks matching-engine output using only the event stream.

It enforces, per call:
* **No double fill**: a maker can trade at most its current leaves; an order that is filled or
  cancelled never trades again; an incoming order never trades more than it brought.
* **Quantity conservation**: every lot an incoming order brings is accounted for exactly once,
  as executions plus either a resting remainder or a cancelled remainder. Globally,
  ``inflow - outflow == total resting leaves`` at all times.
* **Event contract**: event order and shapes as documented in ``mm.domain.book_events``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mm.domain.book_events import (
    BookEvent,
    CancelReason,
    Execution,
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
    RejectReason,
)
from mm.domain.orders import Order
from mm.domain.types import AgentId, OrderId, Side


class LedgerViolationError(AssertionError):
    """Raised when an event stream breaks an invariant."""


@dataclass
class _Live:
    owner: AgentId
    side: Side
    px: int
    leaves: int


@dataclass
class _Incoming:
    """The order being matched in the current call and how much of it is still unaccounted."""

    order_id: OrderId
    owner: AgentId
    side: Side
    px: int
    qty: int
    remaining: int
    settled: bool = False


def _fail(message: str) -> None:
    raise LedgerViolationError(message)


class EventLedger:
    def __init__(self) -> None:
        self.live: dict[OrderId, _Live] = {}
        self.closed: set[OrderId] = set()
        self.inflow = 0
        self.outflow = 0

    @property
    def resting_total(self) -> int:
        return sum(o.leaves for o in self.live.values())

    def _check_global(self) -> None:
        if self.inflow - self.outflow != self.resting_total:
            _fail(
                f"conservation: inflow {self.inflow} - outflow {self.outflow} "
                f"!= resting {self.resting_total}"
            )

    # ------------------------------------------------------------------ calls

    def on_submit(self, order: Order, events: Sequence[BookEvent]) -> None:
        if len(events) == 1 and isinstance(events[0], OrderRejected):
            if events[0].order_id != order.id:
                _fail("reject for the wrong order")
            return
        if order.id in self.live or order.id in self.closed:
            _fail(f"double use of order id {order.id}")
        self.inflow += order.qty
        incoming = _Incoming(order.id, order.owner, order.side, order.px, order.qty, order.qty)
        self._settle(incoming, events)

    def on_cancel(self, order_id: OrderId, events: Sequence[BookEvent]) -> None:
        if len(events) != 1:
            _fail("cancel must emit exactly one event")
        event = events[0]
        if isinstance(event, OrderRejected):
            if event.reason is not RejectReason.UNKNOWN_ORDER or order_id in self.live:
                _fail(f"cancel of live order {order_id} rejected")
            return
        if not isinstance(event, OrderCancelled) or event.reason is not CancelReason.USER:
            _fail("cancel must emit OrderCancelled(USER)")
            return
        self._close_resting(order_id, event.cancelled_qty)
        self._check_global()

    def on_modify(
        self, order_id: OrderId, new_px: int, new_qty: int, events: Sequence[BookEvent]
    ) -> None:
        first = events[0]
        if isinstance(first, OrderRejected):
            if len(events) != 1:
                _fail("reject must be the only event")
            if first.reason is RejectReason.UNKNOWN_ORDER and order_id in self.live:
                _fail(f"modify of live order {order_id} rejected as unknown")
            return
        if not isinstance(first, OrderModified):
            _fail("modify must start with OrderModified")
            return
        live = self.live.get(order_id)
        if live is None:
            _fail(f"modified order {order_id} is not live (double fill / zombie)")
            return
        if (first.old_px, first.old_leaves) != (live.px, live.leaves):
            _fail(f"modify reports stale state for {order_id}")
        if first.priority_kept:
            if len(events) != 1:
                _fail("priority-kept modify must be a single event")
            self.outflow += live.leaves - new_qty
            live.leaves = new_qty
            self._check_global()
            return
        del self.live[order_id]
        self.outflow += live.leaves
        self.inflow += new_qty
        incoming = _Incoming(order_id, live.owner, live.side, new_px, new_qty, new_qty)
        self._settle(incoming, events[1:])

    # ------------------------------------------------------------------ settlement

    def _settle(self, incoming: _Incoming, events: Sequence[BookEvent]) -> None:
        for event in events:
            if incoming.settled:
                _fail(f"event after order {incoming.order_id} was settled: {event}")
            if isinstance(event, Execution):
                self._on_execution(event, incoming)
            elif isinstance(event, OrderCancelled):
                self._on_cancel_during_match(event, incoming)
            elif isinstance(event, OrderAccepted):
                self._on_accept(event, incoming)
            else:
                _fail(f"unexpected event during matching: {event}")
        if incoming.remaining != 0:
            _fail(
                f"conservation: {incoming.remaining} lots of order {incoming.order_id} "
                "unaccounted for"
            )
        if incoming.order_id not in self.live:
            self.closed.add(incoming.order_id)
        self._check_global()

    def _on_execution(self, event: Execution, incoming: _Incoming) -> None:
        maker, taker = event.maker_fill, event.taker_fill
        if (taker.order_id, taker.owner, taker.side) != (
            incoming.order_id,
            incoming.owner,
            incoming.side,
        ):
            _fail("taker fill does not belong to the incoming order")
        if maker.owner == incoming.owner:
            _fail("self-trade executed")
        live = self.live.get(maker.order_id)
        if live is None:
            _fail(f"double fill: maker {maker.order_id} is not live")
            return
        if maker.qty > live.leaves:
            _fail(f"double fill: maker {maker.order_id} traded {maker.qty} > {live.leaves}")
        if maker.px != live.px or maker.side is not live.side:
            _fail("execution not at the resting order's price/side")
        if (incoming.px - maker.px) * incoming.side.sign < 0:
            _fail("execution violates the incoming order's limit price")
        live.leaves -= maker.qty
        self.outflow += 2 * maker.qty  # both sides' quantity leaves the system
        if live.leaves == 0:
            del self.live[maker.order_id]
            self.closed.add(maker.order_id)
        incoming.remaining -= event.qty
        if incoming.remaining < 0:
            _fail(f"double fill: incoming {incoming.order_id} traded more than {incoming.qty}")
        incoming.settled = incoming.remaining == 0

    def _on_cancel_during_match(self, event: OrderCancelled, incoming: _Incoming) -> None:
        if event.order_id != incoming.order_id:
            if event.reason is not CancelReason.SELF_TRADE or event.owner != incoming.owner:
                _fail("only self-trade prevention may cancel another order mid-match")
            self._close_resting(event.order_id, event.cancelled_qty)
            return
        if event.reason not in (CancelReason.IOC_EXPIRED, CancelReason.SELF_TRADE):
            _fail("incoming remainder cancelled with a USER reason")
        if event.cancelled_qty != incoming.remaining:
            _fail(
                f"conservation: cancelled {event.cancelled_qty} != remaining {incoming.remaining}"
            )
        self.outflow += incoming.remaining
        incoming.remaining, incoming.settled = 0, True

    def _on_accept(self, event: OrderAccepted, incoming: _Incoming) -> None:
        if (event.order_id, event.leaves, event.px) != (
            incoming.order_id,
            incoming.remaining,
            incoming.px,
        ):
            _fail(f"conservation: accepted {event} but remaining is {incoming.remaining}")
        self.live[incoming.order_id] = _Live(
            incoming.owner, incoming.side, incoming.px, incoming.remaining
        )
        incoming.remaining, incoming.settled = 0, True

    def _close_resting(self, order_id: OrderId, qty: int) -> None:
        live = self.live.pop(order_id, None)
        if live is None:
            _fail(f"cancelled order {order_id} is not live")
            return
        if qty != live.leaves:
            _fail(f"conservation: cancelled {qty} != leaves {live.leaves}")
        self.outflow += qty
        self.closed.add(order_id)
