r"""Risk ledger: our open orders with every version that may still fill, position, cash and mark.

Why versions
------------
A venue modify sets the order's leaves to an *absolute* quantity (``book.matching``). While a
modify is in flight the order may still fill at its old version first, and then the new version
can fill in full. So an order with unacknowledged modifies can fill up to the sum of all its
unacknowledged versions, and each one may rest at its own price. Counting only the latest
version (what a strategy believes) under-counts risk.

Each open order keeps ``versions`` (oldest first). The front is the version live at the venue as
far as our reports tell. Reports arrive in venue order (FIFO per channel), which makes the
bookkeeping exact:

* ``Fill``: reduces the front (the version live when the venue matched it);
* ``OrderModified``: the front is superseded, so pop it;
* ``OrderRejected``: rejects the oldest unresolved request. A rejected *submit* means the order
  never existed. A rejected *modify* drops that version. ``UNKNOWN_ORDER`` means it is gone
  (filled or cancelled at the venue);
* ``OrderCancelled``: the order is gone.

``outstanding`` lists unresolved requests in send order (``True`` = submit, ``False`` = modify).
A submit resolves on its first ``OrderAccepted`` or ``Fill`` (or on a cancel/reject).

Invariant this supports (I-4): ``side.sign * position + worst_qty(side) <= max_position`` at
every approval. Every future fill on ``side`` is bounded by ``worst_qty(side)``, so
``|position| <= max_position`` holds at the venue at all times.

Cash is integer ``Money`` (one unit = 1/cash_scale tick x lot), signed from our point of view;
fees are paid when positive. Equity is ``cash + position * mid``, exact because ``cash_scale``
is even (``mid * cash_scale = mark_x2 * cash_scale / 2``).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field

from mm.domain.book_events import (
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
    RejectReason,
)
from mm.domain.events import BookTop
from mm.domain.orders import Fill, Order
from mm.domain.types import NANOS_PER_SECOND, Money, Nanos, OrderId, Qty, Side, Tick, require_int
from mm.risk.base import OwnReport


@dataclass(slots=True)
class _Version:
    px: int
    qty: int


@dataclass(slots=True)
class _OpenOrder:
    side: Side
    versions: deque[_Version]
    outstanding: deque[bool] = field(default_factory=deque)
    cancel_sent: bool = False

    @property
    def worst_qty(self) -> int:
        return sum(v.qty for v in self.versions)


class ExposureLedger:
    """Implements ``risk.base.ExposureView`` plus the write side the manager drives."""

    def __init__(self, *, cash_scale: int) -> None:
        require_int("cash_scale", cash_scale, minimum=2)
        if cash_scale % 2:
            raise ValueError("cash_scale must be even (exact mid-price equity)")
        self._cash_scale = cash_scale
        self._orders: dict[OrderId, _OpenOrder] = {}
        self._ops: deque[int] = deque()  # send times of approved submits/modifies
        self._position = 0
        self._cash = 0
        self._mark_x2: int | None = None
        self._last_fill_px: int | None = None
        self._last_book_ts: Nanos | None = None
        self._anomalies = 0

    # ------------------------------------------------------------------ read side (ExposureView)

    @property
    def position(self) -> int:
        return self._position

    @property
    def cash(self) -> Money:
        return Money(self._cash)

    @property
    def mark_x2(self) -> int | None:
        return self._mark_x2

    @property
    def last_book_ts(self) -> Nanos | None:
        return self._last_book_ts

    @property
    def accounting_anomalies(self) -> int:
        """Fills larger than the version they hit. Must stay 0; tests assert it."""
        return self._anomalies

    def _open_on(self, side: Side) -> Iterator[_OpenOrder]:
        return (o for o in self._orders.values() if o.side is side)

    def worst_qty(self, side: Side) -> int:
        return sum(o.worst_qty for o in self._open_on(side))

    def notional_money(self, side: Side) -> int:
        held = max(0, side.sign * self._position)
        position_part = 0
        if held:
            mark_x2 = self._mark_x2_or_fill()
            position_part = held * mark_x2 * (self._cash_scale // 2)
        orders_part = sum(v.qty * v.px for o in self._open_on(side) for v in o.versions)
        return position_part + orders_part * self._cash_scale

    def order_notional_money(self, px: Tick, qty: Qty) -> int:
        return px * qty * self._cash_scale

    def possible_prices(self, side: Side) -> frozenset[int]:
        return frozenset(v.px for o in self._open_on(side) for v in o.versions)

    def ops_in_window(self, now: Nanos) -> int:
        while self._ops and self._ops[0] <= now - NANOS_PER_SECOND:
            self._ops.popleft()
        return len(self._ops)

    def equity(self) -> Money:
        if self._position == 0:
            return Money(self._cash)
        return Money(
            self._cash + self._position * self._mark_x2_or_fill() * (self._cash_scale // 2)
        )

    def _mark_x2_or_fill(self) -> int:
        if self._mark_x2 is not None:
            return self._mark_x2
        if self._last_fill_px is None:
            raise AssertionError("non-zero position without any price")  # pragma: no cover
        return 2 * self._last_fill_px

    def side_of(self, order_id: OrderId) -> Side | None:
        order = self._orders.get(order_id)
        return None if order is None else order.side

    def is_open(self, order_id: OrderId) -> bool:
        order = self._orders.get(order_id)
        return order is not None and not order.cancel_sent

    def is_known(self, order_id: OrderId) -> bool:
        return order_id in self._orders

    def open_orders(self) -> tuple[OrderId, ...]:
        return tuple(oid for oid, o in self._orders.items() if not o.cancel_sent)

    def tracked_orders(self) -> int:
        return len(self._orders)

    # ------------------------------------------------------------------ write side

    def record_new(self, order: Order, now: Nanos) -> None:
        if order.id in self._orders:
            raise ValueError(f"order {order.id} already tracked")
        self._orders[order.id] = _OpenOrder(
            order.side, deque([_Version(order.px, order.qty)]), deque([True])
        )
        self._ops.append(now)

    def record_modify(self, order_id: OrderId, px: Tick, qty: Qty, now: Nanos) -> None:
        order = self._orders[order_id]
        order.versions.append(_Version(px, qty))
        order.outstanding.append(False)
        self._ops.append(now)

    def record_cancel(self, order_id: OrderId) -> None:
        order = self._orders.get(order_id)
        if order is not None:
            order.cancel_sent = True

    def on_book(self, book: BookTop) -> None:
        self._last_book_ts = book.ts
        if book.bid is not None and book.ask is not None:
            self._mark_x2 = book.bid.px + book.ask.px

    def on_report(self, report: OwnReport) -> None:
        if isinstance(report, Fill):
            self._on_fill(report)
            return
        order = self._orders.get(report.order_id)
        if order is None:
            return
        if isinstance(report, OrderAccepted):
            if order.outstanding and order.outstanding[0]:
                order.outstanding.popleft()
        elif isinstance(report, OrderModified):
            if len(order.versions) > 1:
                order.versions.popleft()
            _resolve_first_modify(order)
        elif isinstance(report, OrderCancelled):
            del self._orders[report.order_id]
            return
        elif isinstance(report, OrderRejected):
            self._on_reject(report, order)
            return
        self._maybe_forget(report.order_id, order)

    def _on_fill(self, fill: Fill) -> None:
        self._position += fill.side.sign * fill.qty
        self._cash -= fill.side.sign * fill.px * fill.qty * self._cash_scale + fill.fee
        self._last_fill_px = fill.px
        order = self._orders.get(fill.order_id)
        if order is None:
            return
        if order.outstanding and order.outstanding[0]:
            order.outstanding.popleft()  # the submit reached the book
        front = order.versions[0]
        if fill.qty > front.qty:
            self._anomalies += 1
        front.qty = max(0, front.qty - fill.qty)
        self._maybe_forget(fill.order_id, order)

    def _on_reject(self, report: OrderRejected, order: _OpenOrder) -> None:
        if report.reason is RejectReason.UNKNOWN_ORDER:
            del self._orders[report.order_id]  # not (or no longer) at the venue
            return
        if order.outstanding and order.outstanding[0]:
            del self._orders[report.order_id]  # the submit itself was rejected
            return
        if order.outstanding:
            order.outstanding.popleft()
            if len(order.versions) > 1:
                del order.versions[1]  # the oldest pending version never happened
        self._maybe_forget(report.order_id, order)

    def _maybe_forget(self, order_id: OrderId, order: _OpenOrder) -> None:
        if order.worst_qty == 0 and not order.outstanding:
            del self._orders[order_id]


def _resolve_first_modify(order: _OpenOrder) -> None:
    for index, is_submit in enumerate(order.outstanding):
        if not is_submit:
            del order.outstanding[index]
            return
