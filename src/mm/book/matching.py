"""Price-time priority matching engine. Implements ``book.base.MatchingEngine``.

Rules:
* An incoming order matches the best opposite price first and, within a price, the earliest
  arrival first. Every trade prints at the **resting** order's price.
* ``LIMIT`` rests its remainder, ``IOC`` cancels it, ``POST_ONLY`` is rejected if it would
  match on arrival.
* Modify: a same-price size cut keeps time priority; anything else (price change, size increase)
  loses it and is processed like a new arrival (it may trade if the new price crosses).
* Self-trade prevention (configurable): ``CANCEL_RESTING`` removes the incoming order's own
  resting order and keeps matching; ``CANCEL_AGGRESSOR`` cancels the incoming remainder.
* Order ids are single-use for the life of the engine (a filled id cannot be resubmitted).

Guarantees checked by tests: no order trades more than its leaves (no double fill), quantity is
conserved on every call, and the book is never crossed or locked after any call.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, unique

from mm.book.base import FeeSchedule, OrderBook, OrderBookView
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
from mm.domain.orders import Fill, Order, RestingOrder
from mm.domain.types import (
    AgentId,
    FlowLabel,
    Liquidity,
    Nanos,
    OrderId,
    OrderKind,
    Qty,
    Side,
    Tick,
    require_int,
)


@unique
class SelfTradePolicy(Enum):
    CANCEL_RESTING = "cancel_resting"
    CANCEL_AGGRESSOR = "cancel_aggressor"


@dataclass(frozen=True, slots=True)
class _Incoming:
    """Identity and limit of the order currently being matched."""

    order_id: OrderId
    owner: AgentId
    side: Side
    px: Tick
    kind: OrderKind
    label: FlowLabel


class PriceTimeMatchingEngine:
    def __init__(self, book: OrderBook, fees: FeeSchedule, self_trade: SelfTradePolicy) -> None:
        self._book = book
        self._fees = fees
        self._self_trade = self_trade
        self._used_ids: set[OrderId] = set()
        self._next_seq = 0

    @property
    def book(self) -> OrderBookView:
        return self._book

    # ------------------------------------------------------------------ commands

    def submit(self, order: Order, ts: Nanos) -> tuple[BookEvent, ...]:
        require_int("ts", ts, minimum=0)
        if order.id in self._used_ids:
            return (OrderRejected(ts, order.id, RejectReason.DUPLICATE_ORDER_ID),)
        self._used_ids.add(order.id)
        if order.kind is OrderKind.POST_ONLY and self._would_cross(order.side, order.px):
            return (OrderRejected(ts, order.id, RejectReason.POST_ONLY_WOULD_CROSS),)
        incoming = _Incoming(order.id, order.owner, order.side, order.px, order.kind, order.label)
        events: list[BookEvent] = []
        self._process(incoming, order.qty, ts, events)
        return tuple(events)

    def cancel(self, order_id: OrderId, ts: Nanos) -> tuple[BookEvent, ...]:
        require_int("ts", ts, minimum=0)
        removed = self._book.remove(order_id)
        if removed is None:
            return (OrderRejected(ts, order_id, RejectReason.UNKNOWN_ORDER),)
        return (self._cancelled(removed, removed.leaves, CancelReason.USER, ts),)

    def modify(
        self, order_id: OrderId, new_px: Tick, new_qty: Qty, ts: Nanos
    ) -> tuple[BookEvent, ...]:
        require_int("ts", ts, minimum=0)
        require_int("new_px", new_px, minimum=1)
        require_int("new_qty", new_qty, minimum=1)
        current = self._book.get(order_id)
        if current is None:
            return (OrderRejected(ts, order_id, RejectReason.UNKNOWN_ORDER),)

        keeps_priority = new_px == current.px and new_qty <= current.leaves
        modified = OrderModified(
            ts,
            order_id,
            current.owner,
            current.side,
            current.px,
            current.leaves,
            new_px,
            new_qty,
            priority_kept=keeps_priority,
        )
        if keeps_priority:
            if new_qty < current.leaves:
                self._book.reduce_to(order_id, new_qty)
            return (modified,)
        if current.kind is OrderKind.POST_ONLY and self._would_cross(current.side, new_px):
            return (OrderRejected(ts, order_id, RejectReason.POST_ONLY_WOULD_CROSS),)

        self._book.remove(order_id)
        events: list[BookEvent] = [modified]
        incoming = _Incoming(
            order_id, current.owner, current.side, new_px, current.kind, current.label
        )
        self._process(incoming, new_qty, ts, events)
        return tuple(events)

    # ------------------------------------------------------------------ internals

    def _would_cross(self, side: Side, px: Tick) -> bool:
        head = self._book.best_order(side.opposite)
        return head is not None and (px - head.px) * side.sign >= 0

    def _process(self, incoming: _Incoming, qty: Qty, ts: Nanos, events: list[BookEvent]) -> None:
        """Match, then rest / cancel the remainder according to the order kind."""
        leaves, stopped_by_self_trade = self._match(incoming, qty, ts, events)
        if leaves == 0:
            return
        if stopped_by_self_trade:
            reason = CancelReason.SELF_TRADE
        elif not incoming.kind.can_rest:
            reason = CancelReason.IOC_EXPIRED
        else:
            self._book.rest(
                RestingOrder(
                    incoming.order_id,
                    incoming.owner,
                    incoming.side,
                    incoming.px,
                    Qty(leaves),
                    incoming.kind,
                    incoming.label,
                    ts,
                    self._take_seq(),
                )
            )
            events.append(
                OrderAccepted(
                    ts, incoming.order_id, incoming.owner, incoming.side, incoming.px, Qty(leaves)
                )
            )
            return
        events.append(
            OrderCancelled(
                ts,
                incoming.order_id,
                incoming.owner,
                incoming.side,
                incoming.px,
                Qty(leaves),
                reason,
            )
        )

    def _match(
        self, incoming: _Incoming, qty: Qty, ts: Nanos, events: list[BookEvent]
    ) -> tuple[int, bool]:
        """Cross against the opposite side. Returns (unfilled qty, stopped by self-trade)."""
        leaves: int = qty
        contra = incoming.side.opposite
        while leaves > 0:
            head = self._book.best_order(contra)
            if head is None or (incoming.px - head.px) * incoming.side.sign < 0:
                break
            if head.owner == incoming.owner:
                if self._self_trade is SelfTradePolicy.CANCEL_AGGRESSOR:
                    return leaves, True
                self._book.remove(head.order_id)
                events.append(self._cancelled(head, head.leaves, CancelReason.SELF_TRADE, ts))
                continue
            traded = min(leaves, head.leaves)
            events.append(self._execution(head, incoming, Qty(traded), ts))
            if traded == head.leaves:
                self._book.remove(head.order_id)
            else:
                self._book.reduce_to(head.order_id, Qty(head.leaves - traded))
            leaves -= traded
        return leaves, False

    def _execution(self, maker: RestingOrder, taker: _Incoming, qty: Qty, ts: Nanos) -> Execution:
        maker_fill = Fill(
            ts,
            maker.order_id,
            maker.owner,
            maker.side,
            maker.px,
            qty,
            self._fees.fee(Liquidity.MAKER, qty),
            Liquidity.MAKER,
            taker.label,
        )
        taker_fill = Fill(
            ts,
            taker.order_id,
            taker.owner,
            taker.side,
            maker.px,
            qty,
            self._fees.fee(Liquidity.TAKER, qty),
            Liquidity.TAKER,
            maker.label,
        )
        return Execution(maker_fill, taker_fill)

    @staticmethod
    def _cancelled(
        order: RestingOrder, qty: int, reason: CancelReason, ts: Nanos
    ) -> OrderCancelled:
        return OrderCancelled(
            ts, order.order_id, order.owner, order.side, order.px, Qty(qty), reason
        )

    def _take_seq(self) -> int:
        seq = self._next_seq
        self._next_seq += 1
        return seq
