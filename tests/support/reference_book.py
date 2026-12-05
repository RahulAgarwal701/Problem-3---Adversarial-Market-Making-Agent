"""A deliberately naive reference implementation of the matching rules, for differential tests.

It shares the *specification* with ``mm.book.matching`` but none of its data structures: orders
live in one flat list and priority is recomputed by sorting on every match (O(n log n) per
step). If the two implementations ever emit different events, one of them is wrong.
"""

from __future__ import annotations

from dataclasses import replace

from mm.book.fees import PerLotFeeSchedule
from mm.book.matching import SelfTradePolicy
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
    Liquidity,
    Nanos,
    OrderId,
    OrderKind,
    Qty,
    Side,
    Tick,
)


def _crosses(side: Side, limit: int, px: int) -> bool:
    return px <= limit if side is Side.BID else px >= limit


class ReferenceBook:
    def __init__(self, fees: PerLotFeeSchedule, policy: SelfTradePolicy) -> None:
        self._fees = fees
        self._policy = policy
        self.orders: list[RestingOrder] = []
        self._used: set[OrderId] = set()
        self._seq = 0

    def orders_of(self, owner: AgentId) -> tuple[RestingOrder, ...]:
        return tuple(sorted((o for o in self.orders if o.owner == owner), key=lambda o: o.seq))

    def _best(self, side: Side) -> RestingOrder | None:
        same_side = [o for o in self.orders if o.side is side]
        if not same_side:
            return None
        # better price first (higher bid / lower ask), then earlier arrival
        return sorted(same_side, key=lambda o: (-o.px * side.sign, o.seq))[0]

    def _find(self, order_id: OrderId) -> RestingOrder | None:
        return next((o for o in self.orders if o.order_id == order_id), None)

    def _drop(self, order_id: OrderId) -> None:
        self.orders = [o for o in self.orders if o.order_id != order_id]

    def submit(self, order: Order, ts: Nanos) -> tuple[BookEvent, ...]:
        if order.id in self._used:
            return (OrderRejected(ts, order.id, RejectReason.DUPLICATE_ORDER_ID),)
        self._used.add(order.id)
        best = self._best(order.side.opposite)
        if order.kind is OrderKind.POST_ONLY and best and _crosses(order.side, order.px, best.px):
            return (OrderRejected(ts, order.id, RejectReason.POST_ONLY_WOULD_CROSS),)
        out: list[BookEvent] = []
        self._run(order, ts, out)
        return tuple(out)

    def cancel(self, order_id: OrderId, ts: Nanos) -> tuple[BookEvent, ...]:
        found = self._find(order_id)
        if found is None:
            return (OrderRejected(ts, order_id, RejectReason.UNKNOWN_ORDER),)
        self._drop(order_id)
        return (
            OrderCancelled(
                ts,
                found.order_id,
                found.owner,
                found.side,
                found.px,
                found.leaves,
                CancelReason.USER,
            ),
        )

    def modify(self, order_id: OrderId, px: Tick, qty: Qty, ts: Nanos) -> tuple[BookEvent, ...]:
        found = self._find(order_id)
        if found is None:
            return (OrderRejected(ts, order_id, RejectReason.UNKNOWN_ORDER),)
        kept = px == found.px and qty <= found.leaves
        event = OrderModified(
            ts, order_id, found.owner, found.side, found.px, found.leaves, px, qty, kept
        )
        if kept:
            self.orders = [replace(o, leaves=qty) if o is found else o for o in self.orders]
            return (event,)
        best = self._best(found.side.opposite)
        if found.kind is OrderKind.POST_ONLY and best and _crosses(found.side, px, best.px):
            return (OrderRejected(ts, order_id, RejectReason.POST_ONLY_WOULD_CROSS),)
        self._drop(order_id)
        out: list[BookEvent] = [event]
        moved = Order(order_id, found.owner, found.side, px, qty, found.kind, ts, found.label)
        self._run(moved, ts, out)
        return tuple(out)

    def _run(self, incoming: Order, ts: Nanos, out: list[BookEvent]) -> None:
        oid, owner, side, px = incoming.id, incoming.owner, incoming.side, incoming.px
        kind, label = incoming.kind, incoming.label
        left: int = incoming.qty
        self_traded = False
        while left:
            best = self._best(side.opposite)
            if best is None or not _crosses(side, px, best.px):
                break
            if best.owner == owner:
                if self._policy is SelfTradePolicy.CANCEL_AGGRESSOR:
                    self_traded = True
                    break
                self._drop(best.order_id)
                out.append(
                    OrderCancelled(
                        ts,
                        best.order_id,
                        best.owner,
                        best.side,
                        best.px,
                        best.leaves,
                        CancelReason.SELF_TRADE,
                    )
                )
                continue
            q = Qty(min(left, best.leaves))
            out.append(
                Execution(
                    Fill(
                        ts,
                        best.order_id,
                        best.owner,
                        best.side,
                        best.px,
                        q,
                        self._fees.fee(Liquidity.MAKER, q),
                        Liquidity.MAKER,
                        label,
                    ),
                    Fill(
                        ts,
                        oid,
                        owner,
                        side,
                        best.px,
                        q,
                        self._fees.fee(Liquidity.TAKER, q),
                        Liquidity.TAKER,
                        best.label,
                    ),
                )
            )
            if q == best.leaves:
                self._drop(best.order_id)
            else:
                self.orders = [
                    replace(o, leaves=Qty(o.leaves - q)) if o is best else o for o in self.orders
                ]
            left -= q
        if not left:
            return
        if self_traded or kind is OrderKind.IOC:
            reason = CancelReason.SELF_TRADE if self_traded else CancelReason.IOC_EXPIRED
            out.append(OrderCancelled(ts, oid, owner, side, px, Qty(left), reason))
            return
        self.orders.append(
            RestingOrder(oid, owner, side, px, Qty(left), kind, label, ts, self._seq)
        )
        self._seq += 1
        out.append(OrderAccepted(ts, oid, owner, side, px, Qty(left)))
