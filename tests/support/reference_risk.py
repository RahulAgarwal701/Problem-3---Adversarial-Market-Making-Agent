"""Independent reference for the risk ledger's worst-case exposure, notional and equity.

Deliberately written differently from ``mm.risk.ledger``: each order keeps the full list of
versions it was ever sent with, an index of the version currently applied at the venue, the set
of versions rejected, and the quantity filled on the applied version. Nothing is popped or
mutated in place. It is driven by the same observable stream (what was forwarded to the venue,
what the venue reported, which books were delivered), so the two must agree exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mm.domain.book_events import (
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
    RejectReason,
)
from mm.domain.events import BookTop
from mm.domain.orders import Fill
from mm.domain.types import OrderId, Side
from mm.sim.base import ExecReport


@dataclass
class _Ref:
    side: Side
    prices: list[int]
    qtys: list[int]
    applied: int = 0
    filled_on_applied: int = 0
    rejected: set[int] = field(default_factory=set)
    submit_pending: bool = True
    modifies_sent: int = 0
    modifies_resolved: int = 0
    cancel_sent: bool = False
    gone: bool = False

    def unresolved(self) -> bool:
        return self.submit_pending or self.modifies_resolved < self.modifies_sent

    def pending(self) -> list[int]:
        return [i for i in range(self.applied + 1, len(self.qtys)) if i not in self.rejected]

    def worst(self) -> int:
        if self.gone:
            return 0
        live = max(0, self.qtys[self.applied] - self.filled_on_applied)
        return live + sum(self.qtys[i] for i in self.pending())

    def notional_lots_ticks(self) -> int:
        if self.gone:
            return 0
        live = max(0, self.qtys[self.applied] - self.filled_on_applied)
        return live * self.prices[self.applied] + sum(
            self.qtys[i] * self.prices[i] for i in self.pending()
        )

    def prices_possible(self) -> set[int]:
        if self.gone:
            return set()
        out = {self.prices[i] for i in self.pending()}
        if self.qtys[self.applied] - self.filled_on_applied > 0 or self.pending():
            out.add(self.prices[self.applied])
        return out


class ReferenceRisk:
    def __init__(self, cash_scale: int) -> None:
        self.cash_scale = cash_scale
        self.orders: dict[OrderId, _Ref] = {}
        self.position = 0
        self.cash = 0
        self.mark_x2: int | None = None
        self.last_fill_px: int | None = None
        self.last_book_ts: int | None = None

    # ------------------------------------------------------------------ queries

    def worst(self, side: Side) -> int:
        return sum(o.worst() for o in self.orders.values() if o.side is side)

    def notional(self, side: Side) -> int:
        held = max(0, side.sign * self.position)
        held_money = held * self._mark_x2() * self.cash_scale // 2 if held else 0
        orders = sum(o.notional_lots_ticks() for o in self.orders.values() if o.side is side)
        return held_money + orders * self.cash_scale

    def possible_prices(self, side: Side) -> set[int]:
        out: set[int] = set()
        for o in self.orders.values():
            if o.side is side:
                out |= o.prices_possible()
        return out

    def equity(self) -> int:
        if self.position == 0:
            return self.cash
        return self.cash + self.position * self._mark_x2() * self.cash_scale // 2

    def open_ids(self) -> set[OrderId]:
        """Orders that may still rest or fill and have no cancel in flight. A fully filled
        order with no unresolved request can do neither."""
        return {
            oid
            for oid, o in self.orders.items()
            if not o.gone and not o.cancel_sent and (o.worst() > 0 or o.unresolved())
        }

    def _mark_x2(self) -> int:
        if self.mark_x2 is not None:
            return self.mark_x2
        assert self.last_fill_px is not None
        return 2 * self.last_fill_px

    # ------------------------------------------------------------------ updates

    def sent_new(self, order_id: OrderId, side: Side, px: int, qty: int) -> None:
        self.orders[order_id] = _Ref(side, [px], [qty])

    def sent_modify(self, order_id: OrderId, px: int, qty: int) -> None:
        o = self.orders[order_id]
        o.prices.append(px)
        o.qtys.append(qty)
        o.modifies_sent += 1

    def sent_cancel(self, order_id: OrderId) -> None:
        if order_id in self.orders:
            self.orders[order_id].cancel_sent = True

    def book(self, book: BookTop) -> None:
        self.last_book_ts = book.ts
        if book.bid is not None and book.ask is not None:
            self.mark_x2 = book.bid.px + book.ask.px

    def report(self, report: ExecReport) -> None:
        if isinstance(report, Fill):
            self.position += report.side.sign * report.qty
            self.cash -= report.side.sign * report.px * report.qty * self.cash_scale + report.fee
            self.last_fill_px = report.px
        o = self.orders.get(report.order_id)
        if o is None or o.gone:
            return
        if isinstance(report, Fill):
            o.submit_pending = False
            o.filled_on_applied += report.qty
        elif isinstance(report, OrderAccepted):
            o.submit_pending = False
        elif isinstance(report, OrderModified):
            nxt = o.pending()
            if nxt:
                o.applied = nxt[0]
                o.filled_on_applied = 0
            o.modifies_resolved += 1
        elif isinstance(report, OrderCancelled):
            o.gone = True
        elif isinstance(report, OrderRejected):
            if report.reason is RejectReason.UNKNOWN_ORDER or o.submit_pending:
                o.gone = True
            elif o.modifies_resolved < o.modifies_sent:
                nxt = o.pending()
                if nxt:
                    o.rejected.add(nxt[0])
                o.modifies_resolved += 1
