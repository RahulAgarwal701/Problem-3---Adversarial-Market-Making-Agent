"""Background maker: the exogenous liquidity that gives the simulated market a book.

Implements ``Participant``, ``LatentListener``, ``ExecReportListener``. It quotes a passive
(POST_ONLY) ladder of ``levels`` per side around the true price, ``half_spread_ticks`` away
from it and ``level_step_ticks`` apart. It re-quotes only when the true price has moved at
least ``requote_threshold_ticks`` since its last quote, by modifying each ladder slot in place
(one atomic exchange operation per slot, so the book never flickers empty). Between re-quotes
its orders go stale, which is exactly the opportunity the sniper and informed trader exploit.
It is deliberately simple and is *not* the strategy under test.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from mm.domain.book_events import OrderCancelled, OrderRejected
from mm.domain.orders import Fill
from mm.domain.types import AgentId, Nanos, OrderId, OrderKind, Qty, Side, Tick
from mm.sim.base import Action, Cancel, ExecReport, Modify, Submit
from mm.sim.order_factory import MIN_PRICE, OrderFactory


class BackgroundMaker:
    def __init__(
        self,
        orders: OrderFactory,
        *,
        half_spread_ticks: int,
        levels: int,
        level_step_ticks: int,
        qty_per_level: int,
        requote_threshold_ticks: float,
        withdraw_after_ns: int,
    ) -> None:
        if min(half_spread_ticks, levels, level_step_ticks, qty_per_level) < 1:
            raise ValueError("spread, levels, step and qty must all be >= 1")
        self._orders = orders
        self._half_spread = half_spread_ticks
        self._levels = levels
        self._step = level_step_ticks
        self._qty = qty_per_level
        self._threshold = requote_threshold_ticks
        if withdraw_after_ns < 0:
            raise ValueError("withdraw_after_ns must be >= 0 (0 = never)")
        self._withdraw_after = withdraw_after_ns
        self._withdrawn = False
        self._center: float | None = None
        self._slots: dict[tuple[Side, int], tuple[OrderId, int]] = {}  # slot -> (id, px)
        self._live: dict[OrderId, int] = {}  # sent and not known to be finished -> leaves

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    @property
    def live_orders(self) -> int:
        return len(self._live)

    def on_start(self, now: Nanos) -> Sequence[Action]:
        del now
        return ()

    def ladder(self, price: float) -> list[tuple[Side, int, int]]:
        """(side, level, px) quotes around ``price``; every bid is strictly below every ask."""
        best_bid = math.floor(price) - self._half_spread
        best_ask = math.ceil(price) + self._half_spread
        quotes: list[tuple[Side, int, int]] = []
        for k in range(self._levels):
            if best_bid - k * self._step >= MIN_PRICE:
                quotes.append((Side.BID, k, best_bid - k * self._step))
            quotes.append((Side.ASK, k, best_ask + k * self._step))
        return quotes

    def on_latent(self, now: Nanos, price: float) -> Sequence[Action]:
        if self._withdrawn:
            return ()
        if self._withdraw_after and now >= self._withdraw_after:
            # Liquidity withdrawal (out-of-sample stress): cancel everything, never return.
            self._withdrawn = True
            cancels: list[Action] = [Cancel(order_id) for order_id, _ in self._slots.values()]
            self._slots.clear()
            return cancels
        if self._center is not None and abs(price - self._center) < self._threshold:
            return ()
        rising = self._center is None or price > self._center
        self._center = price
        # Move the side the price is heading towards first, so a re-quote never crosses the
        # maker's own not-yet-moved quotes on the other side.
        first = Side.ASK if rising else Side.BID
        quotes = sorted(self.ladder(price), key=lambda q: (q[0] is not first, q[1]))
        wanted = {(side, k) for side, k, _ in quotes}
        actions: list[Action] = []
        for slot in sorted(set(self._slots) - wanted, key=lambda s: (s[0].value, s[1])):
            order_id, _ = self._slots.pop(slot)
            actions.append(Cancel(order_id))
        for side, k, px in quotes:
            actions.extend(self._place(side, k, px, now))
        return actions

    def _place(self, side: Side, level: int, px: int, now: Nanos) -> list[Action]:
        """Keep the slot's order if it is already right; modify it in place if it is live
        (one atomic exchange operation, no gap in the book); otherwise post a new order."""
        current = self._slots.get((side, level))
        if current is not None and current[0] in self._live:
            order_id, old_px = current
            if old_px == px and self._live[order_id] == self._qty:
                return []
            self._slots[(side, level)] = (order_id, px)
            self._live[order_id] = self._qty
            return [Modify(order_id, Tick(px), Qty(self._qty))]
        order = self._orders.make(side, px, self._qty, OrderKind.POST_ONLY, now)
        self._slots[(side, level)] = (order.id, px)
        self._live[order.id] = self._qty
        return [Submit(order)]

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        del now
        if isinstance(report, Fill):
            leaves = self._live.get(report.order_id, 0) - report.qty
            if leaves > 0:
                self._live[report.order_id] = leaves
            else:
                self._live.pop(report.order_id, None)
        elif isinstance(report, OrderCancelled | OrderRejected):
            # Rejected modify (filled in flight, or post-only would cross): the slot is
            # refilled with a fresh order at the next re-quote.
            self._live.pop(report.order_id, None)
        return ()
