"""Adapter that plugs a ``TradingAgent`` (our strategy stack) into the simulator.

Implements ``Participant``, ``MarketDataListener``, ``ExecReportListener``. The agent speaks in
desired quotes (``KeepQuote`` / ``ReplaceQuote`` / ``PullQuote``); this adapter turns them into
order operations on at most one resting POST_ONLY order per side:

* a side whose price and size are unchanged is left alone (no message churn);
* a live order is **modified in place** (one atomic exchange operation, no gap in our quote);
* a side with no live order gets a new order; a side no longer wanted is cancelled.

If the new bid would reach our own resting ask (or the new ask our own bid), the far side is
moved first, so a re-quote never trips the exchange's post-only check on our own order. Orders
filled or rejected in flight are forgotten when their report arrives; the next book update
re-quotes. Market data for one update is fed to the agent as its trades, then its book.

**Post-only rejects.** A rejected *modify* leaves the order resting at its old price, but a
report cannot say whether the rejected request was the submit or a modify. On a
``POST_ONLY_WOULD_CROSS`` reject of an order we hold, we therefore also send a ``Cancel`` (a
no-op if nothing rests). Measured before this fix: 12 of 20 default 300 s runs left orphan
orders the strategy no longer tracked, one still resting at the end of the run.

**Own-order removal.** The agent must price off *other* participants' liquidity: if our quote is
the touch, a fair value computed from the raw book moves whenever we move, and the agent chases
its own reflection (measured: ~16k modifies in 5 simulated seconds). So the book handed to the
agent is rebuilt from the published depth with our own believed resting size subtracted at its
price. While a modify is unacknowledged the order may still rest at its *old* price in the
depth we receive, so it is subtracted at its new price and at every pre-modify price still
awaiting acknowledgement (a FIFO per order: chained modifies each wait for their own report).
Measured: without this, in-flight modifies alone sustained ~850 modifies/s of self-chasing.
Over-subtraction can only understate others' size, is clamped at zero, and lasts at most one
latency round trip. The quote-rate limit (I-11) is the backstop for any residual churn.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from mm.domain.book_events import OrderCancelled, OrderModified, OrderRejected, RejectReason
from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import Fill, KeepQuote, PullQuote, Quote, QuoteAction
from mm.domain.types import (
    NANOS_PER_SECOND,
    AgentId,
    Nanos,
    OrderId,
    OrderKind,
    Qty,
    Side,
    require_int,
)
from mm.sim.base import Action, Cancel, ExecReport, MarketUpdate, Modify, Submit
from mm.sim.order_factory import OrderFactory
from mm.strategy.base import TradingAgent


def _levels(level: PriceLevel | None) -> tuple[PriceLevel, ...]:
    return () if level is None else (level,)


class MarketMakerParticipant:
    def __init__(self, orders: OrderFactory, agent: TradingAgent, *, max_ops_per_s: int) -> None:
        require_int("max_ops_per_s", max_ops_per_s, minimum=1)
        self._orders = orders
        self._agent = agent
        self._max_ops = max_ops_per_s
        self._recent_ops: deque[int] = deque()  # send times of quote-adding ops, last second
        self._slots: dict[Side, tuple[OrderId, PriceLevel]] = {}
        self._live: dict[OrderId, int] = {}  # sent, not known to be finished -> leaves
        # Pre-modify levels of modifies not yet acknowledged, oldest first (one ack pops one).
        self._previous: dict[OrderId, deque[PriceLevel]] = {}

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    def resting(self, side: Side) -> PriceLevel | None:
        """The level we believe we have resting (or in flight) on ``side``."""
        slot = self._slots.get(side)
        if slot is None or slot[0] not in self._live:
            return None
        return slot[1]

    def on_start(self, now: Nanos) -> Sequence[Action]:
        del now
        return ()

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        for trade in update.trades:
            self._agent.on_market_data(trade, now)
        return self._apply(self._agent.on_market_data(self.others_book(update), now), now)

    def others_book(self, update: MarketUpdate) -> BookTop:
        """Top of book with our own resting size removed (from depth when published)."""
        bid = self._best_excluding_own(Side.BID, update.bids or _levels(update.book.bid))
        ask = self._best_excluding_own(Side.ASK, update.asks or _levels(update.book.ask))
        if bid is not None and ask is not None and bid.px >= ask.px:
            return update.book  # stale own-order view would invert the book: fall back to raw
        return BookTop(update.book.ts, bid, ask)

    def _own_size_at(self, side: Side) -> dict[int, int]:
        """Price -> our size that may be resting there (current and pre-modify levels)."""
        out: dict[int, int] = {}
        slot = self._slots.get(side)
        if slot is not None and slot[0] in self._live:
            order_id, level = slot
            leaves = self._live[order_id]
            out[level.px] = out.get(level.px, 0) + leaves
            for previous in self._previous.get(order_id, ()):
                if previous.px != level.px:
                    out[previous.px] = max(out.get(previous.px, 0), previous.qty)
        return out

    def _best_excluding_own(self, side: Side, levels: tuple[PriceLevel, ...]) -> PriceLevel | None:
        own = self._own_size_at(side)
        for level in levels:
            qty = level.qty - min(level.qty, own.get(level.px, 0))
            if qty > 0:
                return PriceLevel(level.px, Qty(qty))
        return None

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        if isinstance(report, Fill):
            leaves = self._live.get(report.order_id, 0) - report.qty
            if leaves > 0:
                self._live[report.order_id] = leaves
            else:
                self._live.pop(report.order_id, None)
                self._previous.pop(report.order_id, None)
            self._agent.on_fill(report, now)
        elif isinstance(report, OrderCancelled | OrderRejected):
            held = self._live.pop(report.order_id, None) is not None
            self._previous.pop(report.order_id, None)
            if (
                held
                and isinstance(report, OrderRejected)
                and report.reason is RejectReason.POST_ONLY_WOULD_CROSS
            ):
                return [Cancel(report.order_id)]
        elif isinstance(report, OrderModified):
            pending = self._previous.get(report.order_id)
            if pending:
                pending.popleft()
                if not pending:
                    del self._previous[report.order_id]
        return ()

    @property
    def ops_in_last_second(self) -> int:
        return len(self._recent_ops)

    def _needs_op(self, side: Side, level: PriceLevel | None) -> bool:
        """Would moving ``side`` to ``level`` need a submit or modify (a rate-limited op)?"""
        if level is None:
            return False
        current = self._slots.get(side)
        if current is None or current[0] not in self._live:
            return True
        return current[1] != level or self._live[current[0]] != level.qty

    def _apply(self, action: QuoteAction, now: Nanos) -> list[Action]:
        if isinstance(action, KeepQuote):
            return []
        desired = Quote(None, None) if isinstance(action, PullQuote) else action.quote
        own_ask = self.resting(Side.ASK)
        ask_first = desired.bid is not None and own_ask is not None and desired.bid.px >= own_ask.px
        order = (Side.ASK, Side.BID) if ask_first else (Side.BID, Side.ASK)
        # Invariant I-11: at most max_ops_per_s submits/modifies per sliding second. Checked
        # before any state changes; a side that would exceed the budget keeps its current order
        # (re-evaluated on the next update). Cancels always pass: they only reduce risk.
        while self._recent_ops and self._recent_ops[0] <= now - NANOS_PER_SECOND:
            self._recent_ops.popleft()
        actions: list[Action] = []
        for side in order:
            level = desired.level(side)
            if self._needs_op(side, level):
                if len(self._recent_ops) >= self._max_ops:
                    continue
                self._recent_ops.append(now)
            actions.extend(self._place(side, level, now))
        return actions

    def _place(self, side: Side, level: PriceLevel | None, now: Nanos) -> list[Action]:
        current = self._slots.get(side)
        live = current is not None and current[0] in self._live
        if current is not None and live:
            order_id, resting = current
            if level is None:
                del self._slots[side]
                self._previous.pop(order_id, None)
                return [Cancel(order_id)]
            if resting == level and self._live[order_id] == level.qty:
                return []
            self._previous.setdefault(order_id, deque()).append(
                PriceLevel(resting.px, Qty(self._live[order_id]))
            )
            self._slots[side] = (order_id, level)
            self._live[order_id] = level.qty
            return [Modify(order_id, level.px, level.qty)]
        if level is None:
            return []
        order = self._orders.make(side, level.px, level.qty, OrderKind.POST_ONLY, now)
        self._slots[side] = (order.id, level)
        self._live[order.id] = level.qty
        return [Submit(order)]
