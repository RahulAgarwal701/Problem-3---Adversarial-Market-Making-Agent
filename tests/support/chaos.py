"""A deliberately reckless participant for the risk-gate invariant tests.

It sends every order kind at sizes from sane to oversized and at prices from inside the spread
to far outside the band, modifies and cancels random orders (including ones it never sent or
that are long gone), sends orders before any market data, and sometimes reacts to execution
reports (risk rejects included) with more orders. Its view of its own orders is deliberately
sloppy. The gate must keep every limit regardless.

All randomness comes from one seeded stream, so an episode is reproducible from its seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mm.domain.book_events import OrderCancelled, OrderRejected
from mm.domain.protocols import RandomSource
from mm.domain.types import AgentId, Nanos, OrderId, OrderKind, Qty, Side, Tick
from mm.sim.base import Action, Cancel, ExecReport, MarketUpdate, Modify, Submit
from mm.sim.order_factory import OrderFactory

KINDS = (OrderKind.LIMIT, OrderKind.IOC, OrderKind.POST_ONLY)


@dataclass(frozen=True)
class ChaosProfile:
    act_on_data: float  # probability of acting on a market update
    act_on_report: float  # probability of acting on an execution report
    max_burst: int  # actions per decision: 1..max_burst
    qty_scale: int  # sizes drawn from 1..1.5*qty_scale (about a third oversized vs the limit)
    band_ticks: int  # far prices are drawn out to 2x this from mid
    anchor_px: int  # price used before any book is seen


class ChaoticTrader:
    def __init__(self, orders: OrderFactory, rng: RandomSource, profile: ChaosProfile) -> None:
        self._orders = orders
        self._rng = rng
        self._p = profile
        self._mid = profile.anchor_px
        self._believed: list[OrderId] = []  # sloppy: only cancels/rejects remove entries

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return self._burst(now)  # before any market data: stale/band checks must deny

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        book = update.book
        if book.bid is not None and book.ask is not None:
            self._mid = (book.bid.px + book.ask.px) // 2
        if self._rng.random() < self._p.act_on_data:
            return self._burst(now)
        return ()

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        if isinstance(report, OrderCancelled | OrderRejected) and report.order_id in self._believed:
            self._believed.remove(report.order_id)
        if self._rng.random() < self._p.act_on_report:
            return self._burst(now)
        return ()

    # ------------------------------------------------------------------ random actions

    def _burst(self, now: Nanos) -> list[Action]:
        return [self._one(now) for _ in range(self._rng.randint(1, self._p.max_burst))]

    def _one(self, now: Nanos) -> Action:
        roll = self._rng.random()
        if roll < 0.5 or not self._believed:
            side = Side.BID if self._rng.random() < 0.5 else Side.ASK
            kind = KINDS[self._rng.randint(0, len(KINDS) - 1)]
            order = self._orders.make(side, self._price(), self._qty(), kind, now)
            self._believed.append(order.id)
            return Submit(order)
        target = self._target()
        if roll < 0.8:
            return Modify(target, Tick(self._price()), Qty(self._qty()))
        return Cancel(target)

    def _target(self) -> OrderId:
        if self._rng.random() < 0.1:
            return OrderId(self._rng.randint(0, 10_000))
        return self._believed[self._rng.randint(0, len(self._believed) - 1)]

    def _price(self) -> int:
        roll = self._rng.random()
        if roll < 0.7:
            offset = self._rng.randint(-5, 5)
        elif roll < 0.9:
            offset = self._rng.randint(-self._p.band_ticks, self._p.band_ticks)
        else:
            offset = self._rng.randint(-2 * self._p.band_ticks, 2 * self._p.band_ticks)
        return max(1, self._mid + offset)

    def _qty(self) -> int:
        return self._rng.randint(1, self._p.qty_scale + max(1, self._p.qty_scale // 2))
