"""Quote sniper: low-latency true-price feed; hits resting quotes the moment they go stale.

Implements ``Participant``, ``LatentListener``, ``MarketDataListener``. On every true-price tick,
if ``latent - best_ask >= edge_ticks`` it lifts the ask with an IOC at that price (or hits the
bid in the mirror case). It fires at most once per public book update it has seen, so it does
not spam the same stale level while its order is in flight. It uses no randomness.
"""

from __future__ import annotations

from collections.abc import Sequence

from mm.domain.types import AgentId, Nanos, OrderKind, Side
from mm.sim.base import Action, MarketUpdate, Submit
from mm.sim.order_factory import LastBook, OrderFactory


class QuoteSniper:
    def __init__(self, orders: OrderFactory, *, qty: int, edge_ticks: float) -> None:
        self._orders = orders
        self._qty = qty
        self._edge = edge_ticks
        self._view = LastBook()
        self._armed = False

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    def on_start(self, now: Nanos) -> Sequence[Action]:
        del now
        return ()

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        del now
        self._view.book = update.book
        self._armed = True
        return ()

    def on_latent(self, now: Nanos, price: float) -> Sequence[Action]:
        if not self._armed:
            return ()
        ask, bid = self._view.contra(Side.BID), self._view.contra(Side.ASK)
        if ask is not None and price - ask.px >= self._edge:
            side, px = Side.BID, ask.px
        elif bid is not None and bid.px - price >= self._edge:
            side, px = Side.ASK, bid.px
        else:
            return ()
        self._armed = False
        return (Submit(self._orders.make(side, px, self._qty, OrderKind.IOC, now)),)
