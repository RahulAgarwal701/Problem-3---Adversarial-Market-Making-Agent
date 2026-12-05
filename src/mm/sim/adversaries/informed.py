"""Informed trader: sees the future true price with noise and trades when the edge is large.

Implements ``Participant``, ``WakeupListener``, ``MarketDataListener``. At Poisson times it forms
``signal = latent(t + horizon) + N(0, signal_noise^2)``. If the signal clears the best ask by at
least ``threshold_ticks`` it buys with an IOC limited at ``floor(signal - threshold)`` (it never
pays more than its edge allows); symmetrically for sells. This is the adverse-selection source
a market maker must detect.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from mm.domain.protocols import RandomSource
from mm.domain.types import AgentId, Nanos, OrderKind, Side
from mm.sim.base import Action, LatentPriceOracle, MarketUpdate, Submit, Wakeup
from mm.sim.order_factory import LastBook, OrderFactory, next_poisson_arrival

_TAG = "arrival"


class InformedTrader:
    def __init__(
        self,
        orders: OrderFactory,
        rng: RandomSource,
        oracle: LatentPriceOracle,
        *,
        rate_hz: float,
        qty: int,
        horizon_ns: int,
        signal_noise_ticks: float,
        threshold_ticks: float,
    ) -> None:
        self._orders = orders
        self._rng = rng
        self._oracle = oracle
        self._rate_hz = rate_hz
        self._qty = qty
        self._horizon_ns = horizon_ns
        self._noise = signal_noise_ticks
        self._threshold = threshold_ticks
        self._view = LastBook()

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return (Wakeup(next_poisson_arrival(self._rng, self._rate_hz, now), _TAG),)

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        del now
        self._view.book = update.book
        return ()

    def _signal(self, now: Nanos) -> float:
        future = self._oracle.latent_fair(Nanos(now + self._horizon_ns))
        return future + self._rng.gauss(0.0, self._noise)

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        del tag
        signal = self._signal(now)
        actions: list[Action] = []
        ask, bid = self._view.contra(Side.BID), self._view.contra(Side.ASK)
        if ask is not None and signal - ask.px >= self._threshold:
            limit = math.floor(signal - self._threshold)
            actions.append(
                Submit(self._orders.make(Side.BID, limit, self._qty, OrderKind.IOC, now))
            )
        elif bid is not None and bid.px - signal >= self._threshold:
            limit = math.ceil(signal + self._threshold)
            actions.append(
                Submit(self._orders.make(Side.ASK, limit, self._qty, OrderKind.IOC, now))
            )
        actions.append(Wakeup(next_poisson_arrival(self._rng, self._rate_hz, now), _TAG))
        return actions
