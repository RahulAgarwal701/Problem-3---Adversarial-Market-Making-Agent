"""Noise trader: uninformed marketable orders arriving as a Poisson process.

Implements ``Participant``, ``WakeupListener``, ``MarketDataListener``. At each arrival it draws
a side (50/50) and a size (uniform), and sends an IOC priced ``max_slippage_ticks`` through the
best opposite price it has seen. Side and size are drawn on every arrival, even when there is no
liquidity to hit, so its random stream never depends on market state.
"""

from __future__ import annotations

from collections.abc import Sequence

from mm.domain.protocols import RandomSource
from mm.domain.types import AgentId, Nanos, OrderKind, Side
from mm.sim.base import Action, MarketUpdate, Submit, Wakeup
from mm.sim.order_factory import LastBook, OrderFactory, next_poisson_arrival

_TAG = "arrival"


class NoiseTrader:
    def __init__(
        self,
        orders: OrderFactory,
        rng: RandomSource,
        *,
        rate_hz: float,
        buy_probability: float,
        min_qty: int,
        max_qty: int,
        max_slippage_ticks: int,
    ) -> None:
        if not 0 < min_qty <= max_qty:
            raise ValueError("need 0 < min_qty <= max_qty")
        if not 0.0 <= buy_probability <= 1.0:
            raise ValueError("buy_probability must be in [0, 1]")
        self._buy_probability = buy_probability
        self._orders = orders
        self._rng = rng
        self._rate_hz = rate_hz
        self._min_qty = min_qty
        self._max_qty = max_qty
        self._slippage = max_slippage_ticks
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

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        del tag
        side = Side.BID if self._rng.random() < self._buy_probability else Side.ASK
        qty = self._rng.randint(self._min_qty, self._max_qty)
        actions: list[Action] = []
        contra = self._view.contra(side)
        if contra is not None:
            px = contra.px + side.sign * self._slippage
            actions.append(Submit(self._orders.make(side, px, qty, OrderKind.IOC, now)))
        actions.append(Wakeup(next_poisson_arrival(self._rng, self._rate_hz, now), _TAG))
        return actions
