"""Momentum trader: chases trends in the public mid price.

Implements ``Participant``, ``WakeupListener``, ``MarketDataListener``. It keeps fast and slow
time-decayed EWMAs of the mid it observes (``alpha = 1 - exp(-dt * ln2 / halflife)``, so updates
that arrive irregularly are weighted by elapsed time). At Poisson decision times, if
``fast - slow`` exceeds ``threshold_ticks`` in either direction (and it is not cooling down), it
sends an IOC in the trend direction through the best opposite price. It sees only public data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from mm.domain.protocols import RandomSource
from mm.domain.types import AgentId, Nanos, OrderKind, Side
from mm.sim.base import Action, MarketUpdate, Submit, Wakeup
from mm.sim.order_factory import LastBook, OrderFactory, next_poisson_arrival

_TAG = "decide"


class MomentumTrader:
    def __init__(
        self,
        orders: OrderFactory,
        rng: RandomSource,
        *,
        rate_hz: float,
        qty: int,
        fast_halflife_ns: int,
        slow_halflife_ns: int,
        threshold_ticks: float,
        cooldown_ns: int,
        max_slippage_ticks: int,
    ) -> None:
        if not 0 < fast_halflife_ns < slow_halflife_ns:
            raise ValueError("need 0 < fast_halflife_ns < slow_halflife_ns")
        self._orders = orders
        self._rng = rng
        self._rate_hz = rate_hz
        self._qty = qty
        self._fast_rate = math.log(2) / fast_halflife_ns
        self._slow_rate = math.log(2) / slow_halflife_ns
        self._threshold = threshold_ticks
        self._cooldown_ns = cooldown_ns
        self._slippage = max_slippage_ticks
        self._view = LastBook()
        self._fast: float | None = None
        self._slow: float | None = None
        self._last_ts = 0
        self._quiet_until = 0

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    @property
    def trend(self) -> float | None:
        """``fast - slow`` EWMA in ticks, or None before the first two-sided book."""
        if self._fast is None or self._slow is None:
            return None
        return self._fast - self._slow

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return (Wakeup(next_poisson_arrival(self._rng, self._rate_hz, now), _TAG),)

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        self._view.book = update.book
        mid = self._view.mid()
        if mid is None:
            return ()
        if self._fast is None or self._slow is None:
            self._fast = self._slow = mid
        else:
            dt = now - self._last_ts
            self._fast += -math.expm1(-dt * self._fast_rate) * (mid - self._fast)
            self._slow += -math.expm1(-dt * self._slow_rate) * (mid - self._slow)
        self._last_ts = now
        return ()

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        del tag
        actions: list[Action] = []
        trend = self.trend
        if trend is not None and now >= self._quiet_until and abs(trend) >= self._threshold:
            side = Side.BID if trend > 0 else Side.ASK
            contra = self._view.contra(side)
            if contra is not None:
                px = contra.px + side.sign * self._slippage
                actions.append(Submit(self._orders.make(side, px, self._qty, OrderKind.IOC, now)))
                self._quiet_until = now + self._cooldown_ns
        actions.append(Wakeup(next_poisson_arrival(self._rng, self._rate_hz, now), _TAG))
        return actions
