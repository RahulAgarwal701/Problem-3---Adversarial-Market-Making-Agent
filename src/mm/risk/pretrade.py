"""Stale-data guard (I-12), self-cross prevention and the order-rate limit (I-11). Each
implements ``risk.base.PreTradeRule``.
"""

from __future__ import annotations

from mm.domain.types import Nanos, require_int
from mm.risk.base import Deny, ExposureView, OrderRequest


class StaleDataGuard:
    """No new risk if the last book update is older than ``stale_ns`` (or there is none)."""

    name = "stale_data"

    def __init__(self, *, stale_ns: int) -> None:
        require_int("stale_ns", stale_ns, minimum=1)
        self._stale = stale_ns

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None:
        del request
        last = view.last_book_ts
        if last is None:
            return Deny(self.name, "no market data yet")
        if now - last > self._stale:
            return Deny(self.name, f"market data {now - last} ns old > {self._stale}")
        return None


class SelfCrossPrevention:
    """A bid may not reach any price at which one of our asks may rest, and vice versa.

    "May rest" includes unacknowledged pre-modify prices. Our messages reach the venue in send
    order, so checking against every possible state means our own orders can never meet: no
    self-trade, no wash prints, no reliance on the venue's self-trade prevention.
    """

    name = "self_cross"

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None:
        del now
        side = request.side
        for opposite_px in view.possible_prices(side.opposite):
            if (request.px - opposite_px) * side.sign >= 0:
                return Deny(
                    self.name, f"{side.name} {request.px} would reach own order at {opposite_px}"
                )
        return None


class OrderRateLimit:
    """I-11: at most ``max_per_s`` submits + modifies in any sliding second (cancels exempt)."""

    name = "order_rate"

    def __init__(self, *, max_per_s: int) -> None:
        require_int("max_per_s", max_per_s, minimum=1)
        self._max = max_per_s

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None:
        del request
        if view.ops_in_window(now) >= self._max:
            return Deny(self.name, f"{self._max} operations already sent in the last second")
        return None
