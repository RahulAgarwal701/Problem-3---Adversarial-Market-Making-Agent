"""Size, worst-case position, notional and price-band limits. Each implements
``risk.base.PreTradeRule``: a stateless predicate over the ledger view.
"""

from __future__ import annotations

from mm.domain.types import Nanos, require_int
from mm.risk.base import Deny, ExposureView, OrderRequest


class OrderSizeLimit:
    """No single order (or modify) larger than ``max_order_qty`` lots (fat-finger guard)."""

    name = "order_size"

    def __init__(self, *, max_order_qty: int) -> None:
        require_int("max_order_qty", max_order_qty, minimum=1)
        self._max = max_order_qty

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None:
        del view, now
        if request.qty > self._max:
            return Deny(self.name, f"qty {request.qty} > {self._max}")
        return None


class PositionLimit:
    """I-4: ``side.sign * position + worst_qty(side) + qty <= max_position``.

    ``worst_qty`` counts every unacknowledged version of every open order on the side, so no
    sequence of fills can take ``|position|`` past the limit (see ``risk.ledger``). Fills on the
    other side would reduce exposure; they are ignored (conservative).
    """

    name = "position"

    def __init__(self, *, max_position: int) -> None:
        require_int("max_position", max_position, minimum=1)
        self._max = max_position

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None:
        del now
        side = request.side
        worst = side.sign * view.position + view.worst_qty(side) + request.qty
        if worst > self._max:
            return Deny(self.name, f"worst-case {side.name} exposure {worst} > {self._max}")
        return None


class NotionalLimit:
    """Worst-case gross notional per side: held position at mid plus every open version at its
    own price, plus the request, must not exceed ``max_notional_money`` (Money units)."""

    name = "notional"

    def __init__(self, *, max_notional_money: int) -> None:
        require_int("max_notional_money", max_notional_money, minimum=1)
        self._max = max_notional_money

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None:
        del now
        total = view.notional_money(request.side) + view.order_notional_money(
            request.px, request.qty
        )
        if total > self._max:
            return Deny(self.name, f"{request.side.name} notional {total} > {self._max}")
        return None


class PriceBand:
    """Fat-finger guard on *aggressiveness*: a bid at most ``band`` ticks above the mid, an ask at
    most ``band`` below it (exactly: ``side.sign * (2 px - mark_x2) <= 2 band``). Without a
    two-sided book there is no reference price, so the request is denied.

    One-directional on purpose. A passive quote far from the mid (a deep bid, a high ask) cannot
    trade at a bad price; it is just a wide quote, the right response to high volatility. The
    first, symmetric version blocked exactly those: out of sample at ~22 ticks/sqrt(s) the agent
    was absent 80-91% of the time, and in a flash crash a long agent's urgent sell (priced far
    below the mid by its inventory skew) was refused, so it could not unwind.
    """

    name = "price_band"

    def __init__(self, *, band_ticks: int) -> None:
        require_int("band_ticks", band_ticks, minimum=1)
        self._band = band_ticks

    def check(self, request: OrderRequest, view: ExposureView, now: Nanos) -> Deny | None:
        del now
        mark_x2 = view.mark_x2
        if mark_x2 is None:
            return Deny(self.name, "no two-sided book yet")
        if request.side.sign * (2 * request.px - mark_x2) > 2 * self._band:
            return Deny(
                self.name,
                f"{request.side.name} {request.px} > {self._band} through mid {mark_x2 / 2}",
            )
        return None
