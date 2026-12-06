r"""Avellaneda-Stoikov (2008) inventory-aware quoting. Implements ``QuotingStrategy``.

Reference: M. Avellaneda, S. Stoikov, "High-frequency trading in a limit order book",
Quantitative Finance 8(3), 2008. Notation and units used here:

    s      mid / fair value                          [ticks]
    q      inventory                                 [lots]
    x      cash                                      [tick·lots]
    sigma  arithmetic volatility of s                [ticks / sqrt(s)]
    tau    time to the horizon, T - t                [s]
    gamma  CARA risk aversion                        [1 / (tick·lot)]
    k      decay of fill intensity with distance     [1 / tick]
    delta  quote distance from s (delta^b, delta^a)  [ticks]

Model
-----
The mid follows ``ds = sigma dW`` (arithmetic Brownian motion; over seconds the difference from
GBM is negligible). Our bid / ask at distance ``delta^b`` / ``delta^a`` from ``s`` are hit by
Poisson flow with intensity ``lambda(delta) = A exp(-k delta)``. The agent maximises
``E[-exp(-gamma (x_T + q_T s_T))]``.

Step 1: frozen-inventory value. Holding ``q`` with no trading until ``T``, ``s_T ~ N(s, sigma^2
tau)``, so by the normal moment-generating function

    v(x, s, q, t) = -exp(-gamma x) exp(-gamma q s) exp(gamma^2 q^2 sigma^2 tau / 2).

Step 2: reservation (indifference) prices. The bid reservation price ``r^b`` makes the agent
indifferent to buying one more lot, ``v(x - r^b, s, q + 1, t) = v(x, s, q, t)``. Taking logs,

    gamma r^b - gamma s + gamma^2 sigma^2 tau ((q+1)^2 - q^2) / 2 = 0
    =>  r^b = s - (1 + 2q) gamma sigma^2 tau / 2,

and symmetrically ``v(x + r^a, s, q - 1, t) = v(x, s, q, t)`` gives
``r^a = s + (1 - 2q) gamma sigma^2 tau / 2``. Their average is the **reservation price**

    r = (r^a + r^b) / 2 = s - q gamma sigma^2 tau,                                     (1)

and ``r - s = -q gamma sigma^2 tau`` is the **inventory skew**: long inventory (q > 0) lowers
both quotes, so the agent buys less eagerly and sells more eagerly.

Step 3: optimal distances. With trading, the value ``u(x, s, q, t)`` solves the HJB equation

    u_t + (sigma^2 / 2) u_ss
        + max_{delta^b} lambda(delta^b) [u(x - s + delta^b, s, q + 1, t) - u]
        + max_{delta^a} lambda(delta^a) [u(x + s + delta^a, s, q - 1, t) - u] = 0.

The ansatz ``u = -exp(-gamma x) exp(-gamma theta(s, q, t))`` makes ``r^b = theta(q+1) - theta(q)``
and ``r^a = theta(q) - theta(q-1)``. Buying at ``p = s - delta`` gains ``g = r^b - p =
delta - s + r^b`` of indifference value, and ``u(x - p, s, q + 1) = u(x, s, q) exp(-gamma g)``.
Since ``u < 0``, the bid maximand is (up to the positive factor ``|u|``)

    f(delta) = A exp(-k delta) (1 - exp(-gamma (delta - s + r^b))).

Setting ``f'(delta) = 0`` and writing ``E = exp(-gamma (delta - s + r^b))``:

    -k (1 - E) + gamma E = 0
    =>  E = k / (k + gamma)
    =>  delta^b = s - r^b + (1 / gamma) ln(1 + gamma / k),                              (2)

and likewise ``delta^a = r^a - s + (1 / gamma) ln(1 + gamma / k)``.

Step 4: closed form. Approximating ``theta`` by its frozen-inventory value (the first-order
approximation used in the paper) and substituting step 2 into (2):

    bid = s - delta^b = r^b - (1/gamma) ln(1 + gamma/k)
    ask = s + delta^a = r^a + (1/gamma) ln(1 + gamma/k)

so the quotes are centred on ``r`` from (1), with total width

    Delta = delta^a + delta^b = gamma sigma^2 tau + (2 / gamma) ln(1 + gamma / k).        (3)

``A`` cancels: only ``k`` shapes the quotes.

Limits (the edge cases tested in ``tests/unit/test_avellaneda_stoikov.py``)
--------------------------------------------------------------------------
* ``sigma -> 0``: no price risk, so ``r = s`` (no inventory skew at all, for any q) and
  ``Delta = (2/gamma) ln(1 + gamma/k)``. This is a genuine limitation of AS, not a bug; the
  inventory limit below is what still protects the book.
* ``tau -> 0`` (and after the horizon, where tau is clamped to 0): the inventory-risk terms
  vanish continuously, ``r -> s`` and ``Delta -> (2/gamma) ln(1 + gamma/k)``. The spread does
  **not** collapse to zero; it shrinks to the pure adverse-fill-intensity term.
* ``gamma -> 0``: ``(2/gamma) ln(1 + gamma/k) -> 2/k`` (risk-neutral spread) and the skew ->
  0. Computed with ``log1p`` so tiny gamma keeps full precision.
* inventory: AS itself has no inventory bound. Sizes are capped by ``capped_sizes`` so a fill
  can never push ``|q|`` past ``max_inventory``; at the limit the inventory-increasing side
  is not quoted.
* ``min_half_spread_ticks`` floors the half-width around ``r`` (never below the model width).
"""

from __future__ import annotations

import math

from mm.domain.orders import QuoteIntent
from mm.domain.state import QuoteContext
from mm.domain.types import NANOS_PER_SECOND, Nanos, Qty, require_int
from mm.strategy.inventory import capped_sizes


def _check(gamma: float, sigma: float, tau_s: float) -> None:
    if not (math.isfinite(gamma) and gamma > 0):
        raise ValueError(f"gamma must be positive, got {gamma}")
    if not (math.isfinite(sigma) and sigma >= 0):
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if not (math.isfinite(tau_s) and tau_s >= 0):
        raise ValueError(f"tau_s must be >= 0, got {tau_s}")


def inventory_skew(q: int, gamma: float, sigma: float, tau_s: float) -> float:
    """``r - s = -q gamma sigma^2 tau`` in ticks (equation (1))."""
    _check(gamma, sigma, tau_s)
    return -q * gamma * sigma * sigma * tau_s


def reservation_price(fair: float, q: int, gamma: float, sigma: float, tau_s: float) -> float:
    """``r = s - q gamma sigma^2 tau`` (equation (1))."""
    return fair + inventory_skew(q, gamma, sigma, tau_s)


def optimal_spread(gamma: float, sigma: float, k: float, tau_s: float) -> float:
    """``Delta = gamma sigma^2 tau + (2/gamma) ln(1 + gamma/k)`` in ticks (equation (3))."""
    _check(gamma, sigma, tau_s)
    if not (math.isfinite(k) and k > 0):
        raise ValueError(f"k must be positive, got {k}")
    return gamma * sigma * sigma * tau_s + 2.0 * math.log1p(gamma / k) / gamma


class AvellanedaStoikovQuoter:
    """Quotes ``r -/+ max(Delta/2, min_half_spread)`` with inventory-capped sizes.

    Two horizon modes:

    * ``rolling`` (default for a continuously running market maker): ``tau = horizon_ns``
      always, a constant inventory-holding horizon. The quotes then depend on the state
      (inventory, sigma, k), never on the clock.
    * session (``rolling=False``): ``horizon_ns`` is the session end T; ``tau = T - t``, clamped
      at 0 after. Measured failure of this mode in a continuous market: past T the inventory
      skew vanishes, and in a 1,200 s run inventory ran to the 50-lot limit and stayed there
      (0 fills for the last 300 s on one seed). It is kept for the textbook T -> 0 analysis.

    sigma comes from ``ctx.sigma`` (online estimate) and k from ``ctx.intensity.k``.
    """

    def __init__(
        self,
        *,
        gamma: float,
        horizon_ns: int,
        rolling: bool,
        qty: int,
        min_half_spread_ticks: float,
        max_inventory: int,
    ) -> None:
        _check(gamma, 0.0, 0.0)
        require_int("horizon_ns", horizon_ns, minimum=0)
        if not (math.isfinite(min_half_spread_ticks) and min_half_spread_ticks >= 0):
            raise ValueError("min_half_spread_ticks must be finite and >= 0")
        capped_sizes(0, qty, max_inventory)  # validates qty and max_inventory
        self._gamma = gamma
        self._horizon_ns = horizon_ns
        self._rolling = rolling
        self._qty = qty
        self._min_half = min_half_spread_ticks
        self._max_inventory = max_inventory

    def time_to_horizon_s(self, now: Nanos) -> float:
        if self._rolling:
            return self._horizon_ns / NANOS_PER_SECOND
        return max(self._horizon_ns - now, 0) / NANOS_PER_SECOND

    def target(self, ctx: QuoteContext) -> QuoteIntent | None:
        bid_qty, ask_qty = capped_sizes(ctx.position, self._qty, self._max_inventory)
        if bid_qty == 0 and ask_qty == 0:
            return None
        tau = self.time_to_horizon_s(ctx.now)
        center = reservation_price(ctx.fair, ctx.position, self._gamma, ctx.sigma, tau)
        half = max(optimal_spread(self._gamma, ctx.sigma, ctx.intensity.k, tau) / 2, self._min_half)
        return QuoteIntent(
            bid_px=center - half if bid_qty else None,
            ask_px=center + half if ask_qty else None,
            bid_qty=Qty(bid_qty),
            ask_qty=Qty(ask_qty),
        )
