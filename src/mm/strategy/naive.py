"""Naive symmetric quoter: the baseline every other strategy must beat.

Quotes ``fair - h`` / ``fair + h`` with a constant half-spread ``h`` and constant size. It ignores
inventory (no skew), volatility and toxicity, and only respects the inventory limit through
``capped_sizes``. Comparing against it isolates what the model-based strategies add.
Implements ``strategy.base.QuotingStrategy``.
"""

from __future__ import annotations

import math

from mm.domain.orders import QuoteIntent
from mm.domain.state import QuoteContext
from mm.domain.types import Qty
from mm.strategy.inventory import capped_sizes


class NaiveSymmetricQuoter:
    def __init__(self, *, half_spread_ticks: float, qty: int, max_inventory: int) -> None:
        if not (math.isfinite(half_spread_ticks) and half_spread_ticks > 0):
            raise ValueError(f"half_spread_ticks must be positive, got {half_spread_ticks}")
        capped_sizes(0, qty, max_inventory)  # validates qty and max_inventory
        self._half = half_spread_ticks
        self._qty = qty
        self._max_inventory = max_inventory

    def target(self, ctx: QuoteContext) -> QuoteIntent | None:
        bid_qty, ask_qty = capped_sizes(ctx.position, self._qty, self._max_inventory)
        if bid_qty == 0 and ask_qty == 0:
            return None
        return QuoteIntent(
            bid_px=ctx.fair - self._half if bid_qty else None,
            ask_px=ctx.fair + self._half if ask_qty else None,
            bid_qty=Qty(bid_qty),
            ask_qty=Qty(ask_qty),
        )
