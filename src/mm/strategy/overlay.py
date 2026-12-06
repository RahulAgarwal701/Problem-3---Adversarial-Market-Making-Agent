r"""Toxicity defense: a decorator that adapts any ``QuotingStrategy`` to toxic flow.

Given the inner intent (centre ``c``, half-width ``h``, sizes ``n_b, n_a``) and the context's
toxicity ``(level l in [0,1], bias b in [-1,1])``:

* **widen**:  ``h' = h * (1 + (W - 1) l)``, with ``W = widen_max_mult >= 1``. Wider quotes need a
  bigger informed edge to be worth picking off (Glosten-Milgrom: spread grows with the informed
  share).
* **skew**:   ``c' = c + K b l``, with ``K = skew_per_bias_ticks``. With ``b > 0`` buyers look
  informed, the price is expected to rise, so both quotes move up: the ask moves *away* from
  informed buyers, and the bid leans into the expected move.
* **shrink**: ``n' = max(1, round(n (1 - S l)))``, with ``S = size_shrink_max`` in [0, 1]. Less
  size is exposed to each adverse fill.
* **pull**:   if ``l >= pull_level``: when ``|b| >= pull_side_bias`` pull only the side at risk
  (``b > 0``: the ask, ``b < 0``: the bid), otherwise pull both.

**Stale inventory: its reducing side is exempt** from widening, shrinking and pulling (it still
gets the skew) once the position has kept its sign for ``exempt_after_ns`` (when long, the ask;
when short, the bid). The defense exists to avoid fills that *add* adverse exposure; unwinding
inventory that has gone stale reduces risk. Two measured failures shaped the rule:

* without any exemption (out of sample, persistent one-sided toxic flow) the agent went short,
  its widened bid was never reached, and it carried the short against the trend: it lost more
  than the undefended strategy (-148 vs -102 per run);
* with an *immediate* exemption, inventory flipping around +-2 lots made one side "reducing"
  after every fill, which switched the defense off: 1,417 fills instead of 35 and a -4,399 run
  against the sniper (evaluation seed 9).

Age, not size, separates the two: stuck inventory is old, churn is young. The default threshold
(5 s) is the longest markout horizon, i.e. the point at which our own markouts have shown what
that inventory is worth; it was not searched.

At ``l = 0`` the overlay is the identity, so a quiet market is quoted exactly as the inner
strategy would. The overlay preserves the ``QuotingStrategy`` contract: it is pure; it only ever
removes sides or reduces sizes (so inventory safety is preserved); and widening plus an equal
shift of both quotes keeps ``bid < ask``. Implements ``strategy.base.QuotingStrategy``.
"""

from __future__ import annotations

import math

from mm.domain.orders import QuoteIntent
from mm.domain.state import QuoteContext
from mm.domain.types import Qty
from mm.strategy.base import QuotingStrategy


def _check_unit(name: str, value: float) -> None:
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value}")


class ToxicityOverlay:
    def __init__(
        self,
        inner: QuotingStrategy,
        *,
        widen_max_mult: float,
        size_shrink_max: float,
        skew_per_bias_ticks: float,
        pull_level: float,
        pull_side_bias: float,
        exempt_after_ns: int,
    ) -> None:
        if not (math.isfinite(widen_max_mult) and widen_max_mult >= 1.0):
            raise ValueError(f"widen_max_mult must be >= 1, got {widen_max_mult}")
        if not (math.isfinite(skew_per_bias_ticks) and skew_per_bias_ticks >= 0.0):
            raise ValueError(f"skew_per_bias_ticks must be >= 0, got {skew_per_bias_ticks}")
        _check_unit("size_shrink_max", size_shrink_max)
        _check_unit("pull_level", pull_level)
        _check_unit("pull_side_bias", pull_side_bias)
        self._inner = inner
        self._widen = widen_max_mult
        self._shrink = size_shrink_max
        self._skew = skew_per_bias_ticks
        self._pull_level = pull_level
        self._pull_side_bias = pull_side_bias
        if exempt_after_ns < 0:
            raise ValueError("exempt_after_ns must be >= 0 (0 = never exempt)")
        self._exempt_after = exempt_after_ns

    def _size(self, qty: int, level: float) -> int:
        if qty == 0:
            return 0
        return max(1, round(qty * (1.0 - self._shrink * level)))

    def target(self, ctx: QuoteContext) -> QuoteIntent | None:
        intent = self._inner.target(ctx)
        level, bias = ctx.toxicity.level, ctx.toxicity.bias
        if intent is None or level == 0.0:
            return intent
        bid_px, ask_px = intent.bid_px, intent.ask_px
        # Each side moves outward by (W - 1) l h, where h is the inner half-width (two-sided) or
        # the side's distance from fair (one-sided); then both move by the same skew. For a
        # two-sided intent this is exactly h' = h (1 + (W - 1) l) around c' = c + K b l.
        if bid_px is not None and ask_px is not None:
            half_bid = half_ask = (ask_px - bid_px) / 2
        else:
            half_bid = abs(ctx.fair - bid_px) if bid_px is not None else 0.0
            half_ask = abs(ask_px - ctx.fair) if ask_px is not None else 0.0
        extra = (self._widen - 1.0) * level
        shift = self._skew * bias * level
        stale = self._exempt_after > 0 and ctx.inventory_age_ns >= self._exempt_after
        bid_reduces = stale and ctx.position < 0
        ask_reduces = stale and ctx.position > 0
        bid_extra = 0.0 if bid_reduces else extra
        ask_extra = 0.0 if ask_reduces else extra
        new_bid = None if bid_px is None else bid_px - bid_extra * half_bid + shift
        new_ask = None if ask_px is None else ask_px + ask_extra * half_ask + shift
        keep_bid, keep_ask = bid_px is not None, ask_px is not None
        if level >= self._pull_level:
            if abs(bias) < self._pull_side_bias:
                keep_bid, keep_ask = keep_bid and bid_reduces, keep_ask and ask_reduces
            elif bias > 0:
                keep_ask = keep_ask and ask_reduces
            else:
                keep_bid = keep_bid and bid_reduces
        bid_qty = (
            0
            if not keep_bid
            else intent.bid_qty
            if bid_reduces
            else self._size(intent.bid_qty, level)
        )
        ask_qty = (
            0
            if not keep_ask
            else intent.ask_qty
            if ask_reduces
            else self._size(intent.ask_qty, level)
        )
        if bid_qty == 0 and ask_qty == 0:
            return None
        return QuoteIntent(
            bid_px=new_bid if bid_qty else None,
            ask_px=new_ask if ask_qty else None,
            bid_qty=Qty(bid_qty),
            ask_qty=Qty(ask_qty),
        )
