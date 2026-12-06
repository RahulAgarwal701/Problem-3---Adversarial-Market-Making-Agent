r"""Composite toxicity score from VPIN, OFI and our own post-fill markouts.

Inputs
------
* ``VPIN`` (magnitude ``v`` in [0, 1], direction ``v_d`` in [-1, 1]): one-sided *traded* volume.
* ``OFI``  (direction ``o_d`` in [-1, 1]): one-sided pressure on the *quotes*.
* Markouts on our fills: a qty-weighted, exponentially time-decayed mean ``mbar`` (ticks/lot) of
  the **net** markout ``edge + move = side.sign * (fair(t+h) - p)`` over all horizons, i.e. what
  our fills actually earned. ``A = max(0, -mbar)`` is positive only when fills *lose* money: the
  normal adverse move that the spread already pays for is not counted as toxicity (using the raw
  move would flag every market maker as permanently poisoned). We also keep decayed adverse
  *moves* per side: ``a_S`` (our sells were followed by rises, i.e. buyers were informed) and
  ``a_B`` (our buys were followed by falls), which give the direction.

Markout evidence must fade when no new evidence arrives
--------------------------------------------------------
All markout sums decay on **every clock advance** (book, trade or markout), not only when a markout
arrives, and the mean is shrunk towards zero by a prior of ``n0`` lots:

    D = sum of decayed qty,   c = D / (D + n0)            (evidence weight, in [0, 1))
    mbar = (sum of decayed qty * markout) / (D + n0) = c * (plain decayed mean)
    d_mk = c * (a_S - a_B) / (a_S + a_B)

Why: a ratio of two sums that decay by the same factor never decays. Without the prior, a bad
stretch followed by a pull froze ``mbar`` forever (pulling means no fills, so no new markouts): the
measured result was a market maker that stopped trading for the last 240 s of a 300 s run (see
docs/AI_AUDIT.md). With the prior, absence of evidence returns the score to the VPIN/OFI-only
level within a few half-lives. A late markout (nominal time ``fill_ts + h`` before the current
clock) is added with the decay it would have had, so reporting latency does not overweight it.

Level
-----
    z = w_m A + w_v v + w_o |o_d|
    level = (L(s (z - m)) - L(-s m)) / (1 - L(-s m)),      L(x) = 1 / (1 + e^{-x})

The logistic gives a smooth, saturating response with slope ``s`` around midpoint ``m``. The
re-basing makes ``z = 0`` map to exactly 0 (a balanced, harmless tape triggers no defense) while
``z -> infinity`` still maps to 1. ``level`` is monotone non-decreasing in every input.

Bias (which side is at risk)
----------------------------
    d_mk = (a_S - a_B) / (a_S + a_B)       (0 if both are 0)
    bias = clip( (w_v v_d + w_o o_d + w_m d_mk) / (w_v + w_o + w_m), -1, 1 )

``bias > 0`` means buyers look informed: the price is likely to rise and **our ask** is the quote
being picked off. Implements ``signals.base.ToxicityModel``.
"""

from __future__ import annotations

import math

from mm.domain.events import BookTop, Trade
from mm.domain.orders import Fill
from mm.domain.state import Markout, ToxicityScore
from mm.domain.types import Side, require_int
from mm.signals.base import FlowSignal


def _logistic(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def rebased_logistic(z: float, slope: float, midpoint: float) -> float:
    """Logistic of ``slope * (z - midpoint)`` shifted and scaled so f(0) = 0 and f(inf) = 1."""
    floor = _logistic(-slope * midpoint)
    value = (_logistic(slope * (z - midpoint)) - floor) / (1.0 - floor)
    return min(1.0, max(0.0, value))


class CompositeToxicity:
    def __init__(
        self,
        *,
        vpin: FlowSignal,
        ofi: FlowSignal,
        weight_markout: float,
        weight_vpin: float,
        weight_ofi: float,
        logistic_slope: float,
        logistic_midpoint: float,
        halflife_ns: int,
        markout_prior_lots: float,
    ) -> None:
        weights = (weight_markout, weight_vpin, weight_ofi)
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("weights must be finite and >= 0")
        if not (math.isfinite(logistic_slope) and logistic_slope > 0):
            raise ValueError("logistic_slope must be positive")
        if not math.isfinite(logistic_midpoint):
            raise ValueError("logistic_midpoint must be finite")
        require_int("halflife_ns", halflife_ns, minimum=1)
        if not (math.isfinite(markout_prior_lots) and markout_prior_lots > 0):
            raise ValueError("markout_prior_lots must be positive")
        self._prior = markout_prior_lots
        self._vpin = vpin
        self._ofi = ofi
        self._w_markout, self._w_vpin, self._w_ofi = weights
        self._slope = logistic_slope
        self._midpoint = logistic_midpoint
        self._decay_per_ns = math.log(2) / halflife_ns
        self._last_ts: int | None = None
        self._num = 0.0  # decayed sum of qty * markout
        self._den = 0.0  # decayed sum of qty
        self._adverse = {Side.BID: 0.0, Side.ASK: 0.0}  # decayed adverse amount by our fill side

    # ------------------------------------------------------------------ inputs

    def _advance(self, ts: int) -> int:
        """Decay all markout sums to ``ts`` if it is later than the clock; return the clock."""
        if self._last_ts is None:
            self._last_ts = ts
            return ts
        if ts > self._last_ts:
            factor = math.exp(-(ts - self._last_ts) * self._decay_per_ns)
            self._num *= factor
            self._den *= factor
            for side in self._adverse:
                self._adverse[side] *= factor
            self._last_ts = ts
        return self._last_ts

    def on_book(self, book: BookTop) -> None:
        self._advance(book.ts)
        self._vpin.on_book(book)
        self._ofi.on_book(book)

    def on_trade(self, trade: Trade, fair: float) -> None:
        del fair
        self._advance(trade.ts)
        self._vpin.on_trade(trade)
        self._ofi.on_trade(trade)

    def on_fill(self, fill: Fill, fair_at_fill: float) -> None:
        """Fills matter through their markouts, which arrive later via ``on_markout``."""
        del fill, fair_at_fill

    def on_markout(self, markout: Markout) -> None:
        ts = markout.fill_ts + markout.horizon_ns
        clock = self._advance(ts)
        weight = markout.qty * math.exp(-(clock - ts) * self._decay_per_ns)
        self._num += weight * markout.net_ticks
        self._den += weight
        self._adverse[markout.side] += weight * max(0.0, -markout.value_ticks)

    # ------------------------------------------------------------------ outputs

    @property
    def evidence(self) -> float:
        """``c = D / (D + n0)``: how much markout evidence is currently live, in [0, 1)."""
        return self._den / (self._den + self._prior)

    @property
    def mean_markout(self) -> float:
        """Decayed qty-weighted mean *net* markout, shrunk to 0 by the prior (ticks/lot)."""
        return self._num / (self._den + self._prior)

    def raw(self) -> float:
        """The pre-logistic toxicity ``z``."""
        adverse = max(0.0, -self.mean_markout)
        return (
            self._w_markout * adverse
            + self._w_vpin * self._vpin.magnitude()
            + self._w_ofi * self._ofi.magnitude()
        )

    def score(self) -> ToxicityScore:
        level = rebased_logistic(self.raw(), self._slope, self._midpoint)
        a_sell, a_buy = self._adverse[Side.ASK], self._adverse[Side.BID]
        markout_dir = (
            self.evidence * (a_sell - a_buy) / (a_sell + a_buy) if a_sell + a_buy > 0 else 0.0
        )
        total = self._w_markout + self._w_vpin + self._w_ofi
        if total == 0:
            return ToxicityScore(level, 0.0)
        bias = (
            self._w_vpin * self._vpin.direction()
            + self._w_ofi * self._ofi.direction()
            + self._w_markout * markout_dir
        ) / total
        return ToxicityScore(level, max(-1.0, min(1.0, bias)))
