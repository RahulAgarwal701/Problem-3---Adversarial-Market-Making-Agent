r"""Order-flow imbalance (OFI) from top-of-book changes, decayed in time and normalised.

Cont, Kukanov & Stoikov (2014), "The price impact of order book events". Between consecutive
top-of-book states ``(b, Q_b, a, Q_a)`` (prev) and ``(b', Q_b', a', Q_a')`` (new), the event's
contribution is

    e = 1[b' >= b] Q_b' - 1[b' <= b] Q_b  -  1[a' <= a] Q_a' + 1[a' >= a] Q_a.

Read it as: bid-side demand added (better or larger bid) minus bid-side demand removed, minus the
same for supply at the ask. ``e > 0`` is net buying pressure: an aggressive buy that eats the ask
raises ``a`` or shrinks ``Q_a``, and both push ``e`` up.

To get a bounded, scale-free signal we keep two exponentially time-decayed sums, half-life ``H``:

    N = sum w_i e_i,   D = sum w_i |e_i|,   w_i = 2^(-(t - t_i)/H),
    OFI = N / D        in [-1, 1]  (0 when D = 0).

No size-normalisation parameter is needed. A one-sided book carries no comparable level: it is
skipped and resets the reference. Implements ``signals.base.FlowSignal``.
"""

from __future__ import annotations

import math

from mm.domain.errors import ClockRegressionError
from mm.domain.events import BookTop, PriceLevel, Trade
from mm.domain.types import require_int


def ofi_event(prev_bid: PriceLevel, prev_ask: PriceLevel, bid: PriceLevel, ask: PriceLevel) -> int:
    """Cont-Kukanov-Stoikov contribution of one top-of-book transition (in lots)."""
    e = 0
    if bid.px >= prev_bid.px:
        e += bid.qty
    if bid.px <= prev_bid.px:
        e -= prev_bid.qty
    if ask.px <= prev_ask.px:
        e -= ask.qty
    if ask.px >= prev_ask.px:
        e += prev_ask.qty
    return e


class OrderFlowImbalance:
    def __init__(self, *, halflife_ns: int) -> None:
        require_int("halflife_ns", halflife_ns, minimum=1)
        self._decay_per_ns = math.log(2) / halflife_ns
        self._prev: tuple[PriceLevel, PriceLevel] | None = None
        self._last_ts: int | None = None
        self._num = 0.0
        self._den = 0.0

    def on_book(self, book: BookTop) -> None:
        if self._last_ts is not None and book.ts < self._last_ts:
            raise ClockRegressionError(f"book at {book.ts} after {self._last_ts}")
        if book.bid is None or book.ask is None:
            self._prev = None
            return
        if self._last_ts is not None:
            factor = math.exp(-(book.ts - self._last_ts) * self._decay_per_ns)
            self._num *= factor
            self._den *= factor
        self._last_ts = book.ts
        if self._prev is not None:
            e = ofi_event(self._prev[0], self._prev[1], book.bid, book.ask)
            self._num += e
            self._den += abs(e)
        self._prev = (book.bid, book.ask)

    def on_trade(self, trade: Trade) -> None:
        del trade  # trades act through the book changes they cause

    def direction(self) -> float:
        return self._num / self._den if self._den > 0 else 0.0

    def magnitude(self) -> float:
        return abs(self.direction())
