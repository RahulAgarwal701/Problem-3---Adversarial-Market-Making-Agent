r"""Fair value from the public top of book: microprice with a clipped imbalance.

With best bid ``b`` (size ``Q_b``) and best ask ``a`` (size ``Q_a``), the size-weighted
microprice is

    m = (b Q_a + a Q_b) / (Q_a + Q_b) = mid + (a - b)/2 * I,   I = (Q_b - Q_a) / (Q_b + Q_a),

i.e. the mid shifted towards the side more likely to be depleted next. Displayed size is cheap to
fake (spoofing), so ``I`` is clipped to ``[-c, c]``: ``c = 0`` is the plain mid, ``c = 1`` the raw
microprice.

**One-sided or empty books** reuse the last *two-sided* fair value, for at most
``fallback_max_age_ns`` (``0`` disables the fallback; past the age the value is ``None`` and the
agent quotes nothing). With one side visible the reference is kept consistent with it (at least
the best bid when only bids rest, at most the best ask when only asks rest). This bridges brief
gaps (a sweep emptying one side, a liquidity provider re-quoting) instead of vanishing at once.

**Trade prints never set the reference.** Two earlier versions let them, and both failed out of
sample at 10x order flow:

* on a one-sided book, a sweep's print (several ticks through the market) became the fair value:
  the defended agent went from +971 to -296 per run, and the kill switch tripped on 3/6 seeds;
* on an empty book, our *own* fills moved our reference, our quotes became the touch, noise
  traders traded there and printed again: a self-exciting price spiral (mid 10,000 to 100,314 on
  one seed while the true price stayed near 10,000; kill switch on 2/4 seeds).

So after a full liquidity withdrawal the agent bridges at most ``fallback_max_age_ns``, then
stands aside: without an external price reference it cannot safely make a market.
On a two-sided book trades are not used either (the book already reflects them).
Implements ``signals.base.FairValueModel``.
"""

from __future__ import annotations

import math

from mm.domain.events import BookTop, Trade


class MicropriceFairValue:
    def __init__(self, *, imbalance_clip: float, fallback_max_age_ns: int) -> None:
        if not (math.isfinite(imbalance_clip) and 0.0 <= imbalance_clip <= 1.0):
            raise ValueError(f"imbalance_clip must be in [0, 1], got {imbalance_clip}")
        if fallback_max_age_ns < 0:
            raise ValueError("fallback_max_age_ns must be >= 0 (0 = no fallback)")
        self._clip = imbalance_clip
        self._max_age = fallback_max_age_ns
        self._value: float | None = None
        self._reference: float | None = None  # last two-sided fair value or later trade price
        self._reference_ts: int | None = None

    def on_book(self, book: BookTop) -> None:
        bid, ask = book.bid, book.ask
        if bid is not None and ask is not None:
            imbalance = (bid.qty - ask.qty) / (bid.qty + ask.qty)
            imbalance = max(-self._clip, min(self._clip, imbalance))
            mid = (bid.px + ask.px) / 2
            self._value = mid + (ask.px - bid.px) / 2 * imbalance
            self._reference, self._reference_ts = self._value, book.ts
            return
        fresh = (
            self._max_age > 0
            and self._reference is not None
            and self._reference_ts is not None
            and book.ts - self._reference_ts <= self._max_age
        )
        if not fresh or self._reference is None:
            self._value = None
        elif bid is not None:
            self._value = max(self._reference, float(bid.px))
        elif ask is not None:
            self._value = min(self._reference, float(ask.px))
        else:
            self._value = self._reference

    def on_trade(self, trade: Trade) -> None:
        del trade  # never a reference: see the module docstring

    def value(self) -> float | None:
        return self._value
