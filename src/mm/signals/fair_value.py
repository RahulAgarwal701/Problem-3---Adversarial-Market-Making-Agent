r"""Fair value from the public top of book: microprice with a clipped imbalance.

With best bid ``b`` (size ``Q_b``) and best ask ``a`` (size ``Q_a``), the size-weighted
microprice is

    m = (b Q_a + a Q_b) / (Q_a + Q_b) = mid + (a - b)/2 * I,   I = (Q_b - Q_a) / (Q_b + Q_a),

i.e. the mid shifted towards the side more likely to be depleted next. Displayed size is cheap to
fake (spoofing), so ``I`` is clipped to ``[-c, c]``: ``c = 0`` is the plain mid, ``c = 1`` the raw
microprice. One-sided or empty books give no value (``None``): the agent then quotes nothing.
Trades are not used (the next book update already reflects them).
Implements ``signals.base.FairValueModel``.
"""

from __future__ import annotations

import math

from mm.domain.events import BookTop, Trade


class MicropriceFairValue:
    def __init__(self, *, imbalance_clip: float) -> None:
        if not (math.isfinite(imbalance_clip) and 0.0 <= imbalance_clip <= 1.0):
            raise ValueError(f"imbalance_clip must be in [0, 1], got {imbalance_clip}")
        self._clip = imbalance_clip
        self._value: float | None = None

    def on_book(self, book: BookTop) -> None:
        if book.bid is None or book.ask is None:
            self._value = None
            return
        imbalance = (book.bid.qty - book.ask.qty) / (book.bid.qty + book.ask.qty)
        imbalance = max(-self._clip, min(self._clip, imbalance))
        mid = (book.bid.px + book.ask.px) / 2
        self._value = mid + (book.ask.px - book.bid.px) / 2 * imbalance

    def on_trade(self, trade: Trade) -> None:
        del trade

    def value(self) -> float | None:
        return self._value
