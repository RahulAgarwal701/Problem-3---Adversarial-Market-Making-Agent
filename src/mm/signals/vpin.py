r"""VPIN: volume-synchronised probability of informed trading.

Easley, Lopez de Prado & O'Hara (2012), "Flow toxicity and liquidity in a high-frequency world".
Trading is cut into consecutive **volume buckets** of exactly ``V`` lots (a trade straddling a
boundary is split across buckets). For each completed bucket ``tau`` with buy/sell aggressor
volume ``V^B_tau + V^S_tau = V``,

    VPIN = sum_{last n buckets} |V^B_tau - V^S_tau| / (n V)        in [0, 1].

Measuring in volume time rather than clock time makes the estimate adapt to activity: bursts of
informed flow fill buckets fast and one-sidedly.

Deliberate deviation: the paper classifies volume with *bulk volume classification* because
public tick data lacks aggressor flags. Our trades carry the exact aggressor side, so we use it
directly (strictly more accurate). We also expose the signed analogue
``sum (V^B - V^S) / (n V)`` in [-1, 1] as ``direction()``.

Until ``n`` buckets are complete, the average runs over the buckets completed so far; with none,
both outputs are 0. Implements ``signals.base.FlowSignal``.
"""

from __future__ import annotations

from collections import deque

from mm.domain.events import BookTop, Trade
from mm.domain.types import Side, require_int


class Vpin:
    def __init__(self, *, bucket_volume: int, window_buckets: int) -> None:
        require_int("bucket_volume", bucket_volume, minimum=1)
        require_int("window_buckets", window_buckets, minimum=1)
        self._bucket_volume = bucket_volume
        self._buckets: deque[int] = deque(maxlen=window_buckets)  # signed V^B - V^S per bucket
        self._filled = 0  # volume in the current bucket
        self._signed = 0  # V^B - V^S in the current bucket

    @property
    def completed_buckets(self) -> int:
        return len(self._buckets)

    def on_trade(self, trade: Trade) -> None:
        remaining = int(trade.qty)
        sign = 1 if trade.aggressor is Side.BID else -1
        while remaining:
            take = min(remaining, self._bucket_volume - self._filled)
            self._filled += take
            self._signed += sign * take
            remaining -= take
            if self._filled == self._bucket_volume:
                self._buckets.append(self._signed)
                self._filled = self._signed = 0

    def on_book(self, book: BookTop) -> None:
        del book

    def magnitude(self) -> float:
        if not self._buckets:
            return 0.0
        return sum(abs(b) for b in self._buckets) / (len(self._buckets) * self._bucket_volume)

    def direction(self) -> float:
        if not self._buckets:
            return 0.0
        return sum(self._buckets) / (len(self._buckets) * self._bucket_volume)
