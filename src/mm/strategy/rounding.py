"""The single float -> Tick boundary. Implements ``strategy.base.TickRounder`` (I-1, I-2, I-3).

* bid = floor(bid_px), ask = ceil(ask_px): rounding always moves a quote *away* from the market,
  never into it. Since ``bid_px < ask_px`` implies ``floor(bid_px) < ceil(ask_px)``, rounding
  alone can never cross or lock our own quote (I-2).
* post-only (optional, I-3): clamp ``bid <= best_ask - 1`` and ``ask >= best_bid + 1`` against the
  book we last saw, so the quote rests instead of trading. Clamping only lowers the bid and
  raises the ask, so it preserves ``bid < ask``. The book may be stale; the exchange's POST_ONLY
  check is the final guard.
* sides priced below 1 tick are dropped; an intent with no remaining side becomes ``None``.
"""

from __future__ import annotations

import math

from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import Quote, QuoteIntent
from mm.domain.types import Qty, Tick

_MIN_TICK = 1


class ConservativeTickRounder:
    def __init__(self, *, post_only: bool) -> None:
        self._post_only = post_only

    def to_quote(self, intent: QuoteIntent, book: BookTop | None) -> Quote | None:
        bid = math.floor(intent.bid_px) if intent.bid_px is not None and intent.bid_qty else None
        ask = math.ceil(intent.ask_px) if intent.ask_px is not None and intent.ask_qty else None
        if self._post_only and book is not None:
            if bid is not None and book.ask is not None:
                bid = min(bid, book.ask.px - 1)
            if ask is not None and book.bid is not None:
                ask = max(ask, book.bid.px + 1)
        bid_level = (
            PriceLevel(Tick(bid), Qty(intent.bid_qty))
            if bid is not None and bid >= _MIN_TICK
            else None
        )
        ask_level = (
            PriceLevel(Tick(ask), Qty(intent.ask_qty))
            if ask is not None and ask >= _MIN_TICK
            else None
        )
        if bid_level is None and ask_level is None:
            return None
        return Quote(bid_level, ask_level)
