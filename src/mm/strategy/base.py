"""Ports for quoting: strategy (float model space), rounding (the only float->Tick boundary),
and the agent facade the simulator talks to."""

from __future__ import annotations

from typing import Protocol

from mm.domain.events import BookTop, MarketEvent
from mm.domain.orders import Fill, Quote, QuoteAction, QuoteIntent
from mm.domain.state import QuoteContext
from mm.domain.types import Nanos


class QuotingStrategy(Protocol):
    """Decides *where* to quote. Every implementation must honour this contract
    (checked for all of them by ``tests/unit/test_strategy_contract.py``):

    * **pure**: the output depends only on ``ctx`` (no hidden state, I/O or randomness), so the
      same context always gives the same intent;
    * **model space**: prices are float ticks; turning them into ``Tick`` is the rounder's job
      (invariant I-1);
    * **inventory-safe**: a full fill of either side can never take ``|position|`` beyond the
      strategy's inventory limit; at the limit, the side that would add inventory is absent;
    * **well-formed**: a side has a price iff its size is positive; ``bid < ask`` when both
      exist; ``None`` means "quote nothing".
    """

    def target(self, ctx: QuoteContext) -> QuoteIntent | None:
        """Desired quote in float ticks, or None to quote nothing."""
        ...


class TickRounder(Protocol):
    def to_quote(self, intent: QuoteIntent, book: BookTop | None) -> Quote | None:
        """Round bid down and ask up, enforce min width and post-only (I-1, I-2, I-3)."""
        ...


class TradingAgent(Protocol):
    def on_market_data(self, event: MarketEvent, now: Nanos) -> QuoteAction: ...

    def on_fill(self, fill: Fill, now: Nanos) -> None: ...

    def on_timer(self, now: Nanos) -> QuoteAction: ...
