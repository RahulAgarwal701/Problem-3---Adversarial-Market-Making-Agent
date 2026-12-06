"""Market-making agent: public market data in, desired quote out. Implements ``TradingAgent``.

Per book update it runs the pipeline

    fair value -> volatility -> due markouts -> toxicity -> QuoteContext
        -> strategy (optionally wrapped in the toxicity defense) -> tick rounder -> QuoteAction

and on each of its own fills it updates inventory and schedules markouts. It sees only public
data and its own fills (I-14): it imports nothing from the simulator, and every collaborator is
injected. A pre-trade risk gate (counting resting orders as well as position) slots in before
the action in Phase 4; until then inventory safety comes from the strategy contract.
"""

from __future__ import annotations

from mm.domain.events import BookTop, MarketEvent
from mm.domain.orders import Fill, KeepQuote, PullQuote, QuoteAction, ReplaceQuote
from mm.domain.state import IntensityParams, QuoteContext, ToxicityScore
from mm.domain.types import Nanos
from mm.signals.base import FairValueModel, MarkoutTracker, ToxicityModel, VolatilityEstimator
from mm.strategy.base import QuotingStrategy, TickRounder


class MarketMakingAgent:
    def __init__(
        self,
        *,
        fair: FairValueModel,
        volatility: VolatilityEstimator,
        intensity: IntensityParams,
        toxicity: ToxicityModel,
        markouts: MarkoutTracker,
        strategy: QuotingStrategy,
        rounder: TickRounder,
    ) -> None:
        self._fair = fair
        self._vol = volatility
        self._intensity = intensity
        self._toxicity = toxicity
        self._markouts = markouts
        self._strategy = strategy
        self._rounder = rounder
        self._position = 0
        self._position_since: int | None = None  # when the position took its current sign
        self._last_score = ToxicityScore(0.0, 0.0)

    @property
    def position(self) -> int:
        return self._position

    @property
    def last_toxicity(self) -> ToxicityScore:
        return self._last_score

    def on_market_data(self, event: MarketEvent, now: Nanos) -> QuoteAction:
        if not isinstance(event, BookTop):
            fair = self._fair.value()
            self._fair.on_trade(event)
            if fair is not None:
                self._toxicity.on_trade(event, fair)
            return KeepQuote()  # the book update that follows a trade triggers the requote
        self._fair.on_book(event)
        self._toxicity.on_book(event)
        fair = self._fair.value()
        if fair is None:
            return PullQuote()  # one-sided or empty book: no reference price
        self._vol.update(now, fair)
        for markout in self._markouts.due(now, fair):
            self._toxicity.on_markout(markout)
        self._last_score = self._toxicity.score()
        ctx = QuoteContext(
            now=now,
            fair=fair,
            sigma=self._vol.sigma(),
            intensity=self._intensity,
            toxicity=self._last_score,
            position=self._position,
            inventory_age_ns=0 if self._position_since is None else now - self._position_since,
            book=event,
        )
        intent = self._strategy.target(ctx)
        quote = None if intent is None else self._rounder.to_quote(intent, event)
        return PullQuote() if quote is None else ReplaceQuote(quote)

    def on_fill(self, fill: Fill, now: Nanos) -> None:
        del now
        before = self._position
        self._position += fill.side.sign * fill.qty
        if self._position == 0:
            self._position_since = None
        elif before == 0 or (before > 0) != (self._position > 0):
            self._position_since = fill.ts
        fair = self._fair.value()
        reference = float(fill.px) if fair is None else fair
        self._markouts.on_fill(fill, reference)
        self._toxicity.on_fill(fill, reference)

    def on_timer(self, now: Nanos) -> QuoteAction:
        del now
        return KeepQuote()
