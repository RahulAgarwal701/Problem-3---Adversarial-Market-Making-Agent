"""Minimal hand-written fakes for the Protocols. mypy --strict checks they conform structurally."""

from __future__ import annotations

from collections.abc import Sequence

from mm.domain.book_events import BookEvent
from mm.domain.errors import ClockRegressionError
from mm.domain.orders import Fill, Quote, QuoteIntent
from mm.domain.state import QuoteContext, RiskView
from mm.domain.types import AgentId, Nanos, OrderId, Qty
from mm.risk.base import Allow, RuleDecision
from mm.sim.base import Action, ExecReport, MarketUpdate


class ScriptedRandom:
    """RandomSource returning a fixed cycle of uniforms; derived draws are deterministic too."""

    def __init__(self, uniforms: Sequence[float]) -> None:
        if not uniforms:
            raise ValueError("uniforms must be non-empty")
        self._uniforms = tuple(uniforms)
        self._i = 0

    def random(self) -> float:
        value = self._uniforms[self._i % len(self._uniforms)]
        self._i += 1
        return value

    def gauss(self, mu: float, sigma: float) -> float:
        return mu + sigma * (self.random() - 0.5)

    def expovariate(self, rate: float) -> float:
        return self.random() / rate

    def poisson(self, lam: float) -> int:
        return int(lam * self.random())

    def randint(self, low: int, high: int) -> int:
        return low + int(self.random() * (high - low + 1))


class ScriptedRngFactory:
    def __init__(self, uniforms: Sequence[float]) -> None:
        self._uniforms = tuple(uniforms)

    def for_component(self, name: str) -> ScriptedRandom:
        del name
        return ScriptedRandom(self._uniforms)


class ManualClock:
    def __init__(self, start: Nanos) -> None:
        self._now = start

    def now(self) -> Nanos:
        return self._now

    def advance_to(self, ts: Nanos) -> None:
        if ts < self._now:
            raise ClockRegressionError(f"{ts} < {self._now}")
        self._now = ts


class CountingIds:
    def __init__(self) -> None:
        self._next = 0

    def next_id(self) -> OrderId:
        value = OrderId(self._next)
        self._next += 1
        return value


class SymmetricStrategy:
    """QuotingStrategy quoting fair +/- a constant half-spread."""

    def __init__(self, half_spread: float, qty: Qty) -> None:
        self._half = half_spread
        self._qty = qty

    def target(self, ctx: QuoteContext) -> QuoteIntent | None:
        return QuoteIntent(
            bid_px=ctx.fair - self._half,
            ask_px=ctx.fair + self._half,
            bid_qty=self._qty,
            ask_qty=self._qty,
        )


class AllowAllRule:
    @property
    def name(self) -> str:
        return "allow_all"

    def check(self, quote: Quote, view: RiskView) -> RuleDecision:
        del quote, view
        return Allow()


class IdleParticipant:
    """Participant that never acts; implements every capability so it can be routed anything."""

    def __init__(self, agent_id: AgentId) -> None:
        self._id = agent_id
        self.received: list[object] = []

    @property
    def agent_id(self) -> AgentId:
        return self._id

    def on_start(self, now: Nanos) -> Sequence[Action]:
        del now
        return ()

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        self.received.append((now, tag))
        return ()

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        self.received.append((now, update))
        return ()

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        self.received.append((now, report))
        return ()

    def on_latent(self, now: Nanos, price: float) -> Sequence[Action]:
        self.received.append((now, price))
        return ()


class TableOracle:
    """LatentPriceOracle backed by a fixed function of time (in seconds) for agent tests."""

    def __init__(self, price: float, slope_per_s: float = 0.0) -> None:
        self._price = price
        self._slope = slope_per_s

    def latent_fair(self, ts: Nanos) -> float:
        return self._price + self._slope * ts / 1e9


class RecordingObserver:
    def __init__(self) -> None:
        self.latent: list[tuple[int, float, str]] = []
        self.book_events: list[tuple[int, object]] = []
        self.updates: list[MarketUpdate] = []

    def on_latent(self, ts: Nanos, price: float, regime: str) -> None:
        self.latent.append((ts, price, regime))

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None:
        self.book_events.extend((ts, e) for e in events)

    def on_market_update(self, update: MarketUpdate) -> None:
        self.updates.append(update)


class RecordingFillListener:
    def __init__(self) -> None:
        self.fills: list[Fill] = []

    def on_fill(self, fill: Fill) -> None:
        self.fills.append(fill)
