"""Ports for the exchange simulator: data sources, scheduling, latency, venue, adversaries."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from mm.domain.events import BookTop, LabeledTrade, MarketEvent, Trade
from mm.domain.orders import Fill, Order, Quote, QuoteAction
from mm.domain.state import RunReport
from mm.domain.types import AgentId, LatencyChannel, Nanos

# ---------------------------------------------------------------- raw input


@dataclass(frozen=True, slots=True)
class RawEvent:
    """One unvalidated input row, in integer units. ``kind`` is "book" or "trade"."""

    line_no: int
    ts: int | None
    kind: str
    bid_px: int | None = None
    bid_qty: int | None = None
    ask_px: int | None = None
    ask_qty: int | None = None
    trade_px: int | None = None
    trade_qty: int | None = None
    aggressor: str | None = None


@dataclass(frozen=True, slots=True)
class Accepted:
    event: MarketEvent


@dataclass(frozen=True, slots=True)
class Rejected:
    line_no: int
    reason: str


ValidationResult = Accepted | Rejected


class RawEventSource(Protocol):
    def raw_events(self) -> Iterator[RawEvent]: ...


class EventValidator(Protocol):
    def validate(self, raw: RawEvent) -> ValidationResult:
        """Never raises on bad input; bad rows become ``Rejected`` (invariant I-13)."""
        ...


class MarketDataSource(Protocol):
    """Validated stream; timestamps are non-decreasing."""

    def events(self) -> Iterator[MarketEvent]: ...

    def rejected(self) -> Sequence[Rejected]: ...


class LatentPriceOracle(Protocol):
    """Privileged true price. Injected into informed adversaries and markout ground truth only."""

    def latent_fair(self, ts: Nanos) -> float: ...


# ---------------------------------------------------------------- scheduling


@dataclass(frozen=True, slots=True)
class MarketDataArrival:
    event: MarketEvent


@dataclass(frozen=True, slots=True)
class OrderArrival:
    order: Order


@dataclass(frozen=True, slots=True)
class QuoteArrival:
    owner: AgentId
    action: QuoteAction


@dataclass(frozen=True, slots=True)
class FillReport:
    fill: Fill


@dataclass(frozen=True, slots=True)
class TimerFired:
    name: str


SimEvent = MarketDataArrival | OrderArrival | QuoteArrival | FillReport | TimerFired


class EventScheduler(Protocol):
    def schedule(self, ts: Nanos, event: SimEvent) -> None: ...

    def pop(self) -> tuple[Nanos, SimEvent] | None:
        """Earliest event; ties broken by insertion order (invariant I-7)."""
        ...

    def __len__(self) -> int: ...


class LatencyModel(Protocol):
    def delay(self, channel: LatencyChannel, owner: AgentId) -> Nanos: ...


# ---------------------------------------------------------------- venue (interface-segregated)


class LiquidityFeed(Protocol):
    def on_book(self, book: BookTop) -> None:
        """Update exogenous background liquidity."""
        ...


class OrderEntry(Protocol):
    def replace_quote(self, owner: AgentId, quote: Quote | None, ts: Nanos) -> None: ...

    def resting(self, owner: AgentId) -> Quote | None: ...


class AggressorSink(Protocol):
    """Simulated venue only: adversary orders cross against resting liquidity."""

    def submit(self, order: Order, arrival_ts: Nanos) -> Sequence[Fill]: ...


class TradePrintSink(Protocol):
    """Replay venue only: historical prints fill our resting quote via the trade-through rule."""

    def on_trade_print(self, trade: Trade) -> Sequence[Fill]: ...


# ---------------------------------------------------------------- adversaries


@dataclass(frozen=True, slots=True)
class AdversaryView:
    """What an adversary observes. ``latent_fair`` is None unless it is configured as informed."""

    now: Nanos
    book: BookTop | None
    target_quote: Quote | None
    last_trade: LabeledTrade | None
    latent_fair: float | None


class Adversary(Protocol):
    @property
    def agent_id(self) -> AgentId: ...

    def on_market(self, view: AdversaryView) -> Sequence[Order]: ...


# ---------------------------------------------------------------- top level


class Simulation(Protocol):
    def run(self) -> RunReport: ...
