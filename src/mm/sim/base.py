"""Ports for the exchange simulator: participants and their capabilities, actions, market data,
scheduling, latency, the latent-price oracle, the exchange, observers, and replay inputs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from mm.domain.book_events import (
    BookEvent,
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
)
from mm.domain.events import BookTop, MarketEvent, PriceLevel, Trade
from mm.domain.orders import Fill, Order
from mm.domain.types import AgentId, LatencyChannel, Nanos, OrderId, Qty, Tick

# ---------------------------------------------------------------- actions (participant -> sim)


@dataclass(frozen=True, slots=True)
class Submit:
    order: Order


@dataclass(frozen=True, slots=True)
class Cancel:
    order_id: OrderId


@dataclass(frozen=True, slots=True)
class Modify:
    order_id: OrderId
    px: Tick
    qty: Qty


@dataclass(frozen=True, slots=True)
class Wakeup:
    """Ask to be called back via ``on_wakeup(at, tag)``. ``at`` must not be in the past."""

    at: Nanos
    tag: str


OrderAction = Submit | Cancel | Modify
Action = OrderAction | Wakeup

# ---------------------------------------------------------------- information (sim -> participant)


@dataclass(frozen=True, slots=True)
class MarketUpdate:
    """Public market data produced by one exchange operation (no origin labels, I-14).

    ``bids`` / ``asks`` are the top levels of aggregated depth, best first (possibly empty when
    depth is not published). Depth lets a participant remove its own resting size from what it
    sees, which top-of-book alone cannot do when its order is the whole best level.
    """

    ts: Nanos
    book: BookTop
    trades: tuple[Trade, ...]
    bids: tuple[PriceLevel, ...] = ()
    asks: tuple[PriceLevel, ...] = ()


ExecReport = Fill | OrderAccepted | OrderCancelled | OrderModified | OrderRejected
"""Private report about the recipient's own orders. Fill counterparty labels are masked."""

# ---------------------------------------------------------------- participants (capability ports)


@runtime_checkable
class Participant(Protocol):
    @property
    def agent_id(self) -> AgentId: ...

    def on_start(self, now: Nanos) -> Sequence[Action]: ...


@runtime_checkable
class WakeupListener(Protocol):
    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]: ...


@runtime_checkable
class MarketDataListener(Protocol):
    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]: ...


@runtime_checkable
class LatentListener(Protocol):
    """Privileged feed of the true price, one call per price step (after the agent's latency)."""

    def on_latent(self, now: Nanos, price: float) -> Sequence[Action]: ...


@runtime_checkable
class ExecReportListener(Protocol):
    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]: ...


# ---------------------------------------------------------------- scheduling


@dataclass(frozen=True, slots=True)
class PriceStep:
    index: int


@dataclass(frozen=True, slots=True)
class LatentDelivery:
    agent: AgentId
    price: float


@dataclass(frozen=True, slots=True)
class WakeupDue:
    agent: AgentId
    tag: str


@dataclass(frozen=True, slots=True)
class OrderArrival:
    agent: AgentId
    action: OrderAction


@dataclass(frozen=True, slots=True)
class MarketDataDelivery:
    agent: AgentId
    update: MarketUpdate


@dataclass(frozen=True, slots=True)
class ExecReportDelivery:
    agent: AgentId
    report: ExecReport


SimEvent = (
    PriceStep | LatentDelivery | WakeupDue | OrderArrival | MarketDataDelivery | ExecReportDelivery
)


class EventScheduler(Protocol):
    def schedule(self, ts: Nanos, event: SimEvent) -> None:
        """Raises ClockRegressionError if ``ts`` is earlier than the last popped event."""
        ...

    def pop(self) -> tuple[Nanos, SimEvent] | None:
        """Earliest event; ties broken by insertion order (invariant I-7)."""
        ...

    def __len__(self) -> int: ...


class LatencyModel(Protocol):
    def arrival(self, channel: LatencyChannel, agent: AgentId, sent: Nanos) -> Nanos:
        """When a message sent at ``sent`` arrives. Non-decreasing per (agent, channel): FIFO."""
        ...


class LatentPriceOracle(Protocol):
    """True price. Injected only into privileged agents and evaluation, never the strategy."""

    def latent_fair(self, ts: Nanos) -> float: ...


# ---------------------------------------------------------------- exchange


@dataclass(frozen=True, slots=True)
class ExchangeOutcome:
    events: tuple[BookEvent, ...]
    """Full, labelled engine events (for observers and evaluation only)."""
    update: MarketUpdate | None
    """Public update, present when the top of book changed or trades printed."""
    reports: tuple[tuple[AgentId, ExecReport], ...]
    """Private, label-masked reports and their recipients."""


class Exchange(Protocol):
    def apply(self, owner: AgentId, action: OrderAction, ts: Nanos) -> ExchangeOutcome: ...


# ---------------------------------------------------------------- observation / top level


class EventProfiler(Protocol):
    """Optional performance probe around each dispatched event (wall-clock lives in the
    implementation, ``metrics.collector``; the loop itself never reads a clock)."""

    def measure(self, kind: str) -> AbstractContextManager[None]: ...


class SimulationObserver(Protocol):
    def on_latent(self, ts: Nanos, price: float, regime: str) -> None: ...

    def on_book_events(self, ts: Nanos, events: Sequence[BookEvent]) -> None: ...

    def on_market_update(self, update: MarketUpdate) -> None: ...


@dataclass(frozen=True, slots=True)
class SimulationResult:
    end_ts: Nanos
    events_processed: int
    counts: Mapping[str, int]


class Simulation(Protocol):
    def run(self) -> SimulationResult: ...


# ---------------------------------------------------------------- replay inputs (Phase 2b)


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


class TradePrintSink(Protocol):
    """Replay venue: historical prints fill our resting quote via the trade-through rule."""

    def on_trade_print(self, trade: Trade) -> Sequence[Fill]: ...
