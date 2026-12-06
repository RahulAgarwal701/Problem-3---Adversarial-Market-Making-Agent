"""Deterministic discrete-event loop. Implements ``sim.base.Simulation``.

One heap of future events, processed strictly in ``(ts, seq)`` order. Every message between a
participant and the exchange goes through the latency model:

    participant acts at t  --order_entry-->  exchange applies at t1
    exchange output at t1  --market_data-->  every market-data listener
                           --exec_report-->  each affected owner
    price step at t        --market_data-->  every latent listener (privileged feed)

There is no wall clock, no threading and no global randomness here, so a run is a pure
function of its inputs (DESIGN ADR-5, invariant I-8).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from mm.domain.types import AgentId, LatencyChannel, Nanos, require_int
from mm.sim.base import (
    Action,
    EventProfiler,
    EventScheduler,
    Exchange,
    ExecReportDelivery,
    ExecReportListener,
    LatencyModel,
    LatentDelivery,
    LatentListener,
    MarketDataDelivery,
    MarketDataListener,
    OrderArrival,
    Participant,
    PriceStep,
    SimEvent,
    SimulationObserver,
    SimulationResult,
    Wakeup,
    WakeupDue,
    WakeupListener,
)
from mm.sim.clock import SimClock
from mm.sim.sources.synthetic import LatentPath
from mm.sim.venue import SimulationError


class EventLoopSimulator:
    def __init__(
        self,
        *,
        exchange: Exchange,
        scheduler: EventScheduler,
        latency: LatencyModel,
        path: LatentPath,
        participants: Sequence[Participant],
        observers: Sequence[SimulationObserver],
        end_ts: Nanos,
        profiler: EventProfiler | None = None,
    ) -> None:
        require_int("end_ts", end_ts, minimum=0)
        self._profiler = profiler
        ids = [p.agent_id for p in participants]
        if len(set(ids)) != len(ids):
            raise SimulationError(f"duplicate participant ids: {ids}")
        self._exchange = exchange
        self._scheduler = scheduler
        self._latency = latency
        self._path = path
        self._participants = {p.agent_id: p for p in participants}
        self._observers = tuple(observers)
        self._end_ts = end_ts
        self._clock = SimClock(Nanos(0))
        # Capability indexes, built once (interface segregation: agents implement only what
        # they need; the loop never asks an agent for a callback it does not have).
        self._on_md = {p.agent_id: p for p in participants if isinstance(p, MarketDataListener)}
        self._on_latent = {p.agent_id: p for p in participants if isinstance(p, LatentListener)}
        self._on_report = {p.agent_id: p for p in participants if isinstance(p, ExecReportListener)}
        self._on_wakeup = {p.agent_id: p for p in participants if isinstance(p, WakeupListener)}
        self._counts: Counter[str] = Counter()

    def run(self) -> SimulationResult:
        for agent_id, participant in self._participants.items():
            self._act(agent_id, participant.on_start(Nanos(0)))
        self._scheduler.schedule(Nanos(0), PriceStep(0))
        processed = 0
        while (item := self._scheduler.pop()) is not None:
            ts, event = item
            if ts > self._end_ts:
                break
            self._clock.advance_to(ts)
            if self._profiler is None:
                self._dispatch(ts, event)
            else:
                with self._profiler.measure(_kind(event)):
                    self._dispatch(ts, event)
            processed += 1
            self._counts[type(event).__name__] += 1
        return SimulationResult(self._clock.now(), processed, dict(sorted(self._counts.items())))

    # ------------------------------------------------------------------ dispatch

    def _dispatch(self, ts: Nanos, event: SimEvent) -> None:
        if isinstance(event, PriceStep):
            self._on_price_step(ts, event.index)
        elif isinstance(event, OrderArrival):
            self._on_order_arrival(ts, event)
        elif isinstance(event, MarketDataDelivery):
            self._act(event.agent, self._on_md[event.agent].on_market_data(ts, event.update))
        elif isinstance(event, ExecReportDelivery):
            self._act(event.agent, self._on_report[event.agent].on_exec_report(ts, event.report))
        elif isinstance(event, LatentDelivery):
            self._act(event.agent, self._on_latent[event.agent].on_latent(ts, event.price))
        else:
            self._act(event.agent, self._on_wakeup[event.agent].on_wakeup(ts, event.tag))

    def _on_price_step(self, ts: Nanos, index: int) -> None:
        price = self._path.price_at(index)
        regime = self._path.regime_at(index)
        for observer in self._observers:
            observer.on_latent(ts, price, regime)
        for agent in self._on_latent:
            at = self._latency.arrival(LatencyChannel.MARKET_DATA, agent, ts)
            self._scheduler.schedule(at, LatentDelivery(agent, price))
        if index + 1 < len(self._path):
            self._scheduler.schedule(self._path.ts_of(index + 1), PriceStep(index + 1))

    def _on_order_arrival(self, ts: Nanos, event: OrderArrival) -> None:
        outcome = self._exchange.apply(event.agent, event.action, ts)
        for observer in self._observers:
            observer.on_book_events(ts, outcome.events)
        if outcome.update is not None:
            for observer in self._observers:
                observer.on_market_update(outcome.update)
            for agent in self._on_md:
                at = self._latency.arrival(LatencyChannel.MARKET_DATA, agent, ts)
                self._scheduler.schedule(at, MarketDataDelivery(agent, outcome.update))
        for agent, report in outcome.reports:
            if agent in self._on_report:
                at = self._latency.arrival(LatencyChannel.FILL_REPORT, agent, ts)
                self._scheduler.schedule(at, ExecReportDelivery(agent, report))

    def _act(self, agent: AgentId, actions: Sequence[Action]) -> None:
        now = self._clock.now()
        for action in actions:
            if isinstance(action, Wakeup):
                if action.at < now:
                    raise SimulationError(f"{agent!r} asked to wake up in the past")
                if agent not in self._on_wakeup:
                    raise SimulationError(f"{agent!r} scheduled a wakeup but cannot receive it")
                self._scheduler.schedule(action.at, WakeupDue(agent, action.tag))
            else:
                at = self._latency.arrival(LatencyChannel.ORDER_ENTRY, agent, now)
                self._scheduler.schedule(at, OrderArrival(agent, action))


def _kind(event: SimEvent) -> str:
    """Profiling key: the event type, plus the recipient for per-agent deliveries."""
    name = type(event).__name__
    agent = getattr(event, "agent", None)
    if agent is None or isinstance(event, OrderArrival):
        return name
    return f"{name}:{agent}"
