"""mm.sim.loop.EventLoopSimulator: latency causality, routing, capabilities, termination."""

from __future__ import annotations

from array import array
from collections.abc import Sequence

import pytest

from mm.book.fees import PerLotFeeSchedule
from mm.book.matching import PriceTimeMatchingEngine, SelfTradePolicy
from mm.book.order_book import LimitOrderBook
from mm.domain.book_events import Execution, OrderAccepted
from mm.domain.orders import Fill
from mm.domain.types import AgentId, FlowLabel, Nanos, OrderKind, Side
from mm.sim.base import Action, ExecReport, MarketUpdate, Participant, Submit, Wakeup
from mm.sim.ids import SequentialIds
from mm.sim.latency import FifoLatencyModel, LatencyProfile
from mm.sim.loop import EventLoopSimulator
from mm.sim.order_factory import OrderFactory
from mm.sim.rng import StreamRngFactory
from mm.sim.scheduler import HeapScheduler
from mm.sim.sources.synthetic import LatentPath
from mm.sim.venue import SimulatedExchange, SimulationError
from tests.support.fakes import IdleParticipant, RecordingObserver

STEP = 1_000_000  # 1 ms price grid
MAKER_LAT, TAKER_LAT = 300, 7_000


class Poster:
    """Posts one ask at start; records everything it is told."""

    def __init__(self, orders: OrderFactory) -> None:
        self._orders = orders
        self.reports: list[tuple[int, ExecReport]] = []
        self.updates: list[tuple[int, MarketUpdate]] = []

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return (Submit(self._orders.make(Side.ASK, 101, 5, OrderKind.LIMIT, now)),)

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        self.reports.append((now, report))
        return ()

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        self.updates.append((now, update))
        return ()


class Lifter:
    """Wakes at 2 ms and lifts the ask; wakes again at 3 ms to prove wakeups repeat."""

    def __init__(self, orders: OrderFactory) -> None:
        self._orders = orders
        self.wakes: list[int] = []
        self.latent: list[tuple[int, float]] = []

    @property
    def agent_id(self) -> AgentId:
        return self._orders.agent_id

    def on_start(self, now: Nanos) -> Sequence[Action]:
        del now
        return (Wakeup(Nanos(2 * STEP), "lift"),)

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        self.wakes.append(now)
        if len(self.wakes) == 1:
            order = self._orders.make(Side.BID, 101, 2, OrderKind.IOC, now)
            return (Submit(order), Wakeup(Nanos(now + STEP), tag))
        return ()

    def on_latent(self, now: Nanos, price: float) -> Sequence[Action]:
        self.latent.append((now, price))
        return ()


def build(
    participants: Sequence[Participant], end_ms: int = 10, observer: RecordingObserver | None = None
) -> EventLoopSimulator:
    engine = PriceTimeMatchingEngine(
        LimitOrderBook(), PerLotFeeSchedule(0, 0), SelfTradePolicy.CANCEL_RESTING
    )
    profiles = {
        AgentId("maker"): LatencyProfile(MAKER_LAT, MAKER_LAT, MAKER_LAT),
        AgentId("taker"): LatencyProfile(TAKER_LAT, TAKER_LAT, TAKER_LAT),
        AgentId("idle"): LatencyProfile(0, 0, 0),
    }
    path = LatentPath(
        STEP,
        array("d", [100.0 + i for i in range(end_ms + 1)]),
        array("b", [0] * (end_ms + 1)),
        ["calm"],
    )
    return EventLoopSimulator(
        exchange=SimulatedExchange(engine, depth_levels=3),
        scheduler=HeapScheduler(),
        latency=FifoLatencyModel(profiles, 0, StreamRngFactory(1)),
        path=path,
        participants=participants,
        observers=[observer] if observer else [],
        end_ts=Nanos(end_ms * STEP),
    )


def test_latency_causality_and_routing() -> None:
    ids = SequentialIds(0)
    poster = Poster(OrderFactory(AgentId("maker"), FlowLabel.EXOGENOUS, ids))
    lifter = Lifter(OrderFactory(AgentId("taker"), FlowLabel.INFORMED, ids))
    observer = RecordingObserver()
    result = build([poster, lifter], observer=observer).run()

    accepted_at = [ts for ts, e in observer.book_events if isinstance(e, OrderAccepted)]
    assert accepted_at == [MAKER_LAT]  # order sent at 0 reaches the exchange after latency
    trade_at = [ts for ts, e in observer.book_events if isinstance(e, Execution)]
    assert trade_at == [2 * STEP + TAKER_LAT]  # wakeup at 2 ms + taker latency

    report_times = [ts for ts, r in poster.reports]
    assert report_times == [2 * MAKER_LAT, 2 * STEP + TAKER_LAT + MAKER_LAT]
    fill = poster.reports[-1][1]
    assert isinstance(fill, Fill)
    assert fill.counterparty_label is FlowLabel.EXOGENOUS  # masked for participants
    assert [ts for ts, _ in poster.updates] == [2 * MAKER_LAT, 2 * STEP + TAKER_LAT + MAKER_LAT]

    assert lifter.wakes == [2 * STEP, 3 * STEP]
    assert lifter.latent[0] == (TAKER_LAT, 100.0)  # price step 0 delivered after md latency
    assert len(lifter.latent) == 11 - 1  # the step at 10 ms would arrive after end_ts
    assert len(observer.latent) == 11
    assert result.end_ts <= 10 * STEP
    assert result.counts["OrderArrival"] == 2


def test_runs_stop_at_end_ts() -> None:
    ids = SequentialIds(0)
    lifter = Lifter(OrderFactory(AgentId("taker"), FlowLabel.INFORMED, ids))
    result = build([lifter], end_ms=1).run()
    assert lifter.wakes == []  # first wakeup at 2 ms is beyond the 1 ms horizon
    assert result.end_ts <= STEP


def test_duplicate_participants_rejected() -> None:
    with pytest.raises(SimulationError, match="duplicate"):
        build([IdleParticipant(AgentId("idle")), IdleParticipant(AgentId("idle"))])


class PastWaker(IdleParticipant):
    def on_start(self, now: Nanos) -> Sequence[Action]:
        return (Wakeup(Nanos(now + STEP), "x"),)

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        return (Wakeup(Nanos(now - 1), tag),)


def test_wakeup_in_the_past_is_a_bug() -> None:
    with pytest.raises(SimulationError, match="past"):
        build([PastWaker(AgentId("idle"))]).run()


class WakerWithoutHandler:
    @property
    def agent_id(self) -> AgentId:
        return AgentId("idle")

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return (Wakeup(now, "x"),)


def test_wakeup_requires_capability() -> None:
    with pytest.raises(SimulationError, match="cannot receive"):
        build([WakerWithoutHandler()]).run()
