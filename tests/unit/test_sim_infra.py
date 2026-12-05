"""mm.sim.clock, mm.sim.ids, mm.sim.scheduler, mm.sim.latency"""

from __future__ import annotations

import pytest

from mm.domain.errors import ClockRegressionError, DomainValidationError
from mm.domain.types import AgentId, LatencyChannel, Nanos
from mm.sim.base import PriceStep, WakeupDue
from mm.sim.clock import SimClock
from mm.sim.ids import SequentialIds
from mm.sim.latency import FifoLatencyModel, LatencyProfile
from mm.sim.rng import StreamRngFactory
from mm.sim.scheduler import HeapScheduler

A, B = AgentId("a"), AgentId("b")


def test_clock_monotonic() -> None:
    clock = SimClock(Nanos(5))
    clock.advance_to(Nanos(5))
    clock.advance_to(Nanos(9))
    assert clock.now() == 9
    with pytest.raises(ClockRegressionError):
        clock.advance_to(Nanos(8))
    with pytest.raises(DomainValidationError):
        SimClock(Nanos(-1))


def test_sequential_ids() -> None:
    ids = SequentialIds(10)
    assert [ids.next_id() for _ in range(3)] == [10, 11, 12]


def test_scheduler_orders_by_time_then_insertion() -> None:
    sched = HeapScheduler()
    sched.schedule(Nanos(20), PriceStep(2))
    sched.schedule(Nanos(10), WakeupDue(A, "first"))
    sched.schedule(Nanos(10), WakeupDue(A, "second"))
    sched.schedule(Nanos(10), PriceStep(1))
    assert len(sched) == 4
    popped = [sched.pop() for _ in range(4)]
    assert popped == [
        (10, WakeupDue(A, "first")),
        (10, WakeupDue(A, "second")),
        (10, PriceStep(1)),
        (20, PriceStep(2)),
    ]
    assert sched.pop() is None


def test_scheduler_refuses_the_past() -> None:
    sched = HeapScheduler()
    sched.schedule(Nanos(10), PriceStep(0))
    sched.pop()
    sched.schedule(Nanos(10), PriceStep(1))  # same instant is fine
    with pytest.raises(ClockRegressionError):
        sched.schedule(Nanos(9), PriceStep(2))


def profiles() -> dict[AgentId, LatencyProfile]:
    return {A: LatencyProfile(100, 200, 300), B: LatencyProfile(1, 2, 3)}


def test_latency_without_jitter_is_base() -> None:
    model = FifoLatencyModel(profiles(), 0, StreamRngFactory(1))
    assert model.arrival(LatencyChannel.MARKET_DATA, A, Nanos(1000)) == 1100
    assert model.arrival(LatencyChannel.ORDER_ENTRY, A, Nanos(1000)) == 1200
    assert model.arrival(LatencyChannel.FILL_REPORT, A, Nanos(1000)) == 1300


def test_latency_jitter_bounded_and_fifo_per_channel() -> None:
    jitter = 500
    model = FifoLatencyModel(profiles(), jitter, StreamRngFactory(1))
    last = 0
    for sent in range(0, 50_000, 10):  # sends much faster than the jitter range
        arrival = model.arrival(LatencyChannel.ORDER_ENTRY, A, Nanos(sent))
        assert arrival >= sent + 200
        assert arrival >= last  # FIFO: never overtakes an earlier message
        last = arrival
    sparse = FifoLatencyModel(profiles(), jitter, StreamRngFactory(1))
    for sent in range(0, 10_000_000, 100_000):  # sparse sends: jitter shows, bounded
        arrival = sparse.arrival(LatencyChannel.ORDER_ENTRY, A, Nanos(sent))
        assert sent + 200 <= arrival <= sent + 200 + jitter


def test_latency_channels_and_agents_independent() -> None:
    model = FifoLatencyModel(profiles(), 0, StreamRngFactory(1))
    model.arrival(LatencyChannel.ORDER_ENTRY, A, Nanos(10_000))
    assert model.arrival(LatencyChannel.MARKET_DATA, A, Nanos(0)) == 100  # other channel
    assert model.arrival(LatencyChannel.ORDER_ENTRY, B, Nanos(0)) == 2  # other agent


def test_latency_jitter_stream_per_agent() -> None:
    """Adding an agent must not change another agent's jitter sequence."""
    solo = FifoLatencyModel({A: LatencyProfile(0, 0, 0)}, 1000, StreamRngFactory(3))
    duo = FifoLatencyModel(
        {A: LatencyProfile(0, 0, 0), B: LatencyProfile(0, 0, 0)}, 1000, StreamRngFactory(3)
    )
    times = range(0, 10**8, 10**6)
    for t in times:
        duo.arrival(LatencyChannel.ORDER_ENTRY, B, Nanos(t))
    assert [solo.arrival(LatencyChannel.ORDER_ENTRY, A, Nanos(t)) for t in times] == [
        duo.arrival(LatencyChannel.ORDER_ENTRY, A, Nanos(t)) for t in times
    ]


def test_latency_unknown_agent_and_bad_profile() -> None:
    model = FifoLatencyModel(profiles(), 0, StreamRngFactory(1))
    with pytest.raises(KeyError):
        model.arrival(LatencyChannel.ORDER_ENTRY, AgentId("ghost"), Nanos(0))
    with pytest.raises(DomainValidationError):
        LatencyProfile(-1, 0, 0)
