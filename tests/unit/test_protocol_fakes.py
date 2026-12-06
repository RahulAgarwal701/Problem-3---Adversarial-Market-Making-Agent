"""Protocol conformance: the fakes type-check as the Protocols (mypy --strict) and behave."""

from __future__ import annotations

import pytest

from mm.domain.errors import ClockRegressionError
from mm.domain.orders import Fill
from mm.domain.protocols import Clock, IdGenerator, RandomSource, RngFactory
from mm.domain.state import IntensityParams, QuoteContext, ToxicityScore
from mm.domain.types import (
    AgentId,
    FlowLabel,
    Liquidity,
    Money,
    Nanos,
    OrderId,
    Qty,
    Side,
    Tick,
)
from mm.metrics.base import FillListener
from mm.risk.base import OrderRequest, PreTradeRule
from mm.risk.ledger import ExposureLedger
from mm.sim.base import (
    ExecReportListener,
    LatentListener,
    LatentPriceOracle,
    MarketDataListener,
    Participant,
    SimulationObserver,
    WakeupListener,
)
from mm.strategy.base import QuotingStrategy
from tests.support.fakes import (
    AllowAllRule,
    CountingIds,
    IdleParticipant,
    ManualClock,
    RecordingFillListener,
    RecordingObserver,
    ScriptedRandom,
    ScriptedRngFactory,
    SymmetricStrategy,
    TableOracle,
)


def test_random_source_fake() -> None:
    rng: RandomSource = ScriptedRandom([0.0, 0.5])
    assert [rng.random(), rng.random(), rng.random()] == [0.0, 0.5, 0.0]
    assert 1 <= rng.randint(1, 3) <= 3
    factory: RngFactory = ScriptedRngFactory([0.25])
    assert factory.for_component("noise").random() == 0.25


def test_clock_fake_rejects_regression() -> None:
    clock: Clock = ManualClock(Nanos(10))
    clock.advance_to(Nanos(10))
    clock.advance_to(Nanos(20))
    assert clock.now() == 20
    with pytest.raises(ClockRegressionError):
        clock.advance_to(Nanos(19))


def test_id_generator_fake_is_monotonic() -> None:
    ids: IdGenerator = CountingIds()
    assert [ids.next_id() for _ in range(3)] == [0, 1, 2]


def test_strategy_fake() -> None:
    strategy: QuotingStrategy = SymmetricStrategy(half_spread=1.5, qty=Qty(2))
    ctx = QuoteContext(
        now=Nanos(0),
        fair=100.0,
        sigma=0.5,
        intensity=IntensityParams(2.0, 0.8),
        toxicity=ToxicityScore(0.0, 0.0),
        position=0,
        inventory_age_ns=0,
        book=None,
    )
    intent = strategy.target(ctx)
    assert intent is not None
    assert (intent.bid_px, intent.ask_px) == (98.5, 101.5)


def test_risk_rule_fake() -> None:
    rule: PreTradeRule = AllowAllRule()
    request = OrderRequest(OrderId(1), Side.BID, Tick(99), Qty(1), is_modify=False)
    assert rule.check(request, ExposureLedger(cash_scale=2), Nanos(0)) is None
    assert rule.name == "allow_all"


def test_participant_fake_has_every_capability() -> None:
    idle = IdleParticipant(AgentId("idle"))
    participant: Participant = idle
    assert participant.agent_id == "idle"
    assert list(participant.on_start(Nanos(0))) == []
    for capability in (
        Participant,
        WakeupListener,
        MarketDataListener,
        LatentListener,
        ExecReportListener,
    ):
        assert isinstance(idle, capability)


def test_oracle_and_observer_fakes() -> None:
    oracle: LatentPriceOracle = TableOracle(100.0, slope_per_s=2.0)
    assert oracle.latent_fair(Nanos(1_500_000_000)) == 103.0
    observer: SimulationObserver = RecordingObserver()
    observer.on_latent(Nanos(1), 100.0, "calm")


def test_fill_listener_fake() -> None:
    listener = RecordingFillListener()
    sink: FillListener = listener
    fill = Fill(
        Nanos(1),
        OrderId(0),
        AgentId("mm"),
        Side.BID,
        Tick(100),
        Qty(1),
        Money(0),
        Liquidity.MAKER,
        FlowLabel.NOISE,
    )
    sink.on_fill(fill)
    assert listener.fills == [fill]


def test_scripted_random_requires_values() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ScriptedRandom([])
