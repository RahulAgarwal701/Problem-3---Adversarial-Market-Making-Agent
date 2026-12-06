"""mm.metrics.adverse_selection and mm.metrics.stats"""

from __future__ import annotations

import pytest

from mm.domain.book_events import Execution
from mm.domain.orders import Fill
from mm.domain.types import AgentId, FlowLabel, Liquidity, Money, Nanos, OrderId, Qty, Side, Tick
from mm.metrics.adverse_selection import FillCollector, FillRecord, evaluate
from mm.metrics.stats import paired_bootstrap_ci
from mm.sim.rng import SeededRandom
from tests.support.fakes import TableOracle

SEC = 1_000_000_000


def test_collector_keeps_only_owner_fills_with_true_labels() -> None:
    maker = Fill(
        Nanos(5),
        OrderId(1),
        AgentId("mm"),
        Side.ASK,
        Tick(101),
        Qty(2),
        Money(-2),  # rebate: must be carried into the record
        Liquidity.MAKER,
        FlowLabel.INFORMED,
    )
    taker = Fill(
        Nanos(5),
        OrderId(2),
        AgentId("informed"),
        Side.BID,
        Tick(101),
        Qty(2),
        Money(0),
        Liquidity.TAKER,
        FlowLabel.AGENT,
    )
    collector = FillCollector(AgentId("mm"))
    collector.on_book_events(Nanos(5), [Execution(maker, taker)])
    collector.on_latent(Nanos(5), 100.0, "calm")
    assert collector.fills == [FillRecord(Nanos(5), Side.ASK, 101, 2, FlowLabel.INFORMED, -2)]


def test_decomposition_against_the_true_price() -> None:
    oracle = TableOracle(100.0, slope_per_s=1.0)  # truth rises 1 tick per second
    fills = [
        FillRecord(Nanos(0), Side.ASK, 101, 2, FlowLabel.INFORMED, 0),  # sold 1 above truth
        FillRecord(Nanos(0), Side.BID, 99, 1, FlowLabel.NOISE, 0),  # bought 1 below truth
    ]
    report = evaluate(fills, oracle, horizon_ns=5 * SEC)
    informed, noise = report.against(FlowLabel.INFORMED), report.against(FlowLabel.NOISE)
    assert (informed.spread_capture, informed.adverse_selection) == (2.0, -10.0)
    assert informed.markout_pnl == -8.0
    assert informed.adverse_per_lot == -5.0
    assert (noise.spread_capture, noise.adverse_selection) == (1.0, 5.0)
    assert (report.total.fills, report.total.lots) == (2, 3)
    assert report.total.adverse_selection == -5.0
    assert report.against(FlowLabel.SNIPER).fills == 0


def test_paired_bootstrap_detects_a_clear_shift_and_not_noise() -> None:
    shifted = [-5.0 + (i % 5) - 2 for i in range(20)]  # mean -5, spread +/-2
    result = paired_bootstrap_ci(shifted, SeededRandom("b"), samples=2000, level=0.95)
    assert result.mean_diff == pytest.approx(-5.0)
    assert result.ci_low < -5.0 < result.ci_high < 0.0
    assert (result.wins, result.n) == (20, 20)
    centred = [(i % 5) - 2.0 for i in range(20)]
    null = paired_bootstrap_ci(centred, SeededRandom("b"), samples=2000, level=0.95)
    assert null.ci_low < 0.0 < null.ci_high


def test_bootstrap_is_reproducible_and_validates() -> None:
    data = [1.0, -2.0, 3.0, -4.0]
    a = paired_bootstrap_ci(data, SeededRandom("x"), samples=500, level=0.9)
    b = paired_bootstrap_ci(data, SeededRandom("x"), samples=500, level=0.9)
    assert a == b
    with pytest.raises(ValueError, match="two"):
        paired_bootstrap_ci([1.0], SeededRandom("x"), samples=500, level=0.9)
    with pytest.raises(ValueError, match="level"):
        paired_bootstrap_ci(data, SeededRandom("x"), samples=500, level=1.0)
