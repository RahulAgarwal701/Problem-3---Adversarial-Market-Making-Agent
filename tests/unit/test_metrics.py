"""mm.metrics: exact PnL decomposition, performance metrics, percentiles, profiler, summaries."""

from __future__ import annotations

import dataclasses
import math
import xml.dom.minidom
from pathlib import Path

import pytest

from mm.domain.book_events import OrderAccepted
from mm.domain.types import AgentId, FlowLabel, Nanos, OrderId, Qty, Side, Tick
from mm.metrics import svg
from mm.metrics.adverse_selection import FillRecord
from mm.metrics.collector import LatencySummary, Stopwatch, WallClockProfiler, percentile
from mm.metrics.experiment import RunMetrics, grid_digest, median_iqr, summarize
from mm.metrics.performance import (
    PostedLots,
    equity_curve,
    fill_ratio,
    hourly_sharpe,
    informed,
    markout_curve,
    max_abs_position,
    max_drawdown,
    pnl_changes,
    sharpe,
)
from mm.metrics.pnl import MidPath, decompose
from mm.metrics.report import RunReportText, format_run_report, read_headline
from mm.sim.rng import StreamRngFactory

CS = 10  # cash scale (even): 1 tick*lot = 10 Money


def rec(
    ts: int, side: Side, px: int, qty: int, *, fee: int = 0, label: FlowLabel = FlowLabel.NOISE
) -> FillRecord:
    return FillRecord(Nanos(ts), side, px, qty, label, fee)


def mids(*points: tuple[int, int]) -> MidPath:
    path = MidPath()
    for ts, mid_x2 in points:
        path.record(ts, mid_x2)
    return path


# ---------------------------------------------------------------------- mid path


def test_mid_path_at_and_strictly_before() -> None:
    path = mids((10, 200), (20, 202), (20, 202), (30, 199))
    assert len(path) == 3  # unchanged mid not stored twice
    assert path.mid_x2_at(9) is None
    assert path.mid_x2_at(20) == 202
    assert path.mid_x2_before(20) == 200  # what a fill at t=20 traded against
    assert path.mid_x2_before(10) is None
    with pytest.raises(ValueError, match="time order"):
        path.record(5, 100)


# ---------------------------------------------------------------------- decomposition


def test_decomposition_worked_example() -> None:
    # Mid 100.0 before t=10; we buy 2 at 99 (1 tick edge each). By t=10+5 the mid is 98.5
    # (adverse -1.5 per lot); at the end it is 101 (inventory +2.5 per lot). Fee 3 Money.
    path = mids((0, 200), (12, 197), (40, 202))
    fills = [rec(10, Side.BID, 99, 2, fee=3)]
    d = decompose(fills, path, horizon_ns=5, end_ts=50, cash_scale=CS)
    assert d.spread_capture == 2 * 1 * CS
    assert d.adverse_selection == 2 * -1.5 * CS
    assert d.inventory == 2 * 2.5 * CS
    assert d.fees == 3
    assert d.total == 2 * (101 - 99) * CS - 3
    assert d.total == d.spread_capture + d.adverse_selection + d.inventory - d.fees
    assert d.ticks_lots(d.total) == pytest.approx(3.7)


def test_decomposition_identity_is_exact_on_random_fills() -> None:
    rng = StreamRngFactory(7).for_component("test.decompose")
    for trial in range(200):
        path = MidPath()
        mid = 20_000
        for ts in range(0, 1_000, rng.randint(1, 40)):
            mid += rng.randint(-3, 3)
            path.record(ts, mid)
        fills = []
        for _ in range(rng.randint(0, 30)):
            fills.append(
                rec(
                    rng.randint(0, 1_000),
                    Side.BID if rng.random() < 0.5 else Side.ASK,
                    mid // 2 + rng.randint(-5, 5),
                    rng.randint(1, 9),
                    fee=rng.randint(-3, 5),
                )
            )
        fills.sort(key=lambda f: f.ts)
        end = 1_000 + rng.randint(0, 50)
        d = decompose(fills, path, horizon_ns=rng.randint(0, 300), end_ts=end, cash_scale=CS)
        cash = -sum(f.side.sign * f.px * f.qty * CS + f.fee for f in fills)
        position = sum(f.side.sign * f.qty for f in fills)
        final = path.mid_x2_at(end)
        assert final is not None
        assert d.total == cash + position * final * CS // 2, trial
        assert d.total == d.spread_capture + d.adverse_selection + d.inventory - d.fees, trial


def test_decomposition_without_any_book_uses_fill_prices() -> None:
    d = decompose([rec(5, Side.ASK, 100, 1)], MidPath(), horizon_ns=1, end_ts=10, cash_scale=CS)
    assert (d.spread_capture, d.adverse_selection, d.inventory, d.total) == (0, 0, 0, 0)
    with pytest.raises(ValueError, match="even"):
        decompose([], MidPath(), horizon_ns=1, end_ts=1, cash_scale=3)
    with pytest.raises(ValueError, match="horizon"):
        decompose([], MidPath(), horizon_ns=-1, end_ts=1, cash_scale=CS)


# ---------------------------------------------------------------------- performance


def test_equity_curve_drawdown_and_changes() -> None:
    path = mids((0, 200), (15, 196), (25, 204))
    fills = [rec(5, Side.BID, 100, 1)]  # long 1 at 100
    eq = equity_curve(fills, path, step_ns=10, end_ts=30, cash_scale=CS)
    assert eq == [0, -20, 20]  # marks 100, 98, 102 at t = 10, 20, 30
    assert pnl_changes(eq) == [0, -20, 40]
    assert max_drawdown(eq) == 20
    assert max_drawdown([5, 10, -3, 8]) == 13
    assert equity_curve([], path, step_ns=7, end_ts=10, cash_scale=CS) == [0, 0]  # 7 and end
    with pytest.raises(ValueError, match="step"):
        equity_curve([], path, step_ns=0, end_ts=10, cash_scale=CS)


def test_sharpe_definition_and_guards() -> None:
    assert sharpe([1.0, 2.0, 3.0]) == pytest.approx(2.0)  # mean 2, sample sd 1
    assert sharpe([4.0, 4.0, 4.0]) is None
    assert sharpe([1.0]) is None
    assert sharpe([1.0, 2.0, 3.0], min_samples=4) is None
    assert hourly_sharpe(2.0, 10.0) == pytest.approx(2.0 * math.sqrt(360))
    assert hourly_sharpe(None, 10.0) is None


def test_markout_curve_censors_incomplete_horizons() -> None:
    path = mids((0, 200), (20, 204), (60, 196))
    fills = [
        rec(10, Side.BID, 99, 1, label=FlowLabel.INFORMED),  # edge +1, then mid 102 (+3), 98 (-1)
        rec(50, Side.ASK, 103, 3),  # edge +1, then 98 at 60 -> +5 per lot
    ]
    curve = markout_curve(fills, path, [0, 10, 40], end_ts=60)
    assert curve[0] == pytest.approx((1 * 1 + 1 * 3) / 4)
    assert curve[10] == pytest.approx((3 * 1 + 5 * 3) / 4)
    assert curve[40] == pytest.approx(3.0)  # mid 102 at t=50; the t=50 fill (to t=90) is censored
    only = markout_curve(fills, path, [10], end_ts=60, keep=informed)
    assert only[10] == pytest.approx(3.0)
    assert markout_curve([], path, [0], end_ts=60) == {0: None}


def test_fill_ratio_posted_lots_and_position() -> None:
    assert fill_ratio(3, 12) == 0.25
    assert fill_ratio(0, 0) is None
    posted = PostedLots(AgentId("mm"))
    mine = OrderAccepted(Nanos(1), OrderId(1), AgentId("mm"), Side.BID, Tick(99), Qty(4))
    theirs = OrderAccepted(Nanos(1), OrderId(2), AgentId("x"), Side.BID, Tick(99), Qty(9))
    posted.on_book_events(Nanos(1), [mine, theirs, mine])
    assert (posted.lots, posted.rests) == (8, 2)
    assert max_abs_position([rec(1, Side.BID, 1, 3), rec(2, Side.ASK, 1, 5)]) == 3


# ---------------------------------------------------------------------- collector


def test_nearest_rank_percentiles() -> None:
    values = list(range(100, 0, -1))  # unsorted 1..100
    assert percentile(values, 0.5) == 50
    assert percentile(values, 0.99) == 99
    assert percentile(values, 1.0) == 100
    assert percentile([7], 0.999) == 7
    assert percentile([1, 2, 3, 4], 0.5) == 2  # ceil(0.5 * 4) = 2nd value: an observed value
    with pytest.raises(ValueError, match="empty"):
        percentile([], 0.5)
    with pytest.raises(ValueError, match="q"):
        percentile([1], 0.0)
    s = LatencySummary.of([10, 20, 30, 40])
    assert (s.count, s.mean_ns, s.p50_ns, s.p99_ns) == (4, 25.0, 20, 40)


def test_profiler_and_stopwatch_record_wall_time() -> None:
    profiler = WallClockProfiler()
    for _ in range(3):
        with profiler.measure("A"):
            sum(range(100))
    with profiler.measure("B"):
        pass
    assert {k: len(v) for k, v in profiler.samples().items()} == {"A": 3, "B": 1}
    assert all(x >= 0 for v in profiler.samples().values() for x in v)
    assert set(profiler.summary()) == {"A", "B"}
    watch = Stopwatch()
    with watch.running():
        sum(range(1000))
    assert watch.elapsed_ns > 0


# ---------------------------------------------------------------------- experiment summary


def run(arm: str, seed: int, **metrics: float | None) -> RunMetrics:
    return RunMetrics("s", arm, seed, metrics)


def test_summary_means_paired_differences_and_wins() -> None:
    runs = [
        run("base", 1, pnl=10.0, sharpe=None),
        run("base", 2, pnl=20.0, sharpe=1.0),
        run("base", 3, pnl=30.0, sharpe=2.0),
        run("new", 1, pnl=15.0, sharpe=3.0),
        run("new", 2, pnl=18.0, sharpe=3.0),
        run("new", 3, pnl=39.0, sharpe=3.0),
    ]
    rows = summarize(runs, baseline_arm="base", rngs=StreamRngFactory(1), samples=500, level=0.9)
    by = {(r.arm, r.metric): r for r in rows}
    base_pnl = by[("base", "pnl")]
    assert base_pnl.estimate is not None
    assert base_pnl.estimate.mean == pytest.approx(20.0)
    assert base_pnl.estimate.ci_low <= 20.0 <= base_pnl.estimate.ci_high
    assert base_pnl.vs_baseline is None
    new_pnl = by[("new", "pnl")]
    assert new_pnl.vs_baseline is not None
    assert new_pnl.vs_baseline.mean == pytest.approx((5 - 2 + 9) / 3)
    assert new_pnl.wins == 2
    new_sharpe = by[("new", "sharpe")]
    assert new_sharpe.vs_baseline is not None
    assert new_sharpe.vs_baseline.n == 2  # seed 1 baseline undefined: dropped from the pairing
    constant = by[("new", "sharpe")].estimate
    assert constant is not None
    assert (constant.ci_low, constant.ci_high) == (3.0, 3.0)
    again = summarize(runs, baseline_arm="base", rngs=StreamRngFactory(1), samples=500, level=0.9)
    assert again == rows  # reproducible
    with pytest.raises(ValueError, match="duplicate"):
        summarize(
            [*runs, runs[0]], baseline_arm="base", rngs=StreamRngFactory(1), samples=500, level=0.9
        )


def test_grid_digest_ignores_order_and_detects_change() -> None:
    a, b = run("x", 1, pnl=1.0), run("x", 2, pnl=2.0)
    assert grid_digest([a, b]) == grid_digest([b, a])
    assert grid_digest([a, b]) != grid_digest([a, run("x", 2, pnl=2.5)])
    assert median_iqr([1.0, 2.0, 3.0, 4.0, 5.0]) == (3.0, 2.0, 4.0)
    assert median_iqr([7.0]) == (7.0, 7.0, 7.0)


# ---------------------------------------------------------------------- svg


def test_charts_are_well_formed_and_renderer_safe() -> None:
    band = [svg.Band(0, 1.0, 0.5, 1.5), svg.Band(1, -0.5, -1.0, 0.2)]
    outputs = [
        svg.line_panels("t", "s", ["0", "1s"], [("p", [svg.Series("a", 0, band)])], y_label="y"),
        svg.stacked_panels(
            "t",
            "s",
            [("p", [svg.StackedBar("a", [("x", 0, 3.0), ("y", 1, -2.0)], 1.0)])],
            y_label="y",
        ),
        svg.forest("t", "s", [("m", [svg.ForestRow("g", "a", 2, 0.1, -0.2, 0.4)])]),
        svg.dumbbells(
            "t", "s", [svg.Dumbbell("e", 3.0, 80.0)], low_name="p50", high_name="p99", unit="us"
        ),
    ]
    for out in outputs:
        xml.dom.minidom.parseString(out)  # well-formed
        assert "var(" not in out  # librsvg and many viewers cannot resolve CSS variables
        assert "<title>" in out  # every mark has a hover tooltip
        assert "prefers-color-scheme: dark" in out
    with pytest.raises(ValueError, match="four"):
        svg.slot(4)


def test_nice_ticks_cover_the_range() -> None:
    for low, high in [(0.0, 7.3), (-12.0, 3.0), (0.001, 0.009), (5.0, 5.0)]:
        ticks = svg.nice_ticks(low, high)
        assert ticks[0] <= min(low, high)
        assert ticks[-1] >= max(low, high)
        assert ticks == sorted(ticks)
    assert svg.fmt(0) == "0"
    assert svg.fmt(12345.0) == "12,345"


def test_forest_keeps_rows_aligned_when_an_estimate_is_missing() -> None:
    """Regression: a panel with an undefined estimate (Sharpe n/a) used to drop that row and
    shift every later dot under the wrong label."""
    nan = float("nan")
    a = [svg.ForestRow("s1", "x", 0, 1.0, 0.0, 2.0), svg.ForestRow("s2", "x", 0, 5.0, 4.0, 6.0)]
    b = [svg.ForestRow("s1", "x", 0, nan, nan, nan), svg.ForestRow("s2", "x", 0, 9.0, 8.0, 10.0)]
    out = svg.forest("t", "s", [("m1", a), ("m2", b)])
    xml.dom.minidom.parseString(out)
    assert "n/a" in out
    rows_y = sorted({line.split('cy="')[1].split('"')[0] for line in out.split("<circle")[1:]})
    assert len(rows_y) == 2  # the s2 estimates of both panels sit on the same row


def test_run_report_text_and_headline_round_trip(tmp_path: Path) -> None:
    summary = tmp_path / "summary.csv"
    summary.write_text(
        "scenario,arm,metric,n,mean,ci_low,ci_high,diff_n,diff_mean,diff_ci_low,diff_ci_high,"
        "wins_vs_baseline\n"
        "toxic,as_defended,total_pnl,20,10,5,15,20,193.5,89.9,319.9,17\n"
        "toxic,as_defended,fees,20,0,0,0,20,0,0,0,0\n"
        "toxic,naive,total_pnl,20,1,1,1,20,-5,-6,-4,0\n"
        "toxic,avellaneda_stoikov,total_pnl,20,1,1,1,,,,,\n",
        encoding="utf-8",
    )
    rows = read_headline(summary, "as_defended", "total_pnl")
    assert [(r.scenario, r.wins) for r in rows] == [("toxic", 17)]
    run = RunMetrics(
        "report",
        "as",
        1,
        {"total_pnl": 30.0, "spread_capture": 65.5, "kill_switch": 0.0, "sharpe_hourly": None},
        {"all": {0: 2.18, 1000: 1.23}},
    )
    base = RunReportText(
        title="T",
        digest="a" * 64,
        expected_digest="a" * 64,
        run=run,
        events=2_000,
        wall_ns=1_000_000_000,
        latency={"OrderArrival": LatencySummary.of([1_000, 2_000, 3_000])},
        headlines=[(summary, rows)],
        arm="as_defended",
        baseline_arm="avellaneda_stoikov",
    )
    text = format_run_report(base)
    for needle in (
        "MATCHES",
        "2,000 events/s",
        "Sharpe(1h) n/a",
        "1s: 1.23",
        "+193.5",
        "(17/20 seeds higher)",
        "OrderArrival",
        "not tripped",
    ):
        assert needle in text, needle
    other = format_run_report(dataclasses.replace(base, digest="b" * 64))
    assert "DIFFERS FROM" in other
