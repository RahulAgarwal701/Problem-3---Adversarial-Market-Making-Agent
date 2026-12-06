"""mm.signals.markout and mm.signals.toxicity"""

from __future__ import annotations

import math

import pytest

from mm.domain.errors import ClockRegressionError
from mm.domain.events import BookTop, PriceLevel, Trade
from mm.domain.orders import Fill
from mm.domain.state import Markout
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
from mm.signals.base import MarkoutTracker, ToxicityModel
from mm.signals.markout import FifoMarkoutTracker
from mm.signals.toxicity import CompositeToxicity, rebased_logistic

SEC = 1_000_000_000


def fill(ts: int, side: Side, px: int = 100, qty: int = 1, oid: int = 1) -> Fill:
    return Fill(
        Nanos(ts),
        OrderId(oid),
        AgentId("mm"),
        side,
        Tick(px),
        Qty(qty),
        Money(0),
        Liquidity.MAKER,
        FlowLabel.EXOGENOUS,
    )


# ---------------------------------------------------------------- markouts


def test_markouts_due_per_horizon_with_edge_and_sign() -> None:
    tracker: MarkoutTracker = FifoMarkoutTracker(horizons_ns=[SEC, 5 * SEC])
    tracker.on_fill(fill(0, Side.BID, px=99), fair_at_fill=100.0)  # bought 1 below fair
    tracker.on_fill(fill(SEC // 2, Side.ASK, px=101, oid=2), fair_at_fill=100.0)
    assert tracker.due(Nanos(SEC - 1), 100.0) == []
    first = tracker.due(Nanos(SEC), 97.0)
    assert [(m.order_id, m.horizon_ns) for m in first] == [(1, SEC)]
    m = first[0]
    assert (m.value_ticks, m.edge_ticks, m.net_ticks) == (-3.0, 1.0, -2.0)  # bought, price fell
    later = tracker.due(Nanos(10 * SEC), 104.0)
    # returned in fill order (then horizon), as the MarkoutTracker protocol specifies
    assert [(m.order_id, m.horizon_ns) for m in later] == [(1, 5 * SEC), (2, SEC), (2, 5 * SEC)]
    sell = later[1]
    assert (sell.value_ticks, sell.edge_ticks) == (-4.0, 1.0)  # sold, price rose: adverse
    assert isinstance(tracker, FifoMarkoutTracker)
    assert tracker.pending == 0


def test_markout_tracker_validation() -> None:
    with pytest.raises(ValueError, match="horizon"):
        FifoMarkoutTracker(horizons_ns=[])
    tracker = FifoMarkoutTracker(horizons_ns=[SEC])
    tracker.on_fill(fill(10, Side.BID), 100.0)
    with pytest.raises(ClockRegressionError):
        tracker.on_fill(fill(5, Side.BID), 100.0)


# ---------------------------------------------------------------- composite score


class StubFlow:
    def __init__(self, magnitude: float = 0.0, direction: float = 0.0) -> None:
        self.mag, self.dir = magnitude, direction
        self.books = self.trades = 0

    def on_trade(self, trade: Trade) -> None:
        self.trades += 1

    def on_book(self, book: BookTop) -> None:
        self.books += 1

    def magnitude(self) -> float:
        return self.mag

    def direction(self) -> float:
        return self.dir


PRIOR = 1.0  # markout prior in lots: one lot of "nothing happened" evidence


def model(
    vpin: StubFlow,
    ofi: StubFlow,
    *,
    w_m: float = 1.0,
    w_v: float = 1.0,
    w_o: float = 1.0,
    prior: float = PRIOR,
) -> CompositeToxicity:
    return CompositeToxicity(
        vpin=vpin,
        ofi=ofi,
        weight_markout=w_m,
        weight_vpin=w_v,
        weight_ofi=w_o,
        logistic_slope=4.0,
        logistic_midpoint=0.5,
        halflife_ns=30 * SEC,
        markout_prior_lots=prior,
    )


def markout(ts: int, side: Side, value: float, edge: float = 0.0, qty: int = 1) -> Markout:
    return Markout(OrderId(1), Nanos(ts), Nanos(SEC), value, side, Qty(qty), edge)


def test_rebased_logistic_anchors_and_monotonicity() -> None:
    assert rebased_logistic(0.0, 4.0, 0.5) == 0.0
    assert rebased_logistic(100.0, 4.0, 0.5) == pytest.approx(1.0)
    values = [rebased_logistic(z / 10, 4.0, 0.5) for z in range(0, 40)]
    assert values == sorted(values)
    assert rebased_logistic(-5.0, 4.0, 0.5) == 0.0  # clipped below


def test_quiet_market_scores_zero() -> None:
    tox: ToxicityModel = model(StubFlow(), StubFlow())
    score = tox.score()
    assert (score.level, score.bias) == (0.0, 0.0)


def test_forwards_book_and_trades_to_flow_signals() -> None:
    vpin, ofi = StubFlow(), StubFlow()
    tox = model(vpin, ofi)
    tox.on_book(BookTop(Nanos(0), PriceLevel(Tick(99), Qty(1)), None))
    tox.on_trade(Trade(Nanos(0), Tick(100), Qty(1), Side.BID), 100.0)
    tox.on_fill(fill(0, Side.BID), 100.0)  # no effect by design
    assert (vpin.books, vpin.trades, ofi.books, ofi.trades) == (1, 1, 1, 1)
    assert tox.score().level == 0.0


def test_level_rises_with_each_input() -> None:
    base = model(StubFlow(), StubFlow()).score().level
    assert model(StubFlow(0.6), StubFlow()).score().level > base
    assert model(StubFlow(), StubFlow(0.6, 0.6)).score().level > base
    losing = model(StubFlow(), StubFlow())
    losing.on_markout(markout(0, Side.BID, value=-3.0, edge=1.0))  # net -2 ticks/lot
    assert losing.mean_markout == pytest.approx(-2.0 / (1 + PRIOR))  # shrunk by the prior
    assert losing.score().level > base


def test_profitable_fills_are_not_toxic() -> None:
    """The adverse move the spread already pays for must not count: net markout >= 0."""
    tox = model(StubFlow(), StubFlow())
    tox.on_markout(markout(0, Side.BID, value=-1.0, edge=1.5))
    assert tox.raw() == 0.0
    assert tox.score().level == 0.0


def test_bias_points_at_the_side_being_picked_off() -> None:
    tox = model(StubFlow(), StubFlow(), w_v=0.0, w_o=0.0)
    tox.on_markout(markout(0, Side.ASK, value=-2.0, qty=3))  # our sells were followed by rises
    assert tox.evidence == pytest.approx(3 / (3 + PRIOR))
    assert tox.score().bias == pytest.approx(tox.evidence)  # buyers informed: our ask at risk
    flows = model(StubFlow(0.5, -0.5), StubFlow(0.5, -0.9), w_m=0.0)
    assert flows.score().bias == pytest.approx((-0.5 - 0.9) / 2)


def test_markout_memory_decays() -> None:
    tox = model(StubFlow(), StubFlow())
    tox.on_markout(markout(0, Side.BID, value=-4.0))
    tox.on_markout(markout(30 * SEC, Side.BID, value=0.0))  # one half-life later
    assert tox.mean_markout == pytest.approx(-4.0 * 0.5 / (1.5 + PRIOR))


def test_markout_evidence_fades_without_new_fills() -> None:
    """Regression: a ratio of equally-decaying sums never decays, so a pull (no fills, hence no
    markouts) used to freeze toxicity high forever. The clock now advances on every book update
    and the prior shrinks stale evidence to zero."""
    tox = model(StubFlow(), StubFlow(), w_v=0.0, w_o=0.0)
    tox.on_markout(markout(0, Side.ASK, value=-6.0, qty=4))
    hot = tox.score()
    assert hot.level > 0.9
    assert hot.bias > 0.5
    # The shrunk mean is c * mbar, so recovery time grows with log(loss): ~10 half-lives here.
    for k in range(1, 21):  # ten half-lives of book updates, no fills
        tox.on_book(BookTop(Nanos(SEC + k * 15 * SEC), PriceLevel(Tick(99), Qty(1)), None))
    cold = tox.score()
    assert tox.evidence < 0.01
    assert cold.level < 0.05
    assert abs(cold.bias) < 0.01


def test_trades_also_advance_the_clock() -> None:
    tox = model(StubFlow(), StubFlow())
    tox.on_markout(markout(0, Side.BID, value=-4.0))
    before = tox.evidence
    tox.on_trade(Trade(Nanos(SEC + 30 * SEC), Tick(100), Qty(1), Side.BID), 100.0)
    assert tox.evidence == pytest.approx(0.5 / (0.5 + PRIOR))
    assert tox.evidence < before


def test_late_markout_is_weighted_by_its_age() -> None:
    """A markout due at t=1s but delivered at t=31s counts as one half-life old."""
    tox = model(StubFlow(), StubFlow())
    tox.on_book(BookTop(Nanos(31 * SEC), PriceLevel(Tick(99), Qty(1)), None))
    tox.on_markout(markout(0, Side.BID, value=-4.0))  # nominal time fill_ts + 1s = 1s
    assert tox.mean_markout == pytest.approx(-4.0 * 0.5 / (0.5 + PRIOR))
    tox.on_book(BookTop(Nanos(SEC), PriceLevel(Tick(99), Qty(1)), None))  # earlier clock: no-op
    assert tox.mean_markout == pytest.approx(-4.0 * 0.5 / (0.5 + PRIOR))


def test_toxicity_validation() -> None:
    with pytest.raises(ValueError, match="weights"):
        model(StubFlow(), StubFlow(), w_m=-1.0)
    with pytest.raises(ValueError, match="slope"):
        CompositeToxicity(
            vpin=StubFlow(),
            ofi=StubFlow(),
            weight_markout=1,
            weight_vpin=1,
            weight_ofi=1,
            logistic_slope=0.0,
            logistic_midpoint=0.5,
            halflife_ns=SEC,
            markout_prior_lots=1.0,
        )
    with pytest.raises(ValueError, match="markout_prior_lots"):
        model(StubFlow(), StubFlow(), prior=0.0)
    zero = model(StubFlow(0.9, 0.9), StubFlow(), w_m=0.0, w_v=0.0, w_o=0.0)
    assert zero.score().bias == 0.0
    assert math.isfinite(zero.raw())
