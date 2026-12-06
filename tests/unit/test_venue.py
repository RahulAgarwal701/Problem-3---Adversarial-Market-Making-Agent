"""mm.sim.venue.SimulatedExchange"""

from __future__ import annotations

import pytest

from mm.book.fees import PerLotFeeSchedule
from mm.book.matching import PriceTimeMatchingEngine, SelfTradePolicy
from mm.book.order_book import LimitOrderBook
from mm.domain.book_events import OrderAccepted, OrderCancelled, OrderRejected, RejectReason
from mm.domain.orders import Fill, Order
from mm.domain.types import AgentId, FlowLabel, Nanos, OrderId, OrderKind, Qty, Side, Tick
from mm.sim.base import Cancel, Modify, Submit
from mm.sim.venue import SimulatedExchange, SimulationError

MAKER, TAKER = AgentId("maker"), AgentId("taker")
T = Nanos(5)


def order(
    oid: int,
    owner: AgentId,
    side: Side,
    px: int,
    qty: int,
    *,
    kind: OrderKind = OrderKind.LIMIT,
    label: FlowLabel = FlowLabel.NOISE,
) -> Order:
    return Order(OrderId(oid), owner, side, Tick(px), Qty(qty), kind, T, label)


@pytest.fixture
def exchange() -> SimulatedExchange:
    engine = PriceTimeMatchingEngine(
        LimitOrderBook(), PerLotFeeSchedule(-2, 3), SelfTradePolicy.CANCEL_RESTING
    )
    return SimulatedExchange(engine, depth_levels=3)


def test_resting_order_publishes_top_and_reports_to_owner(exchange: SimulatedExchange) -> None:
    outcome = exchange.apply(MAKER, Submit(order(1, MAKER, Side.ASK, 101, 5)), T)
    assert outcome.update is not None
    assert outcome.update.book.ask is not None
    assert outcome.update.book.ask.px == 101
    assert outcome.update.trades == ()
    assert [(who, type(r)) for who, r in outcome.reports] == [(MAKER, OrderAccepted)]


def test_trade_reports_both_sides_with_masked_labels(exchange: SimulatedExchange) -> None:
    exchange.apply(MAKER, Submit(order(1, MAKER, Side.ASK, 101, 5, label=FlowLabel.EXOGENOUS)), T)
    outcome = exchange.apply(
        TAKER,
        Submit(order(2, TAKER, Side.BID, 101, 2, kind=OrderKind.IOC, label=FlowLabel.INFORMED)),
        T,
    )
    fills = {who: r for who, r in outcome.reports if isinstance(r, Fill)}
    assert set(fills) == {MAKER, TAKER}
    assert all(f.counterparty_label is FlowLabel.EXOGENOUS for f in fills.values())
    # observers still get the truth
    (execution,) = outcome.events
    assert execution.maker_fill.counterparty_label is FlowLabel.INFORMED  # type: ignore[union-attr]
    assert outcome.update is not None
    assert [(t.px, t.qty, t.aggressor) for t in outcome.update.trades] == [(101, 2, Side.BID)]


def test_no_update_when_nothing_public_changes(exchange: SimulatedExchange) -> None:
    exchange.apply(MAKER, Submit(order(1, MAKER, Side.ASK, 101, 5)), T)
    deeper = exchange.apply(MAKER, Submit(order(2, MAKER, Side.ASK, 103, 5)), T)
    assert deeper.update is None  # top unchanged
    rejected = exchange.apply(MAKER, Cancel(OrderId(99)), T)
    assert rejected.update is None
    assert rejected.reports == ((MAKER, OrderRejected(T, OrderId(99), RejectReason.UNKNOWN_ORDER)),)


def test_cannot_touch_another_owners_order(exchange: SimulatedExchange) -> None:
    exchange.apply(MAKER, Submit(order(1, MAKER, Side.ASK, 101, 5)), T)
    for action in (Cancel(OrderId(1)), Modify(OrderId(1), Tick(102), Qty(5))):
        outcome = exchange.apply(TAKER, action, T)
        assert outcome.reports == (
            (TAKER, OrderRejected(T, OrderId(1), RejectReason.UNKNOWN_ORDER)),
        )
    own = exchange.apply(MAKER, Cancel(OrderId(1)), T)
    assert isinstance(own.reports[0][1], OrderCancelled)


def test_submitting_under_another_name_is_a_bug(exchange: SimulatedExchange) -> None:
    with pytest.raises(SimulationError, match="owned by"):
        exchange.apply(TAKER, Submit(order(1, MAKER, Side.ASK, 101, 5)), T)
