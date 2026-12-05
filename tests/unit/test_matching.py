"""mm.book.matching.PriceTimeMatchingEngine: hand-written scenarios for every rule."""

from __future__ import annotations

import pytest

from mm.book.fees import PerLotFeeSchedule
from mm.book.matching import PriceTimeMatchingEngine, SelfTradePolicy
from mm.book.order_book import LimitOrderBook
from mm.domain.book_events import (
    BookEvent,
    CancelReason,
    Execution,
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
    RejectReason,
)
from mm.domain.errors import DomainValidationError
from mm.domain.events import PriceLevel
from mm.domain.orders import Order
from mm.domain.types import (
    AgentId,
    FlowLabel,
    Liquidity,
    Nanos,
    OrderId,
    OrderKind,
    Qty,
    Side,
    Tick,
)

MAKER_FEE, TAKER_FEE = -2, 3
T0 = Nanos(1)


def make_engine(
    policy: SelfTradePolicy = SelfTradePolicy.CANCEL_RESTING,
) -> PriceTimeMatchingEngine:
    return PriceTimeMatchingEngine(
        LimitOrderBook(), PerLotFeeSchedule(MAKER_FEE, TAKER_FEE), policy
    )


def order(
    oid: int,
    side: Side,
    px: int,
    qty: int,
    *,
    owner: str = "mm",
    kind: OrderKind = OrderKind.LIMIT,
    label: FlowLabel = FlowLabel.AGENT,
) -> Order:
    return Order(OrderId(oid), AgentId(owner), side, Tick(px), Qty(qty), kind, T0, label)


def executions(events: tuple[BookEvent, ...]) -> list[tuple[int, int, int, int]]:
    """(maker id, taker id, px, qty) per execution."""
    return [
        (e.maker_fill.order_id, e.taker_fill.order_id, e.px, e.qty)
        for e in events
        if isinstance(e, Execution)
    ]


@pytest.fixture
def engine() -> PriceTimeMatchingEngine:
    eng = make_engine()
    eng.submit(order(1, Side.ASK, 101, 5, owner="m1"), T0)
    eng.submit(order(2, Side.ASK, 101, 3, owner="m2"), T0)
    eng.submit(order(3, Side.ASK, 102, 4, owner="m3"), T0)
    eng.submit(order(4, Side.BID, 99, 6, owner="m1"), T0)
    return eng


def test_non_crossing_limit_rests(engine: PriceTimeMatchingEngine) -> None:
    events = engine.submit(order(10, Side.BID, 100, 2, owner="t"), T0)
    assert events == (OrderAccepted(T0, OrderId(10), AgentId("t"), Side.BID, Tick(100), Qty(2)),)
    assert engine.book.best_bid() == PriceLevel(Tick(100), Qty(2))


def test_trade_prints_at_resting_price_with_fees_and_labels(
    engine: PriceTimeMatchingEngine,
) -> None:
    events = engine.submit(order(10, Side.BID, 105, 2, owner="t", label=FlowLabel.INFORMED), T0)
    (execution,) = events
    assert isinstance(execution, Execution)
    assert execution.px == 101  # price improvement goes to the aggressor
    assert execution.maker_fill.fee == MAKER_FEE * 2
    assert execution.taker_fill.fee == TAKER_FEE * 2
    assert execution.maker_fill.liquidity is Liquidity.MAKER
    assert execution.maker_fill.counterparty_label is FlowLabel.INFORMED
    assert execution.taker_fill.counterparty_label is FlowLabel.AGENT


def test_partial_fill_keeps_maker_at_head(engine: PriceTimeMatchingEngine) -> None:
    engine.submit(order(10, Side.BID, 101, 2, owner="t", kind=OrderKind.IOC), T0)
    head = engine.book.get(OrderId(1))
    assert head is not None
    assert head.leaves == 3
    assert engine.book.queue_ahead(OrderId(1)) == 0
    assert engine.book.best_ask() == PriceLevel(Tick(101), Qty(6))


def test_fifo_within_level_then_walk_levels(engine: PriceTimeMatchingEngine) -> None:
    events = engine.submit(order(10, Side.BID, 102, 10, owner="t"), T0)
    assert executions(events) == [(1, 10, 101, 5), (2, 10, 101, 3), (3, 10, 102, 2)]
    assert engine.book.best_ask() == PriceLevel(Tick(102), Qty(2))
    assert engine.book.get(OrderId(10)) is None  # fully filled, nothing rests


def test_limit_stops_at_its_price_and_rests_remainder(engine: PriceTimeMatchingEngine) -> None:
    events = engine.submit(order(10, Side.BID, 101, 10, owner="t"), T0)
    assert executions(events) == [(1, 10, 101, 5), (2, 10, 101, 3)]
    assert events[-1] == OrderAccepted(T0, OrderId(10), AgentId("t"), Side.BID, Tick(101), Qty(2))
    assert engine.book.best_bid() == PriceLevel(Tick(101), Qty(2))
    assert engine.book.best_ask() == PriceLevel(Tick(102), Qty(4))


def test_sell_side_aggressor(engine: PriceTimeMatchingEngine) -> None:
    events = engine.submit(order(10, Side.ASK, 90, 4, owner="t", kind=OrderKind.IOC), T0)
    assert executions(events) == [(4, 10, 99, 4)]


def test_ioc_remainder_is_cancelled_never_rests(engine: PriceTimeMatchingEngine) -> None:
    events = engine.submit(order(10, Side.BID, 101, 10, owner="t", kind=OrderKind.IOC), T0)
    assert events[-1] == OrderCancelled(
        T0, OrderId(10), AgentId("t"), Side.BID, Tick(101), Qty(2), CancelReason.IOC_EXPIRED
    )
    assert engine.book.best_bid() == PriceLevel(Tick(99), Qty(6))


def test_non_marketable_ioc_cancels_everything(engine: PriceTimeMatchingEngine) -> None:
    events = engine.submit(order(10, Side.BID, 100, 3, owner="t", kind=OrderKind.IOC), T0)
    assert events == (
        OrderCancelled(
            T0, OrderId(10), AgentId("t"), Side.BID, Tick(100), Qty(3), CancelReason.IOC_EXPIRED
        ),
    )


@pytest.mark.parametrize("px", [101, 102])
def test_post_only_rejected_if_it_would_cross_or_lock(
    engine: PriceTimeMatchingEngine, px: int
) -> None:
    events = engine.submit(order(10, Side.BID, px, 1, owner="t", kind=OrderKind.POST_ONLY), T0)
    assert events == (OrderRejected(T0, OrderId(10), RejectReason.POST_ONLY_WOULD_CROSS),)
    assert engine.book.get(OrderId(10)) is None


def test_post_only_rests_when_passive(engine: PriceTimeMatchingEngine) -> None:
    events = engine.submit(order(10, Side.BID, 100, 1, owner="t", kind=OrderKind.POST_ONLY), T0)
    assert isinstance(events[0], OrderAccepted)


def test_order_ids_are_single_use(engine: PriceTimeMatchingEngine) -> None:
    engine.submit(order(10, Side.BID, 105, 5, owner="t", kind=OrderKind.IOC), T0)  # fully filled
    assert engine.submit(order(10, Side.BID, 98, 1, owner="t"), T0) == (
        OrderRejected(T0, OrderId(10), RejectReason.DUPLICATE_ORDER_ID),
    )
    assert engine.submit(order(1, Side.BID, 98, 1, owner="t"), T0) == (
        OrderRejected(T0, OrderId(1), RejectReason.DUPLICATE_ORDER_ID),
    )


def test_cancel_known_and_unknown(engine: PriceTimeMatchingEngine) -> None:
    assert engine.cancel(OrderId(2), T0) == (
        OrderCancelled(
            T0, OrderId(2), AgentId("m2"), Side.ASK, Tick(101), Qty(3), CancelReason.USER
        ),
    )
    assert engine.cancel(OrderId(2), T0) == (
        OrderRejected(T0, OrderId(2), RejectReason.UNKNOWN_ORDER),
    )


def test_cancel_after_full_fill_is_rejected(engine: PriceTimeMatchingEngine) -> None:
    engine.submit(order(10, Side.BID, 101, 5, owner="t", kind=OrderKind.IOC), T0)
    assert engine.cancel(OrderId(1), T0) == (
        OrderRejected(T0, OrderId(1), RejectReason.UNKNOWN_ORDER),
    )


def test_modify_size_down_keeps_priority(engine: PriceTimeMatchingEngine) -> None:
    events = engine.modify(OrderId(1), Tick(101), Qty(2), T0)
    assert events == (
        OrderModified(
            T0,
            OrderId(1),
            AgentId("m1"),
            Side.ASK,
            Tick(101),
            Qty(5),
            Tick(101),
            Qty(2),
            priority_kept=True,
        ),
    )
    assert engine.book.queue_ahead(OrderId(1)) == 0
    assert engine.book.best_ask() == PriceLevel(Tick(101), Qty(5))


def test_modify_same_values_is_a_priority_kept_no_op(engine: PriceTimeMatchingEngine) -> None:
    (event,) = engine.modify(OrderId(1), Tick(101), Qty(5), T0)
    assert isinstance(event, OrderModified)
    assert event.priority_kept
    assert engine.book.queue_ahead(OrderId(1)) == 0


def test_modify_size_up_loses_priority(engine: PriceTimeMatchingEngine) -> None:
    events = engine.modify(OrderId(1), Tick(101), Qty(6), T0)
    assert isinstance(events[0], OrderModified)
    assert not events[0].priority_kept
    assert isinstance(events[1], OrderAccepted)
    assert engine.book.queue_ahead(OrderId(1)) == 3  # now behind order 2


def test_modify_price_moves_order(engine: PriceTimeMatchingEngine) -> None:
    engine.modify(OrderId(2), Tick(103), Qty(3), T0)
    assert engine.book.best_ask() == PriceLevel(Tick(101), Qty(5))
    assert engine.book.depth(Side.ASK, 3)[-1] == PriceLevel(Tick(103), Qty(3))


def test_modify_into_cross_executes(engine: PriceTimeMatchingEngine) -> None:
    events = engine.modify(OrderId(4), Tick(101), Qty(7), T0)  # bid 99 -> 101 crosses asks
    assert isinstance(events[0], OrderModified)
    assert executions(events) == [(2, 4, 101, 3)]  # own (m1) order 1 removed by STP first
    cancelled = [e for e in events if isinstance(e, OrderCancelled)]
    assert cancelled[0].order_id == 1
    assert cancelled[0].reason is CancelReason.SELF_TRADE
    assert events[-1] == OrderAccepted(T0, OrderId(4), AgentId("m1"), Side.BID, Tick(101), Qty(4))


def test_modify_post_only_into_cross_rejected_and_unchanged() -> None:
    eng = make_engine()
    eng.submit(order(1, Side.ASK, 101, 5, owner="m"), T0)
    eng.submit(order(2, Side.BID, 99, 5, owner="t", kind=OrderKind.POST_ONLY), T0)
    assert eng.modify(OrderId(2), Tick(101), Qty(5), T0) == (
        OrderRejected(T0, OrderId(2), RejectReason.POST_ONLY_WOULD_CROSS),
    )
    resting = eng.book.get(OrderId(2))
    assert resting is not None
    assert (resting.px, resting.leaves) == (99, 5)


def test_modify_unknown_rejected(engine: PriceTimeMatchingEngine) -> None:
    assert engine.modify(OrderId(999), Tick(100), Qty(1), T0) == (
        OrderRejected(T0, OrderId(999), RejectReason.UNKNOWN_ORDER),
    )


def test_self_trade_cancel_resting_then_continue() -> None:
    eng = make_engine(SelfTradePolicy.CANCEL_RESTING)
    eng.submit(order(1, Side.ASK, 101, 2, owner="me"), T0)
    eng.submit(order(2, Side.ASK, 101, 2, owner="other"), T0)
    events = eng.submit(order(3, Side.BID, 101, 3, owner="me"), T0)
    assert isinstance(events[0], OrderCancelled)
    assert events[0].order_id == 1
    assert events[0].reason is CancelReason.SELF_TRADE
    assert executions(events) == [(2, 3, 101, 2)]
    assert events[-1] == OrderAccepted(T0, OrderId(3), AgentId("me"), Side.BID, Tick(101), Qty(1))


def test_self_trade_cancel_aggressor_keeps_resting() -> None:
    eng = make_engine(SelfTradePolicy.CANCEL_AGGRESSOR)
    eng.submit(order(1, Side.ASK, 100, 1, owner="other"), T0)
    eng.submit(order(2, Side.ASK, 101, 2, owner="me"), T0)
    events = eng.submit(order(3, Side.BID, 101, 3, owner="me"), T0)
    assert executions(events) == [(1, 3, 100, 1)]
    assert events[-1] == OrderCancelled(
        T0, OrderId(3), AgentId("me"), Side.BID, Tick(101), Qty(2), CancelReason.SELF_TRADE
    )
    assert eng.book.get(OrderId(2)) is not None


@pytest.mark.parametrize(
    "call",
    [
        lambda e: e.submit(order(10, Side.BID, 100, 1), Nanos(-1)),
        lambda e: e.cancel(OrderId(1), Nanos(-1)),
        lambda e: e.modify(OrderId(1), Tick(0), Qty(1), T0),
        lambda e: e.modify(OrderId(1), Tick(100), Qty(0), T0),
    ],
)
def test_programming_errors_raise(engine: PriceTimeMatchingEngine, call: object) -> None:
    with pytest.raises(DomainValidationError, match=">= "):
        call(engine)  # type: ignore[operator]


def test_book_never_crossed_after_aggressive_sequence(engine: PriceTimeMatchingEngine) -> None:
    engine.submit(order(10, Side.BID, 102, 20, owner="t"), T0)
    bid, ask = engine.book.best_bid(), engine.book.best_ask()
    assert bid is not None
    assert ask is None or bid.px < ask.px
