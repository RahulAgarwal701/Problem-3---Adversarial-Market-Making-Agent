"""mm.risk: ledger worst-case accounting, each rule at its boundary, kill switch, manager."""

from __future__ import annotations

import pytest

from mm.domain.book_events import (
    CancelReason,
    OrderAccepted,
    OrderCancelled,
    OrderModified,
    OrderRejected,
    RejectReason,
)
from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import Fill, Order
from mm.domain.types import (
    NANOS_PER_SECOND,
    AgentId,
    FlowLabel,
    Liquidity,
    Money,
    Nanos,
    OrderId,
    OrderKind,
    Qty,
    Side,
    Tick,
)
from mm.risk.base import Approve, Deny, OrderRequest
from mm.risk.gate import RiskManager
from mm.risk.kill_switch import DrawdownKillSwitch
from mm.risk.ledger import ExposureLedger
from mm.risk.limits import NotionalLimit, OrderSizeLimit, PositionLimit, PriceBand
from mm.risk.pretrade import OrderRateLimit, SelfCrossPrevention, StaleDataGuard

ME = AgentId("me")
CS = 10  # cash scale (even)
SEC = NANOS_PER_SECOND


def order(oid: int, side: Side, px: int, qty: int, kind: OrderKind = OrderKind.LIMIT) -> Order:
    return Order(OrderId(oid), ME, side, Tick(px), Qty(qty), kind, Nanos(0), FlowLabel.AGENT)


def fill(oid: int, side: Side, px: int, qty: int, *, fee: int = 0, ts: int = 0) -> Fill:
    return Fill(
        Nanos(ts),
        OrderId(oid),
        ME,
        side,
        Tick(px),
        Qty(qty),
        Money(fee),
        Liquidity.MAKER,
        FlowLabel.NOISE,
    )


def modified(oid: int, side: Side, old: tuple[int, int], new: tuple[int, int]) -> OrderModified:
    return OrderModified(
        Nanos(0),
        OrderId(oid),
        ME,
        side,
        Tick(old[0]),
        Qty(old[1]),
        Tick(new[0]),
        Qty(new[1]),
        priority_kept=False,
    )


def accepted(oid: int, side: Side, px: int, qty: int) -> OrderAccepted:
    return OrderAccepted(Nanos(0), OrderId(oid), ME, side, Tick(px), Qty(qty))


def cancelled(oid: int, side: Side) -> OrderCancelled:
    return OrderCancelled(Nanos(0), OrderId(oid), ME, side, Tick(1), Qty(1), CancelReason.USER)


def rejected(oid: int, reason: RejectReason) -> OrderRejected:
    return OrderRejected(Nanos(0), OrderId(oid), reason)


def book(ts: int, bid: int | None, ask: int | None) -> BookTop:
    return BookTop(
        Nanos(ts),
        PriceLevel(Tick(bid), Qty(5)) if bid else None,
        PriceLevel(Tick(ask), Qty(5)) if ask else None,
    )


def req(side: Side, px: int, qty: int, oid: int = 99) -> OrderRequest:
    return OrderRequest(OrderId(oid), side, Tick(px), Qty(qty), is_modify=False)


# ---------------------------------------------------------------------- ledger


def test_worst_case_counts_every_unacknowledged_version() -> None:
    led = ExposureLedger(cash_scale=CS)
    led.record_new(order(1, Side.BID, 100, 3), Nanos(0))
    led.record_modify(OrderId(1), Tick(101), Qty(2), Nanos(1))
    led.record_modify(OrderId(1), Tick(102), Qty(4), Nanos(2))
    assert led.worst_qty(Side.BID) == 3 + 2 + 4  # modify sets absolute leaves: all may fill
    assert led.possible_prices(Side.BID) == {100, 101, 102}
    assert led.worst_qty(Side.ASK) == 0
    led.on_report(accepted(1, Side.BID, 100, 3))
    led.on_report(fill(1, Side.BID, 100, 1))  # hits the version live at the venue
    assert led.worst_qty(Side.BID) == 2 + 2 + 4
    led.on_report(modified(1, Side.BID, (100, 2), (101, 2)))
    assert led.worst_qty(Side.BID) == 2 + 4
    assert led.possible_prices(Side.BID) == {101, 102}
    led.on_report(modified(1, Side.BID, (101, 2), (102, 4)))
    assert led.worst_qty(Side.BID) == 4
    assert led.position == 1


def test_rejected_submit_removes_and_rejected_modify_drops_only_that_version() -> None:
    led = ExposureLedger(cash_scale=CS)
    led.record_new(order(1, Side.ASK, 105, 2, OrderKind.POST_ONLY), Nanos(0))
    led.on_report(rejected(1, RejectReason.POST_ONLY_WOULD_CROSS))
    assert not led.is_known(OrderId(1))

    led.record_new(order(2, Side.ASK, 105, 2, OrderKind.POST_ONLY), Nanos(0))
    led.on_report(accepted(2, Side.ASK, 105, 2))
    led.record_modify(OrderId(2), Tick(103), Qty(3), Nanos(1))
    led.record_modify(OrderId(2), Tick(104), Qty(1), Nanos(2))
    led.on_report(rejected(2, RejectReason.POST_ONLY_WOULD_CROSS))  # first modify refused
    assert led.possible_prices(Side.ASK) == {105, 104}  # still rests at 105
    assert led.worst_qty(Side.ASK) == 2 + 1
    led.on_report(rejected(2, RejectReason.UNKNOWN_ORDER))  # gone at the venue
    assert led.tracked_orders() == 0


def test_cancel_fill_out_and_accept_bookkeeping() -> None:
    led = ExposureLedger(cash_scale=CS)
    led.record_new(order(1, Side.BID, 100, 2), Nanos(0))
    led.record_cancel(OrderId(1))
    assert not led.is_open(OrderId(1))
    assert led.is_known(OrderId(1))
    assert led.open_orders() == ()
    led.on_report(cancelled(1, Side.BID))
    assert not led.is_known(OrderId(1))

    led.record_new(order(2, Side.BID, 100, 2), Nanos(0))
    led.on_report(fill(2, Side.BID, 100, 2))  # fills out: nothing can rest any more
    assert led.tracked_orders() == 0

    led.record_new(order(3, Side.BID, 100, 2), Nanos(0))
    led.on_report(fill(3, Side.BID, 100, 5))  # impossible: larger than the version
    assert led.accounting_anomalies == 1
    led.on_report(accepted(42, Side.BID, 1, 1))  # unknown ids are ignored
    led.on_report(cancelled(42, Side.BID))


def test_fully_filled_order_with_pending_modify_waits_for_the_reject() -> None:
    led = ExposureLedger(cash_scale=CS)
    led.record_new(order(1, Side.BID, 100, 2), Nanos(0))
    led.record_modify(OrderId(1), Tick(99), Qty(2), Nanos(1))
    led.on_report(fill(1, Side.BID, 100, 2))  # old version filled before the modify arrived
    assert led.worst_qty(Side.BID) == 2  # the modify might still have applied
    led.on_report(rejected(1, RejectReason.UNKNOWN_ORDER))
    assert led.tracked_orders() == 0


def test_cash_equity_and_notional_are_exact_integers() -> None:
    led = ExposureLedger(cash_scale=CS)
    led.record_new(order(1, Side.BID, 100, 3), Nanos(0))
    led.on_report(fill(1, Side.BID, 100, 3, fee=-2))  # rebate
    assert led.cash == -100 * 3 * CS + 2
    assert led.equity() == led.cash + 3 * 200 * CS // 2  # no book yet: last fill price
    led.on_book(book(5, 101, 104))
    assert led.mark_x2 == 205
    assert led.equity() == led.cash + 3 * 205 * CS // 2
    led.record_new(order(2, Side.BID, 99, 2), Nanos(0))
    assert led.notional_money(Side.BID) == 3 * 205 * CS // 2 + 99 * 2 * CS
    assert led.notional_money(Side.ASK) == 0  # long position adds nothing to the ask side
    led.on_book(book(6, 101, None))  # one-sided: mark kept, staleness clock moves
    assert (led.mark_x2, led.last_book_ts) == (205, 6)


def test_rate_window_is_a_sliding_second() -> None:
    led = ExposureLedger(cash_scale=CS)
    led.record_new(order(1, Side.BID, 100, 1), Nanos(0))
    led.record_new(order(2, Side.BID, 100, 1), Nanos(SEC // 2))
    assert led.ops_in_window(Nanos(SEC - 1)) == 2
    assert led.ops_in_window(Nanos(SEC)) == 1  # the op at t=0 leaves the window
    assert led.ops_in_window(Nanos(SEC + SEC // 2)) == 0


def test_ledger_validation() -> None:
    with pytest.raises(ValueError, match="even"):
        ExposureLedger(cash_scale=3)
    led = ExposureLedger(cash_scale=CS)
    led.record_new(order(1, Side.BID, 100, 1), Nanos(0))
    with pytest.raises(ValueError, match="already"):
        led.record_new(order(1, Side.BID, 100, 1), Nanos(0))


# ---------------------------------------------------------------------- rules


@pytest.fixture
def led() -> ExposureLedger:
    ledger = ExposureLedger(cash_scale=CS)
    ledger.on_book(book(0, 100, 102))
    return ledger


def test_order_size_boundary(led: ExposureLedger) -> None:
    rule = OrderSizeLimit(max_order_qty=3)
    assert rule.check(req(Side.BID, 100, 3), led, Nanos(0)) is None
    assert isinstance(rule.check(req(Side.BID, 100, 4), led, Nanos(0)), Deny)


def test_position_limit_counts_position_and_worst_case(led: ExposureLedger) -> None:
    rule = PositionLimit(max_position=5)
    led.record_new(order(1, Side.BID, 100, 2), Nanos(0))
    led.on_report(fill(1, Side.BID, 100, 1))  # long 1, one lot still working
    assert rule.check(req(Side.BID, 100, 3), led, Nanos(0)) is None  # 1 + 1 + 3 = 5
    assert isinstance(rule.check(req(Side.BID, 100, 4), led, Nanos(0)), Deny)
    assert rule.check(req(Side.ASK, 102, 6), led, Nanos(0)) is None  # -1 + 0 + 6 = 5
    assert isinstance(rule.check(req(Side.ASK, 102, 7), led, Nanos(0)), Deny)


def test_notional_limit_boundary(led: ExposureLedger) -> None:
    rule = NotionalLimit(max_notional_money=100 * 3 * CS)
    assert rule.check(req(Side.BID, 100, 3), led, Nanos(0)) is None
    assert isinstance(rule.check(req(Side.BID, 101, 3), led, Nanos(0)), Deny)


def test_price_band_limits_aggressiveness_only(led: ExposureLedger) -> None:
    rule = PriceBand(band_ticks=3)  # mid 101
    assert rule.check(req(Side.BID, 104, 1), led, Nanos(0)) is None  # 3 above: allowed
    assert isinstance(rule.check(req(Side.BID, 105, 1), led, Nanos(0)), Deny)  # fat finger
    assert rule.check(req(Side.ASK, 98, 1), led, Nanos(0)) is None
    assert isinstance(rule.check(req(Side.ASK, 97, 1), led, Nanos(0)), Deny)
    assert rule.check(req(Side.BID, 50, 1), led, Nanos(0)) is None  # deep passive: harmless
    assert rule.check(req(Side.ASK, 150, 1), led, Nanos(0)) is None
    led.on_book(book(1, 100, 103))  # mid 101.5: a bid at 105 is 3.5 through
    assert isinstance(rule.check(req(Side.BID, 105, 1), led, Nanos(0)), Deny)
    no_book = ExposureLedger(cash_scale=CS)
    assert isinstance(rule.check(req(Side.BID, 98, 1), no_book, Nanos(0)), Deny)


def test_stale_data_boundary(led: ExposureLedger) -> None:
    rule = StaleDataGuard(stale_ns=10)
    assert rule.check(req(Side.BID, 100, 1), led, Nanos(10)) is None
    assert isinstance(rule.check(req(Side.BID, 100, 1), led, Nanos(11)), Deny)
    no_book = ExposureLedger(cash_scale=CS)
    assert isinstance(rule.check(req(Side.BID, 100, 1), no_book, Nanos(0)), Deny)


def test_self_cross_includes_unacknowledged_prices(led: ExposureLedger) -> None:
    rule = SelfCrossPrevention()
    led.record_new(order(1, Side.ASK, 105, 1), Nanos(0))
    led.record_modify(OrderId(1), Tick(103), Qty(1), Nanos(1))  # may rest at 105 or 103
    assert rule.check(req(Side.BID, 102, 1), led, Nanos(0)) is None
    assert isinstance(rule.check(req(Side.BID, 103, 1), led, Nanos(0)), Deny)  # locks
    led.record_new(order(2, Side.BID, 100, 1), Nanos(0))
    assert isinstance(rule.check(req(Side.ASK, 100, 1), led, Nanos(0)), Deny)
    assert rule.check(req(Side.ASK, 101, 1), led, Nanos(0)) is None


def test_rate_limit_boundary(led: ExposureLedger) -> None:
    rule = OrderRateLimit(max_per_s=2)
    led.record_new(order(1, Side.BID, 100, 1), Nanos(0))
    assert rule.check(req(Side.BID, 100, 1), led, Nanos(1)) is None
    led.record_new(order(2, Side.BID, 100, 1), Nanos(1))
    assert isinstance(rule.check(req(Side.BID, 100, 1), led, Nanos(2)), Deny)
    assert rule.check(req(Side.BID, 100, 1), led, Nanos(SEC)) is None  # first op expired


@pytest.mark.parametrize(
    ("factory", "kwarg"),
    [
        (OrderSizeLimit, "max_order_qty"),
        (PositionLimit, "max_position"),
        (NotionalLimit, "max_notional_money"),
        (PriceBand, "band_ticks"),
        (StaleDataGuard, "stale_ns"),
        (OrderRateLimit, "max_per_s"),
        (DrawdownKillSwitch, "max_drawdown_money"),
    ],
)
def test_limits_must_be_positive(factory: type, kwarg: str) -> None:
    with pytest.raises(Exception, match=kwarg):
        factory(**{kwarg: 0})


# ---------------------------------------------------------------------- kill switch


def is_tripped(kill: DrawdownKillSwitch) -> bool:
    return kill.tripped  # a call, so mypy does not carry narrowing across ``update``


def test_kill_switch_trips_at_the_limit_from_the_peak_and_is_absorbing() -> None:
    kill = DrawdownKillSwitch(max_drawdown_money=100)
    kill.update(Money(50), Nanos(1))
    kill.update(Money(-49), Nanos(2))  # drawdown 99 from the peak of 50
    assert not is_tripped(kill)
    kill.update(Money(-50), Nanos(3))  # drawdown 100
    assert is_tripped(kill)
    assert kill.tripped_at == 3
    assert kill.reason is not None
    assert "100" in kill.reason
    kill.update(Money(1_000), Nanos(4))  # recovery does not reset it
    kill.trip("later reason", Nanos(5))
    assert (kill.tripped, kill.tripped_at) == (True, 3)
    assert kill.peak == 1_000


# ---------------------------------------------------------------------- manager


def manager(*, max_position: int = 5, max_drawdown: int = 10**9) -> RiskManager:
    led = ExposureLedger(cash_scale=CS)
    return RiskManager(
        led,
        [StaleDataGuard(stale_ns=SEC), PositionLimit(max_position=max_position)],
        DrawdownKillSwitch(max_drawdown_money=max_drawdown),
    )


def test_manager_approves_records_and_counts() -> None:
    risk = manager()
    risk.on_book(book(0, 100, 102))
    assert risk.check_new(order(1, Side.BID, 100, 5), Nanos(1)) == Approve()
    assert risk.is_open(OrderId(1))
    assert risk.ledger.worst_qty(Side.BID) == 5
    denied = risk.check_new(order(2, Side.BID, 100, 1), Nanos(1))
    assert isinstance(denied, Deny)
    assert denied.rule == "position"
    assert risk.check_new(order(1, Side.BID, 100, 1), Nanos(1)) == Deny(
        "duplicate_id", "order 1 already sent"
    )
    assert isinstance(risk.check_modify(OrderId(7), Tick(100), Qty(1), Nanos(1)), Deny)
    risk.on_cancel_sent(OrderId(1))
    assert risk.check_modify(OrderId(1), Tick(100), Qty(1), Nanos(1)).rule == "not_open"  # type: ignore[union-attr]
    assert risk.open_orders() == ()
    assert risk.denials == {"position": 1, "duplicate_id": 1, "not_open": 2}
    assert risk.approvals == 1


def test_manager_modify_reserves_the_extra_version() -> None:
    risk = manager(max_position=5)
    risk.on_book(book(0, 100, 102))
    assert risk.check_new(order(1, Side.BID, 100, 3), Nanos(1)) == Approve()
    assert isinstance(risk.check_modify(OrderId(1), Tick(99), Qty(3), Nanos(1)), Deny)
    assert risk.check_modify(OrderId(1), Tick(99), Qty(2), Nanos(1)) == Approve()
    assert risk.ledger.worst_qty(Side.BID) == 5


def test_kill_switch_denies_everything_and_is_checked_first() -> None:
    risk = manager(max_drawdown=10 * CS)
    risk.on_book(book(0, 100, 102))
    assert risk.check_new(order(1, Side.BID, 102, 2), Nanos(1)) == Approve()
    risk.on_report(fill(1, Side.BID, 102, 2, ts=2))  # bought at the ask
    risk.on_book(book(3, 96, 98))  # mid 97: loss 2 * 5 = 10 ticks*lots
    assert risk.tripped
    assert risk.kill_switch.tripped_at == 3
    denial = risk.check_new(order(2, Side.ASK, 98, 1), Nanos(4))  # even risk-reducing new risk
    assert isinstance(denial, Deny)
    assert denial.rule == "kill_switch"


def test_reserved_and_duplicate_rule_names_are_rejected() -> None:
    led = ExposureLedger(cash_scale=CS)
    kill = DrawdownKillSwitch(max_drawdown_money=1)
    with pytest.raises(ValueError, match="unique"):
        RiskManager(led, [SelfCrossPrevention(), SelfCrossPrevention()], kill)

    class Impostor:
        name = "kill_switch"

        def check(self, request: OrderRequest, view: object, now: Nanos) -> None:
            del request, view, now

    with pytest.raises(ValueError, match="reserved"):
        RiskManager(led, [Impostor()], kill)
