"""mm.sim.risk_gate.RiskGatedParticipant, and the adapter's post-only-reject cancel."""

from __future__ import annotations

from collections.abc import Sequence

from mm.domain.book_events import OrderRejected, RejectReason
from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import Fill, Order, Quote, ReplaceQuote
from mm.domain.types import (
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
from mm.risk.base import Approve, Decision, Deny
from mm.risk.gate import RiskManager
from mm.risk.kill_switch import DrawdownKillSwitch
from mm.risk.ledger import ExposureLedger
from mm.risk.limits import OrderSizeLimit, PositionLimit
from mm.sim.base import (
    Action,
    Cancel,
    ExecReport,
    MarketUpdate,
    Modify,
    OrderAction,
    Submit,
    Wakeup,
)
from mm.sim.risk_gate import REJECT_TAG, RiskGatedParticipant
from tests.unit.test_agent_and_adapter import adapter, lv

ME = AgentId("me")


def order(oid: int, side: Side, px: int, qty: int) -> Order:
    return Order(
        OrderId(oid), ME, side, Tick(px), Qty(qty), OrderKind.LIMIT, Nanos(0), FlowLabel.AGENT
    )


def md(ts: int, bid: int, ask: int) -> MarketUpdate:
    top = BookTop(Nanos(ts), PriceLevel(Tick(bid), Qty(5)), PriceLevel(Tick(ask), Qty(5)))
    return MarketUpdate(Nanos(ts), top, ())


class Scripted:
    """Inner participant that replays scripted actions and records every report."""

    def __init__(self, script: list[list[Action]], *, with_wakeup: bool = False) -> None:
        self.script = script
        self.reports: list[ExecReport] = []
        self.wakeups: list[str] = []
        if with_wakeup:
            self.on_wakeup = self._on_wakeup

    @property
    def agent_id(self) -> AgentId:
        return ME

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return ()

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        return self.script.pop(0) if self.script else ()

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        self.reports.append(report)
        return ()

    def _on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        self.wakeups.append(tag)
        return ()


class Audit:
    def __init__(self) -> None:
        self.log: list[tuple[OrderAction, Decision]] = []

    def on_decision(self, now: Nanos, action: OrderAction, decision: Decision) -> None:
        self.log.append((action, decision))


def risk(max_position: int = 3, max_drawdown: int = 10**9) -> RiskManager:
    return RiskManager(
        ExposureLedger(cash_scale=10),
        [OrderSizeLimit(max_order_qty=3), PositionLimit(max_position=max_position)],
        DrawdownKillSwitch(max_drawdown_money=max_drawdown),
    )


def test_approved_operations_pass_and_denied_submit_never_leaves() -> None:
    big = Submit(order(2, Side.BID, 99, 9))
    ok = Submit(order(1, Side.BID, 99, 2))
    inner = Scripted([[ok, big, Cancel(OrderId(5))]])
    audit = Audit()
    gate = RiskGatedParticipant(inner, risk(), audit=audit)
    out = list(gate.on_market_data(Nanos(10), md(10, 99, 101)))
    assert out == [ok, Cancel(OrderId(5)), Wakeup(Nanos(10), REJECT_TAG)]  # cancels always pass
    assert [type(d) for _, d in audit.log] == [Approve, Deny]
    assert inner.reports == []  # the reject is asynchronous, like a broker's
    assert gate.on_wakeup(Nanos(10), REJECT_TAG) == []
    assert inner.reports == [OrderRejected(Nanos(10), OrderId(2), RejectReason.RISK_LIMIT)]
    assert gate.on_wakeup(Nanos(11), REJECT_TAG) == []  # delivered exactly once


def test_denied_modify_becomes_a_cancel() -> None:
    inner = Scripted(
        [
            [Submit(order(1, Side.BID, 99, 2))],
            [Modify(OrderId(1), Tick(99), Qty(3))],  # 2 + 3 > 3 worst case
            [Modify(OrderId(1), Tick(98), Qty(1))],  # cancel already in flight: dropped
            [Modify(OrderId(77), Tick(98), Qty(1))],  # never ours: dropped, nothing sent
        ]
    )
    gate = RiskGatedParticipant(inner, risk())
    assert gate.on_market_data(Nanos(1), md(1, 99, 101)) == [Submit(order(1, Side.BID, 99, 2))]
    assert gate.on_market_data(Nanos(2), md(2, 99, 101)) == [Cancel(OrderId(1))]
    assert gate.on_market_data(Nanos(3), md(3, 99, 101)) == []
    assert gate.on_market_data(Nanos(4), md(4, 99, 101)) == []


def test_kill_switch_cancels_every_open_order_once() -> None:
    inner = Scripted(
        [[Submit(order(1, Side.BID, 101, 2)), Submit(order(2, Side.ASK, 105, 1))], [], []]
    )
    gate = RiskGatedParticipant(inner, risk(max_drawdown=40))
    gate.on_market_data(Nanos(1), md(1, 100, 101))
    fill = Fill(
        Nanos(2),
        OrderId(1),
        ME,
        Side.BID,
        Tick(101),
        Qty(2),
        Money(0),
        Liquidity.MAKER,
        FlowLabel.NOISE,
    )
    assert list(gate.on_exec_report(Nanos(2), fill)) == []
    out = list(gate.on_market_data(Nanos(3), md(3, 98, 100)))  # mid 99: loss 2*2 = 4 = 40 money
    assert out == [Cancel(OrderId(2))]  # order 1 filled out; order 2 must go
    assert gate.on_market_data(Nanos(4), md(4, 98, 100)) == []  # only once
    assert inner.reports == [fill]


def test_other_wakeups_reach_the_inner_participant_only_if_it_listens() -> None:
    listening = Scripted([], with_wakeup=True)
    RiskGatedParticipant(listening, risk()).on_wakeup(Nanos(1), "timer")
    assert listening.wakeups == ["timer"]
    deaf = Scripted([])
    assert RiskGatedParticipant(deaf, risk()).on_wakeup(Nanos(1), "timer") == ()


def test_gate_exposes_identity_and_parts() -> None:
    inner = Scripted([])
    manager = risk()
    gate = RiskGatedParticipant(inner, manager)
    assert gate.agent_id == ME
    assert gate.inner is inner
    assert gate.risk is manager
    assert gate.on_start(Nanos(0)) == []
    assert not hasattr(gate, "on_latent")  # never widens what the inner participant observes


def test_adapter_cancels_after_a_post_only_reject_of_an_order_it_holds() -> None:
    """Regression: a rejected modify leaves the order resting; the adapter used to forget it."""
    mm, _ = adapter([ReplaceQuote(Quote(lv(99, 2), lv(101, 2)))])
    actions = mm.on_market_data(Nanos(1), _update(1))
    bid = next(a for a in actions if isinstance(a, Submit) and a.order.side is Side.BID)
    out = mm.on_exec_report(
        Nanos(2), OrderRejected(Nanos(2), bid.order.id, RejectReason.POST_ONLY_WOULD_CROSS)
    )
    assert out == [Cancel(bid.order.id)]
    again = mm.on_exec_report(
        Nanos(3), OrderRejected(Nanos(3), bid.order.id, RejectReason.POST_ONLY_WOULD_CROSS)
    )
    assert again == ()  # no longer held: no cancel loop
    unknown = mm.on_exec_report(
        Nanos(4), OrderRejected(Nanos(4), OrderId(999), RejectReason.UNKNOWN_ORDER)
    )
    assert unknown == ()


def _update(ts: int) -> MarketUpdate:
    top = BookTop(Nanos(ts), PriceLevel(Tick(98), Qty(5)), PriceLevel(Tick(102), Qty(5)))
    return MarketUpdate(Nanos(ts), top, ())
