"""Decorator that puts a pre-trade risk gate between any participant and the venue.

Every order operation the inner participant emits passes through ``PreTradeRisk``:

* ``Submit``: sent only if approved. A denied submit never leaves the participant; the inner
  participant receives an ``OrderRejected(RISK_LIMIT)`` asynchronously (via a ``Wakeup`` at the
  same timestamp, like a broker's risk reject), so its order state stays consistent.
* ``Modify``: sent only if approved. A denied modify is turned into a ``Cancel``: the order
  cannot move to where the strategy wants it, so it is pulled rather than left at a price the
  strategy has abandoned. The inner participant learns of it from the venue's cancel report.
* ``Cancel``: always forwarded (risk-reducing).

The gate is fed raw market data (its mark and staleness clock) and every own execution report
before the inner participant sees them. When the kill switch trips, the gate cancels every open
order in the same step and from then on denies all new risk.

Only the capabilities the gate needs are exposed (start, market data, execution reports,
wakeups), so wrapping never widens what the inner participant can observe (I-14).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from mm.domain.book_events import OrderRejected, RejectReason
from mm.domain.types import AgentId, Nanos
from mm.risk.base import Approve, Decision, PreTradeRisk
from mm.sim.base import (
    Action,
    Cancel,
    ExecReport,
    ExecReportListener,
    MarketDataListener,
    MarketUpdate,
    Modify,
    OrderAction,
    Submit,
    Wakeup,
    WakeupListener,
)

REJECT_TAG = "risk_gate.reject"


class GatedInner(MarketDataListener, ExecReportListener, Protocol):
    @property
    def agent_id(self) -> AgentId: ...

    def on_start(self, now: Nanos) -> Sequence[Action]: ...


class RiskAuditListener(Protocol):
    def on_decision(self, now: Nanos, action: OrderAction, decision: Decision) -> None: ...


class RiskGatedParticipant:
    def __init__(
        self,
        inner: GatedInner,
        risk: PreTradeRisk,
        *,
        audit: RiskAuditListener | None = None,
    ) -> None:
        self._inner = inner
        self._risk = risk
        self._audit = audit
        self._pending_rejects: list[OrderRejected] = []
        self._wakeup_requested = False
        self._kill_handled = False

    @property
    def agent_id(self) -> AgentId:
        return self._inner.agent_id

    @property
    def inner(self) -> GatedInner:
        return self._inner

    @property
    def risk(self) -> PreTradeRisk:
        return self._risk

    def on_start(self, now: Nanos) -> Sequence[Action]:
        return self._gate(self._inner.on_start(now), now)

    def on_market_data(self, now: Nanos, update: MarketUpdate) -> Sequence[Action]:
        self._risk.on_book(update.book)
        kill = self._kill_cancels()
        return [*kill, *self._gate(self._inner.on_market_data(now, update), now)]

    def on_exec_report(self, now: Nanos, report: ExecReport) -> Sequence[Action]:
        self._risk.on_report(report)
        kill = self._kill_cancels()
        return [*kill, *self._gate(self._inner.on_exec_report(now, report), now)]

    def on_wakeup(self, now: Nanos, tag: str) -> Sequence[Action]:
        if tag != REJECT_TAG:
            if isinstance(self._inner, WakeupListener):
                return self._gate(self._inner.on_wakeup(now, tag), now)
            return ()
        self._wakeup_requested = False
        rejects, self._pending_rejects = self._pending_rejects, []
        actions: list[Action] = []
        for reject in rejects:
            actions.extend(self._gate(self._inner.on_exec_report(now, reject), now))
        return actions

    # ------------------------------------------------------------------ internals

    def _kill_cancels(self) -> list[Action]:
        if not self._risk.tripped or self._kill_handled:
            return []
        self._kill_handled = True
        cancels: list[Action] = []
        for order_id in self._risk.open_orders():
            self._risk.on_cancel_sent(order_id)
            cancels.append(Cancel(order_id))
        return cancels

    def _gate(self, actions: Sequence[Action], now: Nanos) -> list[Action]:
        out: list[Action] = []
        for action in actions:
            if isinstance(action, Submit):
                decision = self._risk.check_new(action.order, now)
                self._record(now, action, decision)
                if isinstance(decision, Approve):
                    out.append(action)
                else:
                    self._pending_rejects.append(
                        OrderRejected(now, action.order.id, RejectReason.RISK_LIMIT)
                    )
            elif isinstance(action, Modify):
                decision = self._risk.check_modify(action.order_id, action.px, action.qty, now)
                self._record(now, action, decision)
                if isinstance(decision, Approve):
                    out.append(action)
                elif self._risk.is_open(action.order_id):
                    self._risk.on_cancel_sent(action.order_id)
                    out.append(Cancel(action.order_id))
            elif isinstance(action, Cancel):
                self._risk.on_cancel_sent(action.order_id)
                out.append(action)
            else:
                out.append(action)
        if self._pending_rejects and not self._wakeup_requested:
            self._wakeup_requested = True
            out.append(Wakeup(now, REJECT_TAG))
        return out

    def _record(self, now: Nanos, action: OrderAction, decision: Decision) -> None:
        if self._audit is not None:
            self._audit.on_decision(now, action, decision)
