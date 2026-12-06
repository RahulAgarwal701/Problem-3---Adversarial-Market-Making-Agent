"""The pre-trade risk manager. Implements ``risk.base.PreTradeRisk``.

Order of checks for a submit or modify (first denial wins):

1. the kill switch (I-9): once tripped, nothing that adds risk passes;
2. structural checks: the order id is new (submit), or the order is open with no cancel in
   flight (modify);
3. the injected rules, in configuration order (stale data, size, price band, self-cross,
   position, notional, rate in the default composition).

An approval is recorded in the ledger before returning, so the caller must send exactly the
approved operation. Cancels are never checked: they only reduce risk. Denials are counted per
rule for reporting.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from mm.domain.events import BookTop
from mm.domain.orders import Fill, Order
from mm.domain.types import Nanos, OrderId, Qty, Tick
from mm.risk.base import Approve, Decision, Deny, KillSwitch, OrderRequest, OwnReport, PreTradeRule
from mm.risk.ledger import ExposureLedger

KILL_SWITCH = "kill_switch"
DUPLICATE_ID = "duplicate_id"
NOT_OPEN = "not_open"


class RiskManager:
    def __init__(
        self, ledger: ExposureLedger, rules: Sequence[PreTradeRule], kill_switch: KillSwitch
    ) -> None:
        names = [rule.name for rule in rules]
        if len(set(names)) != len(names) or {KILL_SWITCH, DUPLICATE_ID, NOT_OPEN} & set(names):
            raise ValueError(f"rule names must be unique and not reserved: {names}")
        self._ledger = ledger
        self._rules = tuple(rules)
        self._kill = kill_switch
        self._denials: Counter[str] = Counter()
        self._approvals = 0

    # ------------------------------------------------------------------ decisions

    def check_new(self, order: Order, now: Nanos) -> Decision:
        if self._ledger.is_known(order.id):
            return self._deny(Deny(DUPLICATE_ID, f"order {order.id} already sent"))
        decision = self._evaluate(
            OrderRequest(order.id, order.side, order.px, order.qty, False), now
        )
        if isinstance(decision, Approve):
            self._ledger.record_new(order, now)
        return decision

    def check_modify(self, order_id: OrderId, px: Tick, qty: Qty, now: Nanos) -> Decision:
        side = self._ledger.side_of(order_id)
        if side is None or not self._ledger.is_open(order_id):
            return self._deny(Deny(NOT_OPEN, f"order {order_id} is not open"))
        decision = self._evaluate(OrderRequest(order_id, side, px, qty, True), now)
        if isinstance(decision, Approve):
            self._ledger.record_modify(order_id, px, qty, now)
        return decision

    def _evaluate(self, request: OrderRequest, now: Nanos) -> Decision:
        if self._kill.tripped:
            return self._deny(Deny(KILL_SWITCH, self._kill.reason or "tripped"))
        for rule in self._rules:
            denial = rule.check(request, self._ledger, now)
            if denial is not None:
                return self._deny(denial)
        self._approvals += 1
        return Approve()

    def _deny(self, denial: Deny) -> Deny:
        self._denials[denial.rule] += 1
        return denial

    # ------------------------------------------------------------------ state updates

    def is_open(self, order_id: OrderId) -> bool:
        return self._ledger.is_open(order_id)

    def on_cancel_sent(self, order_id: OrderId) -> None:
        self._ledger.record_cancel(order_id)

    def on_book(self, book: BookTop) -> None:
        self._ledger.on_book(book)
        if self._ledger.position != 0:
            self._kill.update(self._ledger.equity(), book.ts)

    def on_report(self, report: OwnReport) -> None:
        self._ledger.on_report(report)
        if isinstance(report, Fill):
            self._kill.update(self._ledger.equity(), report.ts)

    def open_orders(self) -> Sequence[OrderId]:
        return self._ledger.open_orders()

    # ------------------------------------------------------------------ reporting

    @property
    def tripped(self) -> bool:
        return self._kill.tripped

    @property
    def kill_switch(self) -> KillSwitch:
        return self._kill

    @property
    def ledger(self) -> ExposureLedger:
        return self._ledger

    @property
    def denials(self) -> Mapping[str, int]:
        return dict(self._denials)

    @property
    def approvals(self) -> int:
        return self._approvals
