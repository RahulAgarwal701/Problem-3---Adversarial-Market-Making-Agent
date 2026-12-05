"""Decorator around an ``Exchange`` that audits every operation of a full simulation.

After each ``apply`` it checks: the book's structural audit is clean and the book is not
crossed; the event ledger finds no double fill and conserves quantity; any public update
matches the real top of book; private reports never reveal counterparty labels.
"""

from __future__ import annotations

from mm.book.base import OrderBook
from mm.domain.orders import Fill
from mm.domain.types import AgentId, FlowLabel, Nanos
from mm.sim.base import Cancel, Exchange, ExchangeOutcome, Modify, OrderAction
from tests.support.book_ledger import EventLedger


class CheckedExchange:
    def __init__(self, inner: Exchange, book: OrderBook) -> None:
        self._inner = inner
        self._book = book
        self.ledger = EventLedger()
        self.operations = 0
        self.fills = 0

    def apply(self, owner: AgentId, action: OrderAction, ts: Nanos) -> ExchangeOutcome:
        outcome = self._inner.apply(owner, action, ts)
        self.operations += 1
        if isinstance(action, Cancel):
            self.ledger.on_cancel(action.order_id, outcome.events)
        elif isinstance(action, Modify):
            self.ledger.on_modify(action.order_id, action.px, action.qty, outcome.events)
        else:
            self.ledger.on_submit(action.order, outcome.events)

        assert self._book.invariant_violations() == (), self._book.invariant_violations()
        bid, ask = self._book.best_bid(), self._book.best_ask()
        assert bid is None or ask is None or bid.px < ask.px, f"crossed at {ts}"
        if outcome.update is not None:
            assert (outcome.update.book.bid, outcome.update.book.ask) == (bid, ask)
            assert outcome.update.ts == ts
        for _, report in outcome.reports:
            if isinstance(report, Fill):
                self.fills += 1
                assert report.counterparty_label is FlowLabel.EXOGENOUS, "label leaked"
        return outcome
