"""mm.domain.orders"""

from __future__ import annotations

import math

import pytest

from mm.domain.errors import DomainValidationError
from mm.domain.events import PriceLevel
from mm.domain.orders import (
    Fill,
    KeepQuote,
    Order,
    PullQuote,
    Quote,
    QuoteAction,
    QuoteIntent,
    ReplaceQuote,
)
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


def lvl(px: int, qty: int) -> PriceLevel:
    return PriceLevel(Tick(px), Qty(qty))


def make_order(**overrides: object) -> Order:
    fields: dict[str, object] = {
        "id": OrderId(1),
        "owner": AgentId("mm"),
        "side": Side.BID,
        "px": Tick(100),
        "qty": Qty(3),
        "kind": OrderKind.LIMIT,
        "ts_sent": Nanos(0),
        "label": FlowLabel.AGENT,
    }
    fields.update(overrides)
    return Order(**fields)  # type: ignore[arg-type]


def test_order_valid() -> None:
    assert make_order().qty == 3


@pytest.mark.parametrize(
    "overrides",
    [{"px": 0}, {"qty": 0}, {"id": -1}, {"ts_sent": -1}, {"owner": ""}, {"px": 99.5}],
)
def test_order_rejects_invalid(overrides: dict[str, object]) -> None:
    with pytest.raises(DomainValidationError):
        make_order(**overrides)


def test_quote_two_sided_valid_and_level_lookup() -> None:
    quote = Quote(lvl(99, 1), lvl(101, 2))
    assert quote.level(Side.BID) == lvl(99, 1)
    assert quote.level(Side.ASK) == lvl(101, 2)
    assert not quote.is_empty


def test_quote_one_sided_and_empty() -> None:
    assert Quote(None, lvl(101, 2)).level(Side.BID) is None
    assert Quote(None, None).is_empty


@pytest.mark.parametrize(("bid", "ask"), [(101, 100), (100, 100)])
def test_quote_rejects_crossed_or_locked(bid: int, ask: int) -> None:
    with pytest.raises(DomainValidationError, match="own quote crossed"):
        Quote(lvl(bid, 1), lvl(ask, 1))


def test_quote_intent_valid() -> None:
    intent = QuoteIntent(99.4, 100.6, Qty(1), Qty(1))
    assert intent.bid_px == pytest.approx(99.4)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_quote_intent_rejects_non_finite(bad: float) -> None:
    with pytest.raises(DomainValidationError):
        QuoteIntent(bad, 101.0, Qty(1), Qty(1))


def test_quote_intent_rejects_crossed_and_negative_qty() -> None:
    with pytest.raises(DomainValidationError, match="crossed"):
        QuoteIntent(101.0, 100.0, Qty(1), Qty(1))
    with pytest.raises(DomainValidationError):
        QuoteIntent(99.0, 101.0, Qty(-1), Qty(1))


def make_fill(**overrides: object) -> Fill:
    fields: dict[str, object] = {
        "ts": Nanos(10),
        "order_id": OrderId(1),
        "owner": AgentId("mm"),
        "side": Side.ASK,
        "px": Tick(101),
        "qty": Qty(1),
        "fee": Money(-2),
        "liquidity": Liquidity.MAKER,
        "counterparty_label": FlowLabel.NOISE,
    }
    fields.update(overrides)
    return Fill(**fields)  # type: ignore[arg-type]


def test_fill_valid_with_rebate() -> None:
    assert make_fill().fee == -2


@pytest.mark.parametrize("overrides", [{"qty": 0}, {"px": 0}, {"fee": 0.5}, {"ts": -1}])
def test_fill_rejects_invalid(overrides: dict[str, object]) -> None:
    with pytest.raises(DomainValidationError):
        make_fill(**overrides)


def test_quote_actions_are_distinct_variants() -> None:
    actions: list[QuoteAction] = [KeepQuote(), PullQuote(), ReplaceQuote(Quote(None, None))]
    assert [type(a).__name__ for a in actions] == ["KeepQuote", "PullQuote", "ReplaceQuote"]
