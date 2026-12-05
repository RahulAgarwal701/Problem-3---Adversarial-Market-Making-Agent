"""mm.domain.book_events and RestingOrder"""

from __future__ import annotations

from dataclasses import replace

import pytest

from mm.domain.book_events import (
    CancelReason,
    Execution,
    OrderAccepted,
    OrderCancelled,
    OrderModified,
)
from mm.domain.errors import DomainValidationError
from mm.domain.events import Trade
from mm.domain.orders import Fill, RestingOrder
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

MAKER = Fill(
    Nanos(5),
    OrderId(1),
    AgentId("m"),
    Side.ASK,
    Tick(100),
    Qty(3),
    Money(-6),
    Liquidity.MAKER,
    FlowLabel.INFORMED,
)
TAKER = Fill(
    Nanos(5),
    OrderId(2),
    AgentId("t"),
    Side.BID,
    Tick(100),
    Qty(3),
    Money(9),
    Liquidity.TAKER,
    FlowLabel.NOISE,
)


def test_execution_exposes_trade() -> None:
    execution = Execution(MAKER, TAKER)
    assert (execution.ts, execution.px, execution.qty, execution.aggressor) == (
        5,
        100,
        3,
        Side.BID,
    )
    assert execution.public_trade() == Trade(Nanos(5), Tick(100), Qty(3), Side.BID)


@pytest.mark.parametrize(
    ("maker", "taker", "message"),
    [
        (replace(MAKER, qty=Qty(2)), TAKER, "share ts, px and qty"),
        (replace(MAKER, px=Tick(101)), TAKER, "share ts, px and qty"),
        (replace(MAKER, ts=Nanos(6)), TAKER, "share ts, px and qty"),
        (replace(MAKER, side=Side.BID), TAKER, "opposite sides"),
        (replace(MAKER, liquidity=Liquidity.TAKER), TAKER, "MAKER"),
        (replace(MAKER, order_id=OrderId(2)), TAKER, "cannot match itself"),
    ],
)
def test_execution_rejects_inconsistent_fills(maker: Fill, taker: Fill, message: str) -> None:
    with pytest.raises(DomainValidationError, match=message):
        Execution(maker, taker)


def test_modified_priority_flag_must_match_semantics() -> None:
    args = (Nanos(1), OrderId(1), AgentId("a"), Side.BID, Tick(100), Qty(5))
    assert OrderModified(*args, Tick(100), Qty(3), priority_kept=True).priority_kept
    assert not OrderModified(*args, Tick(100), Qty(6), priority_kept=False).priority_kept
    assert not OrderModified(*args, Tick(99), Qty(3), priority_kept=False).priority_kept
    with pytest.raises(DomainValidationError, match="priority"):
        OrderModified(*args, Tick(99), Qty(3), priority_kept=True)
    with pytest.raises(DomainValidationError, match="priority"):
        OrderModified(*args, Tick(100), Qty(2), priority_kept=False)


def test_accepted_and_cancelled_require_positive_qty() -> None:
    with pytest.raises(DomainValidationError):
        OrderAccepted(Nanos(0), OrderId(1), AgentId("a"), Side.BID, Tick(100), Qty(0))
    with pytest.raises(DomainValidationError):
        OrderCancelled(
            Nanos(0), OrderId(1), AgentId("a"), Side.BID, Tick(100), Qty(0), CancelReason.USER
        )


def test_resting_order_validation() -> None:
    args = dict(
        order_id=OrderId(1),
        owner=AgentId("a"),
        side=Side.BID,
        px=Tick(100),
        leaves=Qty(2),
        kind=OrderKind.LIMIT,
        label=FlowLabel.AGENT,
        arrival_ts=Nanos(0),
        seq=0,
    )
    assert RestingOrder(**args).leaves == 2  # type: ignore[arg-type]
    for bad in ({"leaves": 0}, {"kind": OrderKind.IOC}, {"owner": ""}, {"seq": -1}):
        with pytest.raises(DomainValidationError):
            RestingOrder(**{**args, **bad})  # type: ignore[arg-type]


def test_order_kind_can_rest() -> None:
    assert OrderKind.LIMIT.can_rest
    assert OrderKind.POST_ONLY.can_rest
    assert not OrderKind.IOC.can_rest
