"""mm.strategy.overlay.ToxicityOverlay and mm.strategy.rounding.ConservativeTickRounder"""

from __future__ import annotations

import pytest

from mm.domain.events import BookTop, PriceLevel
from mm.domain.orders import QuoteIntent
from mm.domain.state import QuoteContext
from mm.domain.types import Nanos, Qty, Tick
from mm.strategy.base import QuotingStrategy, TickRounder
from mm.strategy.naive import NaiveSymmetricQuoter
from mm.strategy.overlay import ToxicityOverlay
from mm.strategy.rounding import ConservativeTickRounder
from tests.support.contexts import make_ctx

MAX_INV = 10


def overlay(inner: QuotingStrategy | None = None, **kw: float) -> ToxicityOverlay:
    params = dict(
        widen_max_mult=3.0,
        size_shrink_max=0.5,
        skew_per_bias_ticks=2.0,
        pull_level=0.8,
        pull_side_bias=0.5,
    )
    params.update(kw)
    base = inner or NaiveSymmetricQuoter(half_spread_ticks=1.0, qty=4, max_inventory=MAX_INV)
    return ToxicityOverlay(base, **params)


def quote(strategy: QuotingStrategy, **ctx: float) -> QuoteIntent:
    intent = strategy.target(make_ctx(fair=100.0, **ctx))  # type: ignore[arg-type]
    assert intent is not None
    return intent


def test_identity_when_market_is_quiet() -> None:
    inner = NaiveSymmetricQuoter(half_spread_ticks=1.0, qty=4, max_inventory=MAX_INV)
    assert overlay(inner).target(make_ctx()) == inner.target(make_ctx())


def test_widens_and_shrinks_with_level() -> None:
    intent = quote(overlay(), level=0.5)
    assert (intent.bid_px, intent.ask_px) == (98.0, 102.0)  # half 1 * (1 + 2 * 0.5)
    assert intent.bid_qty == intent.ask_qty == 3  # round(4 * (1 - 0.25))
    tiny = overlay(NaiveSymmetricQuoter(half_spread_ticks=1.0, qty=1, max_inventory=MAX_INV))
    assert quote(tiny, level=0.7).bid_qty == 1  # never shrinks a live side to zero


def test_skews_away_from_informed_side() -> None:
    up = quote(overlay(widen_max_mult=1.0), level=0.5, bias=1.0)
    assert (up.bid_px, up.ask_px) == (100.0, 102.0)  # +2 * 1 * 0.5: ask moves away from buyers
    down = quote(overlay(widen_max_mult=1.0), level=0.5, bias=-1.0)
    assert (down.bid_px, down.ask_px) == (98.0, 100.0)


def test_pulls_side_at_risk_or_both() -> None:
    buyers = quote(overlay(), level=0.9, bias=0.7)
    assert (buyers.ask_px, buyers.ask_qty) == (None, 0)
    assert buyers.bid_qty > 0
    sellers = quote(overlay(), level=0.9, bias=-0.7)
    assert (sellers.bid_px, sellers.bid_qty) == (None, 0)
    assert overlay().target(make_ctx(level=0.9, bias=0.1)) is None  # unclear direction: pull all


def test_one_sided_intent_moves_outward() -> None:
    """At the long limit the inner strategy quotes only an ask, even below fair; widening must
    push it further from the market, never towards it."""
    intent = quote(overlay(skew_per_bias_ticks=0.0), position=MAX_INV, level=0.5)
    assert intent.bid_qty == 0
    assert intent.ask_px == pytest.approx(101.0 + 1.0 * 1.0)  # +(W-1) l |ask - fair|


def test_overlay_validation() -> None:
    with pytest.raises(ValueError, match="widen"):
        overlay(widen_max_mult=0.5)
    with pytest.raises(ValueError, match="pull_level"):
        overlay(pull_level=1.5)


# ---------------------------------------------------------------- rounding


def lv(px: int, qty: int = 1) -> PriceLevel:
    return PriceLevel(Tick(px), Qty(qty))


def intent(bid: float | None, ask: float | None, qty: int = 2) -> QuoteIntent:
    return QuoteIntent(
        bid, ask, Qty(qty if bid is not None else 0), Qty(qty if ask is not None else 0)
    )


def test_rounds_away_from_the_market() -> None:
    rounder: TickRounder = ConservativeTickRounder(post_only=False)
    q = rounder.to_quote(intent(99.9, 100.1), None)
    assert q is not None
    assert q.bid is not None
    assert q.ask is not None
    assert (q.bid.px, q.ask.px) == (99, 101)
    exact = rounder.to_quote(intent(99.0, 101.0), None)
    assert exact is not None
    assert exact.bid == lv(99, 2)


def test_post_only_clamps_against_the_book() -> None:
    rounder = ConservativeTickRounder(post_only=True)
    book = BookTop(Nanos(0), lv(100), lv(102))
    q = rounder.to_quote(intent(103.4, 104.0), book)  # bid would cross the ask
    assert q is not None
    assert q.bid is not None
    assert q.bid.px == 101
    q2 = rounder.to_quote(intent(97.0, 99.5), book)  # ask would cross the bid
    assert q2 is not None
    assert q2.ask is not None
    assert q2.ask.px == 101
    assert q2.bid is not None
    assert q2.bid.px < q2.ask.px


def test_drops_sides_below_one_tick_and_empty_intents() -> None:
    rounder = ConservativeTickRounder(post_only=False)
    q = rounder.to_quote(intent(0.4, 3.0), None)
    assert q is not None
    assert (q.bid, q.ask) == (None, lv(3, 2))
    assert rounder.to_quote(intent(-5.0, None), None) is None


def test_overlay_inside_contract_suite_is_well_formed() -> None:
    ctx: QuoteContext = make_ctx(level=0.6, bias=0.4, position=3)
    out = overlay().target(ctx)
    assert out is not None
    assert out.bid_px is not None
    assert out.ask_px is not None
    assert out.bid_px < out.ask_px
