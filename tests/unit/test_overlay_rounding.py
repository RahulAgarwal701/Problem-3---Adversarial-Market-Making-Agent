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


def overlay(
    inner: QuotingStrategy | None = None, *, exempt_after_ns: int = 1_000, **kw: float
) -> ToxicityOverlay:
    params = dict(
        widen_max_mult=3.0,
        size_shrink_max=0.5,
        skew_per_bias_ticks=2.0,
        pull_level=0.8,
        pull_side_bias=0.5,
    )
    params.update(kw)
    base = inner or NaiveSymmetricQuoter(half_spread_ticks=1.0, qty=4, max_inventory=MAX_INV)
    return ToxicityOverlay(base, exempt_after_ns=exempt_after_ns, **params)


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


def test_inventory_reducing_side_keeps_its_price_and_size() -> None:
    """Long 3: the ask reduces inventory, so only the bid is widened and shrunk."""
    long = quote(overlay(skew_per_bias_ticks=0.0), position=3, level=0.5, inventory_age=1_000)
    assert long.bid_px == pytest.approx(98.0)  # widened: 99 - (3 - 1) * 0.5 * 1
    assert long.ask_px == pytest.approx(101.0)  # untouched
    assert (long.bid_qty, long.ask_qty) == (3, 4)
    short = quote(overlay(skew_per_bias_ticks=0.0), position=-3, level=0.5, inventory_age=5_000)
    assert short.bid_px == pytest.approx(99.0)
    assert short.ask_px == pytest.approx(102.0)
    flat = quote(overlay(skew_per_bias_ticks=0.0), position=0, level=0.5)
    assert (flat.bid_px, flat.ask_px) == (98.0, 102.0)  # no reducing side when flat


def test_young_inventory_gets_the_full_defense() -> None:
    """Regression (evaluation seed 9, sniper): an immediate exemption let inventory flipping
    around +-2 lots switch the defense off after every fill (1,417 fills, -4,399)."""
    young = quote(overlay(skew_per_bias_ticks=0.0), position=3, level=0.5, inventory_age=999)
    assert (young.bid_px, young.ask_px) == (98.0, 102.0)  # both sides widened
    assert overlay().target(make_ctx(position=-2, level=0.9, bias=0.1, inventory_age=10)) is None
    never = overlay(exempt_after_ns=0, skew_per_bias_ticks=0.0)
    assert quote(never, position=3, level=0.5, inventory_age=10**12).ask_px == 102.0
    with pytest.raises(ValueError, match="exempt_after_ns"):
        overlay(exempt_after_ns=-1)


def test_inventory_reducing_side_is_never_pulled_but_still_skewed() -> None:
    """Regression (out-of-sample, one-sided toxic flow): a short agent whose bid was widened out
    of reach carried the short against the trend."""
    assert quote(overlay(), position=-2, level=0.9, bias=0.1, inventory_age=1_000).bid_qty > 0
    short = quote(
        overlay(widen_max_mult=1.0), position=-2, level=0.9, bias=-0.7, inventory_age=1_000
    )
    assert short.bid_qty == 4  # the side at risk, but it reduces the short: kept at full size
    assert short.bid_px == pytest.approx(99.0 - 2.0 * 0.7 * 0.9)  # skew still applies
    assert short.ask_qty == 2  # not at risk: shrunk only
    assert short.ask_px == pytest.approx(99.74)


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
    rounder: TickRounder = ConservativeTickRounder(post_only=False, band_ticks=None)
    q = rounder.to_quote(intent(99.9, 100.1), None)
    assert q is not None
    assert q.bid is not None
    assert q.ask is not None
    assert (q.bid.px, q.ask.px) == (99, 101)
    exact = rounder.to_quote(intent(99.0, 101.0), None)
    assert exact is not None
    assert exact.bid == lv(99, 2)


def test_post_only_clamps_against_the_book() -> None:
    rounder = ConservativeTickRounder(post_only=True, band_ticks=None)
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
    rounder = ConservativeTickRounder(post_only=False, band_ticks=None)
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


def test_rounder_caps_aggressiveness_at_the_band_and_leaves_passive_quotes() -> None:
    """Out-of-sample regression: the band bounds only how far a quote goes *through* the mid."""
    rounder = ConservativeTickRounder(post_only=False, band_ticks=3)
    book = BookTop(
        Nanos(0), PriceLevel(Tick(100), Qty(5)), PriceLevel(Tick(102), Qty(5))
    )  # mid 101
    aggressive = rounder.to_quote(
        QuoteIntent(bid_px=110.0, ask_px=111.0, bid_qty=Qty(1), ask_qty=Qty(1)), book
    )
    assert aggressive is not None
    assert aggressive.bid is not None
    assert aggressive.bid.px == 104  # capped at mid + 3, i.e. moved *away* from the market
    assert aggressive.ask is not None
    assert aggressive.ask.px == 111
    wide = rounder.to_quote(
        QuoteIntent(bid_px=40.0, ask_px=160.0, bid_qty=Qty(1), ask_qty=Qty(1)), book
    )
    assert wide is not None
    assert wide.bid is not None
    assert wide.ask is not None
    assert (wide.bid.px, wide.ask.px) == (40, 160)  # deep passive quotes are kept
    dump = rounder.to_quote(
        QuoteIntent(bid_px=None, ask_px=90.0, bid_qty=Qty(0), ask_qty=Qty(2)), book
    )
    assert dump is not None
    assert dump.ask is not None
    assert dump.ask.px == 98  # an urgent sell is capped at mid - 3, never dropped
    with pytest.raises(ValueError, match="band"):
        ConservativeTickRounder(post_only=False, band_ticks=0)
