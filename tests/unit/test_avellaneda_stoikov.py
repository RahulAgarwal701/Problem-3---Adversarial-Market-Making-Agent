"""mm.strategy.avellaneda_stoikov: formulas, derivation checks and edge cases."""

from __future__ import annotations

import math

import pytest

from mm.domain.types import Nanos
from mm.strategy.avellaneda_stoikov import (
    AvellanedaStoikovQuoter,
    inventory_skew,
    optimal_spread,
    reservation_price,
)
from tests.support.contexts import make_ctx

SEC = 1_000_000_000
GAMMA, SIGMA, K, TAU = 0.1, 2.0, 1.5, 10.0
HORIZON_S = 60
MAX_INV = 50


def quoter(*, gamma: float = GAMMA, min_half: float = 0.0, qty: int = 2) -> AvellanedaStoikovQuoter:
    return AvellanedaStoikovQuoter(
        gamma=gamma,
        rolling=False,
        horizon_ns=HORIZON_S * SEC,
        qty=qty,
        min_half_spread_ticks=min_half,
        max_inventory=MAX_INV,
    )


def at_tau(tau_s: float) -> int:
    """Simulation time at which ``tau_s`` seconds remain to the horizon."""
    return round((HORIZON_S - tau_s) * SEC)


# ---------------------------------------------------------------- closed forms


def test_hand_computed_values() -> None:
    # skew = -3 * 0.1 * 4 * 10 = -12 ; Delta = 4 + 20 ln(16/15)
    assert inventory_skew(3, GAMMA, SIGMA, TAU) == pytest.approx(-12.0)
    assert reservation_price(100.0, 3, GAMMA, SIGMA, TAU) == pytest.approx(88.0)
    assert optimal_spread(GAMMA, SIGMA, K, TAU) == pytest.approx(4.0 + 20 * math.log(16 / 15))
    intent = quoter().target(make_ctx(position=3, now=at_tau(TAU)))
    assert intent is not None
    assert intent.bid_px == pytest.approx(88.0 - 2.0 - 10 * math.log(16 / 15))
    assert intent.ask_px == pytest.approx(88.0 + 2.0 + 10 * math.log(16 / 15))


def _log_neg_value(x: float, s: float, q: int, tau: float) -> float:
    """log(-v) for the frozen-inventory value v = -exp(-g x - g q s + g^2 q^2 sigma^2 tau / 2)."""
    return -GAMMA * x - GAMMA * q * s + GAMMA**2 * q**2 * SIGMA**2 * tau / 2


@pytest.mark.parametrize("q", [-7, -1, 0, 1, 4])
def test_reservation_price_is_the_indifference_price(q: int) -> None:
    """Step 2 of the derivation, checked numerically: buying (selling) one lot at r^b (r^a)
    leaves the frozen-inventory value unchanged, and r is their average."""
    s, x = 100.0, 1_000.0
    r_b = s - (1 + 2 * q) * GAMMA * SIGMA**2 * TAU / 2
    r_a = s + (1 - 2 * q) * GAMMA * SIGMA**2 * TAU / 2
    base = _log_neg_value(x, s, q, TAU)
    assert _log_neg_value(x - r_b, s, q + 1, TAU) == pytest.approx(base, abs=1e-9)
    assert _log_neg_value(x + r_a, s, q - 1, TAU) == pytest.approx(base, abs=1e-9)
    assert reservation_price(s, q, GAMMA, SIGMA, TAU) == pytest.approx((r_a + r_b) / 2)
    assert r_a - r_b == pytest.approx(GAMMA * SIGMA**2 * TAU)


@pytest.mark.parametrize(
    ("gamma", "k", "offset"), [(0.1, 1.5, 0.0), (0.5, 0.3, -3.0), (2.0, 4.0, 1.7)]
)
def test_optimal_distance_maximises_the_hjb_term(gamma: float, k: float, offset: float) -> None:
    """Step 3, checked by brute force: delta* = s - r^b + ln(1 + gamma/k)/gamma maximises
    f(delta) = exp(-k delta) (1 - exp(-gamma (delta - s + r^b))), with offset = r^b - s."""

    def f(delta: float) -> float:
        return math.exp(-k * delta) * (1 - math.exp(-gamma * (delta + offset)))

    lo, hi = -offset, -offset + 50 / k  # f > 0 and unimodal on this interval
    for _ in range(200):  # ternary search
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (m1, hi) if f(m1) < f(m2) else (lo, m2)
    assert lo == pytest.approx(-offset + math.log1p(gamma / k) / gamma, abs=1e-6)


def test_quotes_are_centred_on_reservation_price_with_model_width() -> None:
    for q in (-20, -1, 0, 5, 30):
        intent = quoter().target(make_ctx(position=q, now=at_tau(TAU)))
        assert intent is not None
        assert intent.bid_px is not None
        assert intent.ask_px is not None
        assert (intent.bid_px + intent.ask_px) / 2 == pytest.approx(
            reservation_price(100.0, q, GAMMA, SIGMA, TAU)
        )
        assert intent.ask_px - intent.bid_px == pytest.approx(optimal_spread(GAMMA, SIGMA, K, TAU))


def test_inventory_skew_direction() -> None:
    quotes = [quoter().target(make_ctx(position=q, now=at_tau(TAU))) for q in (-10, 0, 10)]
    bids = [i.bid_px for i in quotes if i is not None and i.bid_px is not None]
    asks = [i.ask_px for i in quotes if i is not None and i.ask_px is not None]
    assert len(bids) == len(asks) == 3
    assert bids == sorted(bids, reverse=True)  # longer -> lower bid (buys less eagerly)
    assert asks == sorted(asks, reverse=True)  # longer -> lower ask (sells more eagerly)
    flat = quotes[1]
    assert flat is not None
    assert flat.bid_px is not None
    assert flat.ask_px is not None
    assert (flat.bid_px + flat.ask_px) / 2 == pytest.approx(100.0)  # q = 0: no skew


def test_spread_grows_with_risk_terms() -> None:
    base = optimal_spread(GAMMA, SIGMA, K, TAU)
    assert optimal_spread(GAMMA, 2 * SIGMA, K, TAU) > base
    assert optimal_spread(GAMMA, SIGMA, K, 2 * TAU) > base
    assert optimal_spread(GAMMA, SIGMA, 2 * K, TAU) < base  # faster-decaying flow: tighter


# ---------------------------------------------------------------- requested edge cases


@pytest.mark.parametrize("q", [-MAX_INV + 1, -3, 0, 3, MAX_INV - 1])
def test_zero_volatility_removes_skew_and_inventory_term(q: int) -> None:
    intent = quoter().target(make_ctx(sigma=0.0, position=q, now=at_tau(TAU)))
    assert intent is not None
    assert intent.bid_px is not None
    assert intent.ask_px is not None
    assert inventory_skew(q, GAMMA, 0.0, TAU) == 0.0
    assert (intent.bid_px + intent.ask_px) / 2 == pytest.approx(100.0)
    assert intent.ask_px - intent.bid_px == pytest.approx(2 * math.log1p(GAMMA / K) / GAMMA)


def test_max_inventory_drops_the_side_that_adds_risk() -> None:
    long_full = quoter(qty=2).target(make_ctx(position=MAX_INV, now=at_tau(TAU)))
    assert long_full is not None
    assert (long_full.bid_px, long_full.bid_qty) == (None, 0)
    assert long_full.ask_qty == 2
    short_full = quoter(qty=2).target(make_ctx(position=-MAX_INV, now=at_tau(TAU)))
    assert short_full is not None
    assert (short_full.ask_px, short_full.ask_qty) == (None, 0)
    near = quoter(qty=5).target(make_ctx(position=MAX_INV - 1, now=at_tau(TAU)))
    assert near is not None
    assert near.bid_qty == 1  # only what still fits under the limit
    beyond = quoter(qty=5).target(make_ctx(position=MAX_INV + 3, now=at_tau(TAU)))
    assert beyond is not None
    assert beyond.bid_qty == 0
    assert beyond.ask_qty == 5  # reducing inventory is always allowed


def test_tau_zero_at_horizon_leaves_only_intensity_term() -> None:
    intent = quoter().target(make_ctx(position=10, now=at_tau(0.0)))
    assert intent is not None
    assert intent.bid_px is not None
    assert intent.ask_px is not None
    assert (intent.bid_px + intent.ask_px) / 2 == pytest.approx(100.0)  # no skew left
    assert intent.ask_px - intent.bid_px == pytest.approx(2 * math.log1p(GAMMA / K) / GAMMA)


def test_tau_clamped_after_horizon() -> None:
    q = quoter()
    assert q.time_to_horizon_s(Nanos(HORIZON_S * SEC + 5 * SEC)) == 0.0
    late = q.target(make_ctx(position=10, now=HORIZON_S * SEC + 5 * SEC))
    at = q.target(make_ctx(position=10, now=HORIZON_S * SEC))
    assert late == at


def test_quotes_converge_continuously_as_tau_goes_to_zero() -> None:
    widths, skews = [], []
    for tau in (10.0, 1.0, 0.1, 0.01, 0.001, 0.0):
        intent = quoter().target(make_ctx(position=10, now=at_tau(tau)))
        assert intent is not None
        assert intent.bid_px is not None
        assert intent.ask_px is not None
        widths.append(intent.ask_px - intent.bid_px)
        skews.append(abs((intent.bid_px + intent.ask_px) / 2 - 100.0))
    assert widths == sorted(widths, reverse=True)
    assert skews == sorted(skews, reverse=True)
    assert widths[-2] == pytest.approx(widths[-1], abs=1e-2)  # no jump at tau = 0
    assert skews[-1] == pytest.approx(0.0, abs=1e-12)


def test_gamma_to_zero_gives_risk_neutral_spread() -> None:
    tiny = 1e-12
    assert optimal_spread(tiny, SIGMA, K, TAU) == pytest.approx(2 / K, rel=1e-9)
    assert inventory_skew(10, tiny, SIGMA, TAU) == pytest.approx(0.0, abs=1e-9)


def test_min_half_spread_floor_binds_around_reservation_price() -> None:
    intent = quoter(min_half=5.0).target(make_ctx(k=100.0, position=2, now=at_tau(TAU)))
    assert intent is not None
    assert intent.bid_px is not None
    assert intent.ask_px is not None
    assert intent.ask_px - intent.bid_px == pytest.approx(10.0)
    assert (intent.bid_px + intent.ask_px) / 2 == pytest.approx(
        reservation_price(100.0, 2, GAMMA, SIGMA, TAU)
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: optimal_spread(0.0, SIGMA, K, TAU),
        lambda: optimal_spread(GAMMA, -1.0, K, TAU),
        lambda: optimal_spread(GAMMA, SIGMA, 0.0, TAU),
        lambda: optimal_spread(GAMMA, SIGMA, K, -1.0),
        lambda: inventory_skew(1, GAMMA, math.nan, TAU),
        lambda: AvellanedaStoikovQuoter(
            gamma=-1.0,
            rolling=False,
            horizon_ns=0,
            qty=1,
            min_half_spread_ticks=0.0,
            max_inventory=1,
        ),
        lambda: AvellanedaStoikovQuoter(
            gamma=0.1,
            rolling=False,
            horizon_ns=0,
            qty=1,
            min_half_spread_ticks=-1.0,
            max_inventory=1,
        ),
    ],
)
def test_invalid_parameters_rejected(call: object) -> None:
    with pytest.raises(ValueError, match="must be"):
        call()  # type: ignore[operator]


def test_rolling_horizon_quotes_do_not_depend_on_the_clock() -> None:
    """Out-of-sample regression: with a session horizon the inventory skew vanished after T and
    a 1,200 s run pinned inventory at the limit. Rolling mode keeps tau constant."""
    rolling = AvellanedaStoikovQuoter(
        gamma=GAMMA,
        horizon_ns=HORIZON_S * SEC,
        rolling=True,
        qty=2,
        min_half_spread_ticks=0.0,
        max_inventory=MAX_INV,
    )
    early = rolling.target(make_ctx(position=10, now=0))
    late = rolling.target(make_ctx(position=10, now=10 * HORIZON_S * SEC))  # far past "T"
    assert early == late
    assert rolling.time_to_horizon_s(Nanos(10**15)) == HORIZON_S
    session_late = quoter().target(make_ctx(position=10, now=10 * HORIZON_S * SEC))
    assert early is not None
    assert session_late is not None
    assert early.bid_px is not None
    assert session_late.bid_px is not None
    assert early.bid_px < session_late.bid_px  # rolling keeps skewing a long book down
