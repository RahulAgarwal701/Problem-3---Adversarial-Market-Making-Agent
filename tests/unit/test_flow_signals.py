"""mm.signals.fair_value, mm.signals.vpin, mm.signals.ofi"""

from __future__ import annotations

import random

import pytest

from mm.domain.errors import ClockRegressionError
from mm.domain.events import BookTop, PriceLevel, Trade
from mm.domain.types import Nanos, Qty, Side, Tick
from mm.signals.base import FairValueModel, FlowSignal
from mm.signals.fair_value import MicropriceFairValue
from mm.signals.ofi import OrderFlowImbalance, ofi_event
from mm.signals.vpin import Vpin

SEC = 1_000_000_000


def lv(px: int, qty: int) -> PriceLevel:
    return PriceLevel(Tick(px), Qty(qty))


def book(ts: int, bid: tuple[int, int] | None, ask: tuple[int, int] | None) -> BookTop:
    return BookTop(Nanos(ts), lv(*bid) if bid else None, lv(*ask) if ask else None)


def trade(qty: int, side: Side, ts: int = 0) -> Trade:
    return Trade(Nanos(ts), Tick(100), Qty(qty), side)


# ---------------------------------------------------------------- fair value


@pytest.mark.parametrize(
    ("clip", "expected"),
    [(0.0, 100.0), (1.0, 100.0 + 2 * 0.5), (0.25, 100.0 + 2 * 0.25)],
)
def test_microprice_with_clipped_imbalance(clip: float, expected: float) -> None:
    fair: FairValueModel = MicropriceFairValue(imbalance_clip=clip, fallback_max_age_ns=0)
    fair.on_book(book(0, (98, 30), (102, 10)))  # imbalance (30-10)/40 = 0.5, half-spread 2
    assert fair.value() == pytest.approx(expected)


def test_fair_value_undefined_on_one_sided_book() -> None:
    fair = MicropriceFairValue(imbalance_clip=0.0, fallback_max_age_ns=0)
    assert fair.value() is None
    fair.on_book(book(0, (99, 1), (101, 1)))
    fair.on_trade(trade(1, Side.BID))  # trades do not move it
    assert fair.value() == 100.0
    fair.on_book(book(1, None, (101, 1)))
    assert fair.value() is None
    with pytest.raises(ValueError, match="imbalance_clip"):
        MicropriceFairValue(imbalance_clip=1.5, fallback_max_age_ns=0)


# ---------------------------------------------------------------- VPIN


def test_vpin_empty_is_zero() -> None:
    vpin: FlowSignal = Vpin(bucket_volume=10, window_buckets=3)
    assert (vpin.magnitude(), vpin.direction()) == (0.0, 0.0)


def test_vpin_splits_trades_across_buckets() -> None:
    vpin = Vpin(bucket_volume=10, window_buckets=5)
    vpin.on_trade(trade(25, Side.BID))  # two full buy buckets + 5 lots pending
    assert vpin.completed_buckets == 2
    assert (vpin.magnitude(), vpin.direction()) == (1.0, 1.0)
    vpin.on_trade(trade(5, Side.ASK))  # bucket 3: 5 buy + 5 sell -> |0|
    assert vpin.completed_buckets == 3
    assert vpin.magnitude() == pytest.approx(2 / 3)
    assert vpin.direction() == pytest.approx(2 / 3)


def test_vpin_window_forgets_old_buckets() -> None:
    vpin = Vpin(bucket_volume=10, window_buckets=2)
    vpin.on_trade(trade(20, Side.ASK))
    vpin.on_trade(trade(20, Side.BID))
    assert vpin.direction() == 1.0  # only the two most recent (buy) buckets remain


def test_vpin_balanced_random_flow_is_low_and_one_sided_flow_is_high() -> None:
    rng = random.Random(5)
    balanced, informed = (Vpin(bucket_volume=50, window_buckets=20) for _ in range(2))
    for _ in range(5000):
        balanced.on_trade(trade(rng.randint(1, 5), rng.choice((Side.BID, Side.ASK))))
        informed.on_trade(trade(rng.randint(1, 5), Side.BID if rng.random() < 0.8 else Side.ASK))
    assert balanced.magnitude() < 0.25
    assert informed.magnitude() > 0.5
    assert informed.direction() > 0.5


# ---------------------------------------------------------------- OFI


def test_ofi_event_cases() -> None:
    # bid up (new demand), ask unchanged: +new bid qty
    assert ofi_event(lv(99, 5), lv(101, 5), lv(100, 3), lv(101, 5)) == 3
    # ask eaten at same price (5 -> 2): -2 + 5 = +3 buying pressure
    assert ofi_event(lv(99, 5), lv(101, 5), lv(99, 5), lv(101, 2)) == 3
    # ask moves up (ask level fully lifted): + old ask qty
    assert ofi_event(lv(99, 5), lv(101, 5), lv(99, 5), lv(102, 7)) == 5
    # bid hit at same price (5 -> 1): -4 selling pressure
    assert ofi_event(lv(99, 5), lv(101, 5), lv(99, 1), lv(101, 5)) == -4
    # nothing changed
    assert ofi_event(lv(99, 5), lv(101, 5), lv(99, 5), lv(101, 5)) == 0


def test_ofi_normalised_and_decays() -> None:
    ofi = OrderFlowImbalance(halflife_ns=SEC)
    ofi.on_book(book(0, (99, 5), (101, 5)))
    ofi.on_book(book(1, (99, 5), (101, 2)))  # +3
    assert ofi.direction() == 1.0
    ofi.on_book(book(SEC, (99, 1), (101, 2)))  # -4, earlier +3 halved to 1.5
    assert ofi.direction() == pytest.approx((1.5 - 4) / (1.5 + 4))
    assert ofi.magnitude() == pytest.approx(abs(ofi.direction()))


def test_ofi_one_sided_resets_and_regression_raises() -> None:
    ofi = OrderFlowImbalance(halflife_ns=SEC)
    ofi.on_trade(trade(1, Side.BID))  # ignored
    ofi.on_book(book(0, (99, 5), (101, 5)))
    ofi.on_book(book(1, None, (101, 5)))
    ofi.on_book(book(2, (99, 1), (101, 5)))  # no comparison across the gap
    assert ofi.direction() == 0.0
    with pytest.raises(ClockRegressionError):
        ofi.on_book(book(1, (99, 1), (101, 5)))


def test_fair_value_fallback_bridges_one_sided_books_and_expires() -> None:
    fair = MicropriceFairValue(imbalance_clip=0.0, fallback_max_age_ns=10)
    two = BookTop(Nanos(0), PriceLevel(Tick(99), Qty(1)), PriceLevel(Tick(101), Qty(1)))
    fair.on_book(two)
    assert fair.value() == 100.0
    fair.on_book(BookTop(Nanos(5), PriceLevel(Tick(99), Qty(1)), None))  # asks swept
    assert fair.value() == 100.0  # last two-sided reference, consistent with the bid
    fair.on_book(BookTop(Nanos(6), PriceLevel(Tick(103), Qty(1)), None))
    assert fair.value() == 103.0  # never below a visible bid
    fair.on_book(BookTop(Nanos(7), None, PriceLevel(Tick(98), Qty(1))))
    assert fair.value() == 98.0  # never above a visible ask
    fair.on_book(BookTop(Nanos(8), None, None))
    assert fair.value() == 100.0  # empty book: the reference
    fair.on_book(BookTop(Nanos(11), None, None))
    assert fair.value() is None  # older than the max age: stand aside


def test_trade_prints_never_set_the_reference() -> None:
    """Out-of-sample regression (10x flow): sweep prints and our own fills used to move the
    reference, which produced a self-exciting price spiral."""
    fair = MicropriceFairValue(imbalance_clip=0.0, fallback_max_age_ns=10**9)
    fair.on_book(BookTop(Nanos(0), PriceLevel(Tick(99), Qty(1)), PriceLevel(Tick(101), Qty(1))))
    fair.on_trade(Trade(Nanos(1), Tick(500), Qty(1), Side.BID))
    fair.on_book(BookTop(Nanos(2), None, None))
    assert fair.value() == 100.0
    disabled = MicropriceFairValue(imbalance_clip=0.0, fallback_max_age_ns=0)
    disabled.on_book(BookTop(Nanos(0), PriceLevel(Tick(99), Qty(1)), PriceLevel(Tick(101), Qty(1))))
    disabled.on_book(BookTop(Nanos(1), PriceLevel(Tick(99), Qty(1)), None))
    assert disabled.value() is None
