"""mm.book.fees"""

from __future__ import annotations

from mm.book.base import FeeSchedule
from mm.book.fees import PerLotFeeSchedule
from mm.domain.types import Liquidity, Qty


def test_per_lot_fees_scale_with_quantity_and_allow_rebates() -> None:
    fees: FeeSchedule = PerLotFeeSchedule(maker_fee_money=-2, taker_fee_money=3)
    assert fees.fee(Liquidity.MAKER, Qty(5)) == -10
    assert fees.fee(Liquidity.TAKER, Qty(5)) == 15
