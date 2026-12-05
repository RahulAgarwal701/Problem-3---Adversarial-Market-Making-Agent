"""Linear per-lot fee schedule. Implements ``book.base.FeeSchedule``."""

from __future__ import annotations

from mm.domain.types import Liquidity, Money, Qty


class PerLotFeeSchedule:
    """``fee = per_lot_fee(liquidity) * qty`` in Money units; negative values are rebates."""

    def __init__(self, maker_fee_money: int, taker_fee_money: int) -> None:
        self._per_lot = {Liquidity.MAKER: maker_fee_money, Liquidity.TAKER: taker_fee_money}

    def fee(self, liquidity: Liquidity, qty: Qty) -> Money:
        return Money(self._per_lot[liquidity] * qty)
