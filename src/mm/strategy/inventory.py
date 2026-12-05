"""Inventory-limit sizing shared by every quoting strategy.

With position ``q`` and limit ``Q``, a bid of size ``b`` is safe iff ``q + b <= Q`` and an ask of
size ``a`` iff ``q - a >= -Q``. So the largest safe sizes are ``Q - q`` and ``Q + q``, clipped to
``[0, qty]``. At ``q = Q`` the bid size is 0: the side that would add inventory disappears.
This is invariant I-4 applied at the strategy level; the risk gate re-checks it independently
(and also counts resting orders), so a strategy bug cannot breach the limit.
"""

from __future__ import annotations

from mm.domain.types import require_int


def capped_sizes(position: int, qty: int, max_inventory: int) -> tuple[int, int]:
    """Return ``(bid_qty, ask_qty)``, each in ``[0, qty]``, such that a full fill of either side
    keeps ``|position| <= max_inventory``."""
    require_int("qty", qty, minimum=1)
    require_int("max_inventory", max_inventory, minimum=1)
    if type(position) is not int:
        raise TypeError(f"position must be int, got {type(position).__name__}")
    bid = max(0, min(qty, max_inventory - position))
    ask = max(0, min(qty, max_inventory + position))
    return bid, ask
