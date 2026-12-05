"""Price-time priority limit order book (storage only). Implements ``book.base.OrderBook``.

Data structures (see docs/DESIGN.md §3.3 for the full justification):

* Per side, a ``dict`` price -> level and a ``list`` of sort keys kept ordered with ``bisect``.
  The key is ``px * side.sign`` so the **best price is the last element on both sides**:
  best-level access is O(1) and removing an exhausted best level is an O(1) ``list.pop``.
  Inserting or removing a non-best level is O(log L) search + O(L) C-level memmove, with L
  (active levels) small in practice.
* Per level, an ``OrderedDict`` order_id -> RestingOrder giving FIFO time priority with O(1)
  append, O(1) head access and O(1) cancel-by-id. (A ``deque`` makes cancels O(n); a plain
  ``dict`` degrades on repeated head deletion because iteration skips dead slots.)
* Level quantity is maintained incrementally, so top-of-book is O(1).
* ``_index`` (order_id -> snapshot) and ``_by_owner`` (owner -> ordered ids) give O(1)
  lookups. Snapshots are immutable; a partial fill replaces the value in place, which keeps
  the order's FIFO position.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from dataclasses import replace

from mm.domain.errors import BookError
from mm.domain.events import PriceLevel
from mm.domain.orders import RestingOrder
from mm.domain.types import AgentId, OrderId, Qty, Side, Tick


class _Level:
    __slots__ = ("orders", "qty")

    def __init__(self) -> None:
        self.orders: OrderedDict[OrderId, RestingOrder] = OrderedDict()
        self.qty = 0


class _SideBook:
    __slots__ = ("keys", "levels", "sign")

    def __init__(self, side: Side) -> None:
        self.sign = side.sign
        self.keys: list[int] = []  # ascending; best price is keys[-1]
        self.levels: dict[int, _Level] = {}

    def key(self, px: int) -> int:
        return px * self.sign

    def best_px(self) -> int | None:
        return self.keys[-1] * self.sign if self.keys else None

    def level_for_insert(self, px: int) -> _Level:
        level = self.levels.get(px)
        if level is None:
            level = _Level()
            self.levels[px] = level
            bisect.insort(self.keys, self.key(px))
        return level

    def drop_level(self, px: int) -> None:
        del self.levels[px]
        key = self.key(px)
        if self.keys[-1] == key:  # common case: the best level was exhausted
            self.keys.pop()
            return
        i = bisect.bisect_left(self.keys, key)
        del self.keys[i]


class LimitOrderBook:
    """Two-sided book of resting limit orders with price-time priority."""

    def __init__(self) -> None:
        self._sides = {Side.BID: _SideBook(Side.BID), Side.ASK: _SideBook(Side.ASK)}
        self._index: dict[OrderId, RestingOrder] = {}
        self._by_owner: dict[AgentId, dict[OrderId, None]] = {}

    # ------------------------------------------------------------------ read side

    def _top(self, side: Side) -> PriceLevel | None:
        book = self._sides[side]
        px = book.best_px()
        if px is None:
            return None
        return PriceLevel(Tick(px), Qty(book.levels[px].qty))

    def best_bid(self) -> PriceLevel | None:
        return self._top(Side.BID)

    def best_ask(self) -> PriceLevel | None:
        return self._top(Side.ASK)

    def depth(self, side: Side, max_levels: int) -> tuple[PriceLevel, ...]:
        book = self._sides[side]
        out: list[PriceLevel] = []
        for key in reversed(book.keys):
            if len(out) >= max_levels:
                break
            px = key * book.sign
            out.append(PriceLevel(Tick(px), Qty(book.levels[px].qty)))
        return tuple(out)

    def get(self, order_id: OrderId) -> RestingOrder | None:
        return self._index.get(order_id)

    def queue_ahead(self, order_id: OrderId) -> Qty:
        order = self._require(order_id)
        ahead = 0
        for oid, other in self._sides[order.side].levels[order.px].orders.items():
            if oid == order_id:
                break
            ahead += other.leaves
        return Qty(ahead)

    def orders_of(self, owner: AgentId) -> tuple[RestingOrder, ...]:
        return tuple(self._index[oid] for oid in self._by_owner.get(owner, ()))

    def __len__(self) -> int:
        return len(self._index)

    # ------------------------------------------------------------------ write side

    def rest(self, order: RestingOrder) -> None:
        if order.order_id in self._index:
            raise BookError(f"order {order.order_id} is already resting")
        opposite = self._sides[order.side.opposite].best_px()
        if opposite is not None and (order.px - opposite) * order.side.sign >= 0:
            raise BookError(f"order {order.order_id} at {order.px} would cross {opposite}")
        level = self._sides[order.side].level_for_insert(order.px)
        level.orders[order.order_id] = order
        level.qty += order.leaves
        self._index[order.order_id] = order
        self._by_owner.setdefault(order.owner, {})[order.order_id] = None

    def remove(self, order_id: OrderId) -> RestingOrder | None:
        order = self._index.pop(order_id, None)
        if order is None:
            return None
        book = self._sides[order.side]
        level = book.levels[order.px]
        del level.orders[order_id]
        level.qty -= order.leaves
        if not level.orders:
            book.drop_level(order.px)
        owned = self._by_owner[order.owner]
        del owned[order_id]
        if not owned:
            del self._by_owner[order.owner]
        return order

    def reduce_to(self, order_id: OrderId, leaves: Qty) -> RestingOrder:
        order = self._require(order_id)
        if not 1 <= leaves < order.leaves:
            raise BookError(f"reduce_to({leaves}) must be in [1, {order.leaves})")
        updated = replace(order, leaves=leaves)
        level = self._sides[order.side].levels[order.px]
        level.orders[order_id] = updated  # assignment to an existing key keeps FIFO position
        level.qty -= order.leaves - leaves
        self._index[order_id] = updated
        return updated

    def best_order(self, side: Side) -> RestingOrder | None:
        book = self._sides[side]
        px = book.best_px()
        if px is None:
            return None
        return next(iter(book.levels[px].orders.values()))

    # ------------------------------------------------------------------ audit

    def invariant_violations(self) -> tuple[str, ...]:
        problems: list[str] = []
        seen = sum(self._audit_side(side, book, problems) for side, book in self._sides.items())
        if seen != len(self._index):
            problems.append(f"index has {len(self._index)} orders, levels hold {seen}")
        if sum(len(ids) for ids in self._by_owner.values()) != len(self._index):
            problems.append("owner index size mismatch")
        bid, ask = self._sides[Side.BID].best_px(), self._sides[Side.ASK].best_px()
        if bid is not None and ask is not None and bid >= ask:
            problems.append(f"book crossed: bid {bid} >= ask {ask}")
        return tuple(problems)

    def _audit_side(self, side: Side, book: _SideBook, problems: list[str]) -> int:
        """Append problems found on one side; return the number of orders seen."""
        if book.keys != sorted(set(book.keys)):
            problems.append(f"{side.name}: keys not strictly ascending")
        if {k * book.sign for k in book.keys} != set(book.levels):
            problems.append(f"{side.name}: keys and levels disagree")
        seen = 0
        for px, level in book.levels.items():
            if not level.orders:
                problems.append(f"{side.name} {px}: empty level")
            if sum(o.leaves for o in level.orders.values()) != level.qty:
                problems.append(f"{side.name} {px}: level qty {level.qty} is stale")
            for oid, order in level.orders.items():
                seen += 1
                problems.extend(self._audit_order(oid, order, side, px))
        return seen

    def _audit_order(self, oid: OrderId, order: RestingOrder, side: Side, px: int) -> list[str]:
        found: list[str] = []
        if order.order_id != oid or order.side is not side or order.px != px:
            found.append(f"order {oid}: misfiled")
        if self._index.get(oid) is not order:
            found.append(f"order {oid}: index mismatch")
        if oid not in self._by_owner.get(order.owner, {}):
            found.append(f"order {oid}: owner index missing")
        return found

    def _require(self, order_id: OrderId) -> RestingOrder:
        order = self._index.get(order_id)
        if order is None:
            raise BookError(f"order {order_id} is not resting")
        return order
