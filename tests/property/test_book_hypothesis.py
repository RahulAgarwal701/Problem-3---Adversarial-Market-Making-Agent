"""Hypothesis property tests for the order book and matching engine.

Hypothesis generates (and on failure *shrinks*) operation sequences; ``BookHarness`` checks every
step. Settings are derandomized (no example database, no wall-clock deadline) so the same code
always explores the same examples: the repo's determinism rule applies to tests too.
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from mm.book.matching import SelfTradePolicy
from mm.domain.types import OrderKind, Side
from tests.support.book_harness import (
    OWNERS,
    PX_HIGH,
    PX_LOW,
    QTY_MAX,
    BookHarness,
    BookOp,
    CancelOp,
    ModifyOp,
    ResubmitOp,
    SubmitOp,
)

pytestmark = pytest.mark.property

DETERMINISTIC = settings(
    max_examples=300,
    derandomize=True,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

sides = st.sampled_from(Side)
prices = st.integers(min_value=PX_LOW, max_value=PX_HIGH)
quantities = st.integers(min_value=1, max_value=QTY_MAX)
targets = st.integers(min_value=0, max_value=10_000)

submits = st.builds(
    SubmitOp,
    side=sides,
    px=prices,
    qty=quantities,
    kind=st.sampled_from(OrderKind),
    owner_idx=st.integers(min_value=0, max_value=len(OWNERS) - 1),
)
resubmits = st.builds(ResubmitOp, target_idx=targets, side=sides, px=prices, qty=quantities)
cancels = st.builds(CancelOp, target_idx=targets)
modifies = st.builds(ModifyOp, target_idx=targets, px=prices, qty=quantities)

# Submits listed three times to weight them (st.one_of picks branches uniformly).
any_op: st.SearchStrategy[BookOp] = st.one_of(
    submits, submits, submits, cancels, modifies, resubmits
)
lifecycle_op: st.SearchStrategy[BookOp] = st.one_of(submits, cancels, cancels, modifies, modifies)
aggressive_op: st.SearchStrategy[BookOp] = st.one_of(
    st.builds(
        SubmitOp,
        side=sides,
        px=prices,
        qty=quantities,
        kind=st.sampled_from([OrderKind.LIMIT, OrderKind.IOC]),
        owner_idx=st.integers(min_value=0, max_value=len(OWNERS) - 1),
    ),
    modifies,
)
policies = st.sampled_from(SelfTradePolicy)


def _run(policy: SelfTradePolicy, ops: list[BookOp]) -> BookHarness:
    harness = BookHarness(policy)
    for op in ops:
        harness.apply(op)  # every invariant is asserted after each step
    return harness


@DETERMINISTIC
@given(policy=policies, ops=st.lists(lifecycle_op, max_size=150))
def test_no_double_fill(policy: SelfTradePolicy, ops: list[BookOp]) -> None:
    """Cancel/modify-heavy sequences: no order ever trades beyond its leaves or after it closed."""
    harness = _run(policy, ops)
    assert harness.ledger.live.keys().isdisjoint(harness.ledger.closed)


@DETERMINISTIC
@given(policy=policies, ops=st.lists(any_op, max_size=150))
def test_quantity_conservation(policy: SelfTradePolicy, ops: list[BookOp]) -> None:
    """Every lot in is accounted for exactly once: executed, resting, or cancelled."""
    harness = _run(policy, ops)
    ledger = harness.ledger
    resting_in_book = sum(o.leaves for owner in OWNERS for o in harness.book.orders_of(owner))
    assert ledger.inflow - ledger.outflow == ledger.resting_total == resting_in_book


@DETERMINISTIC
@given(policy=policies, ops=st.lists(aggressive_op, max_size=150))
def test_book_never_crossed_after_matching(policy: SelfTradePolicy, ops: list[BookOp]) -> None:
    """Aggressive-only flow: after every match the best bid stays strictly below the best ask."""
    harness = BookHarness(policy)
    for op in ops:
        harness.apply(op)
        bid, ask = harness.book.best_bid(), harness.book.best_ask()
        assert bid is None or ask is None or bid.px < ask.px


@DETERMINISTIC
@given(policy=policies, ops=st.lists(any_op, max_size=150))
def test_matches_reference_implementation(policy: SelfTradePolicy, ops: list[BookOp]) -> None:
    """Differential test: identical event streams from the engine and the naive reference."""
    _run(policy, ops)
