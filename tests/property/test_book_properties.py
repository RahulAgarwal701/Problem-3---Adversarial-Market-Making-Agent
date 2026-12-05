"""Seeded randomized order-book properties (stdlib driver; same harness as the Hypothesis tests).

Each step is checked for: no double fill, quantity conservation, book never crossed,
structural integrity, event-replay fidelity and agreement with the naive reference book.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from mm.book.matching import SelfTradePolicy
from mm.domain.book_events import Execution, OrderCancelled, OrderModified, OrderRejected
from tests.support.book_harness import BookHarness, random_op

pytestmark = pytest.mark.property

SEEDS = tuple(range(8))
STEPS = 400


@pytest.mark.parametrize("policy", list(SelfTradePolicy), ids=lambda p: p.value)
@pytest.mark.parametrize("seed", SEEDS)
def test_random_sequences_hold_all_invariants(seed: int, policy: SelfTradePolicy) -> None:
    harness = BookHarness(policy)
    rng = random.Random(seed)
    for _ in range(STEPS):
        harness.apply(random_op(rng))
    assert harness.ledger.inflow - harness.ledger.outflow == harness.ledger.resting_total


@pytest.mark.parametrize("policy", list(SelfTradePolicy), ids=lambda p: p.value)
def test_generator_exercises_every_path(policy: SelfTradePolicy) -> None:
    """Guard against a vacuous property test: the random ops must hit every interesting branch."""
    harness = BookHarness(policy)
    rng = random.Random(1234)
    kinds: Counter[str] = Counter()
    for _ in range(STEPS * 3):
        for event in harness.apply(random_op(rng)):
            kinds[type(event).__name__] += 1
            if isinstance(event, OrderCancelled | OrderRejected):
                kinds[event.reason.value] += 1
            if isinstance(event, OrderModified):
                kinds["modify_kept" if event.priority_kept else "modify_moved"] += 1
            if isinstance(event, Execution) and event.qty < 2:
                kinds["small_fill"] += 1
    required = {
        "Execution",
        "OrderAccepted",
        "user",
        "ioc_expired",
        "self_trade",
        "duplicate_order_id",
        "post_only_would_cross",
        "unknown_order",
        "modify_kept",
        "modify_moved",
    }
    missing = required - set(kinds)
    assert not missing, f"generator never produced: {missing}"
