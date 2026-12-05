"""Long random sequences against the engine (ledger + audit, no O(n) reference)."""

from __future__ import annotations

import random

import pytest

from mm.book.matching import SelfTradePolicy
from tests.support.book_harness import BookHarness, random_op

pytestmark = pytest.mark.stress

STEPS = 50_000


@pytest.mark.parametrize("policy", list(SelfTradePolicy), ids=lambda p: p.value)
def test_long_run_invariants(policy: SelfTradePolicy) -> None:
    harness = BookHarness(policy, with_reference=False)
    rng = random.Random(2026)
    for _ in range(STEPS):
        harness.apply(random_op(rng))
    assert harness.events_seen > STEPS
