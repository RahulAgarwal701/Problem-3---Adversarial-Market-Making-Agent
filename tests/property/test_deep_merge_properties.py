"""Seeded property tests for config overlay merging."""

from __future__ import annotations

import copy
import random

import pytest

from mm.config import deep_merge

pytestmark = pytest.mark.property

SEEDS = (11, 12, 13)
CASES = 500
MAX_DEPTH = 3
KEYS = ("a", "b", "c", "d")


def _tree(rng: random.Random, depth: int) -> dict[str, object]:
    node: dict[str, object] = {}
    for key in rng.sample(KEYS, rng.randint(0, len(KEYS))):
        if depth < MAX_DEPTH and rng.random() < 0.5:
            node[key] = _tree(rng, depth + 1)
        else:
            node[key] = rng.randint(0, 9)
    return node


def _leaves(tree: dict[str, object], prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], object]:
    out: dict[tuple[str, ...], object] = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            out.update(_leaves(value, (*prefix, key)))
        else:
            out[(*prefix, key)] = value
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_merge_laws(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(CASES):
        base, overlay = _tree(rng, 0), _tree(rng, 0)
        base_before, overlay_before = copy.deepcopy(base), copy.deepcopy(overlay)
        merged = deep_merge(base, overlay)

        assert base == base_before  # inputs untouched
        assert overlay == overlay_before
        assert deep_merge(base, {}) == base  # right identity
        assert deep_merge(merged, overlay) == merged  # idempotent overlay
        merged_leaves = _leaves(merged)
        for path, value in _leaves(overlay).items():
            assert merged_leaves[path] == value  # overlay leaves always win
