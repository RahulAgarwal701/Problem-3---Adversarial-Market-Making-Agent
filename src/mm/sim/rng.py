"""String-seeded, per-component random streams (DESIGN ADR-5).

The only module allowed to import ``random`` (enforced by tests/invariants/test_architecture.py).
``random.Random`` seeded with a ``str`` hashes it with SHA-512, so a stream depends only on
(root seed, component name): not on ``PYTHONHASHSEED``, creation order or other components.
Each name can be handed out once, so two components can never silently share a stream.
"""

from __future__ import annotations

import math
import random
from typing import Final

_KNUTH_MAX_LAMBDA: Final = 30.0  # keeps exp(-lambda) far from underflow


class SeededRandom:
    """Implements ``domain.protocols.RandomSource``."""

    def __init__(self, seed_material: str) -> None:
        self._rng = random.Random(seed_material)

    def random(self) -> float:
        return self._rng.random()

    def gauss(self, mu: float, sigma: float) -> float:
        return self._rng.gauss(mu, sigma)

    def expovariate(self, rate: float) -> float:
        if rate <= 0:
            raise ValueError(f"rate must be positive, got {rate}")
        return self._rng.expovariate(rate)

    def poisson(self, lam: float) -> int:
        """Exact Poisson draw. Knuth's method on chunks of at most 30: a sum of independent
        Poisson variables is Poisson, so chunking keeps exactness without underflow."""
        if lam < 0 or not math.isfinite(lam):
            raise ValueError(f"lam must be finite and >= 0, got {lam}")
        total = 0
        remaining = lam
        while remaining > 0:
            chunk = min(remaining, _KNUTH_MAX_LAMBDA)
            remaining -= chunk
            threshold = math.exp(-chunk)
            product = self._rng.random()
            while product > threshold:
                total += 1
                product *= self._rng.random()
        return total

    def randint(self, low: int, high: int) -> int:
        return self._rng.randint(low, high)


class StreamRngFactory:
    """Implements ``domain.protocols.RngFactory``."""

    def __init__(self, root_seed: int) -> None:
        self._root_seed = root_seed
        self._issued: set[str] = set()

    def for_component(self, name: str) -> SeededRandom:
        if not name:
            raise ValueError("component name must be non-empty")
        if name in self._issued:
            raise ValueError(f"random stream {name!r} was already issued; names must be unique")
        self._issued.add(name)
        return SeededRandom(f"{self._root_seed}:{name}")
