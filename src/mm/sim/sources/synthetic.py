"""Latent ("true") price process: regime-switching geometric Brownian motion with Merton jumps.

Per step of length ``dt`` (seconds), in regime ``r``:

* regime switch: leave ``r`` with probability ``1 - exp(-exit_rate_r * dt)`` (continuous-time
  Markov chain sampled on the grid); the next regime is drawn from ``r``'s ``next`` weights;
* diffusion: ``(mu_r - sigma_r^2 / 2) * dt + sigma_r * sqrt(dt) * Z``, ``Z ~ N(0, 1)``;
* jumps: ``N ~ Poisson(lambda_r * dt)`` log-jumps, each ``~ N(jump_mean_r, jump_std_r^2)``;
* ``log S`` accumulates the sum, so ``S`` stays strictly positive.

The switch is applied before the step, so a step's moments are those of its own regime.
Diffusion, jump and regime draws use three separate random streams: changing jump parameters
leaves the diffusion path and regime sequence unchanged (and vice versa for regime timing).
The path is generated up front, which is what lets the informed trader look ahead.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass

from mm.domain.protocols import RandomSource
from mm.domain.types import NANOS_PER_SECOND, Nanos, require_int

_MAX_REGIMES = 127  # regime indices are stored in a signed-byte array


@dataclass(frozen=True, slots=True)
class Regime:
    name: str
    drift_per_s: float
    vol_per_sqrt_s: float
    jump_rate_hz: float
    jump_mean_log: float
    jump_std_log: float
    exit_rate_hz: float
    next_weights: tuple[tuple[int, float], ...]
    """(index of next regime, weight) pairs; weights need not sum to one."""

    def __post_init__(self) -> None:
        if self.vol_per_sqrt_s < 0 or self.jump_rate_hz < 0 or self.jump_std_log < 0:
            raise ValueError(f"regime {self.name!r}: negative volatility, jump rate or jump std")
        if self.exit_rate_hz < 0:
            raise ValueError(f"regime {self.name!r}: negative exit rate")
        if self.exit_rate_hz > 0 and not self.next_weights:
            raise ValueError(f"regime {self.name!r}: can exit but has nowhere to go")


class LatentPath:
    """Pre-generated true price on a fixed grid. Implements ``sim.base.LatentPriceOracle``.

    ``latent_fair(ts)`` returns the value of the step containing ``ts`` (a step function);
    timestamps past the end clamp to the last value.
    """

    def __init__(
        self, step_ns: int, prices: array[float], regimes: array[int], names: Sequence[str]
    ) -> None:
        require_int("step_ns", step_ns, minimum=1)
        if len(prices) == 0 or len(prices) != len(regimes):
            raise ValueError("prices and regimes must be non-empty and equally long")
        self.step_ns = step_ns
        self._prices = prices
        self._regimes = regimes
        self._names = tuple(names)

    def __len__(self) -> int:
        return len(self._prices)

    def ts_of(self, index: int) -> Nanos:
        return Nanos(index * self.step_ns)

    def price_at(self, index: int) -> float:
        return self._prices[index]

    def regime_at(self, index: int) -> str:
        return self._names[self._regimes[index]]

    def _index(self, ts: Nanos) -> int:
        require_int("ts", ts, minimum=0)
        return min(ts // self.step_ns, len(self._prices) - 1)

    def latent_fair(self, ts: Nanos) -> float:
        return self._prices[self._index(ts)]


class RegimeSwitchingJumpGBM:
    def __init__(
        self,
        regimes: Sequence[Regime],
        initial_regime: int,
        *,
        s0: float,
        step_ns: int,
        diffusion_rng: RandomSource,
        jump_rng: RandomSource,
        regime_rng: RandomSource,
    ) -> None:
        if not 1 <= len(regimes) <= _MAX_REGIMES:
            raise ValueError(f"between 1 and {_MAX_REGIMES} regimes are supported")
        if not 0 <= initial_regime < len(regimes):
            raise ValueError("initial_regime out of range")
        if not (math.isfinite(s0) and s0 > 0):
            raise ValueError(f"s0 must be finite and positive, got {s0}")
        require_int("step_ns", step_ns, minimum=1)
        for regime in regimes:
            for idx, weight in regime.next_weights:
                if not 0 <= idx < len(regimes) or weight <= 0:
                    raise ValueError(f"regime {regime.name!r}: bad transition ({idx}, {weight})")
        self._regimes = tuple(regimes)
        self._initial = initial_regime
        self._s0 = s0
        self._step_ns = step_ns
        self._diffusion = diffusion_rng
        self._jumps = jump_rng
        self._switch = regime_rng

    def generate(self, steps: int) -> LatentPath:
        """Path with ``steps`` points at t = 0, dt, 2dt, ...; point 0 is ``s0``."""
        require_int("steps", steps, minimum=1)
        dt = self._step_ns / NANOS_PER_SECOND
        sqrt_dt = math.sqrt(dt)
        prices: array[float] = array("d", [self._s0])
        regimes: array[int] = array("b", [self._initial])
        log_s = math.log(self._s0)
        current = self._initial
        for _ in range(1, steps):
            current = self._maybe_switch(current, dt)
            regime = self._regimes[current]
            sigma = regime.vol_per_sqrt_s
            log_s += (regime.drift_per_s - 0.5 * sigma * sigma) * dt
            log_s += sigma * sqrt_dt * self._diffusion.gauss(0.0, 1.0)
            if regime.jump_rate_hz > 0:
                for _ in range(self._jumps.poisson(regime.jump_rate_hz * dt)):
                    log_s += self._jumps.gauss(regime.jump_mean_log, regime.jump_std_log)
            prices.append(math.exp(log_s))
            regimes.append(current)
        return LatentPath(self._step_ns, prices, regimes, [r.name for r in self._regimes])

    def _maybe_switch(self, current: int, dt: float) -> int:
        regime = self._regimes[current]
        if regime.exit_rate_hz == 0:
            return current
        if self._switch.random() >= -math.expm1(-regime.exit_rate_hz * dt):
            return current
        total = sum(weight for _, weight in regime.next_weights)
        pick = self._switch.random() * total
        for idx, weight in regime.next_weights:
            pick -= weight
            if pick < 0:
                return idx
        return regime.next_weights[-1][0]  # guard against float round-off at the boundary
