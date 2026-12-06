r"""Online volatility: time-decayed EWMA of realised variance rate, in ticks / sqrt(s).

Derivation
----------
For the arithmetic diffusion ``dS = sigma dW`` assumed by the quoting models, increments over an
interval ``dt`` satisfy ``E[(dS)^2] = sigma^2 dt``. Each observation therefore gives an unbiased
one-sample estimate of the variance *rate*

    y_i = (S_i - S_{i-1})^2 / dt_i        [ticks^2 / s],

whatever the (irregular) sampling interval. Recent samples matter more, so they are averaged
with an exponential weight that decays in *time*, not in sample count:

    alpha_i = 1 - exp(-dt_i ln 2 / H)      (H = half-life; a gap of H halves old information)
    m_i     = (1 - alpha_i) m_{i-1} + alpha_i y_i
    w_i     = (1 - alpha_i) w_{i-1} + alpha_i            (m_0 = w_0 = 0)

``w_i = 1 - prod(1 - alpha_j)`` is the total weight placed on real data. Starting from
``m_0 = 0`` biases ``m`` low during warm-up; dividing by ``w`` removes that bias exactly (the
same correction as Adam's), so

    sigma_hat = max( sqrt(m_i / w_i), floor ).

The floor keeps strategies from quoting a zero-width spread on a quiet tape, and is also the
value returned before the first increment.

Microstructure noise: observed prices are ``S_obs = S + eps`` (tick rounding, spread flicker), so
an increment over ``dt`` has ``E[(dS_obs)^2] = sigma^2 dt + 2 Var(eps)``; divided by ``dt`` the
noise term explodes as ``dt -> 0`` and sampling on every book update grossly overstates sigma.
Increments are therefore taken on a coarser clock: an update less than ``sample_interval`` after
the last sample point is ignored (the move is measured at the next accepted update, from the last
sample point). A timestamp earlier than the last one raises ``ClockRegressionError``.
Implements ``signals.base.VolatilityEstimator``.
"""

from __future__ import annotations

import math

from mm.domain.errors import ClockRegressionError
from mm.domain.types import NANOS_PER_SECOND, Nanos, require_int


class EwmaVolatility:
    def __init__(
        self, *, halflife_ns: int, floor_ticks_sqrt_s: float, sample_interval_ns: int
    ) -> None:
        require_int("halflife_ns", halflife_ns, minimum=1)
        require_int("sample_interval_ns", sample_interval_ns, minimum=1)
        self._interval = sample_interval_ns
        if not (math.isfinite(floor_ticks_sqrt_s) and floor_ticks_sqrt_s >= 0):
            raise ValueError("floor_ticks_sqrt_s must be finite and >= 0")
        self._decay_per_ns = math.log(2) / halflife_ns
        self._floor = floor_ticks_sqrt_s
        self._last_ts: int | None = None
        self._last_price = 0.0
        self._mean = 0.0
        self._weight = 0.0

    @property
    def samples_weight(self) -> float:
        """Total weight on real data, in [0, 1); 0 until the first increment."""
        return self._weight

    def update(self, ts: Nanos, fair: float) -> None:
        if not math.isfinite(fair):
            raise ValueError(f"fair must be finite, got {fair}")
        if self._last_ts is None:
            self._last_ts, self._last_price = ts, fair
            return
        dt = ts - self._last_ts
        if dt < 0:
            raise ClockRegressionError(f"volatility update at {ts} after {self._last_ts}")
        if dt < self._interval:
            return
        rate = (fair - self._last_price) ** 2 / (dt / NANOS_PER_SECOND)
        alpha = -math.expm1(-dt * self._decay_per_ns)
        self._mean += alpha * (rate - self._mean)
        self._weight += alpha * (1.0 - self._weight)
        self._last_ts, self._last_price = ts, fair

    def sigma(self) -> float:
        if self._weight == 0.0:
            return self._floor
        return max(math.sqrt(self._mean / self._weight), self._floor)
