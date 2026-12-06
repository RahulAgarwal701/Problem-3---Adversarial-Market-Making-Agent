"""Builders for strategy inputs."""

from __future__ import annotations

from mm.domain.state import IntensityParams, QuoteContext, ToxicityScore
from mm.domain.types import Nanos


def make_ctx(
    *,
    fair: float = 100.0,
    sigma: float = 2.0,
    k: float = 1.5,
    position: int = 0,
    now: int = 0,
    level: float = 0.0,
    bias: float = 0.0,
    inventory_age: int = 0,
) -> QuoteContext:
    return QuoteContext(
        now=Nanos(now),
        fair=fair,
        sigma=sigma,
        intensity=IntensityParams(a=1.0, k=k),
        toxicity=ToxicityScore(level, bias),
        position=position,
        inventory_age_ns=inventory_age,
        book=None,
    )
