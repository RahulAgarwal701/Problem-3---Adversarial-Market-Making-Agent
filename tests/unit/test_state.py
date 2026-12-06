"""mm.domain.state"""

from __future__ import annotations

import pytest

from mm.domain.errors import DomainValidationError
from mm.domain.state import IntensityParams, Markout, RunReport, ToxicityScore
from mm.domain.types import Nanos, OrderId, Qty, Side


@pytest.mark.parametrize(("level", "bias"), [(0.0, -1.0), (1.0, 1.0), (0.3, 0.0)])
def test_toxicity_score_bounds_accept(level: float, bias: float) -> None:
    assert ToxicityScore(level, bias).level == level


@pytest.mark.parametrize(("level", "bias"), [(-0.1, 0.0), (1.1, 0.0), (0.5, 1.5)])
def test_toxicity_score_bounds_reject(level: float, bias: float) -> None:
    with pytest.raises(DomainValidationError):
        ToxicityScore(level, bias)


@pytest.mark.parametrize(("a", "k"), [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0)])
def test_intensity_params_require_positive(a: float, k: float) -> None:
    with pytest.raises(DomainValidationError):
        IntensityParams(a, k)


def test_markout_requires_positive_horizon() -> None:
    m = Markout(OrderId(1), Nanos(0), Nanos(1), -0.5, Side.ASK, Qty(2), 1.5)
    assert (m.value_ticks, m.side, m.qty, m.edge_ticks, m.net_ticks) == (
        -0.5,
        Side.ASK,
        2,
        1.5,
        1.0,
    )
    with pytest.raises(DomainValidationError):
        Markout(OrderId(1), Nanos(0), Nanos(0), 0.0, Side.BID, Qty(1), 0.0)
    with pytest.raises(DomainValidationError):
        Markout(OrderId(1), Nanos(0), Nanos(1), 0.0, Side.BID, Qty(0), 0.0)


def test_run_report_perf_defaults_empty() -> None:
    report = RunReport("h", 1, {}, (), "d")
    assert dict(report.perf) == {}
