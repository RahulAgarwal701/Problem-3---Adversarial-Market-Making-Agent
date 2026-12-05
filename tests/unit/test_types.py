"""mm.domain.types"""

from __future__ import annotations

import math

import pytest

from mm.domain.errors import DomainValidationError
from mm.domain.types import FlowLabel, Side, require_finite, require_int


def test_side_sign_and_opposite() -> None:
    assert Side.BID.sign == 1
    assert Side.ASK.sign == -1
    assert Side.BID.opposite is Side.ASK
    assert Side.ASK.opposite is Side.BID


def test_flow_label_values_unique() -> None:
    values = [label.value for label in FlowLabel]
    assert len(values) == len(set(values))


@pytest.mark.parametrize("value", [0, 1, 10**30])
def test_require_int_accepts_ints_at_or_above_minimum(value: int) -> None:
    require_int("x", value, minimum=0)


@pytest.mark.parametrize("value", [1.0, True, "1", None])
def test_require_int_rejects_non_int(value: object) -> None:
    with pytest.raises(DomainValidationError, match="must be int"):
        require_int("x", value, minimum=0)


def test_require_int_rejects_below_minimum() -> None:
    with pytest.raises(DomainValidationError, match=">= 1"):
        require_int("x", 0, minimum=1)


@pytest.mark.parametrize("value", [0, 0.5, 1.0])
def test_require_finite_accepts_in_range(value: float) -> None:
    require_finite("x", value, low=0.0, high=1.0)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_require_finite_rejects_non_finite(value: float) -> None:
    with pytest.raises(DomainValidationError, match="finite"):
        require_finite("x", value, low=-math.inf, high=math.inf)


@pytest.mark.parametrize("value", [True, "0.5", None])
def test_require_finite_rejects_non_numbers(value: object) -> None:
    with pytest.raises(DomainValidationError, match="real number"):
        require_finite("x", value, low=0.0, high=1.0)


def test_require_finite_rejects_out_of_range() -> None:
    with pytest.raises(DomainValidationError, match=r"\[0.0, 1.0\]"):
        require_finite("x", 1.5, low=0.0, high=1.0)
