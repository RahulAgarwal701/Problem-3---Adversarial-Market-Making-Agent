"""Exception hierarchy. Every error raised by ``mm`` derives from :class:`MMError`."""

from __future__ import annotations


class MMError(Exception):
    """Base class for all project errors."""


class DomainValidationError(MMError, ValueError):
    """A domain object was constructed with values that violate its invariants."""


class ConfigError(MMError):
    """Configuration could not be read or failed validation."""


class ClockRegressionError(MMError):
    """Simulated time was asked to move backwards (invariant I-7)."""


class BookError(MMError):
    """Illegal use of the order book storage (a bug in the caller, never bad market input)."""


class InvariantViolationError(MMError):
    """A runtime invariant from docs/DESIGN.md section 6 was violated."""
