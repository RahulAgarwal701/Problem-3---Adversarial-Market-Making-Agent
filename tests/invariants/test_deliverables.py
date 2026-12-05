"""Required repository layout and the SUBMISSION.md contract (800-word limit, schema)."""

from __future__ import annotations

import re

import pytest

from tests.support.paths import REPO_ROOT

pytestmark = pytest.mark.invariant

WORD_LIMIT = 800
REQUIRED_SECTIONS = (
    "1. Problem Definition",
    "2. Solution Approach",
    "3. User Interface Design",
    "4. System Architecture & Technical Approach",
    "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics",
    "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log",
)
REQUIRED_HEADER_FIELDS = (
    "Submission Header",
    "Candidate Name",
    "Institution & Roll Identifier",
    "GitHub Repository Link",
    "Target Commit Hash",
)


@pytest.mark.parametrize("name", ["README.md", "SUBMISSION.md", "Dockerfile", "src", "tests"])
def test_required_layout(name: str) -> None:
    assert (REPO_ROOT / name).exists()


def test_submission_within_word_limit() -> None:
    text = (REPO_ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    words = re.findall(r"\S+", text)
    assert len(words) <= WORD_LIMIT, f"SUBMISSION.md has {len(words)} words"


def test_submission_follows_schema() -> None:
    text = (REPO_ROOT / "SUBMISSION.md").read_text(encoding="utf-8")
    for field in (*REQUIRED_HEADER_FIELDS, *REQUIRED_SECTIONS):
        assert field in text, f"missing: {field}"
