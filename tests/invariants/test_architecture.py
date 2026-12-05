"""Architecture rules enforced on the source tree (dependency inversion, information barrier,
determinism). Static: parses imports with ``ast``; nothing is executed."""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.support.paths import PACKAGE_DIR, SRC_DIR

pytestmark = pytest.mark.invariant

THIRD_PARTY_ALLOWED = {"pydantic": ("mm.config",)}
AGENT_PACKAGES = ("mm.strategy", "mm.signals", "mm.risk")
VENUE_AND_ACCOUNTING = ("mm.sim", "mm.book", "mm.metrics", "mm.cli", "mm.composition_root")
RANDOM_ALLOWED = {"mm.sim.rng"}
WALL_CLOCK_MODULES = {"time", "datetime"}
WALL_CLOCK_ALLOWED = {"mm.metrics.collector"}  # decision-latency measurement only (Phase 6)


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(SRC_DIR).with_suffix("").parts).removesuffix(".__init__")


def _sources() -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        yield _module_name(path), ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imports(tree: ast.Module) -> Iterator[tuple[str, int]]:
    """Absolute imported module names, with relative-import level (0 = absolute)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, 0
        elif isinstance(node, ast.ImportFrom):
            yield node.module or "", node.level


SOURCES = list(_sources())


def _within(name: str, packages: tuple[str, ...] | set[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in packages)


def test_no_relative_imports() -> None:
    offenders = [m for m, tree in SOURCES for _, level in _imports(tree) if level]
    assert not offenders


def test_domain_is_pure() -> None:
    for module, tree in SOURCES:
        if not _within(module, ("mm.domain",)):
            continue
        for name, _ in _imports(tree):
            root = name.split(".")[0]
            ok = root in sys.stdlib_module_names or _within(name, ("mm.domain",))
            assert ok, f"{module} imports {name}"


def test_agent_never_imports_venue_or_accounting() -> None:
    """I-14 information barrier: the agent side cannot reach the simulator, oracle or labels."""
    for module, tree in SOURCES:
        if not _within(module, AGENT_PACKAGES):
            continue
        for name, _ in _imports(tree):
            assert not _within(name, VENUE_AND_ACCOUNTING), f"{module} imports {name}"


def test_only_cli_imports_composition_root_and_only_main_imports_cli() -> None:
    for module, tree in SOURCES:
        for name, _ in _imports(tree):
            if name == "mm.composition_root":
                assert module == "mm.cli", module
            if name == "mm.cli":
                assert module == "mm.__main__", module


def test_random_only_in_rng_module() -> None:
    for module, tree in SOURCES:
        for name, _ in _imports(tree):
            if name.split(".")[0] in {"random", "secrets"}:
                assert module in RANDOM_ALLOWED, f"{module} imports {name}"


def test_no_wall_clock_in_simulation_logic() -> None:
    for module, tree in SOURCES:
        for name, _ in _imports(tree):
            if name.split(".")[0] in WALL_CLOCK_MODULES:
                assert module in WALL_CLOCK_ALLOWED, f"{module} imports {name}"


def test_third_party_imports_are_confined() -> None:
    for module, tree in SOURCES:
        for name, _ in _imports(tree):
            root = name.split(".")[0]
            if root in sys.stdlib_module_names or root == "mm":
                continue
            allowed = THIRD_PARTY_ALLOWED.get(root)
            assert allowed is not None, f"{module} imports unapproved package {name}"
            assert _within(module, allowed), f"{module} may not import {name}"
