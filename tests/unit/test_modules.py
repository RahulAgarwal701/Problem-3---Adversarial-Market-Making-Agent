"""Every module under src/mm imports cleanly and documents its responsibility."""

from __future__ import annotations

import importlib

import pytest

from tests.support.paths import PACKAGE_DIR, SRC_DIR

MODULES = sorted(
    ".".join(path.relative_to(SRC_DIR).with_suffix("").parts).removesuffix(".__init__")
    for path in PACKAGE_DIR.rglob("*.py")
    if path.name != "__main__.py"  # executes main() on import; covered in test_cli
)


def test_module_list_is_complete() -> None:
    assert "mm.domain.types" in MODULES
    assert "mm.composition_root" in MODULES
    assert len(MODULES) > 50


@pytest.mark.parametrize("name", MODULES)
def test_module_imports_and_has_docstring(name: str) -> None:
    module = importlib.import_module(name)
    assert module.__doc__, f"{name} has no module docstring"
    assert module.__doc__.strip()
