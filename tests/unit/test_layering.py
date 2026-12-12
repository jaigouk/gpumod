"""Layering guards: production modules must not depend on bench-only packages (gpumod-ht3l)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src" / "gpumod"
_PRODUCTION_FILES = [*sorted((_SRC / "services").rglob("*.py")), _SRC / "cli_watchdog.py"]


def _absolute_module(path: Path, node: ast.ImportFrom) -> str:
    """``from ..x import y`` in src/gpumod/a/b.py -> ``gpumod.x`` (relative imports count too)."""
    if node.level == 0:
        return node.module or ""
    package = ["gpumod", *path.relative_to(_SRC).parent.parts]
    base = package[: len(package) - (node.level - 1)]
    return ".".join([*base, node.module] if node.module else base)


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.append(_absolute_module(path, node))
    return names


def test_relative_import_resolves_to_absolute() -> None:
    node = ast.parse("from ..benchmarks import host_events").body[0]
    assert isinstance(node, ast.ImportFrom)
    assert _absolute_module(_SRC / "services" / "x.py", node) == "gpumod.benchmarks"


def test_production_file_list_is_not_empty() -> None:
    assert len(_PRODUCTION_FILES) > 10


@pytest.mark.parametrize("path", _PRODUCTION_FILES, ids=lambda p: str(p.relative_to(_SRC)))
def test_services_do_not_import_benchmarks(path: Path) -> None:
    offending = [
        m
        for m in _imported_modules(path)
        if m == "gpumod.benchmarks" or m.startswith("gpumod.benchmarks.")
    ]
    assert offending == [], f"{path.relative_to(_SRC)} imports {offending}"
