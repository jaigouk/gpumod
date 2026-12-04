"""Unit tests for scripts/run_benchmarks.py helpers (gpumod-ybxr)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "run_benchmarks.py"


def _load(name: str, path: Path) -> ModuleType:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rb = _load("_run_benchmarks_ybxr", _SCRIPT)

_GIB = 1073741824


def _make(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.truncate(size)


class TestGgufGb:
    def test_finds_file_under_bin_models_subdir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        _make(tmp_path / "bin" / "models" / "Qwen3.8-27B" / "m.gguf", 2 * _GIB)
        assert rb._gguf_gb("m.gguf") == pytest.approx(2.0)

    def test_flat_bin_still_works(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        _make(tmp_path / "bin" / "m.gguf", _GIB)
        assert rb._gguf_gb("m.gguf") == pytest.approx(1.0)

    def test_missing_file_is_none(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        assert rb._gguf_gb("absent.gguf") is None

    def test_empty_name_is_none(self) -> None:
        assert rb._gguf_gb("") is None
        assert rb._gguf_gb(None) is None

    def test_path_components_in_name_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        _make(tmp_path / "secret.gguf", _GIB)
        assert rb._gguf_gb("../secret.gguf") is None


class TestVerdictFile:
    def test_parse_args_accepts_verdict_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vf = tmp_path / "verdict.md"
        monkeypatch.setattr(
            sys,
            "argv",
            ["run_benchmarks.py", "--output-dir", str(tmp_path), "--verdict-file", str(vf)],
        )
        assert rb.parse_args().verdict_file == vf

    def test_read_verdict_strips_text(self, tmp_path: Path) -> None:
        vf = tmp_path / "verdict.md"
        vf.write_text("\n**Pick pi.**\n\n")
        assert rb._read_verdict(vf) == "**Pick pi.**"

    def test_read_verdict_none_when_not_given(self) -> None:
        assert rb._read_verdict(None) is None
