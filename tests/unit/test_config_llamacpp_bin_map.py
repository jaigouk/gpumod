"""Tests for the per-host llama.cpp build-tag map loader (gpumod-jvzz).

``config.load_llamacpp_bin_map`` reads the host's build-tag map (default
``~/.config/gpumod/llamacpp-bins.yaml``, overridable via
``GPUMOD_LLAMACPP_BIN_MAP_PATH``): a YAML mapping of build tag -> llama-server
path. Presets name builds by tag (``unit_vars.llamacpp_bin_tag``); each host
maps tags to its own absolute paths outside the repo.

Contract (PLAN.md, gpumod-jvzz):
- missing file -> empty map (tags then fail loudly at resolution, never silently)
- malformed content -> typed ``LlamaBinMapError``
- ``~`` / ``$HOME`` values are expanded so templates get absolute paths
- relative values are rejected: systemd user units need absolute ExecStart paths
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from gpumod.config import (
    GpumodSettings,
    LlamaBinMapError,
    _clear_settings_cache,
    load_llamacpp_bin_map,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    MonkeyPatch = pytest.MonkeyPatch

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    """Fresh settings singleton per test (see test_config.py)."""
    _clear_settings_cache()
    yield
    _clear_settings_cache()


@pytest.fixture
def bin_map_path(tmp_path: Path, monkeypatch: MonkeyPatch) -> Path:
    """Point GPUMOD_LLAMACPP_BIN_MAP_PATH at a per-test map file."""
    path = tmp_path / "llamacpp-bins.yaml"
    monkeypatch.setenv("GPUMOD_LLAMACPP_BIN_MAP_PATH", str(path))
    return path


# ---------------------------------------------------------------------------
# Missing file / defaults
# ---------------------------------------------------------------------------


class TestMissingFile:
    def test_missing_file_returns_empty_map(self, bin_map_path: Path) -> None:
        """No host map = empty map, not an error (host opts in by creating it)."""
        assert load_llamacpp_bin_map(bin_map_path) == {}

    def test_default_path_is_under_config(
        self, bin_map_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        """The default map path is ~/.config/gpumod/llamacpp-bins.yaml."""
        monkeypatch.delenv("GPUMOD_LLAMACPP_BIN_MAP_PATH", raising=False)
        settings = GpumodSettings()
        expected = Path.home() / ".config" / "gpumod" / "llamacpp-bins.yaml"
        assert settings.llamacpp_bin_map_path == expected

    def test_empty_file_returns_empty_map(self, bin_map_path: Path) -> None:
        """A map file that parses to null (empty) behaves like a missing file."""
        bin_map_path.write_text("", encoding="utf-8")
        assert load_llamacpp_bin_map(bin_map_path) == {}


# ---------------------------------------------------------------------------
# Valid maps
# ---------------------------------------------------------------------------

VALID_MAP = """\
# per-host llama.cpp build-tag map
muse-1.1.1: ~/bin/llama.cpp-v1.1.1/build/bin/llama-server
muse-1.1.1-native: $HOME/bin/llama.cpp-v1.1.1-src/build/bin/llama-server
reasoning-5839ba3: ~/bin/llama.cpp/build/bin/llama-server
"""


class TestValidMap:
    def test_loads_tags_and_expands_tilde(self, bin_map_path: Path) -> None:
        bin_map_path.write_text(VALID_MAP, encoding="utf-8")
        result = load_llamacpp_bin_map(bin_map_path)
        assert result["muse-1.1.1"] == str(
            Path.home() / "bin" / "llama.cpp-v1.1.1" / "build" / "bin" / "llama-server"
        )

    def test_loads_tags_and_expands_home_var(self, bin_map_path: Path) -> None:
        bin_map_path.write_text(VALID_MAP, encoding="utf-8")
        result = load_llamacpp_bin_map(bin_map_path)
        assert result["muse-1.1.1-native"] == str(
            Path.home() / "bin" / "llama.cpp-v1.1.1-src" / "build" / "bin" / "llama-server"
        )

    def test_settings_field_holds_loaded_map(
        self, bin_map_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        """get_settings() exposes the loaded map as settings.llamacpp_bin_map."""
        bin_map_path.write_text(VALID_MAP, encoding="utf-8")
        settings = GpumodSettings()
        assert settings.llamacpp_bin_map["reasoning-5839ba3"] == str(
            Path.home() / "bin" / "llama.cpp" / "build" / "bin" / "llama-server"
        )

    def test_settings_field_empty_when_no_file(
        self, tmp_path: Path, monkeypatch: MonkeyPatch
    ) -> None:
        """Missing host map: settings.llamacpp_bin_map is an empty dict."""
        # Point at a nonexistent path rather than unsetting the env var: a
        # developer machine may legitimately HAVE a live map at the default
        # ~/.config/gpumod/llamacpp-bins.yaml (gpumod-jvzz).
        monkeypatch.setenv("GPUMOD_LLAMACPP_BIN_MAP_PATH", str(tmp_path / "missing.yaml"))
        settings = GpumodSettings()
        assert settings.llamacpp_bin_map == {}


# ---------------------------------------------------------------------------
# Malformed maps -> typed error
# ---------------------------------------------------------------------------


class TestMalformedMap:
    def test_non_mapping_document_raises(self, bin_map_path: Path) -> None:
        bin_map_path.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError, match="mapping"):
            load_llamacpp_bin_map(bin_map_path)

    def test_non_string_value_raises(self, bin_map_path: Path) -> None:
        bin_map_path.write_text("muse-1.1.1: 42\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError, match="muse-1.1.1"):
            load_llamacpp_bin_map(bin_map_path)

    def test_empty_value_raises(self, bin_map_path: Path) -> None:
        bin_map_path.write_text('muse-1.1.1: ""\n', encoding="utf-8")
        with pytest.raises(LlamaBinMapError, match="muse-1.1.1"):
            load_llamacpp_bin_map(bin_map_path)

    def test_relative_path_raises(self, bin_map_path: Path) -> None:
        """A relative path can never exec from a systemd user unit — reject it."""
        bin_map_path.write_text("muse-1.1.1: bin/llama-server\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError, match="absolute"):
            load_llamacpp_bin_map(bin_map_path)

    @pytest.mark.parametrize(
        ("bad_value", "label"),
        [
            ("/opt/llama bin/llama-server", "whitespace"),
            ('/opt/llama"q"/bin/llama-server', "double quote"),
            ("/opt/llama's/bin/llama-server", "single quote"),
            ("/opt/llama\\bin/llama-server", "backslash"),
            ("/opt/llama%h/bin/llama-server", "percent specifier"),
        ],
    )
    def test_unsafe_characters_rejected(
        self, bin_map_path: Path, bad_value: str, label: str
    ) -> None:
        """ExecStart interpolates the resolved path UNQUOTED (WH M-1): values
        carrying whitespace, quotes, backslashes, or systemd % specifiers must
        be rejected at load time, mirroring the relative-path rejection."""
        bin_map_path.write_text(f"muse-1.1.1: {bad_value}\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError, match="unsafe"):
            load_llamacpp_bin_map(bin_map_path)

    def test_tilde_expanded_value_with_space_rejected(self, bin_map_path: Path) -> None:
        """The unsafe-character check runs on the EXPANDED value."""
        bin_map_path.write_text("muse-1.1.1: ~/bin/llama server/llama-server\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError, match="whitespace"):
            load_llamacpp_bin_map(bin_map_path)

    def test_broken_yaml_raises(self, bin_map_path: Path) -> None:
        bin_map_path.write_text("muse-1.1.1: [unclosed\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError):
            load_llamacpp_bin_map(bin_map_path)

    def test_non_string_tag_raises(self, bin_map_path: Path) -> None:
        bin_map_path.write_text("1: ~/bin/llama-server\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError, match="tag"):
            load_llamacpp_bin_map(bin_map_path)

    def test_malformed_map_fails_settings_loudly(self, bin_map_path: Path) -> None:
        """A malformed map must not silently load as partial/empty settings."""
        bin_map_path.write_text("muse-1.1.1: 42\n", encoding="utf-8")
        with pytest.raises(LlamaBinMapError):
            GpumodSettings()

    def test_error_is_typed(self) -> None:
        """The error is its own class, not a bare ValueError/RuntimeError."""
        assert issubclass(LlamaBinMapError, Exception)
        assert LlamaBinMapError.__name__ == "LlamaBinMapError"

    def test_no_map_env_var_interplay(self, bin_map_path: Path, monkeypatch: MonkeyPatch) -> None:
        """Env override wins over the default path (per-host testability)."""
        bin_map_path.write_text("t1: /opt/llama/llama-server\n", encoding="utf-8")
        monkeypatch.setenv("GPUMOD_LLAMACPP_BIN_MAP_PATH", str(bin_map_path))
        assert load_llamacpp_bin_map() == {"t1": "/opt/llama/llama-server"}
        assert "t1" in GpumodSettings().llamacpp_bin_map
        assert os.environ.get("GPUMOD_LLAMACPP_BIN_MAP_PATH") == str(bin_map_path)
