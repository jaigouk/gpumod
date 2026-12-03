"""gpumod-hs69.22: `gpumod discover` must not build a preset path from an
unvalidated generated id (path traversal). The id goes through the shared
``validate_service_id`` rule and the resolved file must stay in the presets dir.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from gpumod.cli_discover import _resolve_preset_path

if TYPE_CHECKING:
    from pathlib import Path


class TestResolvePresetPath:
    def test_plain_id(self, tmp_path: Path) -> None:
        assert _resolve_preset_path("qwen3-8b-q4", tmp_path) == (
            tmp_path.resolve() / "qwen3-8b-q4.yaml"
        )

    def test_valid_dotted_id(self, tmp_path: Path) -> None:
        # Dotted ids are valid since gpumod-hs69.16 (e.g. laguna-s-2.1-q2kxl).
        assert _resolve_preset_path("laguna-s-2.1-q2kxl", tmp_path) == (
            tmp_path.resolve() / "laguna-s-2.1-q2kxl.yaml"
        )

    @pytest.mark.parametrize(
        "bad_id",
        [
            "../../evil",
            "../evil",
            "..",
            "a/../../b",
            "/etc/evil",
            "sub/evil",
            ".hidden",
            "trailing.",
            "a b",
            "$(whoami)",
            "",
            "a\nb",
        ],
    )
    def test_unsafe_id_rejected(self, tmp_path: Path, bad_id: str) -> None:
        with pytest.raises(ValueError, match="Invalid service_id"):
            _resolve_preset_path(bad_id, tmp_path)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("bad_id", [None, 42, ["a"], {"a": 1}])
    def test_non_string_id_rejected(self, tmp_path: Path, bad_id: object) -> None:
        with pytest.raises(ValueError, match="Invalid service_id"):
            _resolve_preset_path(bad_id, tmp_path)

    def test_symlinked_escape_rejected(self, tmp_path: Path) -> None:
        # Defence in depth: even a valid id must resolve inside presets_dir.
        presets_dir = tmp_path / "presets"
        outside = tmp_path / "outside"
        presets_dir.mkdir()
        outside.mkdir()
        (presets_dir / "evil.yaml").symlink_to(outside / "evil.yaml")
        with pytest.raises(ValueError, match="outside"):
            _resolve_preset_path("evil", presets_dir)


class TestDiscoverShadowCheck:
    """gpumod-hs69.26: discover refuses an id whose unit would shadow another."""

    def test_shadowing_id_refused(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from gpumod.cli_discover import _check_new_preset_id
        from gpumod.services import unit_ownership
        from gpumod.services.unit_ownership import UnitShadowError

        vendor = tmp_path / "vendor"
        vendor.mkdir()
        (vendor / "pipewire.service").write_text("[Unit]\n")
        with (
            patch.object(unit_ownership, "unit_search_dirs", return_value=(vendor,)),
            pytest.raises(UnitShadowError, match="pipewire.service"),
        ):
            _check_new_preset_id("pipewire", tmp_path / "presets", unit_dir=tmp_path / "own")

    def test_free_id_returns_preset_path(self, tmp_path: Path) -> None:
        from unittest.mock import patch

        from gpumod.cli_discover import _check_new_preset_id
        from gpumod.services import unit_ownership

        with patch.object(unit_ownership, "unit_search_dirs", return_value=()):
            path = _check_new_preset_id(
                "qwen3-8b-q4", tmp_path / "presets", unit_dir=tmp_path / "own"
            )
        assert path == (tmp_path / "presets").resolve() / "qwen3-8b-q4.yaml"
