"""gpumod-hs69.18: extra mode dirs, mirroring the extra preset dirs design (hs69.17).

- ``GPUMOD_EXTRA_MODE_DIRS`` persists extra mode dirs for every command + MCP.
- ``init --mode-dir`` only asserts a dir is configured.
- Mode ids must be unique across dirs; the same file reached twice is fine.
- While a configured mode dir is missing, sync does not delete modes.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING

import pytest
import typer.testing

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

runner = typer.testing.CliRunner()


def _write_mode(directory: Path, mode_id: str, services: list[str] | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{mode_id}.yaml"
    path.write_text(f"id: {mode_id}\nname: {mode_id}\nservices: {services or []}\n")
    return path


def _write_preset(directory: Path, preset_id: str, port: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{preset_id}.yaml").write_text(
        f"id: {preset_id}\nname: {preset_id}\ndriver: llamacpp\nport: {port}\nvram_mb: 1024\n"
    )


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestExtraModeDirsSetting:
    def test_default_is_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from gpumod.config import GpumodSettings

        monkeypatch.delenv("GPUMOD_EXTRA_MODE_DIRS", raising=False)
        assert GpumodSettings().extra_mode_dirs == []

    def test_env_is_path_separated_and_expanded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from pathlib import Path

        from gpumod.config import GpumodSettings

        monkeypatch.setenv(
            "GPUMOD_EXTRA_MODE_DIRS", os.pathsep.join(["/opt/gpumod/m", "", "~/modes-x"])
        )
        assert GpumodSettings().extra_mode_dirs == [
            Path("/opt/gpumod/m"),
            Path.home() / "modes-x",
        ]

    def test_relative_entry_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from pydantic import ValidationError

        from gpumod.config import GpumodSettings

        monkeypatch.setenv("GPUMOD_EXTRA_MODE_DIRS", "modes-x")
        with pytest.raises(ValidationError, match="GPUMOD_EXTRA_MODE_DIRS.*absolute"):
            GpumodSettings()


# ---------------------------------------------------------------------------
# Dir builder + loader
# ---------------------------------------------------------------------------


class TestBuildModeDirs:
    def test_builtin_then_extras_and_missing_reported(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from gpumod.templates.modes import build_mode_dirs

        (tmp_path / "builtin").mkdir()
        (tmp_path / "extra").mkdir(mode=0o755)

        with caplog.at_level(logging.WARNING):
            result = build_mode_dirs(tmp_path / "builtin", [tmp_path / "extra", tmp_path / "gone"])

        assert result.dirs == [tmp_path / "builtin", tmp_path / "extra"]
        assert result.missing == [tmp_path / "gone"]
        assert "Extra mode directory not found" in caplog.text

    def test_world_writable_extra_mode_dir_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from gpumod.templates.modes import build_mode_dirs

        extra = tmp_path / "shared"
        extra.mkdir()
        extra.chmod(0o777)

        with caplog.at_level(logging.WARNING):
            build_mode_dirs(tmp_path / "nope", [extra])

        assert "world-writable" in caplog.text


class TestModeLoaderDuplicateIds:
    def test_same_id_in_two_dirs_raises_naming_both_files(self, tmp_path: Path) -> None:
        from gpumod.templates.modes import DuplicateModeIdError, ModeLoader

        first = _write_mode(tmp_path / "builtin", "code")
        second = _write_mode(tmp_path / "extra", "code")

        with pytest.raises(DuplicateModeIdError) as exc_info:
            ModeLoader(mode_dirs=[tmp_path / "builtin", tmp_path / "extra"]).discover_modes()

        assert issubclass(DuplicateModeIdError, ValueError)
        message = str(exc_info.value)
        assert "'code'" in message
        assert str(first.resolve()) in message
        assert str(second.resolve()) in message

    def test_same_file_through_overlapping_dirs_is_not_a_duplicate(self, tmp_path: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        _write_mode(tmp_path / "modes" / "sub", "code")

        modes = ModeLoader(
            mode_dirs=[tmp_path / "modes", tmp_path / "modes" / "sub", tmp_path / "modes"]
        ).discover_modes()

        assert [m.id for m in modes] == ["code"]


class TestSyncModesMissingDirs:
    async def test_deletes_skipped_when_loader_has_missing_dirs(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from gpumod.db import Database
        from gpumod.templates.modes import ModeLoader, sync_modes

        present = tmp_path / "present"
        gone = tmp_path / "gone"
        _write_mode(present, "kept")
        _write_mode(gone, "orphan")
        db = Database(tmp_path / "t.db")
        await db.connect()
        try:
            await sync_modes(db, ModeLoader(mode_dirs=[present, gone]))
            loader = ModeLoader(mode_dirs=[present], missing_dirs=[gone])
            with caplog.at_level(logging.WARNING):
                result = await sync_modes(db, loader)
            ids = {m.id for m in await db.list_modes()}
        finally:
            await db.close()

        assert ids == {"kept", "orphan"}
        assert result.deleted == 0
        assert result.deletes_skipped == 1
        assert "deletes skipped" in caplog.text
        assert str(gone) in caplog.text


# ---------------------------------------------------------------------------
# CLI end to end (real DB in tmp; built-in dirs patched to tmp)
# ---------------------------------------------------------------------------


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Built-in preset/mode dirs -> tmp; returns a setter for GPUMOD_EXTRA_MODE_DIRS."""
    from gpumod.config import _clear_settings_cache

    presets = tmp_path / "builtin-presets"
    modes = tmp_path / "builtin-modes"
    _write_preset(presets, "svc-a", 7901)
    modes.mkdir()
    monkeypatch.setattr("gpumod.cli._builtin_presets_dir", lambda: presets)
    monkeypatch.setattr("gpumod.cli._builtin_modes_dir", lambda: modes)
    monkeypatch.delenv("GPUMOD_EXTRA_PRESET_DIRS", raising=False)
    monkeypatch.delenv("GPUMOD_EXTRA_MODE_DIRS", raising=False)
    _clear_settings_cache()

    def _set(*extra: Path) -> None:
        monkeypatch.setenv("GPUMOD_EXTRA_MODE_DIRS", os.pathsep.join(str(d) for d in extra))
        _clear_settings_cache()

    yield _set
    _clear_settings_cache()


def _mode_ids_after_second_sync(db_path: Path) -> set[str]:
    from gpumod.cli import cli_context

    async def _ids() -> set[str]:
        async with cli_context(db_path=db_path) as ctx:
            return {m.id for m in await ctx.db.list_modes()}

    return asyncio.run(_ids())


class TestInitModeDir:
    def test_mode_from_setting_survives_second_sync(
        self, tmp_path: Path, dirs: Callable[..., None]
    ) -> None:
        from gpumod.cli import app

        extra = tmp_path / "ladder-modes"
        _write_mode(extra, "ladder", ["svc-a"])
        dirs(extra)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        assert "ladder" in _mode_ids_after_second_sync(db_path)

    def test_mode_dir_must_be_configured(self, tmp_path: Path, dirs: Callable[..., None]) -> None:
        from gpumod.cli import app

        extra = tmp_path / "ladder-modes"
        _write_mode(extra, "ladder", ["svc-a"])
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path), "--mode-dir", str(extra)])

        assert result.exit_code != 0
        assert "GPUMOD_EXTRA_MODE_DIRS" in "".join(result.output.split())
        assert not db_path.exists()

    def test_mode_dir_accepted_when_configured_and_repeatable(
        self, tmp_path: Path, dirs: Callable[..., None]
    ) -> None:
        from gpumod.cli import app

        _write_mode(tmp_path / "ma", "mode-a", ["svc-a"])
        _write_mode(tmp_path / "mb", "mode-b", ["svc-a"])
        dirs(tmp_path / "ma", tmp_path / "mb")
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app,
            [
                "init",
                "--db-path",
                str(db_path),
                "--mode-dir",
                str(tmp_path / "ma"),
                "--mode-dir",
                str(tmp_path / "mb"),
            ],
        )

        assert result.exit_code == 0, result.output
        assert {"mode-a", "mode-b"} <= _mode_ids_after_second_sync(db_path)

    def test_missing_mode_dir_option_fails(
        self, tmp_path: Path, dirs: Callable[..., None]
    ) -> None:
        from gpumod.cli import app

        db_path = tmp_path / "gpumod.db"
        result = runner.invoke(
            app, ["init", "--db-path", str(db_path), "--mode-dir", str(tmp_path / "nope")]
        )

        assert result.exit_code != 0
        assert not db_path.exists()

    def test_duplicate_mode_id_fails_init(self, tmp_path: Path, dirs: Callable[..., None]) -> None:
        from gpumod.cli import _builtin_modes_dir, app

        _write_mode(_builtin_modes_dir(), "code", ["svc-a"])
        extra = tmp_path / "ladder-modes"
        _write_mode(extra, "code", ["svc-a"])
        dirs(extra)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code != 0
        assert "Duplicatemodeid'code'" in "".join(result.output.split())

    def test_missing_configured_mode_dir_keeps_its_modes(
        self, tmp_path: Path, dirs: Callable[..., None], caplog: pytest.LogCaptureFixture
    ) -> None:
        import shutil

        from gpumod.cli import _builtin_modes_dir, app

        # A built-in mode keeps discovery non-empty, so sync reaches the delete
        # path (an all-empty discovery never deletes, by older design).
        _write_mode(_builtin_modes_dir(), "base", ["svc-a"])
        extra = tmp_path / "ladder-modes"
        _write_mode(extra, "ladder", ["svc-a"])
        dirs(extra)
        db_path = tmp_path / "gpumod.db"
        assert runner.invoke(app, ["init", "--db-path", str(db_path)]).exit_code == 0

        shutil.rmtree(extra)
        with caplog.at_level(logging.WARNING):
            ids = _mode_ids_after_second_sync(db_path)

        assert "ladder" in ids
        assert "deletes skipped" in caplog.text


class TestMcpModeDirs:
    async def test_mcp_mode_loader_includes_extra_mode_dirs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gpumod.config import _clear_settings_cache
        from gpumod.mcp_server import create_mcp_server, gpumod_lifespan

        extra = tmp_path / "ladder-modes"
        extra.mkdir()
        monkeypatch.setenv("GPUMOD_EXTRA_MODE_DIRS", str(extra))
        _clear_settings_cache()
        try:
            async with gpumod_lifespan(create_mcp_server(), db_path=tmp_path / "m.db") as ctx:
                assert extra in ctx["mode_loader"].mode_dirs
        finally:
            _clear_settings_cache()
