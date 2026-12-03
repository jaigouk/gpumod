"""Tests for gpumod.cli — CLI foundation (Typer app skeleton)."""

from __future__ import annotations

import json
from io import StringIO
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
import typer
import typer.testing

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

runner = typer.testing.CliRunner()


# ---------------------------------------------------------------------------
# App structure tests
# ---------------------------------------------------------------------------


class TestAppStructure:
    """Verify the Typer app and its registered subcommand groups."""

    def test_app_is_typer_instance(self) -> None:
        from gpumod.cli import app

        assert isinstance(app, typer.Typer)

    def test_app_has_service_subcommand(self) -> None:
        from gpumod.cli import app

        result = runner.invoke(app, ["service", "--help"])
        assert result.exit_code == 0
        assert "service" in result.output.lower()

    def test_app_has_mode_subcommand(self) -> None:
        from gpumod.cli import app

        result = runner.invoke(app, ["mode", "--help"])
        assert result.exit_code == 0
        assert "mode" in result.output.lower()

    def test_app_has_template_subcommand(self) -> None:
        from gpumod.cli import app

        result = runner.invoke(app, ["template", "--help"])
        assert result.exit_code == 0
        assert "template" in result.output.lower()

    def test_app_has_model_subcommand(self) -> None:
        from gpumod.cli import app

        result = runner.invoke(app, ["model", "--help"])
        assert result.exit_code == 0
        assert "model" in result.output.lower()


# ---------------------------------------------------------------------------
# Placeholder command tests
# ---------------------------------------------------------------------------


class TestPlaceholderCommands:
    """Verify placeholder status and init commands exist."""

    def test_status_command_exists(self) -> None:
        from gpumod.cli import app

        result = runner.invoke(app, ["status", "--help"])
        assert result.exit_code == 0

    def test_init_command_exists(self) -> None:
        from gpumod.cli import app

        result = runner.invoke(app, ["init", "--help"])
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# json_output helper tests
# ---------------------------------------------------------------------------


class TestJsonOutput:
    """Verify the json_output helper function."""

    def test_json_output_renders_dict_as_json(self, capsys: object) -> None:
        from gpumod.cli import json_output

        data = {"name": "test", "count": 42}
        result = json_output(data, as_json=True)
        assert result is None

        # json_output prints to stdout when as_json is True
        out = StringIO()
        with patch("sys.stdout", out):
            json_output(data, as_json=True)
        output = out.getvalue()
        parsed = json.loads(output)
        assert parsed == data

    def test_json_output_without_flag_returns_data(self) -> None:
        from gpumod.cli import json_output

        data = {"name": "test", "count": 42}
        result = json_output(data, as_json=False)
        assert result == data


# ---------------------------------------------------------------------------
# error_handler context manager tests
# ---------------------------------------------------------------------------


class TestErrorHandler:
    """Verify the error_handler context manager."""

    def test_error_handler_catches_runtime_error(self) -> None:
        # gpumod-p2gj: error_handler prints the error AND raises typer.Exit(1)
        # so shell automation sees a non-zero exit code.
        import pytest

        from gpumod.cli import error_handler

        console_mock = MagicMock()
        with pytest.raises(typer.Exit) as exc_info:  # noqa: SIM117
            with error_handler(console=console_mock):
                msg = "something went wrong"
                raise RuntimeError(msg)

        assert exc_info.value.exit_code == 1
        console_mock.print.assert_called_once()
        call_args = str(console_mock.print.call_args)
        assert "something went wrong" in call_args

    def test_error_handler_lets_system_exit_through(self) -> None:
        from gpumod.cli import error_handler

        console_mock = MagicMock()
        with (
            error_handler(console=console_mock),
            typer.testing.CliRunner().isolated_filesystem(),
        ):
            # SystemExit should propagate, not be caught
            pass

        # Test that SystemExit actually propagates
        import pytest

        with pytest.raises(SystemExit), error_handler(console=console_mock):
            raise SystemExit(1)


# ---------------------------------------------------------------------------
# run_async helper tests
# ---------------------------------------------------------------------------


class TestRunAsync:
    """Verify the run_async helper."""

    def test_run_async_helper_runs_coroutine(self) -> None:
        from gpumod.cli import run_async

        async def _coro() -> int:
            return 42

        result = run_async(_coro())
        assert result == 42


# ---------------------------------------------------------------------------
# create_context tests
# ---------------------------------------------------------------------------


class TestCreateContext:
    """Verify AppContext factory function."""

    def test_create_context_returns_app_context(self, tmp_path: Path) -> None:
        from gpumod.cli import AppContext, create_context, run_async

        db_path = tmp_path / "test.db"

        ctx = run_async(create_context(db_path=db_path))

        assert isinstance(ctx, AppContext)
        assert ctx.db is not None
        assert ctx.registry is not None
        assert ctx.lifecycle is not None
        assert ctx.vram is not None
        assert ctx.sleep is not None
        assert ctx.manager is not None
        assert ctx.model_registry is not None
        assert ctx.template_engine is not None
        assert ctx.preset_loader is not None

        # Clean up — close the database
        run_async(ctx.db.close())


# ---------------------------------------------------------------------------
# __main__ module tests
# ---------------------------------------------------------------------------


class TestMainModule:
    """Verify __main__.py entry point."""

    def test_main_module_invokes_app(self) -> None:
        """Verify that __main__.py imports and invokes app."""
        import importlib

        # Patch app() so it doesn't actually run the CLI
        with patch("gpumod.cli.app") as mock_app:
            # reload __main__ to trigger app()
            import gpumod.__main__

            mock_app.reset_mock()
            importlib.reload(gpumod.__main__)
            mock_app.assert_called_once()


# ---------------------------------------------------------------------------
# gpumod-zek3: `init --preset-dir` is wired through to the preset loader
# ---------------------------------------------------------------------------

_PRESET_YAML = """\
id: {id}
name: {id}
driver: llamacpp
port: {port}
vram_mb: 1024
"""


def _write_preset(directory: Path, preset_id: str, port: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{preset_id}.yaml").write_text(_PRESET_YAML.format(id=preset_id, port=port))


def _service_ids(db_path: Path) -> set[str]:
    import asyncio

    from gpumod.db import Database

    async def _ids() -> set[str]:
        db = Database(db_path)
        await db.connect()
        try:
            return {svc.id for svc in await db.list_services()}
        finally:
            await db.close()

    return asyncio.run(_ids())


@pytest.fixture
def builtin_presets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the CLI's built-in preset/mode dirs at empty tmp dirs; return the preset dir."""
    presets = tmp_path / "builtin"
    modes = tmp_path / "modes"
    presets.mkdir()
    modes.mkdir()
    monkeypatch.setattr("gpumod.cli._builtin_presets_dir", lambda: presets)
    monkeypatch.setattr("gpumod.cli._builtin_modes_dir", lambda: modes)
    return presets


@pytest.fixture
def extra_preset_dirs_setting(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Configure GPUMOD_EXTRA_PRESET_DIRS for the test; resets the settings singleton."""
    import os

    from gpumod.config import _clear_settings_cache

    def _set(*dirs: Path) -> None:
        monkeypatch.setenv("GPUMOD_EXTRA_PRESET_DIRS", os.pathsep.join(str(d) for d in dirs))
        _clear_settings_cache()

    monkeypatch.delenv("GPUMOD_EXTRA_PRESET_DIRS", raising=False)
    _clear_settings_cache()
    yield _set
    _clear_settings_cache()


def _service_ids_after_second_sync(db_path: Path) -> set[str]:
    """Open a fresh cli_context (which re-syncs presets) and list services."""
    import asyncio

    from gpumod.cli import cli_context

    async def _ids() -> set[str]:
        async with cli_context(db_path=db_path) as ctx:
            return {svc.id for svc in await ctx.db.list_services()}

    return asyncio.run(_ids())


@pytest.mark.usefixtures("builtin_presets")
class TestExtraPresetDirsSetting:
    """gpumod-hs69.17: extra preset dirs persist via GPUMOD_EXTRA_PRESET_DIRS."""

    def test_preset_from_setting_survives_second_sync(
        self, tmp_path: Path, extra_preset_dirs_setting: Callable[..., None]
    ) -> None:
        from gpumod.cli import app

        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "ladder-rung-1", 7901)
        extra_preset_dirs_setting(extra)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        assert "ladder-rung-1" in _service_ids(db_path)
        # The trap: the next command's sync used to delete it.
        assert "ladder-rung-1" in _service_ids_after_second_sync(db_path)

    def test_multiple_dirs_in_setting(
        self, tmp_path: Path, extra_preset_dirs_setting: Callable[..., None]
    ) -> None:
        from gpumod.cli import app

        _write_preset(tmp_path / "a", "rung-a", 7901)
        _write_preset(tmp_path / "b", "rung-b", 7902)
        extra_preset_dirs_setting(tmp_path / "a", tmp_path / "b")
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        assert {"rung-a", "rung-b"} <= _service_ids_after_second_sync(db_path)

    def test_init_preset_dir_must_be_configured_in_setting(
        self, tmp_path: Path, extra_preset_dirs_setting: Callable[..., None]
    ) -> None:
        # A flag-only dir would be loaded once and deleted by the next sync;
        # init refuses it and says how to persist it.
        from gpumod.cli import app

        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "ladder-rung-1", 7901)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app, ["init", "--db-path", str(db_path), "--preset-dir", str(extra)]
        )

        assert result.exit_code != 0
        compact = "".join(result.output.split())  # Rich may wrap mid-word
        assert "GPUMOD_EXTRA_PRESET_DIRS" in compact
        assert not db_path.exists()

    def test_init_preset_dir_accepted_when_configured(
        self, tmp_path: Path, extra_preset_dirs_setting: Callable[..., None]
    ) -> None:
        from gpumod.cli import app

        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "ladder-rung-1", 7901)
        extra_preset_dirs_setting(extra)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app, ["init", "--db-path", str(db_path), "--preset-dir", str(extra)]
        )

        assert result.exit_code == 0, result.output
        assert "ladder-rung-1" in _service_ids_after_second_sync(db_path)


class TestInitPresetDir:
    """`gpumod init` with preset dirs configured via the setting (real DB, tmp dirs).

    gpumod-hs69.17: --preset-dir no longer adds a directory by itself; it
    asserts the directory is configured in GPUMOD_EXTRA_PRESET_DIRS.
    """

    @pytest.fixture(autouse=True)
    def _setting(self, extra_preset_dirs_setting: Callable[..., None]) -> None:
        self.configure = extra_preset_dirs_setting

    def test_init_loads_preset_from_preset_dir(
        self, tmp_path: Path, builtin_presets: Path
    ) -> None:
        from gpumod.cli import app

        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "ladder-rung-1", 7901)
        self.configure(extra)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app, ["init", "--db-path", str(db_path), "--preset-dir", str(extra)]
        )

        assert result.exit_code == 0, result.output
        assert "ladder-rung-1" in _service_ids(db_path)

    def test_init_preset_dir_is_additional_to_builtin_dir(
        self, tmp_path: Path, builtin_presets: Path
    ) -> None:
        from gpumod.cli import app

        _write_preset(builtin_presets, "builtin-svc", 7902)
        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "ladder-rung-1", 7901)
        self.configure(extra)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app, ["init", "--db-path", str(db_path), "--preset-dir", str(extra)]
        )

        assert result.exit_code == 0, result.output
        assert {"builtin-svc", "ladder-rung-1"} <= _service_ids(db_path)

    def test_init_preset_dir_is_repeatable(self, tmp_path: Path, builtin_presets: Path) -> None:
        from gpumod.cli import app

        _write_preset(tmp_path / "ladder-a", "ladder-rung-1", 7901)
        _write_preset(tmp_path / "ladder-b", "ladder-rung-2", 7902)
        self.configure(tmp_path / "ladder-a", tmp_path / "ladder-b")
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app,
            [
                "init",
                "--db-path",
                str(db_path),
                "--preset-dir",
                str(tmp_path / "ladder-a"),
                "--preset-dir",
                str(tmp_path / "ladder-b"),
            ],
        )

        assert result.exit_code == 0, result.output
        assert {"ladder-rung-1", "ladder-rung-2"} <= _service_ids(db_path)

    def test_init_without_preset_dir_ignores_other_dirs(
        self, tmp_path: Path, builtin_presets: Path
    ) -> None:
        from gpumod.cli import app

        _write_preset(tmp_path / "ladder-presets", "ladder-rung-1", 7901)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        assert "ladder-rung-1" not in _service_ids(db_path)

    def test_init_missing_preset_dir_fails_loudly(
        self, tmp_path: Path, builtin_presets: Path
    ) -> None:
        # A typo'd --preset-dir must not be silently ignored (the original bug).
        from gpumod.cli import app

        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app,
            ["init", "--db-path", str(db_path), "--preset-dir", str(tmp_path / "nope")],
        )

        assert result.exit_code != 0
        assert not db_path.exists()

    def test_init_duplicate_preset_id_fails_naming_both_files(
        self, tmp_path: Path, builtin_presets: Path
    ) -> None:
        # zek3 review fix: a same-id preset must fail loudly, with no override.
        from gpumod.cli import app

        _write_preset(builtin_presets, "shared", 7902)
        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "shared", 7999)
        self.configure(extra)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(
            app, ["init", "--db-path", str(db_path), "--preset-dir", str(extra)]
        )

        assert result.exit_code != 0
        # Rich wraps long tmp paths, sometimes mid-word: compare without whitespace.
        compact = "".join(result.output.split())
        assert "Duplicatepresetid'shared'" in compact
        assert "builtin/shared.yaml" in compact
        assert "ladder-presets/shared.yaml" in compact
        assert "shared" not in _service_ids(db_path)


@pytest.mark.usefixtures("builtin_presets")
class TestPresetSyncSafety:
    """gpumod-hs69.17 review: syncs must not wipe presets they cannot see."""

    def test_missing_extra_dir_does_not_delete_its_presets(
        self,
        tmp_path: Path,
        extra_preset_dirs_setting: Callable[..., None],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # Unmounted disk / typo: the configured dir vanishes after init.
        import logging
        import shutil

        from gpumod.cli import app

        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "ladder-rung-1", 7901)
        extra_preset_dirs_setting(extra)
        db_path = tmp_path / "gpumod.db"
        assert runner.invoke(app, ["init", "--db-path", str(db_path)]).exit_code == 0

        shutil.rmtree(extra)
        with caplog.at_level(logging.WARNING):
            ids = _service_ids_after_second_sync(db_path)

        assert "ladder-rung-1" in ids
        assert "deletes skipped" in caplog.text
        assert str(extra) in caplog.text

    def test_duplicate_after_first_sync_leaves_db_unchanged_and_warns(
        self,
        tmp_path: Path,
        builtin_presets: Path,
        extra_preset_dirs_setting: Callable[..., None],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # Non-init path: a later command's sync hits a duplicate id.
        import logging

        from gpumod.cli import app

        _write_preset(builtin_presets, "builtin-svc", 7902)
        extra = tmp_path / "ladder-presets"
        _write_preset(extra, "ladder-rung-1", 7901)
        extra_preset_dirs_setting(extra)
        db_path = tmp_path / "gpumod.db"
        assert runner.invoke(app, ["init", "--db-path", str(db_path)]).exit_code == 0
        before = _service_ids(db_path)

        _write_preset(builtin_presets, "ladder-rung-1", 7999)  # now a duplicate id
        (builtin_presets / "builtin-svc.yaml").unlink()  # would be deleted by a sync
        with caplog.at_level(logging.WARNING):
            after = _service_ids_after_second_sync(db_path)

        assert after == before
        assert "Duplicate preset id 'ladder-rung-1'" in caplog.text
        assert "preset sync skipped" in caplog.text.lower()
        assert "database unchanged" in caplog.text.lower()


@pytest.mark.usefixtures("extra_preset_dirs_setting")
class TestInitReportsSyncCounts:
    """gpumod-hs69.19: init reports what the sync did, not 'loaded 0, skipped N'."""

    def test_first_init_reports_inserted(self, tmp_path: Path, builtin_presets: Path) -> None:
        from gpumod.cli import app

        _write_preset(builtin_presets, "svc-a", 7901)
        _write_preset(builtin_presets, "svc-b", 7902)
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        out = " ".join(result.output.split())
        assert "2 preset(s): 2 inserted, 0 updated, 0 unchanged, 0 deleted" in out
        assert "skipped" not in out.lower()

    def test_second_init_reports_unchanged(self, tmp_path: Path, builtin_presets: Path) -> None:
        from gpumod.cli import app

        _write_preset(builtin_presets, "svc-a", 7901)
        db_path = tmp_path / "gpumod.db"
        assert runner.invoke(app, ["init", "--db-path", str(db_path)]).exit_code == 0

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        out = " ".join(result.output.split())
        assert "1 preset(s): 0 inserted, 0 updated, 1 unchanged, 0 deleted" in out

    def test_init_reports_updates_and_deletes(self, tmp_path: Path, builtin_presets: Path) -> None:
        from gpumod.cli import app

        _write_preset(builtin_presets, "svc-a", 7901)
        _write_preset(builtin_presets, "svc-b", 7902)
        db_path = tmp_path / "gpumod.db"
        assert runner.invoke(app, ["init", "--db-path", str(db_path)]).exit_code == 0
        _write_preset(builtin_presets, "svc-a", 7999)  # changed port
        (builtin_presets / "svc-b.yaml").unlink()

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        out = " ".join(result.output.split())
        assert "1 preset(s): 0 inserted, 1 updated, 0 unchanged, 1 deleted" in out

    def test_init_reports_mode_counts(self, tmp_path: Path, builtin_presets: Path) -> None:
        from gpumod.cli import app

        _write_preset(builtin_presets, "svc-a", 7901)
        modes_dir = tmp_path / "modes"  # the builtin_presets fixture's empty modes dir
        (modes_dir / "m.yaml").write_text("id: m\nname: M\nservices: [svc-a]\n")
        db_path = tmp_path / "gpumod.db"

        result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        out = " ".join(result.output.split())
        assert "1 mode(s): 1 inserted, 0 updated, 0 unchanged, 0 deleted" in out
