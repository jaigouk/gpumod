"""gpumod-hs69.25: ``gpumod prune`` -- deliberately remove items origin-aware sync keeps.

Origin-aware sync never deletes a service/mode whose origin dir is not searched
in this run (or whose origin is unknown). ``gpumod prune`` lists those items and,
with ``--yes``, deletes them -- refusing services whose systemd unit is not
stopped, and the current mode. Items from a configured-but-missing dir are never
pruned. No systemctl is run: the unit-state function is injected / patched.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
import typer.testing
import yaml

from gpumod.db import Database
from gpumod.models import DriverType, Mode, Service
from gpumod.templates.modes import ModeLoader, sync_modes
from gpumod.templates.presets import PresetLoader, sync_presets
from gpumod.templates.prune import apply_prune, plan_prune

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator
    from pathlib import Path

runner = typer.testing.CliRunner()


def _preset(directory: Path, preset_id: str, port: int = 7901) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{preset_id}.yaml").write_text(
        yaml.safe_dump(
            {"id": preset_id, "name": preset_id, "driver": "llamacpp", "port": port, "vram_mb": 1}
        )
    )


def _mode(directory: Path, mode_id: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{mode_id}.yaml").write_text(
        yaml.safe_dump({"id": mode_id, "name": mode_id, "services": []})
    )


def _states(**by_unit: str) -> Callable[[str], Awaitable[str]]:
    async def unit_state(unit: str) -> str:
        return by_unit.get(unit, "inactive")

    return unit_state


async def _seed(tmp_path: Path, db: Database) -> tuple[PresetLoader, ModeLoader]:
    """builtin b1 + mode mb; extra e1/e2 + mode me (later unconfigured);
    usb u1 (later missing); a pre-v5 'legacy' service with no origin."""
    builtin, extra, usb = tmp_path / "builtin", tmp_path / "extra", tmp_path / "usb"
    mbuiltin, mextra = tmp_path / "mbuiltin", tmp_path / "mextra"
    _preset(builtin, "b1")
    _preset(extra, "e1", 7902)
    _preset(extra, "e2", 7903)
    _preset(usb, "u1", 7904)
    _mode(mbuiltin, "mb")
    _mode(mextra, "me")
    await sync_presets(db, PresetLoader(preset_dirs=[builtin, extra, usb]))
    await sync_modes(db, ModeLoader(mode_dirs=[mbuiltin, mextra]))
    await db.insert_service(
        Service(
            id="legacy",
            name="legacy",
            driver=DriverType.LLAMACPP,
            port=7999,
            vram_mb=1,
            unit_name="legacy.service",
        )
    )
    # This run: extra dirs not configured, usb configured but unmounted.
    shutil.rmtree(usb)
    return (
        PresetLoader(preset_dirs=[builtin], missing_dirs=[usb]),
        ModeLoader(mode_dirs=[mbuiltin]),
    )


class TestPlanPrune:
    async def test_lists_unconfigured_and_unknown_not_missing_or_discovered(
        self, tmp_path: Path
    ) -> None:
        async with Database(tmp_path / "t.db") as db:
            presets, modes = await _seed(tmp_path, db)

            plan = await plan_prune(db, presets, modes)

        by_id = {i.item_id: i for i in plan.services}
        assert set(by_id) == {"e1", "e2", "legacy"}  # not b1 (found), not u1 (missing dir)
        assert "not configured" in by_id["e1"].reason
        assert str((tmp_path / "extra").resolve()) in by_id["e1"].reason
        assert by_id["legacy"].reason == "origin unknown"
        assert [i.item_id for i in plan.modes] == ["me"]
        assert not plan.is_empty


class TestApplyPrune:
    async def test_deletes_stopped_refuses_running_and_current_mode(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            presets, modes = await _seed(tmp_path, db)
            await db.insert_mode(Mode(id="mx", name="mx", services=[]))  # unknown origin
            await db.set_current_mode("me")
            plan = await plan_prune(db, presets, modes)

            outcome = await apply_prune(
                db,
                plan,
                unit_state=_states(**{"e1.service": "active", "legacy.service": "unknown"}),
            )

            remaining = {s.id for s in await db.list_services()}
            remaining_modes = {m.id for m in await db.list_modes()}

        assert outcome.deleted_services == ["e2"]
        assert outcome.deleted_modes == ["mx"]
        refused = dict(outcome.refused)
        assert "active" in refused["e1"]
        assert "unknown" in refused["legacy"]
        assert "current mode" in refused["me"]
        assert remaining == {"b1", "e1", "u1", "legacy"}
        assert remaining_modes == {"mb", "me"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    from gpumod.config import _clear_settings_cache

    builtin = tmp_path / "builtin"
    modes = tmp_path / "modes"
    _preset(builtin, "b1")
    modes.mkdir()
    monkeypatch.setattr("gpumod.cli._builtin_presets_dir", lambda: builtin)
    monkeypatch.setattr("gpumod.cli._builtin_modes_dir", lambda: modes)
    monkeypatch.delenv("GPUMOD_EXTRA_PRESET_DIRS", raising=False)
    monkeypatch.delenv("GPUMOD_EXTRA_MODE_DIRS", raising=False)
    _clear_settings_cache()
    yield tmp_path
    _clear_settings_cache()


def _init_with_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """init with an extra preset dir, then drop the env var (the hs69.25 trap)."""
    from gpumod.cli import app
    from gpumod.config import _clear_settings_cache

    extra = tmp_path / "ladder"
    _preset(extra, "rung", 7950)
    monkeypatch.setenv("GPUMOD_EXTRA_PRESET_DIRS", os.pathsep.join([str(extra)]))
    _clear_settings_cache()
    db_path = tmp_path / "gpumod.db"
    assert runner.invoke(app, ["init", "--db-path", str(db_path)]).exit_code == 0
    monkeypatch.delenv("GPUMOD_EXTRA_PRESET_DIRS")
    _clear_settings_cache()
    return db_path


def _ids(db_path: Path) -> set[str]:
    async def _list() -> set[str]:
        async with Database(db_path) as db:
            return {s.id for s in await db.list_services()}

    return asyncio.run(_list())


@pytest.mark.usefixtures("cli_dirs")
class TestPruneCli:
    def test_run_without_env_keeps_extra_service(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The bug itself, end to end: a command without the env var.
        import logging

        from gpumod.cli import app

        db_path = _init_with_extra(tmp_path, monkeypatch)
        with caplog.at_level(logging.WARNING):
            result = runner.invoke(app, ["init", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        assert "rung" in _ids(db_path)
        assert "gpumod prune" in caplog.text

    def test_prune_without_yes_only_lists(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gpumod.cli import app

        db_path = _init_with_extra(tmp_path, monkeypatch)
        with patch("gpumod.cli_prune.get_unit_state", new=AsyncMock(return_value="inactive")):
            result = runner.invoke(app, ["prune", "--db-path", str(db_path)])

        assert result.exit_code == 0, result.output
        out = " ".join(result.output.split())
        assert "rung" in out
        assert "--yes" in out
        assert "rung" in _ids(db_path)

    def test_prune_yes_deletes_stopped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gpumod.cli import app

        db_path = _init_with_extra(tmp_path, monkeypatch)
        state = AsyncMock(return_value="inactive")
        with patch("gpumod.cli_prune.get_unit_state", new=state):
            result = runner.invoke(app, ["prune", "--db-path", str(db_path), "--yes"])

        assert result.exit_code == 0, result.output
        assert _ids(db_path) == {"b1"}
        state.assert_awaited_with("rung.service")

    def test_prune_yes_refuses_running(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from gpumod.cli import app

        db_path = _init_with_extra(tmp_path, monkeypatch)
        with patch("gpumod.cli_prune.get_unit_state", new=AsyncMock(return_value="active")):
            result = runner.invoke(app, ["prune", "--db-path", str(db_path), "--yes"])

        assert result.exit_code == 1
        out = " ".join(result.output.split())
        assert "rung" in out
        assert "active" in out
        assert "rung" in _ids(db_path)

    def test_nothing_to_prune(self, tmp_path: Path) -> None:
        from gpumod.cli import app

        db_path = tmp_path / "gpumod.db"
        assert runner.invoke(app, ["init", "--db-path", str(db_path)]).exit_code == 0

        result = runner.invoke(app, ["prune", "--db-path", str(db_path), "--yes"])

        assert result.exit_code == 0, result.output
        assert "Nothing to prune" in result.output


class TestPruneModesReferences:
    """Minors 9/10: show which modes use a service; refuse one in the current mode."""

    async def test_plan_lists_referencing_modes(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            presets, modes = await _seed(tmp_path, db)
            await db.insert_mode(Mode(id="uses-e1", name="u", services=["e1"]))
            await db.set_mode_services("uses-e1", ["e1"])

            plan = await plan_prune(db, presets, modes)

        by_id = {i.item_id: i for i in plan.services}
        assert by_id["e1"].referenced_by == ["uses-e1"]
        assert by_id["e2"].referenced_by == []

    async def test_refuses_service_in_current_mode(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            presets, modes = await _seed(tmp_path, db)
            await db.insert_mode(Mode(id="live", name="live", services=["e2"]))
            await db.set_mode_services("live", ["e2"])
            await db.set_sync_origin("mode", "live", "<manual>")
            await db.set_current_mode("live")
            plan = await plan_prune(db, presets, modes)

            outcome = await apply_prune(db, plan, unit_state=_states())

            remaining = {s.id for s in await db.list_services()}

        assert "e2" in remaining
        assert "current mode" in dict(outcome.refused)["e2"]

    def test_cli_mentions_unit_files_and_doctor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_dirs: Path
    ) -> None:
        from gpumod.cli import app

        db_path = _init_with_extra(tmp_path, monkeypatch)
        with patch("gpumod.cli_prune.get_unit_state", new=AsyncMock(return_value="inactive")):
            result = runner.invoke(app, ["prune", "--db-path", str(db_path)])

        out = " ".join(result.output.split())
        assert "unit files" in out
        assert "gpumod doctor units" in out
