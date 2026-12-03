"""gpumod-hs69.25: origin-aware preset/mode sync.

A sync deletes a stale item (YAML gone) only if the item's recorded origin dir
is one it is searching right now. Items from a dir that is configured but
missing, from a dir that is not configured in this run (e.g. a shell without
GPUMOD_EXTRA_PRESET_DIRS), or with no recorded origin (pre-v5 rows) are kept
with a warning that names ``gpumod prune``.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from gpumod.db import Database
from gpumod.models import DriverType, Mode, Service
from gpumod.templates.modes import ModeLoader, sync_modes
from gpumod.templates.presets import PresetLoader, sync_presets
from gpumod.templates.sync_origins import classify_stale

if TYPE_CHECKING:
    import pytest


def _preset(directory: Path, preset_id: str, port: int = 7901) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{preset_id}.yaml").write_text(
        yaml.safe_dump(
            {"id": preset_id, "name": preset_id, "driver": "llamacpp", "port": port, "vram_mb": 1}
        )
    )


def _mode(directory: Path, mode_id: str, services: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{mode_id}.yaml").write_text(
        yaml.safe_dump({"id": mode_id, "name": mode_id, "services": services})
    )


# ---------------------------------------------------------------------------
# Pure rule
# ---------------------------------------------------------------------------


class TestClassifyStale:
    def test_rules(self) -> None:
        searched = [Path("/opt/gpumod/presets"), Path("/opt/gpumod/extra")]
        missing = [Path("/mnt/usb/presets")]
        origins = {
            "gone-builtin": "/opt/gpumod/presets",
            "gone-extra": "/opt/gpumod/extra",
            "on-usb": "/mnt/usb/presets",
            "other-shell": "/opt/gpumod/ladder",
        }

        d = classify_stale(
            ["gone-builtin", "gone-extra", "on-usb", "other-shell", "pre-v5"],
            origins,
            searched=searched,
            missing=missing,
        )

        assert d.delete == ["gone-builtin", "gone-extra"]
        assert d.kept_missing == ["on-usb"]
        assert d.kept_unconfigured == ["other-shell"]
        assert d.kept_unknown == ["pre-v5"]
        assert d.kept == 3

    def test_paths_compared_resolved(self, tmp_path: Path) -> None:
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)

        d = classify_stale(["a"], {"a": str(real.resolve())}, searched=[link], missing=[])

        assert d.delete == ["a"]


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


async def _service_ids(db: Database) -> set[str]:
    return {s.id for s in await db.list_services()}


class TestPresetSyncOrigins:
    async def test_sync_records_origin_per_preset(self, tmp_path: Path) -> None:
        builtin, extra = tmp_path / "builtin", tmp_path / "extra"
        _preset(builtin, "b1")
        _preset(extra, "e1", 7902)
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, PresetLoader(preset_dirs=[builtin, extra]))

            assert await db.get_sync_origins("preset") == {
                "b1": str(builtin.resolve()),
                "e1": str(extra.resolve()),
            }

    async def test_run_without_extra_dir_keeps_its_services(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The hs69.25 bug: another shell / cron / IDE MCP without the env var.
        builtin, extra = tmp_path / "builtin", tmp_path / "extra"
        _preset(builtin, "b1")
        _preset(extra, "e1", 7902)
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, PresetLoader(preset_dirs=[builtin, extra]))

            with caplog.at_level(logging.WARNING):
                result = await sync_presets(db, PresetLoader(preset_dirs=[builtin]))

            assert await _service_ids(db) == {"b1", "e1"}
        assert result.deleted == 0
        assert result.deletes_skipped == 1
        assert "e1" in caplog.text
        assert "gpumod prune" in caplog.text

    async def test_removed_yaml_in_searched_dirs_still_deleted(self, tmp_path: Path) -> None:
        builtin, extra = tmp_path / "builtin", tmp_path / "extra"
        _preset(builtin, "b1")
        _preset(builtin, "b2", 7903)
        _preset(extra, "e1", 7902)
        _preset(extra, "e-stays", 7904)  # keep extra non-empty (empty-dir guard)
        loader = PresetLoader(preset_dirs=[builtin, extra])
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, loader)
            (builtin / "b2.yaml").unlink()
            (extra / "e1.yaml").unlink()

            result = await sync_presets(db, loader)

            assert await _service_ids(db) == {"b1", "e-stays"}
            assert set(await db.get_sync_origins("preset")) == {"b1", "e-stays"}
        assert result.deleted == 2

    async def test_unknown_origin_kept_with_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A pre-v5 row (no origin) whose YAML is not found is kept, not deleted.
        builtin = tmp_path / "builtin"
        _preset(builtin, "b1")
        async with Database(tmp_path / "t.db") as db:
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
            with caplog.at_level(logging.WARNING):
                result = await sync_presets(db, PresetLoader(preset_dirs=[builtin]))

            assert "legacy" in await _service_ids(db)
        assert result.deletes_skipped == 1
        assert "origin unknown" in caplog.text
        assert "gpumod prune" in caplog.text

    async def test_preset_moved_between_dirs_updates_origin(self, tmp_path: Path) -> None:
        a, b = tmp_path / "a", tmp_path / "b"
        _preset(a, "p1")
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, PresetLoader(preset_dirs=[a, b]))
            b.mkdir()
            (a / "p1.yaml").rename(b / "p1.yaml")
            await sync_presets(db, PresetLoader(preset_dirs=[a, b]))

            assert await db.get_sync_origins("preset") == {"p1": str(b.resolve())}


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


class TestModeSyncOrigins:
    async def test_mode_origin_recorded_and_unconfigured_kept(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        builtin, extra = tmp_path / "builtin", tmp_path / "extra"
        _mode(builtin, "m-b", [])
        _mode(extra, "m-e", [])
        async with Database(tmp_path / "t.db") as db:
            await sync_modes(db, ModeLoader(mode_dirs=[builtin, extra]))
            assert await db.get_sync_origins("mode") == {
                "m-b": str(builtin.resolve()),
                "m-e": str(extra.resolve()),
            }

            with caplog.at_level(logging.WARNING):
                result = await sync_modes(db, ModeLoader(mode_dirs=[builtin]))

            assert {m.id for m in await db.list_modes()} == {"m-b", "m-e"}
        assert result.deletes_skipped == 1
        assert "gpumod prune" in caplog.text

    async def test_removed_mode_yaml_in_searched_dir_deleted(self, tmp_path: Path) -> None:
        builtin = tmp_path / "builtin"
        _mode(builtin, "m1", [])
        _mode(builtin, "m2", [])
        loader = ModeLoader(mode_dirs=[builtin])
        async with Database(tmp_path / "t.db") as db:
            await sync_modes(db, loader)
            (builtin / "m2.yaml").unlink()

            result = await sync_modes(db, loader)

            assert {m.id for m in await db.list_modes()} == {"m1"}
        assert result.deleted == 1

    async def test_unknown_origin_mode_kept(self, tmp_path: Path) -> None:
        builtin = tmp_path / "builtin"
        _mode(builtin, "m1", [])
        async with Database(tmp_path / "t.db") as db:
            await db.insert_mode(Mode(id="manual", name="manual", services=[]))

            result = await sync_modes(db, ModeLoader(mode_dirs=[builtin]))

            assert {m.id for m in await db.list_modes()} == {"m1", "manual"}
        assert result.deletes_skipped == 1


# ---------------------------------------------------------------------------
# hs69.25 review: MAJOR findings (each from the reviewer's repro script)
# ---------------------------------------------------------------------------


class TestSearchedMeansScanned:
    """MAJOR 1: a dir the loader lists but that vanished before sync is not 'searched'."""

    async def test_extra_dir_vanishing_between_loader_and_sync_keeps_services(
        self, tmp_path: Path
    ) -> None:
        # gpumod watch reuses one loader; the extra dir is unmounted mid-watch.
        from gpumod.templates.presets import build_preset_dirs

        builtin, extra = tmp_path / "b", tmp_path / "e"
        _preset(builtin, "b1")
        _preset(extra, "e1", 7902)
        found = build_preset_dirs(builtin, [extra])
        loader = PresetLoader(found.dirs, missing_dirs=found.missing)
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, loader)
            shutil.rmtree(extra)

            result = await sync_presets(db, loader)

            assert await _service_ids(db) == {"b1", "e1"}
        assert result.deleted == 0
        assert result.kept_by_reason == {"missing": 1}

    async def test_mode_dir_vanishing_between_loader_and_sync_keeps_modes(
        self, tmp_path: Path
    ) -> None:
        builtin, extra = tmp_path / "mb", tmp_path / "me"
        _mode(builtin, "m-b", [])
        _mode(extra, "m-e", [])
        loader = ModeLoader(mode_dirs=[builtin, extra])
        async with Database(tmp_path / "t.db") as db:
            await sync_modes(db, loader)
            shutil.rmtree(extra)

            result = await sync_modes(db, loader)

            assert {m.id for m in await db.list_modes()} == {"m-b", "m-e"}
        assert result.deleted == 0


class TestMissingBuiltinNeverPrunable:
    """MAJOR 3: a missing built-in dir keeps its items as 'missing', not prunable."""

    async def test_missing_builtin_items_kept_missing_and_not_prunable(
        self, tmp_path: Path
    ) -> None:
        from gpumod.templates.presets import build_preset_dirs
        from gpumod.templates.prune import plan_prune

        builtin = tmp_path / "b"
        _preset(builtin, "b1")
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, PresetLoader([builtin]))
            shutil.rmtree(builtin)
            found = build_preset_dirs(builtin, [])
            loader = PresetLoader(found.dirs, missing_dirs=found.missing)

            result = await sync_presets(db, loader)
            plan = await plan_prune(db, loader, ModeLoader([]))

            assert await _service_ids(db) == {"b1"}
        assert found.missing == [builtin]
        assert result.kept_by_reason == {"missing": 1}
        assert plan.services == []


class TestManualOrigin:
    """MAJOR 4: DB-only items (gpumod mode create) carry the '<manual>' origin."""

    def test_classify_keeps_manual_silently_and_not_prunable(self) -> None:
        from gpumod.templates.sync_origins import MANUAL_ORIGIN

        d = classify_stale(["m"], {"m": MANUAL_ORIGIN}, searched=[Path("/opt/x")], missing=[])

        assert d.delete == []
        assert d.kept == 0
        assert d.prunable == []

    async def test_manual_mode_not_warned_or_deleted(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from gpumod.templates.sync_origins import MANUAL_ORIGIN

        builtin = tmp_path / "mb"
        _mode(builtin, "m1", [])
        async with Database(tmp_path / "t.db") as db:
            await db.insert_mode(Mode(id="mine", name="mine", services=[]))
            await db.set_sync_origin("mode", "mine", MANUAL_ORIGIN)

            with caplog.at_level(logging.WARNING):
                result = await sync_modes(db, ModeLoader(mode_dirs=[builtin]))

            assert {m.id for m in await db.list_modes()} == {"m1", "mine"}
        assert result.deletes_skipped == 0
        assert "mine" not in caplog.text

    def test_mode_create_records_manual_origin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        import typer.testing

        from gpumod.cli import app
        from gpumod.config import _clear_settings_cache
        from gpumod.templates.sync_origins import MANUAL_ORIGIN

        builtin, modes = tmp_path / "b", tmp_path / "m"
        _preset(builtin, "svc-a")
        modes.mkdir()
        monkeypatch.setattr("gpumod.cli._builtin_presets_dir", lambda: builtin)
        monkeypatch.setattr("gpumod.cli._builtin_modes_dir", lambda: modes)
        db_path = tmp_path / "gpumod.db"
        monkeypatch.setenv("GPUMOD_DB_PATH", str(db_path))
        _clear_settings_cache()
        try:
            r = typer.testing.CliRunner().invoke(
                app, ["mode", "create", "My Mode", "--services", "svc-a"]
            )
            assert r.exit_code == 0, r.output

            async def _origins() -> dict[str, str]:
                async with Database(db_path) as db:
                    return await db.get_sync_origins("mode")

            assert asyncio.run(_origins()) == {"my-mode": MANUAL_ORIGIN}
        finally:
            _clear_settings_cache()

    async def test_register_service_records_manual_origin(self, tmp_path: Path) -> None:
        from gpumod.services.registry import ServiceRegistry
        from gpumod.templates.sync_origins import MANUAL_ORIGIN

        async with Database(tmp_path / "t.db") as db:
            await ServiceRegistry(db).register_service(
                Service(
                    id="hand",
                    name="hand",
                    driver=DriverType.LLAMACPP,
                    port=7999,
                    vram_mb=1,
                    unit_name="hand.service",
                )
            )
            assert await db.get_sync_origins("preset") == {"hand": MANUAL_ORIGIN}


# ---------------------------------------------------------------------------
# hs69.25 review: minors
# ---------------------------------------------------------------------------


class TestNestedOrigins:
    """Minor 5: an origin under a searched dir counts as searched; not the reverse."""

    def test_origin_under_searched_dir_is_searched(self) -> None:
        d = classify_stale(
            ["a"],
            {"a": "/opt/gpumod/presets/llm"},
            searched=[Path("/opt/gpumod/presets")],
            missing=[],
        )
        assert d.delete == ["a"]

    def test_searched_dir_under_origin_is_not_full_search(self) -> None:
        # Only a sub-dir of the origin was scanned: the YAML may be elsewhere.
        d = classify_stale(
            ["a"],
            {"a": "/opt/gpumod/presets"},
            searched=[Path("/opt/gpumod/presets/llm")],
            missing=[],
        )
        assert d.delete == []
        assert d.kept_unconfigured == ["a"]

    def test_most_specific_root_wins(self) -> None:
        d = classify_stale(
            ["a"],
            {"a": "/opt/gpumod/presets/usb"},
            searched=[Path("/opt/gpumod/presets")],
            missing=[Path("/opt/gpumod/presets/usb")],
        )
        assert d.kept_missing == ["a"]


class TestEmptyOriginGuard:
    """Minor 6: an origin dir that yielded zero YAMLs this run gets deletes skipped."""

    async def test_empty_mountpoint_keeps_services(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        builtin, extra = tmp_path / "b", tmp_path / "e"
        _preset(builtin, "b1")
        _preset(extra, "e1", 7902)
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, PresetLoader([builtin, extra]))
            (extra / "e1.yaml").unlink()  # empty mountpoint left behind

            with caplog.at_level(logging.WARNING):
                result = await sync_presets(db, PresetLoader([builtin, extra]))

            assert await _service_ids(db) == {"b1", "e1"}
        assert result.deleted == 0
        assert result.kept_by_reason == {"empty": 1}
        assert "no YAML" in caplog.text

    async def test_non_empty_origin_still_deletes(self, tmp_path: Path) -> None:
        extra = tmp_path / "e"
        _preset(extra, "e1")
        _preset(extra, "e2", 7902)
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, PresetLoader([extra]))
            (extra / "e2.yaml").unlink()

            result = await sync_presets(db, PresetLoader([extra]))

            assert await _service_ids(db) == {"e1"}
        assert result.deleted == 1


class TestDeletePhaseTransaction:
    """Minor 7: the sync delete phase runs inside one BEGIN IMMEDIATE transaction."""

    async def test_sync_presets_deletes_inside_transaction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builtin = tmp_path / "b"
        _preset(builtin, "b1")
        _preset(builtin, "b2", 7902)
        async with Database(tmp_path / "t.db") as db:
            await sync_presets(db, PresetLoader([builtin]))
            (builtin / "b2.yaml").unlink()
            seen: list[bool] = []
            real_delete = db.delete_service

            async def spy(service_id: str) -> None:
                seen.append(db.in_transaction)
                await real_delete(service_id)

            monkeypatch.setattr(db, "delete_service", spy)
            await sync_presets(db, PresetLoader([builtin]))

        assert seen == [True]

    async def test_sync_modes_deletes_inside_transaction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builtin = tmp_path / "mb"
        _mode(builtin, "m1", [])
        _mode(builtin, "m2", [])
        async with Database(tmp_path / "t.db") as db:
            await sync_modes(db, ModeLoader([builtin]))
            (builtin / "m2.yaml").unlink()
            seen: list[bool] = []
            real_delete = db.delete_mode

            async def spy(mode_id: str) -> None:
                seen.append(db.in_transaction)
                await real_delete(mode_id)

            monkeypatch.setattr(db, "delete_mode", spy)
            await sync_modes(db, ModeLoader([builtin]))

        assert seen == [True]
