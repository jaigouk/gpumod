"""gpumod-hs69.25: schema v5, ``sync_origins`` table (per-item YAML origin dir).

The v4 fixture below is a frozen copy of the schema as it shipped at v4, so the
upgrade test runs against a real v4 database, not a v5 one with a table dropped.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import aiosqlite
import pytest

from gpumod.db import Database
from gpumod.models import DriverType, Mode, Service

if TYPE_CHECKING:
    from pathlib import Path

# Frozen schema v4 DDL (copied from src/gpumod/db.py at schema v4). Do not edit.
_V4_DDL = """
CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS services (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    driver TEXT NOT NULL,
    port INTEGER,
    vram_mb INTEGER NOT NULL,
    sleep_mode TEXT NOT NULL DEFAULT 'none',
    health_endpoint TEXT DEFAULT '/health',
    model_id TEXT,
    unit_name TEXT,
    depends_on TEXT NOT NULL DEFAULT '[]',
    startup_timeout INTEGER NOT NULL DEFAULT 120,
    extra_config TEXT NOT NULL DEFAULT '{}',
    preflight_required INTEGER NOT NULL DEFAULT 0,
    compat TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS modes (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    total_vram_mb INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS mode_services (
    mode_id TEXT NOT NULL REFERENCES modes(id) ON DELETE CASCADE,
    service_id TEXT NOT NULL REFERENCES services(id) ON DELETE CASCADE,
    start_order INTEGER DEFAULT 0,
    PRIMARY KEY (mode_id, service_id)
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    description TEXT DEFAULT '',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS service_templates (
    service_id TEXT PRIMARY KEY REFERENCES services(id) ON DELETE CASCADE,
    unit_template TEXT NOT NULL,
    preset_template TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    parameters_b REAL,
    architecture TEXT,
    base_vram_mb INTEGER,
    kv_cache_per_1k_tokens_mb INTEGER,
    quantizations TEXT NOT NULL DEFAULT '[]',
    capabilities TEXT NOT NULL DEFAULT '[]',
    fetched_at TIMESTAMP,
    notes TEXT,
    kv_cache_profile TEXT
);
INSERT INTO schema_version (version) VALUES (4);
INSERT INTO services (id, name, driver, port, vram_mb, unit_name, extra_config)
    VALUES ('svc-a', 'A', 'llamacpp', 7901, 1024, 'svc-a.service', '{"unit_vars": {"k": 1}}');
INSERT INTO services (id, name, driver, port, vram_mb, unit_name)
    VALUES ('svc-b', 'B', 'vllm', 7902, 2048, 'svc-b.service');
INSERT INTO modes (id, name, description, total_vram_mb) VALUES ('m', 'M', 'desc', 3072);
INSERT INTO mode_services (mode_id, service_id, start_order) VALUES ('m', 'svc-a', 0);
INSERT INTO mode_services (mode_id, service_id, start_order) VALUES ('m', 'svc-b', 1);
INSERT INTO settings (key, value) VALUES ('current_mode', 'm');
INSERT INTO models (id, source, parameters_b) VALUES ('org/model', 'huggingface', 7.0);
"""


async def _version(db: Database) -> int:
    cursor = await db._ensure_conn().execute("SELECT version FROM schema_version")
    row = await cursor.fetchone()
    assert row is not None
    return int(row[0])


async def _tables(db: Database) -> set[str]:
    cursor = await db._ensure_conn().execute("SELECT name FROM sqlite_master WHERE type='table'")
    return {row[0] for row in await cursor.fetchall()}


class TestSchemaV5:
    async def test_fresh_db_is_v5_with_sync_origins(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "fresh.db") as db:
            assert await _version(db) == 5
            assert "sync_origins" in await _tables(db)

    async def test_real_v4_db_upgrades_without_data_loss(self, tmp_path: Path) -> None:
        db_path = tmp_path / "v4.db"
        async with aiosqlite.connect(db_path) as raw:
            await raw.executescript(_V4_DDL)
            await raw.commit()

        async with Database(db_path) as db:
            assert await _version(db) == 5
            assert "sync_origins" in await _tables(db)
            # Every v4 row survives, unchanged.
            services = {s.id: s for s in await db.list_services()}
            assert set(services) == {"svc-a", "svc-b"}
            assert services["svc-a"].port == 7901
            assert services["svc-a"].driver == DriverType.LLAMACPP
            assert services["svc-a"].extra_config == {"unit_vars": {"k": 1}}
            mode = await db.get_mode("m")
            assert mode is not None
            assert mode.services == ["svc-a", "svc-b"]
            assert mode.total_vram_mb == 3072
            assert await db.get_current_mode() == "m"
            assert await db.get_model("org/model") is not None
            # No origins are invented for pre-existing rows (unknown origin).
            assert await db.get_sync_origins("preset") == {}
            assert await db.get_sync_origins("mode") == {}

    async def test_upgrade_is_idempotent(self, tmp_path: Path) -> None:
        db_path = tmp_path / "v4.db"
        async with aiosqlite.connect(db_path) as raw:
            await raw.executescript(_V4_DDL)
            await raw.commit()

        async with Database(db_path) as db:
            await db.set_sync_origin("preset", "svc-a", "/opt/gpumod/presets")
        async with Database(db_path) as db:
            assert await _version(db) == 5
            assert await db.get_sync_origins("preset") == {"svc-a": "/opt/gpumod/presets"}


class TestSyncOriginCrud:
    async def test_set_get_overwrite(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            await db.set_sync_origin("preset", "svc-a", "/opt/a")
            await db.set_sync_origin("preset", "svc-a", "/opt/b")
            await db.set_sync_origin("mode", "svc-a", "/opt/m")

            assert await db.get_sync_origins("preset") == {"svc-a": "/opt/b"}
            assert await db.get_sync_origins("mode") == {"svc-a": "/opt/m"}

    async def test_delete_service_removes_its_preset_origin(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            await db.insert_service(
                Service(
                    id="svc-a",
                    name="A",
                    driver=DriverType.LLAMACPP,
                    port=7901,
                    vram_mb=1024,
                    unit_name="svc-a.service",
                )
            )
            await db.set_sync_origin("preset", "svc-a", "/opt/a")
            await db.set_sync_origin("mode", "svc-a", "/opt/m")  # same id, other kind

            await db.delete_service("svc-a")

            assert await db.get_sync_origins("preset") == {}
            assert await db.get_sync_origins("mode") == {"svc-a": "/opt/m"}

    async def test_delete_mode_removes_its_mode_origin(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            await db.insert_mode(Mode(id="m", name="M", services=[]))
            await db.set_sync_origin("mode", "m", "/opt/m")

            await db.delete_mode("m")

            assert await db.get_sync_origins("mode") == {}


class TestDowngradeReupgrade:
    """MAJOR 2: a v5 DB opened by a v4 build, then by v5 again, must not trust old origins.

    The v4 build sets the version to 4 and syncs without maintaining
    ``sync_origins``, so recorded origins can be stale (a preset moved dirs).
    On re-upgrade every origin is cleared -> unknown -> kept, never deleted.
    """

    async def test_reupgrade_clears_origins(self, tmp_path: Path) -> None:
        db_path = tmp_path / "d.db"
        async with Database(db_path) as db:
            await db.set_sync_origin("preset", "x", "/opt/gpumod/A")
            await db.set_sync_origin("mode", "m", "/opt/gpumod/modes")
        async with aiosqlite.connect(db_path) as raw:  # a v4 build ran
            await raw.execute("UPDATE schema_version SET version = 4")
            await raw.commit()

        async with Database(db_path) as db:
            assert await _version(db) == 5
            assert await db.get_sync_origins("preset") == {}
            assert await db.get_sync_origins("mode") == {}

    async def test_reviewer_repro_moved_preset_not_deleted(self, tmp_path: Path) -> None:
        import yaml

        from gpumod.templates.presets import PresetLoader, sync_presets

        a, b = tmp_path / "A", tmp_path / "B"
        a.mkdir()
        for pid, port in (("x", 7001), ("keep", 7002)):
            (a / f"{pid}.yaml").write_text(
                yaml.safe_dump(
                    {"id": pid, "name": pid, "driver": "llamacpp", "port": port, "vram_mb": 1}
                )
            )
        db_path = tmp_path / "d.db"
        async with Database(db_path) as db:
            await sync_presets(db, PresetLoader([a, b]))  # origin x = A
        b.mkdir()
        (a / "x.yaml").rename(b / "x.yaml")  # moved while a v4 build was in charge
        async with aiosqlite.connect(db_path) as raw:
            await raw.execute("UPDATE schema_version SET version = 4")
            await raw.commit()

        async with Database(db_path) as db:  # re-upgrade; only A configured
            result = await sync_presets(db, PresetLoader([a]))
            ids = {s.id for s in await db.list_services()}

        assert ids == {"x", "keep"}
        assert result.deleted == 0

    async def test_normal_reconnect_keeps_origins(self, tmp_path: Path) -> None:
        db_path = tmp_path / "d.db"
        async with Database(db_path) as db:
            await db.set_sync_origin("preset", "x", "/opt/gpumod/A")
        async with Database(db_path) as db:
            assert await db.get_sync_origins("preset") == {"x": "/opt/gpumod/A"}


class TestTransaction:
    """Minor 7: Database.transaction() = BEGIN IMMEDIATE ... COMMIT / ROLLBACK."""

    async def test_commits_on_success(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            await db.insert_mode(Mode(id="m", name="M", services=[]))
            async with db.transaction():
                assert db.in_transaction
                await db.delete_mode("m")
            assert not db.in_transaction
            assert await db.get_mode("m") is None

    async def test_rolls_back_on_error(self, tmp_path: Path) -> None:
        async with Database(tmp_path / "t.db") as db:
            await db.insert_mode(Mode(id="m", name="M", services=[]))
            await db.set_sync_origin("mode", "m", "/opt/m")
            with pytest.raises(RuntimeError):
                async with db.transaction():
                    await db.delete_mode("m")
                    raise RuntimeError("boom")
            assert not db.in_transaction
            assert await db.get_mode("m") is not None
            assert await db.get_sync_origins("mode") == {"m": "/opt/m"}
