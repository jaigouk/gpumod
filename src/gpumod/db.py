"""SQLite database layer for gpumod.

Provides async CRUD operations for services, modes, settings, and state.
Uses aiosqlite with WAL mode and foreign keys enabled.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import aiosqlite

from gpumod.models import (
    DriverType,
    KVCacheProfile,
    Mode,
    ModelInfo,
    ModelSource,
    Service,
    ServiceTemplate,
    SleepMode,
)
from gpumod.validation import validate_extra_config, validate_model_id, validate_vram_mb

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 5

_CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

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
    notes TEXT
);

-- gpumod-hs69.25 (v5): the YAML search dir each synced preset/mode came
-- from, so a sync only deletes items whose origin dir it can see.
CREATE TABLE IF NOT EXISTS sync_origins (
    kind TEXT NOT NULL CHECK (kind IN ('preset', 'mode')),
    item_id TEXT NOT NULL,
    origin_dir TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (kind, item_id)
);
"""


class Database:
    """Async SQLite database wrapper for gpumod."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._in_tx = False

    async def connect(self) -> None:
        """Open the database connection and ensure the schema exists."""
        logger.debug("Connecting to database at %s", self._db_path)
        self._conn = await aiosqlite.connect(self._db_path)
        # Enable WAL mode for better concurrent read performance.
        await self._conn.execute("PRAGMA journal_mode=WAL")
        # Enable foreign key enforcement.
        await self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.row_factory = aiosqlite.Row

        # Read the stored version before anything bumps it (gpumod-hs69.25).
        previous_version = await self._stored_version()

        await self._conn.executescript(_CREATE_TABLES)

        # Migrations for databases created on an older schema. CREATE TABLE
        # IF NOT EXISTS above leaves pre-existing tables untouched, so any
        # column added after the initial release needs an ALTER here.
        await self._migrate_services_v3()
        await self._migrate_models_v4()
        await self._migrate_sync_origins_v5(previous_version)

        # Manage schema version: insert if empty, update if outdated.
        cursor = await self._conn.execute("SELECT COUNT(*) FROM schema_version")
        row = await cursor.fetchone()
        assert row is not None
        if row[0] == 0:
            await self._conn.execute(
                "INSERT INTO schema_version (version) VALUES (?)", (_SCHEMA_VERSION,)
            )
        else:
            await self._conn.execute("UPDATE schema_version SET version = ?", (_SCHEMA_VERSION,))
        await self._conn.commit()
        logger.debug("Database connected (schema v%d)", _SCHEMA_VERSION)

    async def _migrate_services_v3(self) -> None:
        """Add preflight_required + compat columns when missing (v2 → v3).

        Safe to run on any version: existing columns are detected via
        PRAGMA table_info and skipped, so re-running on a v3 DB is a no-op.
        """
        assert self._conn is not None
        cursor = await self._conn.execute("PRAGMA table_info(services)")
        columns = {row["name"] for row in await cursor.fetchall()}
        if "preflight_required" not in columns:
            await self._conn.execute(
                "ALTER TABLE services ADD COLUMN preflight_required INTEGER NOT NULL DEFAULT 0",
            )
        if "compat" not in columns:
            await self._conn.execute("ALTER TABLE services ADD COLUMN compat TEXT")

    async def _migrate_models_v4(self) -> None:
        """Add kv_cache_profile column to models table (v3 → v4).

        Safe to run on any version: existing column is detected via
        PRAGMA table_info and skipped, so re-running on a v4 DB is a no-op.
        """
        assert self._conn is not None
        cursor = await self._conn.execute("PRAGMA table_info(models)")
        columns = {row["name"] for row in await cursor.fetchall()}
        if "kv_cache_profile" not in columns:
            await self._conn.execute(
                "ALTER TABLE models ADD COLUMN kv_cache_profile TEXT",
            )

    async def _stored_version(self) -> int | None:
        """Schema version recorded in the file, or ``None`` for a new DB."""
        assert self._conn is not None
        cursor = await self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
        )
        if await cursor.fetchone() is None:
            return None
        cursor = await self._conn.execute("SELECT MAX(version) FROM schema_version")
        row = await cursor.fetchone()
        return int(row[0]) if row is not None and row[0] is not None else None

    async def _migrate_sync_origins_v5(self, previous_version: int | None) -> None:
        """Ensure ``sync_origins`` exists and is trustworthy (v4 → v5).

        The table is new in v5 (no column changes), so ``_CREATE_TABLES``
        already creates it on a v4 DB; this check makes the step explicit and
        fails loudly if it did not happen. Existing services/modes get no
        origin rows: their origin is "unknown" until the next sync that
        discovers them records it.

        Downgrade then re-upgrade (gpumod-hs69.25 review): a v4 build opening
        a v5 DB sets the version to 4 and syncs without maintaining
        ``sync_origins``, so recorded origins may be stale (a preset moved
        dirs). When the stored version is below 5 and origin rows exist, they
        are all cleared: every origin becomes unknown, which sync keeps.
        Safe to re-run.
        """
        assert self._conn is not None
        cursor = await self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sync_origins'"
        )
        if await cursor.fetchone() is None:
            msg = "schema v5 migration failed: sync_origins table missing"
            raise RuntimeError(msg)
        if previous_version is not None and previous_version < 5:
            cursor = await self._conn.execute("SELECT COUNT(*) FROM sync_origins")
            row = await cursor.fetchone()
            if row is not None and row[0]:
                await self._conn.execute("DELETE FROM sync_origins")
                logger.warning(
                    "Database was opened by an older gpumod (schema v%d); cleared %d "
                    "recorded preset/mode origin(s). Affected items are kept until a "
                    "sync finds their YAML again.",
                    previous_version,
                    row[0],
                )

    @property
    def in_transaction(self) -> bool:
        """True inside :meth:`transaction`."""
        return self._in_tx

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        """Run the body as one ``BEGIN IMMEDIATE`` transaction (gpumod-hs69.25).

        Takes the write lock up front, so another process cannot write between
        the body's reads and deletes. Commits on success, rolls back on error.
        Methods that normally commit per call defer to this transaction.
        """
        conn = self._ensure_conn()
        if self._in_tx:
            msg = "nested Database.transaction() is not supported"
            raise RuntimeError(msg)
        await conn.commit()  # close any implicit transaction first
        await conn.execute("BEGIN IMMEDIATE")
        self._in_tx = True
        try:
            yield
        except BaseException:
            await conn.rollback()
            raise
        else:
            await conn.commit()
        finally:
            self._in_tx = False

    async def _commit(self) -> None:
        """Commit unless inside :meth:`transaction` (which commits at its end)."""
        if not self._in_tx:
            await self._ensure_conn().commit()

    async def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
            logger.debug("Database connection closed")

    async def __aenter__(self) -> Database:
        await self.connect()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            msg = "Database is not connected. Call connect() first."
            raise RuntimeError(msg)
        return self._conn

    @staticmethod
    def _row_to_service(row: Any) -> Service:
        compat_raw = row["compat"]
        return Service(
            id=row["id"],
            name=row["name"],
            driver=DriverType(row["driver"]),
            port=row["port"],
            vram_mb=row["vram_mb"],
            sleep_mode=SleepMode(row["sleep_mode"]),
            health_endpoint=row["health_endpoint"],
            model_id=row["model_id"],
            unit_name=row["unit_name"],
            depends_on=json.loads(row["depends_on"]),
            startup_timeout=row["startup_timeout"],
            extra_config=json.loads(row["extra_config"]),
            preflight_required=bool(row["preflight_required"]),
            compat=json.loads(compat_raw) if compat_raw else None,
        )

    @staticmethod
    def _row_to_mode(row: Any) -> Mode:
        return Mode(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            total_vram_mb=row["total_vram_mb"],
        )

    @staticmethod
    def _row_to_service_template(row: Any) -> ServiceTemplate:
        return ServiceTemplate(
            service_id=row["service_id"],
            unit_template=row["unit_template"],
            preset_template=row["preset_template"],
        )

    @staticmethod
    def _row_to_model_info(row: Any) -> ModelInfo:
        profile_raw = row["kv_cache_profile"]
        return ModelInfo(
            id=row["id"],
            source=ModelSource(row["source"]),
            parameters_b=row["parameters_b"],
            architecture=row["architecture"],
            base_vram_mb=row["base_vram_mb"],
            kv_cache_per_1k_tokens_mb=row["kv_cache_per_1k_tokens_mb"],
            kv_cache_profile=(
                KVCacheProfile.model_validate_json(profile_raw)
                if profile_raw is not None
                else None
            ),
            quantizations=json.loads(row["quantizations"]),
            capabilities=json.loads(row["capabilities"]),
            fetched_at=row["fetched_at"],
            notes=row["notes"],
        )

    # ------------------------------------------------------------------
    # Services CRUD
    # ------------------------------------------------------------------

    async def list_services(self) -> list[Service]:
        """Return all services ordered by ID."""
        conn = self._ensure_conn()
        cursor = await conn.execute("SELECT * FROM services ORDER BY id")
        rows = await cursor.fetchall()
        result = [self._row_to_service(r) for r in rows]
        logger.debug("Listed %d services", len(result))
        return result

    async def get_service(self, service_id: str) -> Service | None:
        """Return a single service by ID, or None if not found."""
        conn = self._ensure_conn()
        cursor = await conn.execute("SELECT * FROM services WHERE id = ?", (service_id,))
        row = await cursor.fetchone()
        if row is None:
            logger.debug("Service %r not found", service_id)
            return None
        logger.debug("Retrieved service %r", service_id)
        return self._row_to_service(row)

    async def insert_service(self, service: Service) -> None:
        """Insert a service into the database."""
        validate_vram_mb(service.vram_mb)
        validate_extra_config(service.extra_config)
        conn = self._ensure_conn()
        await conn.execute(
            """
            INSERT INTO services
                (id, name, driver, port, vram_mb, sleep_mode, health_endpoint,
                 model_id, unit_name, depends_on, startup_timeout, extra_config,
                 preflight_required, compat)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                service.id,
                service.name,
                service.driver.value,
                service.port,
                service.vram_mb,
                service.sleep_mode.value,
                service.health_endpoint,
                service.model_id,
                service.unit_name,
                json.dumps(service.depends_on),
                service.startup_timeout,
                json.dumps(service.extra_config),
                int(service.preflight_required),
                json.dumps(service.compat) if service.compat is not None else None,
            ),
        )
        await conn.commit()
        logger.debug(
            "Inserted service %r (driver=%s, vram=%dMB)",
            service.id,
            service.driver.value,
            service.vram_mb,
        )

    async def update_service(self, service: Service) -> bool:
        """Update an existing service in the database.

        All columns except ``id`` and ``created_at`` are overwritten.

        Returns
        -------
        bool
            True if a row was updated, False if no service with that ID exists.
        """
        validate_vram_mb(service.vram_mb)
        validate_extra_config(service.extra_config)
        conn = self._ensure_conn()
        cursor = await conn.execute(
            """
            UPDATE services SET
                name = ?,
                driver = ?,
                port = ?,
                vram_mb = ?,
                sleep_mode = ?,
                health_endpoint = ?,
                model_id = ?,
                unit_name = ?,
                depends_on = ?,
                startup_timeout = ?,
                extra_config = ?,
                preflight_required = ?,
                compat = ?
            WHERE id = ?
            """,
            (
                service.name,
                service.driver.value,
                service.port,
                service.vram_mb,
                service.sleep_mode.value,
                service.health_endpoint,
                service.model_id,
                service.unit_name,
                json.dumps(service.depends_on),
                service.startup_timeout,
                json.dumps(service.extra_config),
                int(service.preflight_required),
                json.dumps(service.compat) if service.compat is not None else None,
                service.id,
            ),
        )
        await conn.commit()
        updated = cursor.rowcount > 0
        if updated:
            logger.debug(
                "Updated service %r (driver=%s, vram=%dMB)",
                service.id,
                service.driver.value,
                service.vram_mb,
            )
        else:
            logger.debug("No service found with id=%r to update", service.id)
        return updated

    async def delete_service(self, service_id: str) -> None:
        """Delete a service by ID."""
        conn = self._ensure_conn()
        await conn.execute("DELETE FROM services WHERE id = ?", (service_id,))
        await conn.execute(
            "DELETE FROM sync_origins WHERE kind = 'preset' AND item_id = ?", (service_id,)
        )
        await self._commit()
        logger.debug("Deleted service %r", service_id)

    # ------------------------------------------------------------------
    # Modes CRUD
    # ------------------------------------------------------------------

    async def _populate_mode_services(self, mode: Mode) -> Mode:
        """Populate the services list on a Mode from the junction table."""
        conn = self._ensure_conn()
        cursor = await conn.execute(
            "SELECT service_id FROM mode_services WHERE mode_id = ? ORDER BY start_order",
            (mode.id,),
        )
        rows = await cursor.fetchall()
        mode.services = [r["service_id"] for r in rows]
        return mode

    async def list_modes(self) -> list[Mode]:
        """Return all modes ordered by ID, with services populated."""
        conn = self._ensure_conn()
        cursor = await conn.execute("SELECT * FROM modes ORDER BY id")
        rows = await cursor.fetchall()
        result = [self._row_to_mode(r) for r in rows]
        for mode in result:
            await self._populate_mode_services(mode)
        logger.debug("Listed %d modes", len(result))
        return result

    async def get_mode(self, mode_id: str) -> Mode | None:
        """Return a single mode by ID, or None if not found."""
        conn = self._ensure_conn()
        cursor = await conn.execute("SELECT * FROM modes WHERE id = ?", (mode_id,))
        row = await cursor.fetchone()
        if row is None:
            logger.debug("Mode %r not found", mode_id)
            return None
        mode = self._row_to_mode(row)
        await self._populate_mode_services(mode)
        logger.debug("Retrieved mode %r", mode_id)
        return mode

    async def insert_mode(self, mode: Mode) -> None:
        """Insert a mode into the database."""
        conn = self._ensure_conn()
        await conn.execute(
            """
            INSERT INTO modes (id, name, description, total_vram_mb)
            VALUES (?, ?, ?, ?)
            """,
            (mode.id, mode.name, mode.description, mode.total_vram_mb),
        )
        await conn.commit()
        logger.debug("Inserted mode %r", mode.id)

    async def update_mode(self, mode: Mode) -> bool:
        """Update an existing mode in the database.

        Updates name, description, and total_vram_mb for the mode.
        The ``id`` and ``created_at`` columns are not modified.

        Returns
        -------
        bool
            True if a row was updated, False if no mode with that ID exists.
        """
        conn = self._ensure_conn()
        cursor = await conn.execute(
            """
            UPDATE modes SET
                name = ?,
                description = ?,
                total_vram_mb = ?
            WHERE id = ?
            """,
            (mode.name, mode.description, mode.total_vram_mb, mode.id),
        )
        await conn.commit()
        updated = cursor.rowcount > 0
        if updated:
            logger.debug(
                "Updated mode %r (name=%s, vram=%s)",
                mode.id,
                mode.name,
                mode.total_vram_mb,
            )
        else:
            logger.debug("No mode found with id=%r to update", mode.id)
        return updated

    async def delete_mode(self, mode_id: str) -> None:
        """Delete a mode by ID."""
        conn = self._ensure_conn()
        await conn.execute("DELETE FROM modes WHERE id = ?", (mode_id,))
        await conn.execute(
            "DELETE FROM sync_origins WHERE kind = 'mode' AND item_id = ?", (mode_id,)
        )
        await self._commit()
        logger.debug("Deleted mode %r", mode_id)

    async def get_mode_services(self, mode_id: str) -> list[Service]:
        """Return services for a mode, ordered by start_order."""
        conn = self._ensure_conn()
        cursor = await conn.execute(
            """
            SELECT s.*
            FROM services s
            JOIN mode_services ms ON s.id = ms.service_id
            WHERE ms.mode_id = ?
            ORDER BY ms.start_order
            """,
            (mode_id,),
        )
        rows = await cursor.fetchall()
        result = [self._row_to_service(r) for r in rows]
        logger.debug("Mode %r has %d services", mode_id, len(result))
        return result

    async def set_mode_services(
        self,
        mode_id: str,
        service_ids: list[str],
        orders: list[int] | None = None,
    ) -> None:
        """Replace the mode_services junction rows for a mode."""
        conn = self._ensure_conn()
        # Remove existing rows.
        await conn.execute("DELETE FROM mode_services WHERE mode_id = ?", (mode_id,))
        # Insert new rows.
        if orders is None:
            orders = list(range(len(service_ids)))
        for sid, order in zip(service_ids, orders, strict=True):
            await conn.execute(
                "INSERT INTO mode_services (mode_id, service_id, start_order) VALUES (?, ?, ?)",
                (mode_id, sid, order),
            )
        await conn.commit()
        logger.debug("Set %d services for mode %r", len(service_ids), mode_id)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Sync origins (gpumod-hs69.25)
    # ------------------------------------------------------------------

    async def get_sync_origins(self, kind: str) -> dict[str, str]:
        """Return ``{item_id: origin_dir}`` for *kind* (``"preset"`` or ``"mode"``)."""
        conn = self._ensure_conn()
        cursor = await conn.execute(
            "SELECT item_id, origin_dir FROM sync_origins WHERE kind = ?", (kind,)
        )
        return {str(row["item_id"]): str(row["origin_dir"]) for row in await cursor.fetchall()}

    async def set_sync_origin(self, kind: str, item_id: str, origin_dir: str) -> None:
        """Upsert the origin dir of one synced preset or mode."""
        conn = self._ensure_conn()
        await conn.execute(
            """
            INSERT INTO sync_origins (kind, item_id, origin_dir, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(kind, item_id) DO UPDATE SET
                origin_dir = excluded.origin_dir,
                updated_at = CURRENT_TIMESTAMP
            """,
            (kind, item_id, origin_dir),
        )
        await self._commit()

    async def get_setting(self, key: str, default: str | None = None) -> str | None:
        """Return the value for a setting key, or *default* if not found."""
        conn = self._ensure_conn()
        cursor = await conn.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = await cursor.fetchone()
        if row is None:
            return default
        return str(row["value"])

    async def set_setting(self, key: str, value: str, description: str = "") -> None:
        """Upsert a setting."""
        conn = self._ensure_conn()
        await conn.execute(
            """
            INSERT INTO settings (key, value, description, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                description = excluded.description,
                updated_at = CURRENT_TIMESTAMP
            """,
            (key, value, description),
        )
        await conn.commit()

    # ------------------------------------------------------------------
    # State: current mode
    # ------------------------------------------------------------------

    async def get_current_mode(self) -> str | None:
        """Return the current mode ID, or None if not set."""
        return await self.get_setting("current_mode")

    async def set_current_mode(self, mode_id: str) -> None:
        """Set the current mode ID."""
        await self.set_setting("current_mode", mode_id, description="Currently active mode")

    # ------------------------------------------------------------------
    # Service Templates CRUD
    # ------------------------------------------------------------------

    async def get_template(self, service_id: str) -> ServiceTemplate | None:
        """Return a service template by service_id, or None if not found."""
        conn = self._ensure_conn()
        cursor = await conn.execute(
            "SELECT * FROM service_templates WHERE service_id = ?", (service_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return self._row_to_service_template(row)

    async def insert_template(self, template: ServiceTemplate) -> None:
        """Insert a service template into the database."""
        conn = self._ensure_conn()
        await conn.execute(
            """
            INSERT INTO service_templates (service_id, unit_template, preset_template)
            VALUES (?, ?, ?)
            """,
            (template.service_id, template.unit_template, template.preset_template),
        )
        await conn.commit()

    async def delete_template(self, service_id: str) -> None:
        """Delete a service template by service_id."""
        conn = self._ensure_conn()
        await conn.execute("DELETE FROM service_templates WHERE service_id = ?", (service_id,))
        await conn.commit()

    # ------------------------------------------------------------------
    # Models CRUD
    # ------------------------------------------------------------------

    async def get_model(self, model_id: str) -> ModelInfo | None:
        """Return a model by ID, or None if not found."""
        validate_model_id(model_id)
        conn = self._ensure_conn()
        cursor = await conn.execute("SELECT * FROM models WHERE id = ?", (model_id,))
        row = await cursor.fetchone()
        if row is None:
            logger.debug("Model %r not found", model_id)
            return None
        logger.debug("Retrieved model %r", model_id)
        return self._row_to_model_info(row)

    async def list_models(self) -> list[ModelInfo]:
        """Return all models ordered by ID."""
        conn = self._ensure_conn()
        cursor = await conn.execute("SELECT * FROM models ORDER BY id")
        rows = await cursor.fetchall()
        result = [self._row_to_model_info(r) for r in rows]
        logger.debug("Listed %d models", len(result))
        return result

    async def insert_model(self, model: ModelInfo) -> None:
        """Insert a model into the database."""
        validate_model_id(model.id)
        conn = self._ensure_conn()
        await conn.execute(
            """
            INSERT INTO models
                (id, source, parameters_b, architecture, base_vram_mb,
                 kv_cache_per_1k_tokens_mb, kv_cache_profile, quantizations,
                 capabilities, fetched_at, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model.id,
                model.source.value,
                model.parameters_b,
                model.architecture,
                model.base_vram_mb,
                model.kv_cache_per_1k_tokens_mb,
                (
                    model.kv_cache_profile.model_dump_json()
                    if model.kv_cache_profile is not None
                    else None
                ),
                json.dumps(model.quantizations),
                json.dumps(model.capabilities),
                model.fetched_at,
                model.notes,
            ),
        )
        await conn.commit()
        logger.debug("Inserted model %r", model.id)

    async def update_model(self, model: ModelInfo) -> bool:
        """Update an existing model in the database.

        All columns except ``id`` are overwritten.

        Returns
        -------
        bool
            True if a row was updated, False if no model with that ID exists.
        """
        validate_model_id(model.id)
        conn = self._ensure_conn()
        cursor = await conn.execute(
            """
            UPDATE models SET
                source = ?,
                parameters_b = ?,
                architecture = ?,
                base_vram_mb = ?,
                kv_cache_per_1k_tokens_mb = ?,
                kv_cache_profile = ?,
                quantizations = ?,
                capabilities = ?,
                fetched_at = ?,
                notes = ?
            WHERE id = ?
            """,
            (
                model.source.value,
                model.parameters_b,
                model.architecture,
                model.base_vram_mb,
                model.kv_cache_per_1k_tokens_mb,
                (
                    model.kv_cache_profile.model_dump_json()
                    if model.kv_cache_profile is not None
                    else None
                ),
                json.dumps(model.quantizations),
                json.dumps(model.capabilities),
                model.fetched_at,
                model.notes,
                model.id,
            ),
        )
        await conn.commit()
        updated = cursor.rowcount > 0
        if updated:
            logger.debug("Updated model %r", model.id)
        else:
            logger.debug("No model found with id=%r to update", model.id)
        return updated

    async def delete_model(self, model_id: str) -> None:
        """Delete a model by ID."""
        conn = self._ensure_conn()
        await conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
        await conn.commit()
        logger.debug("Deleted model %r", model_id)
