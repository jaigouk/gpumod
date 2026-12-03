"""YAML preset loader for gpumod service configurations.

Loads YAML preset files and converts them into PresetConfig and Service
model objects. Uses ``yaml.safe_load()`` exclusively for security.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import yaml

from gpumod.models import PresetConfig, Service
from gpumod.templates.search_dirs import SearchDirs, build_search_dirs
from gpumod.templates.sync_origins import (
    Discovery,
    classify_stale,
    record_origins,
    roots_from_discovery,
    stale_service_ids,
    warn_kept,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from gpumod.db import Database


def build_preset_dirs(builtin: Path, extra: Iterable[Path]) -> SearchDirs:
    """Preset search dirs: the built-in dir, then the extra dirs (gpumod-hs69.17).

    Shared by the CLI (``create_context``) and the MCP server. Pass
    ``.missing`` to :class:`PresetLoader` so :func:`sync_presets` skips
    deletes while a configured dir is missing. See
    :func:`gpumod.templates.search_dirs.build_search_dirs`.
    """
    return build_search_dirs(builtin, extra, kind="preset")


class DuplicatePresetIdError(ValueError):
    """Two distinct preset files declare the same preset ``id`` (gpumod-zek3).

    Raised instead of letting one silently override the other, e.g. a preset
    in ``gpumod init --preset-dir`` shadowing a built-in preset.
    """

    def __init__(self, preset_id: str, first: Path, second: Path) -> None:
        self.preset_id = preset_id
        self.first = first
        self.second = second
        super().__init__(
            f"Duplicate preset id {preset_id!r}: defined in both {first} and {second}. "
            "Preset ids must be unique across all preset directories; "
            "rename one of them."
        )


@dataclass
class PresetSyncResult:
    """Result of a preset sync operation."""

    inserted: int
    updated: int
    unchanged: int
    deleted: int
    # gpumod-hs69.17/25: services that would have been deleted but were kept,
    # in total and by reason ("missing", "empty", "unconfigured", "unknown").
    deletes_skipped: int = 0
    kept_by_reason: dict[str, int] = field(default_factory=dict)


async def sync_presets(db: Database, loader: PresetLoader) -> PresetSyncResult:
    """Sync YAML presets into the database.

    YAML files are the source of truth.  For each preset discovered by *loader*:
    - If it doesn't exist in the DB, insert it.
    - If it exists but fields differ, update it.
    - If it exists and matches, skip it.

    Services in the DB whose IDs match a known preset naming pattern
    (i.e. they were previously synced from a YAML file) but no longer
    have a corresponding YAML file are deleted only when their recorded
    origin dir was scanned in this run and yielded YAML (gpumod-hs69.25).
    Others (missing or empty dir, dir not configured now, unknown origin)
    are kept with a warning and counted in ``deletes_skipped`` /
    ``kept_by_reason``; ``<manual>`` items are left alone. See
    :mod:`gpumod.templates.sync_origins`.

    Returns a :class:`PresetSyncResult` with counts.
    """
    discovery = loader.discover_presets_with_origins()
    presets = [preset for preset, _ in discovery.items]
    preset_ids = {p.id for p in presets}

    inserted = 0
    updated = 0
    unchanged = 0
    deleted = 0

    for preset in presets:
        svc = loader.to_service(preset)
        existing = await db.get_service(svc.id)

        if existing is None:
            await db.insert_service(svc)
            inserted += 1
        elif _service_differs(existing, svc):
            await db.update_service(svc)
            updated += 1
        else:
            unchanged += 1

    # Delete DB services that came from presets but whose YAML was removed.
    # Only delete services whose unit_name matches the preset convention
    # ("{id}.service") — manually created services are left alone.
    # gpumod-hs69.25: record where each preset came from, then delete a stale
    # service only if its origin dir was actually scanned in this run and
    # yielded YAML (see gpumod.templates.sync_origins). The read-classify-
    # delete phase is one BEGIN IMMEDIATE transaction, so a concurrent sync
    # cannot interleave.
    origins = await db.get_sync_origins("preset")
    await record_origins(db, "preset", ((p.id, d) for p, d in discovery.items), origins)
    roots = roots_from_discovery(discovery, loader.missing_dirs)
    async with db.transaction():
        stale_ids = stale_service_ids(await db.list_services(), preset_ids)
        decision = classify_stale(
            stale_ids, origins, searched=roots.searched, missing=roots.missing, empty=roots.empty
        )
        for service_id in decision.delete:
            await db.delete_service(service_id)
            deleted += 1
    warn_kept("preset", decision, origins, roots)

    return PresetSyncResult(
        inserted=inserted,
        updated=updated,
        unchanged=unchanged,
        deleted=deleted,
        deletes_skipped=decision.kept,
        kept_by_reason=decision.kept_by_reason,
    )


def _service_differs(existing: Service, new: Service) -> bool:
    """Return True if any mutable field differs between two services."""
    return (
        existing.name != new.name
        or existing.driver != new.driver
        or existing.port != new.port
        or existing.vram_mb != new.vram_mb
        or existing.sleep_mode != new.sleep_mode
        or existing.health_endpoint != new.health_endpoint
        or existing.model_id != new.model_id
        or existing.unit_name != new.unit_name
        or existing.depends_on != new.depends_on
        or existing.startup_timeout != new.startup_timeout
        or existing.extra_config != new.extra_config
        or existing.preflight_required != new.preflight_required
        or existing.compat != new.compat
    )


_YAML_EXTENSIONS = frozenset({".yaml", ".yml"})


class PresetLoader:
    """Loads YAML preset files into PresetConfig objects.

    Security:
    - Uses ``yaml.safe_load()`` exclusively (never ``yaml.load()``).
    - Validates file paths to prevent path traversal.
    - Expands environment variables in ``model_path`` safely.
    """

    def __init__(
        self,
        preset_dirs: list[Path] | None = None,
        *,
        missing_dirs: Iterable[Path] = (),
    ) -> None:
        """Initialize with preset search directories.

        Args:
            preset_dirs: Directories to search for preset YAML files.
                If ``None``, defaults to an empty list (no auto-discovery).
            missing_dirs: Configured dirs that do not exist right now
                (see :class:`~gpumod.templates.search_dirs.SearchDirs`);
                :func:`sync_presets` skips
                deletes while any are missing.
        """
        self._preset_dirs = preset_dirs if preset_dirs is not None else []
        self._missing_dirs = list(missing_dirs)

    @property
    def preset_dirs(self) -> list[Path]:
        """Return the configured preset directories."""
        return self._preset_dirs

    @property
    def missing_dirs(self) -> list[Path]:
        """Configured preset dirs that were missing when the loader was built."""
        return self._missing_dirs

    def load_file(self, path: Path) -> PresetConfig:
        """Load a single YAML preset file.

        Args:
            path: Path to the YAML preset file.

        Returns:
            A validated PresetConfig object.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file path is invalid (path traversal).
            yaml.YAMLError: If the YAML is malformed.
            pydantic.ValidationError: If the data fails validation.
        """
        resolved = path.resolve()
        if not resolved.is_file():
            msg = f"Preset file not found: {path}"
            raise FileNotFoundError(msg)

        raw_text = resolved.read_text(encoding="utf-8")
        data: Any = yaml.safe_load(raw_text)

        if not isinstance(data, dict):
            msg = f"Preset file must contain a YAML mapping, got: {type(data).__name__}"
            raise ValueError(msg)

        # Expand environment variables in model_path if present.
        if "model_path" in data and isinstance(data["model_path"], str):
            data["model_path"] = os.path.expandvars(data["model_path"])

        # Expand environment variables in unit_vars string values.
        if "unit_vars" in data and isinstance(data["unit_vars"], dict):
            data["unit_vars"] = {
                k: os.path.expandvars(v) if isinstance(v, str) else v
                for k, v in data["unit_vars"].items()
            }

        return PresetConfig(**data)

    def load_directory(self, directory: Path) -> list[PresetConfig]:
        """Load all YAML preset files from a directory (recursive).

        Files that fail to parse (malformed YAML, validation errors) are
        logged and skipped rather than failing the entire load.

        Args:
            directory: Directory to scan for ``.yaml`` / ``.yml`` files.

        Returns:
            List of validated PresetConfig objects, sorted by id.

        Raises:
            FileNotFoundError: If the directory does not exist.
        """
        resolved = directory.resolve()
        if not resolved.is_dir():
            msg = f"Preset directory not found: {directory}"
            raise FileNotFoundError(msg)

        presets = [preset for _, preset in self._load_entries(resolved)]
        return sorted(presets, key=lambda p: p.id)

    def _load_entries(self, resolved_dir: Path) -> list[tuple[Path, PresetConfig]]:
        """Load ``(resolved file path, preset)`` pairs from a resolved directory.

        Files that fail to parse are logged and skipped.
        """
        entries: list[tuple[Path, PresetConfig]] = []
        for yaml_file in sorted(resolved_dir.rglob("*")):
            if yaml_file.is_file() and yaml_file.suffix in _YAML_EXTENSIONS:
                try:
                    entries.append((yaml_file.resolve(), self.load_file(yaml_file)))
                except Exception as exc:
                    logger.warning("Failed to load preset %s: %s", yaml_file.name, exc)
        return entries

    def to_service(self, preset: PresetConfig) -> Service:
        """Convert a PresetConfig to a Service object.

        Maps preset fields to the Service model, storing driver-specific
        ``unit_vars`` inside ``extra_config``.

        Args:
            preset: The preset configuration to convert.

        Returns:
            A Service object ready for registration.
        """
        extra_config: dict[str, Any] = {}
        if preset.unit_vars:
            extra_config["unit_vars"] = dict(preset.unit_vars)

        return Service(
            id=preset.id,
            name=preset.name,
            driver=preset.driver,
            port=preset.port,
            vram_mb=preset.vram_mb,
            sleep_mode=preset.sleep_mode,
            health_endpoint=preset.health_endpoint,
            model_id=preset.model_id,
            unit_name=f"{preset.id}.service",
            startup_timeout=preset.startup_timeout,
            extra_config=extra_config,
            preflight_required=preset.preflight_required,
            compat=preset.compat,
        )

    def discover_presets(self) -> list[PresetConfig]:
        """Discover all presets from configured directories (sorted by id).

        See :meth:`discover_presets_with_origins`.

        Raises:
            DuplicatePresetIdError: If two distinct files declare the same id.
        """
        return [preset for preset, _ in self.discover_presets_with_origins().items]

    def discover_presets_with_origins(self) -> Discovery[PresetConfig]:
        """Discover presets with the resolved search dir each came from.

        Scans all directories provided at initialization and loads
        every valid YAML preset file found.

        The same file reached through overlapping directories (a directory
        listed twice, or a sub-directory of another listed directory) is
        loaded once.

        The origin is the first listed search dir that contains the file
        (gpumod-hs69.25, recorded in ``sync_origins``).

        Returns:
            A :class:`~gpumod.templates.sync_origins.Discovery`: ``(preset,
            origin_dir)`` pairs sorted by preset id, the dirs actually scanned
            (with how many presets each held, counting overlaps), and the
            listed dirs that were not a directory at scan time.

        Raises:
            DuplicatePresetIdError: If two distinct files declare the same id.
        """
        discovery: Discovery[PresetConfig] = Discovery()
        by_id: dict[str, tuple[Path, PresetConfig, Path]] = {}
        seen_files: set[Path] = set()
        for directory in self._preset_dirs:
            resolved = directory.resolve()
            if not resolved.is_dir():
                discovery.skipped.append(directory)
                continue
            entries = self._load_entries(resolved)
            discovery.scanned[resolved] = len(entries)
            for path, preset in entries:
                if path in seen_files:
                    continue
                seen_files.add(path)
                if preset.id in by_id:
                    raise DuplicatePresetIdError(preset.id, by_id[preset.id][0], path)
                by_id[preset.id] = (path, preset, resolved)
        discovery.items = sorted(
            ((preset, origin) for _, preset, origin in by_id.values()), key=lambda po: po[0].id
        )
        return discovery
