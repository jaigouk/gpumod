"""YAML mode loader for gpumod mode definitions.

Loads YAML mode files and converts them into Mode objects.
Uses ``yaml.safe_load()`` exclusively for security.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import yaml

from gpumod.models import Mode
from gpumod.templates.search_dirs import SearchDirs, build_search_dirs
from gpumod.templates.sync_origins import (
    Discovery,
    StaleDecision,
    classify_stale,
    record_origins,
    roots_from_discovery,
    warn_kept,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from gpumod.db import Database
    from gpumod.models import PresetConfig

logger = logging.getLogger(__name__)

_YAML_EXTENSIONS = frozenset({".yaml", ".yml"})


def build_mode_dirs(builtin: Path, extra: Iterable[Path]) -> SearchDirs:
    """Mode search dirs: the built-in dir, then the extra dirs (gpumod-hs69.18).

    Mirrors :func:`gpumod.templates.presets.build_preset_dirs`. Pass
    ``.missing`` to :class:`ModeLoader` so :func:`sync_modes` skips deletes
    while a configured dir is missing.
    """
    return build_search_dirs(builtin, extra, kind="mode")


class DuplicateModeIdError(ValueError):
    """Two distinct mode files declare the same mode ``id`` (gpumod-hs69.18)."""

    def __init__(self, mode_id: str, first: Path, second: Path) -> None:
        self.mode_id = mode_id
        self.first = first
        self.second = second
        super().__init__(
            f"Duplicate mode id {mode_id!r}: defined in both {first} and {second}. "
            "Mode ids must be unique across all mode directories; rename one of them."
        )


class ModeLoader:
    """Loads YAML mode files into Mode objects.

    Security:
    - Uses ``yaml.safe_load()`` exclusively (never ``yaml.load()``).
    """

    def __init__(
        self,
        mode_dirs: list[Path] | None = None,
        *,
        missing_dirs: Iterable[Path] = (),
    ) -> None:
        self._mode_dirs = mode_dirs if mode_dirs is not None else []
        self._missing_dirs = list(missing_dirs)

    @property
    def mode_dirs(self) -> list[Path]:
        """Return the configured mode directories."""
        return self._mode_dirs

    @property
    def missing_dirs(self) -> list[Path]:
        """Configured mode dirs that were missing when the loader was built."""
        return self._missing_dirs

    def load_file(self, path: Path) -> Mode:
        """Load a single YAML mode file.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the YAML is not a mapping.
            yaml.YAMLError: If the YAML is malformed.
            pydantic.ValidationError: If the data fails validation.
        """
        resolved = path.resolve()
        if not resolved.is_file():
            msg = f"Mode file not found: {path}"
            raise FileNotFoundError(msg)

        raw_text = resolved.read_text(encoding="utf-8")
        data: Any = yaml.safe_load(raw_text)

        if not isinstance(data, dict):
            msg = f"Mode file must contain a YAML mapping, got: {type(data).__name__}"
            raise ValueError(msg)

        return Mode(**data)

    def load_directory(self, directory: Path) -> list[Mode]:
        """Load all YAML mode files from a directory.

        Files that fail to parse (malformed YAML, validation errors) are
        logged and skipped rather than failing the entire load.

        Raises:
            FileNotFoundError: If the directory does not exist.
        """
        resolved = directory.resolve()
        if not resolved.is_dir():
            msg = f"Mode directory not found: {directory}"
            raise FileNotFoundError(msg)

        modes = [mode for _, mode in self._load_entries(resolved)]
        return sorted(modes, key=lambda m: m.id)

    def _load_entries(self, resolved_dir: Path) -> list[tuple[Path, Mode]]:
        """Load ``(resolved file path, mode)`` pairs; unparsable files are skipped."""
        entries: list[tuple[Path, Mode]] = []
        for yaml_file in sorted(resolved_dir.rglob("*")):
            if yaml_file.is_file() and yaml_file.suffix in _YAML_EXTENSIONS:
                try:
                    entries.append((yaml_file.resolve(), self.load_file(yaml_file)))
                except Exception as exc:
                    logger.warning("Failed to load mode %s: %s", yaml_file.name, exc)
        return entries

    def discover_modes(self) -> list[Mode]:
        """Discover all modes from configured directories (sorted by id).

        Raises:
            DuplicateModeIdError: If two distinct files declare the same id.
        """
        return [mode for mode, _ in self.discover_modes_with_origins().items]

    def discover_modes_with_origins(self) -> Discovery[Mode]:
        """Discover modes with the resolved search dir each came from.

        The same file reached through overlapping directories is loaded once;
        its origin is the first listed dir that contains it (gpumod-hs69.25).

        Raises:
            DuplicateModeIdError: If two distinct files declare the same id.
        """
        discovery: Discovery[Mode] = Discovery()
        by_id: dict[str, tuple[Path, Mode, Path]] = {}
        seen_files: set[Path] = set()
        for directory in self._mode_dirs:
            resolved = directory.resolve()
            if not resolved.is_dir():
                discovery.skipped.append(directory)
                continue
            entries = self._load_entries(resolved)
            discovery.scanned[resolved] = len(entries)
            for path, mode in entries:
                if path in seen_files:
                    continue
                seen_files.add(path)
                if mode.id in by_id:
                    raise DuplicateModeIdError(mode.id, by_id[mode.id][0], path)
                by_id[mode.id] = (path, mode, resolved)
        discovery.items = sorted(
            ((mode, origin) for _, mode, origin in by_id.values()), key=lambda mo: mo[0].id
        )
        return discovery

    @staticmethod
    def calculate_vram(mode: Mode, presets: list[PresetConfig]) -> int:
        """Calculate total VRAM for a mode from its service presets.

        Raises:
            ValueError: If a service ID in the mode is not found in presets.
        """
        preset_map = {p.id: p.vram_mb for p in presets}
        total = 0
        for svc_id in mode.services:
            if svc_id not in preset_map:
                msg = f"Mode '{mode.id}' references unknown service '{svc_id}'"
                raise ValueError(msg)
            total += preset_map[svc_id]
        return total


@dataclass
class ModeSyncResult:
    """Result of a mode sync operation."""

    inserted: int
    updated: int
    unchanged: int
    deleted: int
    warnings: list[str] = field(default_factory=list)
    # gpumod-hs69.18/25: modes kept instead of deleted, in total and by reason.
    deletes_skipped: int = 0
    kept_by_reason: dict[str, int] = field(default_factory=dict)


async def sync_modes(db: Database, loader: ModeLoader) -> ModeSyncResult:
    """Sync YAML modes into the database.

    YAML files are the source of truth. For each mode discovered by *loader*:
    - If it doesn't exist in the DB, insert it.
    - If it exists but fields differ, update it.
    - If it exists and matches, skip it.

    Modes in the DB that no longer have a corresponding YAML file are
    deleted, with two exceptions:

    - If discovery finds no YAML modes at all, nothing is deleted (protects
      manually created modes and a temporarily empty/missing modes dir).
    - A mode is deleted only when its recorded origin dir is searched in
      this run (gpumod-hs69.25). Modes from a missing configured dir, from a
      dir not configured in this run, or with no recorded origin are kept
      with a warning and counted in ``ModeSyncResult.deletes_skipped``; see
      :mod:`gpumod.templates.sync_origins`.

    The ``total_vram_mb`` is calculated from current DB service VRAM values,
    counting only discrete-GPU services: iGPU/Vulkan sidecars use GTT in
    system RAM (gpumod-aj38), the same rule ``ServiceManager.switch_mode``
    and the simulator apply (gpumod-mgch).
    The ``mode_services`` junction table is updated when service lists change.

    Returns a :class:`ModeSyncResult` with counts.
    """
    discovery = loader.discover_modes_with_origins()
    modes = [mode for mode, _ in discovery.items]
    mode_ids = {m.id for m in modes}

    # Build service VRAM map from DB for VRAM calculation
    services = await db.list_services()
    service_vram = {s.id: s.vram_mb if s.uses_discrete_gpu else 0 for s in services}
    service_ids_in_db = set(service_vram.keys())

    inserted = 0
    updated = 0
    unchanged = 0
    deleted = 0
    warnings: list[str] = []

    for mode in modes:
        # Filter out services that don't exist in DB, warn about them
        valid_services: list[str] = []
        for svc_id in mode.services:
            if svc_id in service_ids_in_db:
                valid_services.append(svc_id)
            else:
                warnings.append(
                    f"Mode '{mode.id}' references unknown service '{svc_id}' — skipping"
                )

        # Calculate total VRAM from valid services
        total_vram = sum(service_vram.get(sid, 0) for sid in valid_services)

        existing = await db.get_mode(mode.id)

        if existing is None:
            # Insert new mode
            mode_to_insert = Mode(
                id=mode.id,
                name=mode.name,
                description=mode.description,
                services=valid_services,
                total_vram_mb=total_vram,
            )
            await db.insert_mode(mode_to_insert)
            await db.set_mode_services(mode.id, valid_services)
            inserted += 1
        elif _mode_differs(existing, mode, valid_services, total_vram):
            # Update existing mode
            mode_to_update = Mode(
                id=mode.id,
                name=mode.name,
                description=mode.description,
                services=valid_services,
                total_vram_mb=total_vram,
            )
            await db.update_mode(mode_to_update)
            await db.set_mode_services(mode.id, valid_services)
            updated += 1
        else:
            unchanged += 1

    # Delete DB modes that came from YAML but whose YAML was removed.
    # Only delete modes when we have at least one YAML file discovered.
    # If no YAMLs were found, don't delete anything — this preserves
    # manually created modes and handles the case where the modes
    # directory might be temporarily empty/missing.
    # gpumod-hs69.25: record where each mode came from.
    origins = await db.get_sync_origins("mode")
    await record_origins(db, "mode", ((m.id, d) for m, d in discovery.items), origins)

    decision = StaleDecision()
    if mode_ids:  # Only delete if we found at least one YAML mode
        roots = roots_from_discovery(discovery, loader.missing_dirs)
        async with db.transaction():  # read-classify-delete as one unit
            stale_ids = sorted(m.id for m in await db.list_modes() if m.id not in mode_ids)
            decision = classify_stale(
                stale_ids,
                origins,
                searched=roots.searched,
                missing=roots.missing,
                empty=roots.empty,
            )
            for mode_id in decision.delete:
                await db.delete_mode(mode_id)
                deleted += 1
        warn_kept("mode", decision, origins, roots)

    return ModeSyncResult(
        inserted=inserted,
        updated=updated,
        unchanged=unchanged,
        deleted=deleted,
        warnings=warnings,
        deletes_skipped=decision.kept,
        kept_by_reason=decision.kept_by_reason,
    )


def _mode_differs(existing: Mode, new: Mode, valid_services: list[str], total_vram: int) -> bool:
    """Return True if any mutable field differs between DB mode and YAML mode."""
    return (
        existing.name != new.name
        or existing.description != new.description
        or existing.services != valid_services
        or existing.total_vram_mb != total_vram
    )
