"""Origin-aware deletion rule for preset and mode sync (gpumod-hs69.25).

Every synced preset/mode records the search dir its YAML came from
(``sync_origins`` table). When an item's YAML is no longer found, a sync only
deletes it if that origin dir was actually scanned in this run and yielded at
least one YAML file. Anything else is kept, because its YAML may just be out
of sight for this run:

- origin dir configured but missing, or vanished before the scan
  (unmounted disk, typo, a missing built-in dir) -> ``kept_missing``
- origin dir scanned but yielded no YAML at all (an empty mountpoint)
  -> ``kept_empty``
- origin dir not configured in this run (e.g. a shell, cron job or MCP server
  without ``GPUMOD_EXTRA_PRESET_DIRS``) -> ``kept_unconfigured``
- no recorded origin (rows from before schema v5) -> ``kept_unknown``
- created in the DB on purpose (``gpumod mode create``): origin
  :data:`MANUAL_ORIGIN` -> kept silently, never a deletion candidate

An origin *under* a scanned dir counts as that dir (the most specific matching
root wins). ``gpumod prune`` removes the ``empty``, ``unconfigured`` and
``unknown`` groups on request; ``missing`` items (including those of a
missing built-in dir) are never pruned and come back with their dir.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from gpumod.db import Database
    from gpumod.models import Service

logger = logging.getLogger(__name__)

PRUNE_HINT = "Run `gpumod prune` to list and remove them."

#: Origin recorded for items created directly in the DB (not from YAML).
MANUAL_ORIGIN = "<manual>"


def origin_key(directory: Path) -> str:
    """Canonical string stored in ``sync_origins.origin_dir``."""
    return str(directory.resolve())


@dataclass
class Discovery[T]:
    """Result of one discovery pass (gpumod-hs69.25 review).

    ``items`` are ``(item, origin_dir)`` pairs. ``scanned`` maps each search
    dir that was actually scanned (resolved) to the number of items it
    yielded. ``skipped`` are listed dirs that were not a directory at scan
    time (vanished since the loader was built).
    """

    items: list[tuple[T, Path]] = field(default_factory=list)
    scanned: dict[Path, int] = field(default_factory=dict)
    skipped: list[Path] = field(default_factory=list)


@dataclass
class Roots:
    """Search roots of one run, by what the scan found."""

    searched: list[Path] = field(default_factory=list)
    empty: list[Path] = field(default_factory=list)
    missing: list[Path] = field(default_factory=list)


def roots_from_discovery[T](discovery: Discovery[T], configured_missing: Iterable[Path]) -> Roots:
    """Searched = scanned and non-empty; empty = scanned, no YAML; missing = the rest."""
    return Roots(
        searched=[d for d, n in discovery.scanned.items() if n > 0],
        empty=[d for d, n in discovery.scanned.items() if n == 0],
        missing=[*configured_missing, *discovery.skipped],
    )


@dataclass
class StaleDecision:
    """What to do with items whose YAML was not found in this sync."""

    delete: list[str] = field(default_factory=list)
    kept_missing: list[str] = field(default_factory=list)
    kept_empty: list[str] = field(default_factory=list)
    kept_unconfigured: list[str] = field(default_factory=list)
    kept_unknown: list[str] = field(default_factory=list)
    manual: list[str] = field(default_factory=list)

    @property
    def kept(self) -> int:
        """Deletion candidates that were kept (manual items are not candidates)."""
        return sum(self.kept_by_reason.values())

    @property
    def kept_by_reason(self) -> dict[str, int]:
        counts = {
            "missing": len(self.kept_missing),
            "empty": len(self.kept_empty),
            "unconfigured": len(self.kept_unconfigured),
            "unknown": len(self.kept_unknown),
        }
        return {reason: n for reason, n in counts.items() if n}

    @property
    def prunable(self) -> list[str]:
        """Kept items ``gpumod prune`` may remove (never those in a missing dir)."""
        return [*self.kept_empty, *self.kept_unconfigured, *self.kept_unknown]


def _match_root(origin: Path, roots: Iterable[tuple[Path, str]]) -> str | None:
    """Category of the most specific root that is *origin* or an ancestor of it."""
    best: tuple[int, str] | None = None
    for root, category in roots:
        if origin == root or origin.is_relative_to(root):
            depth = len(root.parts)
            if best is None or depth > best[0]:
                best = (depth, category)
    return best[1] if best else None


def classify_stale(
    stale_ids: Iterable[str],
    origins: Mapping[str, str],
    *,
    searched: Iterable[Path],
    missing: Iterable[Path],
    empty: Iterable[Path] = (),
) -> StaleDecision:
    """Apply the origin rule (see module docstring) to *stale_ids*."""
    roots = [
        *((d.resolve(), "searched") for d in searched),
        *((d.resolve(), "empty") for d in empty),
        *((d.resolve(), "missing") for d in missing),
    ]
    decision = StaleDecision()
    for item_id in stale_ids:
        origin = origins.get(item_id)
        if origin is None:
            decision.kept_unknown.append(item_id)
            continue
        if origin == MANUAL_ORIGIN:
            decision.manual.append(item_id)
            continue
        category = _match_root(Path(origin).resolve(), roots)
        if category == "searched":
            decision.delete.append(item_id)
        elif category == "missing":
            decision.kept_missing.append(item_id)
        elif category == "empty":
            decision.kept_empty.append(item_id)
        else:
            decision.kept_unconfigured.append(item_id)
    return decision


def stale_service_ids(services: Iterable[Service], discovered_ids: set[str]) -> list[str]:
    """Preset-derived services (``<id>.service``) whose preset was not discovered.

    Shared by :func:`gpumod.templates.presets.sync_presets` and
    :func:`gpumod.templates.prune.plan_prune`.
    """
    return sorted(
        s.id for s in services if s.id not in discovered_ids and s.unit_name == f"{s.id}.service"
    )


def warn_kept(
    kind: str, decision: StaleDecision, origins: Mapping[str, str], roots: Roots
) -> None:
    """Log why stale items were kept; the prunable ones name ``gpumod prune``."""
    if decision.kept_missing:
        logger.warning(
            "%s sync: deletes skipped for %d %s(s) (%s) because configured %s dir(s) "
            "are missing: %s",
            kind.capitalize(),
            len(decision.kept_missing),
            kind,
            ", ".join(decision.kept_missing),
            kind,
            ", ".join(str(d) for d in roots.missing),
        )
    if decision.kept_empty:
        logger.warning(
            "%s sync: deletes skipped for %d %s(s) (%s) because their dir has no YAML "
            "files right now (empty mountpoint?): %s. If you emptied it on purpose: %s",
            kind.capitalize(),
            len(decision.kept_empty),
            kind,
            ", ".join(decision.kept_empty),
            ", ".join(str(d) for d in roots.empty),
            PRUNE_HINT,
        )
    if decision.kept_unconfigured or decision.kept_unknown:
        details = [f"{i} (origin {origins[i]} not configured)" for i in decision.kept_unconfigured]
        details += [f"{i} (origin unknown)" for i in decision.kept_unknown]
        logger.warning(
            "%s sync: kept %d %s(s) whose YAML is not in the current %s dirs: %s. %s",
            kind.capitalize(),
            len(details),
            kind,
            kind,
            "; ".join(details),
            PRUNE_HINT,
        )


async def record_origins(
    db: Database,
    kind: str,
    discovered: Iterable[tuple[str, Path]],
    origins: dict[str, str],
) -> None:
    """Upsert the origin of each discovered ``(item_id, dir)``; updates *origins*."""
    for item_id, directory in discovered:
        key = origin_key(directory)
        if origins.get(item_id) != key:
            await db.set_sync_origin(kind, item_id, key)
            origins[item_id] = key
