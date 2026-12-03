"""Plan and apply ``gpumod prune`` (gpumod-hs69.25).

Origin-aware sync (:mod:`gpumod.templates.sync_origins`) never deletes a
service or mode whose YAML it cannot see in this run. That is right for a run
that merely lacks ``GPUMOD_EXTRA_PRESET_DIRS``, but it also keeps items from a
dir the operator removed on purpose. Prune is the explicit cleanup: it lists
items whose YAML is not found and whose origin dir is not configured (or is
unknown) and deletes them on request. Items from a configured-but-missing dir
are never pruned; they come back when the dir does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from gpumod.templates.sync_origins import (
    StaleDecision,
    classify_stale,
    roots_from_discovery,
    stale_service_ids,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from gpumod.db import Database
    from gpumod.templates.modes import ModeLoader
    from gpumod.templates.presets import PresetLoader

# Unit states in which a service is safe to remove from the DB. Anything else
# (active, activating, deactivating, reloading, unknown, ...) is refused.
_STOPPED_STATES = frozenset({"inactive", "failed"})


@dataclass
class PruneItem:
    kind: str  # "service" or "mode"
    item_id: str
    reason: str
    unit_name: str | None = None
    #: Modes whose service list includes this service (services only).
    referenced_by: list[str] = field(default_factory=list)


@dataclass
class PrunePlan:
    services: list[PruneItem] = field(default_factory=list)
    modes: list[PruneItem] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.services and not self.modes


@dataclass
class PruneOutcome:
    deleted_services: list[str] = field(default_factory=list)
    deleted_modes: list[str] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)


def _items(kind: str, decision: StaleDecision, origins: Mapping[str, str]) -> list[PruneItem]:
    items = [
        PruneItem(kind, i, f"origin {origins[i]} has no YAML files right now")
        for i in decision.kept_empty
    ]
    items += [
        PruneItem(kind, i, f"origin {origins[i]} not configured")
        for i in decision.kept_unconfigured
    ]
    items += [PruneItem(kind, i, "origin unknown") for i in decision.kept_unknown]
    return sorted(items, key=lambda it: it.item_id)


async def plan_prune(
    db: Database, preset_loader: PresetLoader, mode_loader: ModeLoader
) -> PrunePlan:
    """List services/modes that sync keeps but that ``prune`` may delete."""
    plan = PrunePlan()

    # Same inputs as sync_presets: stale services by the shared helper, roots
    # from what discovery actually scanned this run.
    discovery = preset_loader.discover_presets_with_origins()
    services = {s.id: s for s in await db.list_services()}
    stale = stale_service_ids(services.values(), {p.id for p, _ in discovery.items})
    preset_origins = await db.get_sync_origins("preset")
    roots = roots_from_discovery(discovery, preset_loader.missing_dirs)
    decision = classify_stale(
        stale, preset_origins, searched=roots.searched, missing=roots.missing, empty=roots.empty
    )
    all_modes = await db.list_modes()
    plan.services = _items("service", decision, preset_origins)
    for item in plan.services:
        item.unit_name = services[item.item_id].unit_name
        item.referenced_by = sorted(m.id for m in all_modes if item.item_id in m.services)

    mode_discovery = mode_loader.discover_modes_with_origins()
    mode_ids = {m.id for m, _ in mode_discovery.items}
    if mode_ids:  # same guard as sync_modes: no YAML modes found -> touch nothing
        stale_modes = sorted(m.id for m in all_modes if m.id not in mode_ids)
        mode_origins = await db.get_sync_origins("mode")
        mode_roots = roots_from_discovery(mode_discovery, mode_loader.missing_dirs)
        decision = classify_stale(
            stale_modes,
            mode_origins,
            searched=mode_roots.searched,
            missing=mode_roots.missing,
            empty=mode_roots.empty,
        )
        plan.modes = _items("mode", decision, mode_origins)
    return plan


async def apply_prune(
    db: Database,
    plan: PrunePlan,
    *,
    unit_state: Callable[[str], Awaitable[str]],
) -> PruneOutcome:
    """Delete the planned items; refuse running services and the current mode.

    *unit_state* returns the systemd state of a unit (e.g.
    :func:`gpumod.services.systemd.get_unit_state`); only ``inactive`` and
    ``failed`` units are deleted. A service that belongs to the current mode
    is refused too, so pruning never changes what is running.
    """
    outcome = PruneOutcome()
    current_mode = await db.get_current_mode()
    current = await db.get_mode(current_mode) if current_mode else None
    current_services = set(current.services) if current else set()
    for item in plan.services:
        if item.item_id in current_services:
            outcome.refused.append(
                (item.item_id, f"it is in the current mode {current_mode}; switch first")
            )
            continue
        state = await unit_state(item.unit_name or f"{item.item_id}.service")
        if state not in _STOPPED_STATES:
            outcome.refused.append(
                (item.item_id, f"unit is {state}; stop it first (gpumod service stop)")
            )
            continue
        await db.delete_service(item.item_id)
        outcome.deleted_services.append(item.item_id)

    for item in plan.modes:
        if item.item_id == current_mode:
            outcome.refused.append((item.item_id, "it is the current mode; switch first"))
            continue
        await db.delete_mode(item.item_id)
        outcome.deleted_modes.append(item.item_id)
    return outcome
