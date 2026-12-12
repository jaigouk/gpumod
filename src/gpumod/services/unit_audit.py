"""Report-only audit of the systemd user unit dir (gpumod-hs69.28).

Backs ``gpumod doctor units``. Each ``*.service`` regular file in the unit
directory is classified against the registered services, using the ownership
marker from :mod:`gpumod.services.unit_ownership`:

- **managed**: its marker names the registered service writing it (OK).
- **orphaned**: marked, but no registered service writes it (finding).
- **needs_adopt**: unmarked (or a symlink) at a registered service's path and
  not identical to the current render minus the marker, so gpumod will refuse
  to overwrite it without ``--adopt`` (finding).
- **auto_adoptable**: unmarked but identical to the current render minus the
  marker; adopted automatically on the next install (info only).
- **ignored**: unmarked and unregistered (hand-written units, or pre-marker
  leftovers of removed presets). Only counted; gpumod does not own them.

gpumod's own infrastructure units (:data:`INFRASTRUCTURE_UNITS`: the MCP
server, the slot watchdog (gpumod-4vcz) and the llama-swap router
(gpumod-no7z.1)) are **managed** when unregistered, but only if both the file
name and the marker id match; any other marked, unregistered file is still
orphaned.

Registered services with no unit file are reported as **missing** (finding).
Nothing is ever modified or deleted here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpumod.services.unit_ownership import _read_exact, marker_service_id, strip_marker

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


#: Unit file name -> marker id of gpumod's own (non-preset) units.
INFRASTRUCTURE_UNITS: Mapping[str, str] = {
    "gpumod-mcp.service": "mcp-server",
    "gpumod-slot-watchdog.service": "slot-watchdog",
    "gpumod-llama-swap.service": "llama-swap",
}


@dataclass(frozen=True)
class RegisteredUnit:
    """A registered service and its current render (None if rendering failed)."""

    service_id: str
    rendered: str | None


@dataclass(frozen=True)
class UnitRef:
    """A unit file and the service it belongs to (None if unknown)."""

    service_id: str | None
    file: str


@dataclass(frozen=True)
class UnitAuditResult:
    managed: tuple[str, ...]
    orphaned: tuple[UnitRef, ...]
    missing: tuple[UnitRef, ...]
    needs_adopt: tuple[UnitRef, ...]
    auto_adoptable: tuple[UnitRef, ...]
    ignored_count: int

    @property
    def ok(self) -> bool:
        """True when there is nothing to act on (info items do not count)."""
        return not (self.orphaned or self.missing or self.needs_adopt)


def _classify_unregistered(
    name: str, marker_id: str | None, managed: list[str], orphaned: list[UnitRef]
) -> int:
    """File an unregistered unit; return 1 if it is only counted (unmarked), else 0."""
    if marker_id is None:
        return 1
    if INFRASTRUCTURE_UNITS.get(name) == marker_id:
        managed.append(name)
    else:
        orphaned.append(UnitRef(marker_id, name))
    return 0


def audit_units(unit_dir: Path, registered: Mapping[str, RegisteredUnit]) -> UnitAuditResult:
    """Classify unit files in *unit_dir*; *registered* maps file name -> service."""
    managed: list[str] = []
    orphaned: list[UnitRef] = []
    needs_adopt: list[UnitRef] = []
    auto_adoptable: list[UnitRef] = []
    ignored = 0
    present: set[str] = set()

    files = sorted(unit_dir.glob("*.service")) if unit_dir.is_dir() else []
    for path in files:
        name = path.name
        reg = registered.get(name)
        if path.is_symlink():
            present.add(name)
            if reg is not None:
                needs_adopt.append(UnitRef(reg.service_id, name))
            else:
                ignored += 1
            continue
        if not path.is_file():
            continue
        present.add(name)
        text = _read_exact(path)  # byte-exact (no newline translation)
        marker_id = marker_service_id(text)
        if reg is None:
            ignored += _classify_unregistered(name, marker_id, managed, orphaned)
        elif marker_id == reg.service_id:
            managed.append(name)
        elif marker_id is not None:
            # Marked for a different service: not this service's file.
            needs_adopt.append(UnitRef(reg.service_id, name))
        elif reg.rendered is not None and text == strip_marker(reg.rendered):
            auto_adoptable.append(UnitRef(reg.service_id, name))
        else:
            needs_adopt.append(UnitRef(reg.service_id, name))

    missing = [
        UnitRef(reg.service_id, name)
        for name, reg in sorted(registered.items())
        if name not in present
    ]
    return UnitAuditResult(
        managed=tuple(managed),
        orphaned=tuple(orphaned),
        missing=tuple(missing),
        needs_adopt=tuple(needs_adopt),
        auto_adoptable=tuple(auto_adoptable),
        ignored_count=ignored,
    )
