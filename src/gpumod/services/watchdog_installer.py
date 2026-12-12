"""Install the slot-progress watchdog timer + oneshot (gpumod-4vcz).

``gpumod watchdog install`` writes two systemd user units:

- ``gpumod-slot-watchdog.service``: ``Type=oneshot``, runs one
  ``python -m gpumod watchdog slots`` tick (``TimeoutStartSec=180``);
- ``gpumod-slot-watchdog.timer``: starts it every ``interval_seconds``.

Both carry the ``# Managed by gpumod (service: slot-watchdog)`` marker and go
through the same ownership and shadowing checks as every gpumod unit writer.
Rendering uses the sandboxed :class:`~gpumod.templates.engine.TemplateEngine`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpumod.services.unit_installer import atomic_write_text
from gpumod.services.unit_ownership import (
    WriteDecision,
    backup_unit_file,
    check_can_write,
    check_not_shadowing,
    user_unit_dir,
)
from gpumod.templates.engine import TemplateEngine

if TYPE_CHECKING:
    from pathlib import Path

WATCHDOG_SERVICE = "gpumod-slot-watchdog.service"
WATCHDOG_TIMER = "gpumod-slot-watchdog.timer"
#: Marker id of both units (``unit_audit`` treats the .service as infrastructure).
WATCHDOG_MARKER_ID = "slot-watchdog"
#: Keeps timer-driven starts under ``StartLimitBurst=5`` / 60 s.
MIN_INTERVAL_SECONDS = 15
DEFAULT_INTERVAL_SECONDS = 30

_TEMPLATES: dict[str, str] = {
    WATCHDOG_SERVICE: "slot-watchdog.service.j2",
    WATCHDOG_TIMER: "slot-watchdog.timer.j2",
}


def _check_interval(interval_seconds: int) -> None:
    if interval_seconds < MIN_INTERVAL_SECONDS:
        msg = f"interval must be >= {MIN_INTERVAL_SECONDS} s, got {interval_seconds}"
        raise ValueError(msg)


def render_watchdog_units(
    *,
    python_bin: str,
    venv_bin: str,
    working_dir: str,
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
) -> dict[str, str]:
    """Render both units; returns ``{file name: text}``.

    Raises
    ------
    ValueError
        *interval_seconds* is below :data:`MIN_INTERVAL_SECONDS`.
    """
    _check_interval(interval_seconds)
    engine = TemplateEngine()
    context = {
        "python_bin": python_bin,
        "venv_bin": venv_bin,
        "working_dir": working_dir,
        "interval_seconds": interval_seconds,
    }
    return {name: engine.render(template, context) for name, template in _TEMPLATES.items()}


def install_watchdog_units(
    *,
    python_bin: str,
    venv_bin: str,
    working_dir: str,
    interval_seconds: int = DEFAULT_INTERVAL_SECONDS,
    unit_dir: Path | None = None,
    adopt: bool = False,
) -> list[Path]:
    """Render and write both units into *unit_dir* (default: the user unit dir).

    All checks run for both files before either is written, so a refusal never
    leaves a half-installed pair.

    Raises
    ------
    ValueError
        *interval_seconds* is below :data:`MIN_INTERVAL_SECONDS`.
    UnitShadowError
        A unit with the same name exists in another systemd user unit dir.
    UnitOwnershipError
        An existing file is not gpumod's and *adopt* is False.
    """
    rendered = render_watchdog_units(
        python_bin=python_bin,
        venv_bin=venv_bin,
        working_dir=working_dir,
        interval_seconds=interval_seconds,
    )
    target_dir = unit_dir or user_unit_dir()
    decisions: dict[str, WriteDecision] = {}
    for name, text in rendered.items():
        check_not_shadowing(name, own_dir=target_dir)
        decisions[name] = check_can_write(
            target_dir / name, text, adopt=adopt, adopt_command="gpumod watchdog install --adopt"
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, text in rendered.items():
        path = target_dir / name
        if decisions[name] is WriteDecision.ADOPTED:
            backup_unit_file(path)
        atomic_write_text(path, text)
        written.append(path)
    return written
