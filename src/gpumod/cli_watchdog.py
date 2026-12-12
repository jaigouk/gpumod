"""``gpumod watchdog`` — slot-progress watchdog for llama.cpp services (gpumod-4vcz).

``gpumod watchdog slots`` runs one tick (the systemd timer calls it every
30 s). Silent when healthy; a WARNING line per wedge and an ERROR line per
config error go to stderr (the journal). Evidence goes to
``<state-dir>/wedges.jsonl``.

Exit codes (``slots``):
  0 -- tick done
  1 -- a config error or a failed restart
  2 -- unknown ``--service-id`` or a bad option

Known limitation: a wedge means *no* processing slot advanced; one stuck slot
beside a progressing one is not detected (operator ruling R0).
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import typer

watchdog_app = typer.Typer(
    name="watchdog",
    help="Slot-progress watchdog for llama.cpp services (catches decode wedges /health misses).",
    no_args_is_help=True,
)

_SYSTEMCTL = "/usr/bin/systemctl"
_MIN_STALL_SECONDS = 60.0
_OVERRIDE_ACTIONS = ("alert", "restart")


def _state_dir_option(value: str | None) -> str | None:
    if value is None:
        return None
    from gpumod.config import validate_home_or_tmp_path

    try:
        validate_home_or_tmp_path(Path(value).expanduser(), "--state-dir")
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return value


def _action_option(value: str | None) -> str | None:
    if value is not None and value not in _OVERRIDE_ACTIONS:
        msg = f"must be one of {', '.join(_OVERRIDE_ACTIONS)}"
        raise typer.BadParameter(msg)
    return value


class _ScopedStderrLog:
    """Attach a stderr handler to the watchdog logger for one command run."""

    def __init__(self) -> None:
        self._logger = logging.getLogger("gpumod.services.slot_watchdog")
        self._handler = logging.StreamHandler(sys.stderr)
        self._handler.setLevel(logging.WARNING)
        self._handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    def __enter__(self) -> None:
        self._logger.addHandler(self._handler)

    def __exit__(self, *exc: object) -> None:
        self._logger.removeHandler(self._handler)


@watchdog_app.command("slots")
def slots_command(
    as_json: bool = typer.Option(False, "--json", help="Print the tick results as JSON."),
    state_dir: str | None = typer.Option(
        None,
        "--state-dir",
        help="State/evidence dir (default: GPUMOD_SLOT_WATCHDOG_STATE_DIR). Under $HOME or /tmp.",
        callback=_state_dir_option,
    ),
    service_ids: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--service-id",
        help="Watch only these services, even if not opted in (drills). Repeatable.",
    ),
    action: str | None = typer.Option(
        None,
        "--action",
        help="Override the action: alert | restart (default for non-opted-in: alert).",
        callback=_action_option,
    ),
    stall_seconds: float | None = typer.Option(
        None, "--stall-seconds", min=_MIN_STALL_SECONDS, help="Override stall_seconds (min 60)."
    ),
) -> None:
    """Run one watchdog tick over opted-in, active llama.cpp services.

    A restart kills every in-flight request on the service (both slots with
    --parallel 2).
    """
    from gpumod.cli import cli_context, run_async
    from gpumod.config import get_settings

    resolved_dir = (
        Path(state_dir).expanduser() if state_dir else get_settings().slot_watchdog_state_dir
    )

    async def _cmd() -> int:
        from gpumod.benchmarks.host_events import JournalctlKernelLog
        from gpumod.models import DriverType, Service
        from gpumod.services.drivers.llamacpp import LlamaCppDriver
        from gpumod.services.slot_progress import WatchAction
        from gpumod.services.slot_watchdog import (
            SlotWatchdog,
            SlotWatchTarget,
            SystemdUnitControl,
            WatchOverrides,
            WatchStateStore,
            tick_exit_code,
        )

        async with cli_context(no_sync=True) as ctx:
            services = await ctx.registry.list_all()
            known = {s.id for s in services}
            wanted = tuple(service_ids or ())
            unknown = [sid for sid in wanted if sid not in known]
            if unknown:
                sys.stderr.write(f"Unknown --service-id: {', '.join(unknown)}\n")
                return 2

            pairs: list[tuple[Service, SlotWatchTarget]] = []
            for svc in services:
                if svc.driver is not DriverType.LLAMACPP:
                    if svc.id in wanted:
                        sys.stderr.write(f"--service-id {svc.id}: not a llama.cpp service\n")
                        return 2
                    continue
                driver = ctx.registry.get_driver(svc.driver)
                if isinstance(driver, LlamaCppDriver):  # get_driver returns the base type
                    pairs.append((svc, driver))

            watchdog = SlotWatchdog(
                store=WatchStateStore(resolved_dir),
                units=SystemdUnitControl(),
                kernel_log=JournalctlKernelLog(),
            )
            overrides = WatchOverrides(
                service_ids=wanted,
                action=WatchAction(action) if action else None,
                stall_seconds=stall_seconds,
            )
            with _ScopedStderrLog():
                results = await watchdog.tick(pairs, overrides)

        if as_json:
            typer.echo("[" + ",".join(r.model_dump_json() for r in results) + "]")
        return tick_exit_code(results)

    raise typer.Exit(code=run_async(_cmd()))


def _systemctl(*args: str) -> subprocess.CompletedProcess[str]:
    from gpumod.services.systemd import get_systemd_env

    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        [_SYSTEMCTL, "--user", *args],
        check=False,
        capture_output=True,
        text=True,
        env=get_systemd_env(),
    )


@watchdog_app.command("install")
def install_command(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print both units without writing."),
    interval: int = typer.Option(30, "--interval", min=15, help="Timer interval in seconds."),
    unit_dir: str | None = typer.Option(None, "--unit-dir", help="Target unit directory."),
    no_reload: bool = typer.Option(False, "--no-reload", help="Skip systemctl daemon-reload."),
    no_enable: bool = typer.Option(
        False, "--no-enable", help="Do not enable/start the timer after installing."
    ),
    adopt: bool = typer.Option(
        False, "--adopt", help="Take over existing unit files gpumod cannot prove it wrote."
    ),
) -> None:
    """Install gpumod-slot-watchdog.{service,timer} and start the timer."""
    from gpumod.services import mcp_installer, watchdog_installer
    from gpumod.services.unit_ownership import UnitOwnershipError, UnitShadowError

    paths = mcp_installer.detect_server_paths()

    if dry_run:
        units = watchdog_installer.render_watchdog_units(**paths, interval_seconds=interval)
        for name, text in units.items():
            typer.echo(f"# {name}")
            typer.echo(text)
        return

    try:
        written = watchdog_installer.install_watchdog_units(
            **paths,
            interval_seconds=interval,
            unit_dir=Path(unit_dir) if unit_dir else None,
            adopt=adopt,
        )
    except (UnitOwnershipError, UnitShadowError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    for path in written:
        typer.echo(f"Installed: {path}")

    if not no_reload:
        _systemctl("daemon-reload")
        typer.echo("Ran systemctl --user daemon-reload")

    if no_enable:
        typer.echo(f"To start: systemctl --user enable --now {watchdog_installer.WATCHDOG_TIMER}")
        return

    result = _systemctl("enable", "--now", "--", watchdog_installer.WATCHDOG_TIMER)
    if result.returncode != 0:
        typer.echo(
            f"Error: enabling {watchdog_installer.WATCHDOG_TIMER} failed: {result.stderr.strip()}",
            err=True,
        )
        raise typer.Exit(1)
    typer.echo(f"Enabled and started {watchdog_installer.WATCHDOG_TIMER}")
