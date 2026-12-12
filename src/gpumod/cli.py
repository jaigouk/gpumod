"""CLI foundation for gpumod — Typer app skeleton with subcommand groups.

Defines the main Typer app, sub-apps for service/mode/template/model,
the AppContext dataclass for backend dependency injection, and helper utilities
(run_async, json_output, error_handler, cli_context).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console
from rich.table import Table

from gpumod.cli_compat import compat_app
from gpumod.cli_discover import discover_app
from gpumod.cli_doctor import doctor_app
from gpumod.cli_llama_swap import llama_swap_app
from gpumod.cli_mode import mode_app
from gpumod.cli_model import model_app
from gpumod.cli_plan import plan_app
from gpumod.cli_preflight import preflight_app
from gpumod.cli_preset import preset_app
from gpumod.cli_prune import prune as prune_command
from gpumod.cli_service import service_app
from gpumod.cli_simulate import simulate_app
from gpumod.cli_template import template_app
from gpumod.cli_watchdog import watchdog_app
from gpumod.config import get_settings
from gpumod.db import Database
from gpumod.registry import ModelRegistry
from gpumod.services.lifecycle import LifecycleManager
from gpumod.services.manager import ServiceManager
from gpumod.services.registry import ServiceRegistry
from gpumod.services.sleep import SleepController
from gpumod.services.unit_installer import UnitFileInstaller
from gpumod.services.vram import VRAMTracker
from gpumod.simulation import SimulationEngine
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.modes import (
    DuplicateModeIdError,
    ModeLoader,
    ModeSyncResult,
    build_mode_dirs,
    sync_modes,
)
from gpumod.templates.presets import (
    DuplicatePresetIdError,
    PresetLoader,
    PresetSyncResult,
    build_preset_dirs,
    sync_presets,
)
from gpumod.visualization import StatusPanel

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Coroutine, Generator


# ---------------------------------------------------------------------------
# AppContext — backend dependency container
# ---------------------------------------------------------------------------


@dataclass
class AppContext:
    """Container for all backend service dependencies.

    Provides a single object through which CLI commands can access
    all backend services without coupling to concrete instantiation.
    """

    db: Database
    registry: ServiceRegistry
    lifecycle: LifecycleManager
    vram: VRAMTracker
    sleep: SleepController
    manager: ServiceManager
    model_registry: ModelRegistry
    template_engine: TemplateEngine
    preset_loader: PresetLoader
    mode_loader: ModeLoader
    simulation: SimulationEngine


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------


def _default_db_path() -> Path:
    """Return the default database path from centralized settings."""
    return get_settings().db_path


def _builtin_presets_dir() -> Path:
    """Return the built-in presets directory from centralized settings."""
    return get_settings().presets_dir


def _extra_preset_dirs() -> list[Path]:
    """Return the persisted extra preset dirs (``GPUMOD_EXTRA_PRESET_DIRS``)."""
    return list(get_settings().extra_preset_dirs)


def _extra_mode_dirs() -> list[Path]:
    """Return the persisted extra mode dirs (``GPUMOD_EXTRA_MODE_DIRS``)."""
    return list(get_settings().extra_mode_dirs)


def _unconfigured_dirs(requested: list[Path], builtin: Path, extra: list[Path]) -> list[Path]:
    """Dirs in *requested* that are neither *builtin* nor in *extra*."""
    configured = {d.resolve() for d in (builtin, *extra)}
    return [d for d in requested if d.resolve() not in configured]


def _reject_unconfigured_dirs(
    console: Console, option: str, env_var: str, unconfigured: list[Path], extra: list[Path]
) -> None:
    """Exit 1 if init was given a dir that is not persisted in *env_var*.

    gpumod-hs69.17/18: a dir loaded for one init run only would be deleted by
    the next command's sync, so ``--preset-dir`` / ``--mode-dir`` only assert
    that the dir is configured.
    """
    if not unconfigured:
        return
    missing = os.pathsep.join(str(d) for d in unconfigured)
    suggested = os.pathsep.join(str(d) for d in (*extra, *unconfigured))
    console.print(
        f"[bold red]Error:[/bold red] {option} not configured in {env_var}: {missing}. "
        "Entries loaded only by init would be deleted by the next command's sync. "
        f'Persist it first, e.g. export {env_var}="{suggested}"'
    )
    raise typer.Exit(code=1)


def _builtin_modes_dir() -> Path:
    """Return the built-in modes directory from centralized settings."""
    return get_settings().modes_dir


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


async def create_context(db_path: Path | None = None) -> AppContext:
    """Create and wire up all backend dependencies.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file. Defaults to
        ``~/.config/gpumod/gpumod.db``.

    Returns
    -------
    AppContext
        A fully-initialized context with all backend services.
    """
    resolved_db_path = db_path if db_path is not None else _default_db_path()

    # Ensure parent directory exists.
    resolved_db_path.parent.mkdir(parents=True, exist_ok=True)

    db = Database(resolved_db_path)
    await db.connect()

    registry = ServiceRegistry(db)
    unit_installer = UnitFileInstaller(db=db, template_engine=TemplateEngine())
    lifecycle = LifecycleManager(registry, unit_installer=unit_installer, db=db)
    vram = VRAMTracker()
    sleep = SleepController(registry)
    manager = ServiceManager(
        db=db,
        registry=registry,
        lifecycle=lifecycle,
        vram=vram,
        sleep=sleep,
    )
    model_registry = ModelRegistry(db)
    template_engine = TemplateEngine()

    # gpumod-hs69.17: built-in dir + persisted GPUMOD_EXTRA_PRESET_DIRS, so
    # every command's sync sees the same preset set (no silent deletion).
    # A missing configured dir is carried on the loader so sync skips deletes.
    found = build_preset_dirs(_builtin_presets_dir(), _extra_preset_dirs())
    preset_loader = PresetLoader(preset_dirs=found.dirs, missing_dirs=found.missing)

    # gpumod-hs69.18: same for modes (GPUMOD_EXTRA_MODE_DIRS).
    found_modes = build_mode_dirs(_builtin_modes_dir(), _extra_mode_dirs())
    mode_loader = ModeLoader(mode_dirs=found_modes.dirs, missing_dirs=found_modes.missing)

    simulation = SimulationEngine(db=db, vram=vram, model_registry=model_registry)

    return AppContext(
        db=db,
        registry=registry,
        lifecycle=lifecycle,
        vram=vram,
        sleep=sleep,
        manager=manager,
        model_registry=model_registry,
        template_engine=template_engine,
        preset_loader=preset_loader,
        mode_loader=mode_loader,
        simulation=simulation,
    )


# ---------------------------------------------------------------------------
# cli_context — async context manager for CLI commands
# ---------------------------------------------------------------------------


@asynccontextmanager
async def cli_context(
    db_path: Path | None = None,
    *,
    no_sync: bool = False,
) -> AsyncGenerator[AppContext, None]:
    """Async context manager that creates an AppContext and closes the DB.

    Replaces the repeated pattern of calling create_context() in a
    try/finally with an explicit ctx.db.close() call.

    By default, syncs presets and modes from YAML files to the database
    before yielding. This ensures the DB always reflects the current
    state of YAML definitions.

    Parameters
    ----------
    db_path:
        Optional path forwarded to :func:`create_context`.
    no_sync:
        If True, skip auto-sync of presets and modes. Useful for
        read-only commands or when sync is not needed.

    Yields
    ------
    AppContext
        A fully-initialized context with all backend services.
    """
    ctx = await create_context(db_path=db_path)
    try:
        if not no_sync:
            # gpumod-hs69.27: mode sync reads the services table; after a failed
            # preset sync that table is stale, and syncing modes against it can
            # trim (even empty) persisted mode service lists. Skip it, as init does.
            presets_synced = False
            try:
                preset_result = await sync_presets(ctx.db, ctx.preset_loader)
                presets_synced = True
                logger.debug(
                    "Preset sync: %d inserted, %d updated, %d unchanged, %d deleted",
                    preset_result.inserted,
                    preset_result.updated,
                    preset_result.unchanged,
                    preset_result.deleted,
                )
            except DuplicatePresetIdError as exc:
                # Raised by discovery, before any DB write.
                logger.warning("Preset sync skipped entirely; database unchanged: %s", exc)
            except Exception as exc:
                logger.warning("Preset sync failed: %s", exc)

            if not presets_synced:
                logger.warning("Mode sync skipped because preset sync failed")
            else:
                try:
                    mode_result = await sync_modes(ctx.db, ctx.mode_loader)
                    logger.debug(
                        "Mode sync: %d inserted, %d updated, %d unchanged, %d deleted",
                        mode_result.inserted,
                        mode_result.updated,
                        mode_result.unchanged,
                        mode_result.deleted,
                    )
                except DuplicateModeIdError as exc:
                    # Raised by discovery, before any DB write.
                    logger.warning("Mode sync skipped entirely; database unchanged: %s", exc)
                except Exception as exc:
                    logger.warning("Mode sync failed: %s", exc)

        yield ctx
    finally:
        await ctx.db.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine from synchronous Typer command code.

    Parameters
    ----------
    coro:
        An awaitable coroutine to execute.

    Returns
    -------
    T
        The return value of the coroutine, preserving the original type.
    """
    return asyncio.run(coro)


def json_output(data: Any, *, as_json: bool) -> Any:
    """Conditionally print data as JSON or return it for Rich formatting.

    Parameters
    ----------
    data:
        The data to output.
    as_json:
        If True, print as formatted JSON to stdout and return None.
        If False, return data unchanged for Rich table rendering.

    Returns
    -------
    Any | None
        None if printed as JSON, otherwise the original data.
    """
    if as_json:
        print(json.dumps(data, indent=2, default=str))
        return None
    return data


@contextmanager
def error_handler(
    console: Console | None = None,
) -> Generator[None, None, None]:
    """Context manager that catches exceptions and prints Rich-formatted errors.

    SystemExit, KeyboardInterrupt, and typer.Exit are allowed to propagate.

    Parameters
    ----------
    console:
        Optional Rich Console instance for output. Creates a new one if None.
    """
    if console is None:
        console = Console(stderr=True)
    try:
        yield
    except (SystemExit, KeyboardInterrupt, typer.Exit):
        raise
    except Exception as exc:
        # gpumod-p2gj: print the error for the human, then propagate a non-zero
        # exit code so shell automation (set -e / $?) can detect the failure.
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="gpumod",
    help="GPU Service Manager for ML workloads.",
    no_args_is_help=True,
)


def run_cli() -> None:
    """Entry point for the ``gpumod`` console script."""
    app()


app.add_typer(service_app, name="service")
app.add_typer(mode_app, name="mode")
app.add_typer(template_app, name="template")
app.add_typer(model_app, name="model")
app.add_typer(preset_app, name="preset")
app.command(name="prune")(prune_command)
app.add_typer(simulate_app, name="simulate")
app.add_typer(plan_app, name="plan")
app.add_typer(discover_app, name="discover")
app.add_typer(preflight_app, name="preflight")
app.add_typer(doctor_app, name="doctor")
app.add_typer(compat_app, name="compat")
app.add_typer(watchdog_app, name="watchdog")
app.add_typer(llama_swap_app, name="llama-swap")


# ---------------------------------------------------------------------------
# install-server command (gpumod-xbx)
# ---------------------------------------------------------------------------


@app.command("install-server")
def install_server(
    dry_run: bool = typer.Option(False, "--dry-run", help="Print unit file without writing."),
    transport: str = typer.Option(
        None, "--transport", help="MCP transport (stdio, sse, streamable-http)."
    ),
    host: str = typer.Option(None, "--host", help="Host to bind MCP server to."),
    port: int = typer.Option(None, "--port", help="Port to bind MCP server to."),
    unit_dir: str = typer.Option(None, "--unit-dir", help="Target directory for unit file."),
    no_reload: bool = typer.Option(False, "--no-reload", help="Skip systemctl daemon-reload."),
    adopt: bool = typer.Option(
        False,
        "--adopt",
        help=(
            "Take over an existing gpumod-mcp.service gpumod cannot prove it wrote "
            "(backed up to *.gpumod-bak)."
        ),
    ),
) -> None:
    """Install the gpumod MCP server as a systemd user service."""
    from gpumod.services.mcp_installer import (
        detect_server_paths,
        install_server_unit,
        render_mcp_unit,
    )
    from gpumod.services.unit_ownership import UnitOwnershipError, UnitShadowError

    console = Console()
    paths = detect_server_paths()

    if dry_run:
        rendered = render_mcp_unit(
            python_bin=paths["python_bin"],
            venv_bin=paths["venv_bin"],
            working_dir=paths["working_dir"],
            transport=transport,
            host=host,
            port=port,
        )
        console.print(rendered)
        return

    target_dir = Path(unit_dir) if unit_dir else None
    try:
        unit_path = install_server_unit(
            python_bin=paths["python_bin"],
            venv_bin=paths["venv_bin"],
            working_dir=paths["working_dir"],
            transport=transport,
            host=host,
            port=port,
            unit_dir=target_dir,
            adopt=adopt,
        )
    except (UnitOwnershipError, UnitShadowError) as exc:
        # gpumod-hs69.29: a refusal is an expected outcome, not a traceback.
        console.print(f"[bold red]Error:[/bold red] {exc}", soft_wrap=True)
        raise typer.Exit(1) from exc

    console.print(f"[bold green]Installed:[/bold green] {unit_path}")

    if not no_reload:
        import subprocess

        subprocess.run(
            ["/usr/bin/systemctl", "--user", "daemon-reload"],
            check=False,
        )
        console.print("[dim]Ran systemctl --user daemon-reload[/dim]")

    console.print(
        "\n[bold]To enable and start:[/bold]\n"
        "  systemctl --user enable gpumod-mcp\n"
        "  systemctl --user start gpumod-mcp"
    )


# ---------------------------------------------------------------------------
# State color mapping for Rich table rendering
# ---------------------------------------------------------------------------

_STATE_COLORS: dict[str, str] = {
    "running": "green",
    "starting": "green",
    "sleeping": "yellow",
    "stopping": "yellow",
    "unhealthy": "red",
    "failed": "red",
    "stopped": "dim",
    "unknown": "dim",
}


# ---------------------------------------------------------------------------
# Top-level commands
# ---------------------------------------------------------------------------


@app.command()
def status(
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
    visual: bool = typer.Option(False, "--visual", help="Show VRAM bar visualization."),
    no_sync: bool = typer.Option(False, "--no-sync", help="Skip auto-sync of presets and modes."),
) -> None:
    """Show system status (GPU, VRAM, services)."""
    console = Console()

    async def _cmd() -> None:
        async with cli_context(no_sync=no_sync) as ctx:
            system_status = await ctx.manager.get_status()

            if as_json:
                json_output(
                    system_status.model_dump(mode="json"),
                    as_json=True,
                )
                return

            if visual:
                panel = StatusPanel()
                rendered = panel.render(system_status)
                console.print(rendered)
                return

            if system_status.gpu is None:
                console.print("[bold yellow]Warning:[/bold yellow] No GPU detected")
            else:
                gpu = system_status.gpu
                console.print(
                    f"[bold]GPU:[/bold] {gpu.name}  [dim]VRAM: {gpu.vram_total_mb} MB[/dim]"
                )

            if system_status.current_mode is not None:
                console.print(f"[bold]Mode:[/bold] {system_status.current_mode}")

            if system_status.services:
                table = Table(title="Services")
                table.add_column("Name", style="bold")
                table.add_column("State")
                table.add_column("VRAM (MB)", justify="right")
                table.add_column("Driver")

                for si in system_status.services:
                    state_val = si.status.state.value
                    color = _STATE_COLORS.get(state_val, "dim")
                    vram = (
                        si.status.vram_mb if si.status.vram_mb is not None else si.service.vram_mb
                    )
                    table.add_row(
                        si.service.name,
                        f"[{color}]{state_val}[/{color}]",
                        str(vram),
                        si.service.driver.value,
                    )
                console.print(table)
            else:
                console.print("[dim]No services registered.[/dim]")

    with error_handler(console=console):
        run_async(_cmd())


@app.command()
def tui() -> None:
    """Launch the interactive TUI dashboard."""
    from gpumod.tui import GpumodApp

    async def _run() -> None:
        async with cli_context() as ctx:
            tui_app = GpumodApp(ctx=ctx)
            await tui_app.run_async()

    run_async(_run())


@app.command()
def init(
    db_path: str = typer.Option(
        None,
        "--db-path",
        help="Path to the SQLite database file.",
    ),
    preset_dir: list[Path] | None = typer.Option(  # noqa: B008
        None,
        "--preset-dir",
        help=(
            "Preset directory that must already be configured in "
            "GPUMOD_EXTRA_PRESET_DIRS (repeatable); init fails otherwise, because "
            "presets from an unconfigured dir would be deleted by the next sync."
        ),
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
    mode_dir: list[Path] | None = typer.Option(  # noqa: B008
        None,
        "--mode-dir",
        help=(
            "Mode directory that must already be configured in "
            "GPUMOD_EXTRA_MODE_DIRS (repeatable); init fails otherwise, because "
            "modes from an unconfigured dir would be deleted by the next sync."
        ),
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
) -> None:
    """Initialize the gpumod database and configuration."""
    console = Console()

    async def _cmd() -> None:
        resolved_path = Path(db_path) if db_path is not None else None
        # gpumod-hs69.19: run the sync here (not in cli_context) so init reports
        # what actually changed, and so a sync error (e.g. duplicate preset ids)
        # fails init instead of being logged and hidden.
        async with cli_context(db_path=resolved_path, no_sync=True) as ctx:
            preset_result = await sync_presets(ctx.db, ctx.preset_loader)
            console.print(
                f"[bold green]Services:[/bold green] {_sync_counts(preset_result, 'preset')}"
            )
            if preset_result.deletes_skipped:
                console.print(f"[yellow]{_kept_message(preset_result, 'service')}[/yellow]")

            mode_result = await sync_modes(ctx.db, ctx.mode_loader)
            console.print(f"[bold green]Modes:[/bold green] {_sync_counts(mode_result, 'mode')}")
            if mode_result.deletes_skipped:
                console.print(f"[yellow]{_kept_message(mode_result, 'mode')}[/yellow]")
            for warning in mode_result.warnings:
                console.print(f"[yellow]{warning}[/yellow]")

            console.print("[bold green]Initialized.[/bold green]")

    # gpumod-hs69.17/18: --preset-dir / --mode-dir only assert the dir is
    # persisted; loading a dir for this run alone would let the next
    # command's sync delete what it loaded.
    _reject_unconfigured_dirs(
        console,
        "--preset-dir",
        "GPUMOD_EXTRA_PRESET_DIRS",
        _unconfigured_dirs(list(preset_dir or []), _builtin_presets_dir(), _extra_preset_dirs()),
        _extra_preset_dirs(),
    )
    _reject_unconfigured_dirs(
        console,
        "--mode-dir",
        "GPUMOD_EXTRA_MODE_DIRS",
        _unconfigured_dirs(list(mode_dir or []), _builtin_modes_dir(), _extra_mode_dirs()),
        _extra_mode_dirs(),
    )

    with error_handler(console=console):
        run_async(_cmd())


_KEPT_REASONS = (
    ("missing", "in a missing dir"),
    ("empty", "in a dir with no YAML"),
    ("unconfigured", "from a dir not configured now"),
    ("unknown", "with unknown origin"),
)


def _kept_message(result: PresetSyncResult | ModeSyncResult, noun: str) -> str:
    """'Kept N <noun>(s): a in a missing dir, b ...' (gpumod-hs69.25 review)."""
    parts = [
        f"{result.kept_by_reason[reason]} {label}"
        for reason, label in _KEPT_REASONS
        if result.kept_by_reason.get(reason)
    ]
    message = f"Kept {result.deletes_skipped} {noun}(s): {', '.join(parts)}"
    if result.kept_by_reason.get("unconfigured") or result.kept_by_reason.get("unknown"):
        message += " (see `gpumod prune`)"
    return message


def _sync_counts(result: PresetSyncResult | ModeSyncResult, noun: str) -> str:
    """'N <noun>(s): I inserted, U updated, C unchanged, D deleted' for init."""
    total = result.inserted + result.updated + result.unchanged
    return (
        f"{total} {noun}(s): {result.inserted} inserted, {result.updated} updated, "
        f"{result.unchanged} unchanged, {result.deleted} deleted"
    )


def _format_sync_summary(
    preset_result: Any,
    mode_result: Any,
) -> list[str]:
    """Build summary parts from sync results."""
    parts = []
    if preset_result.inserted > 0:
        parts.append(f"{preset_result.inserted} inserted")
    if preset_result.updated > 0:
        parts.append(f"{preset_result.updated} updated")
    if preset_result.deleted > 0:
        parts.append(f"{preset_result.deleted} deleted")
    if mode_result.inserted > 0:
        parts.append(f"{mode_result.inserted} modes inserted")
    if mode_result.updated > 0:
        parts.append(f"{mode_result.updated} modes updated")
    if mode_result.deleted > 0:
        parts.append(f"{mode_result.deleted} modes deleted")
    return parts


@app.command()
def watch(
    timeout: float = typer.Option(
        None,
        "--timeout",
        help="Stop watching after N seconds (for testing).",
    ),
    debounce: int = typer.Option(
        500,
        "--debounce",
        help="Debounce window in milliseconds.",
    ),
    no_sync: bool = typer.Option(
        False,
        "--no-sync",
        help="Skip initial sync before starting watcher.",
    ),
) -> None:
    """Watch preset/mode directories for changes and auto-sync.

    Monitors YAML files for changes and automatically syncs to the database.
    Useful for rapid iteration during development.
    """
    from gpumod.watcher import run_watcher

    console = Console()

    async def _run_watch() -> None:
        async with cli_context(no_sync=no_sync) as ctx:
            console.print("[bold]gpumod watch[/bold] starting...")
            console.print(f"  Preset dirs: {[str(d) for d in ctx.preset_loader.preset_dirs]}")
            console.print(f"  Mode dirs: {[str(d) for d in ctx.mode_loader.mode_dirs]}")
            console.print(f"  Debounce: {debounce}ms\n")
            console.print("[dim]Watching for changes. Press Ctrl+C to stop.[/dim]")

            async def do_sync() -> None:
                """Sync presets and modes, print summary."""
                try:
                    preset_result = await sync_presets(ctx.db, ctx.preset_loader)
                    mode_result = await sync_modes(ctx.db, ctx.mode_loader)
                    parts = _format_sync_summary(preset_result, mode_result)
                    if parts:
                        console.print(f"[green]Synced:[/green] {', '.join(parts)}")
                    else:
                        console.print("[dim]No changes detected.[/dim]")
                except Exception as exc:
                    console.print(f"[red]Sync error:[/red] {exc}")
                    logger.exception("Sync failed")

            try:
                await run_watcher(
                    preset_dirs=ctx.preset_loader.preset_dirs,
                    mode_dirs=ctx.mode_loader.mode_dirs,
                    sync_fn=do_sync,
                    debounce_ms=debounce,
                    watch_timeout=timeout,
                )
            except KeyboardInterrupt:
                console.print("\n[dim]Watcher stopped.[/dim]")

    with error_handler(console=console):
        run_async(_run_watch())
