"""Mode CLI commands -- gpumod mode list|status|switch|create."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from gpumod.templates.sync_origins import MANUAL_ORIGIN
from gpumod.validation import sanitize_name

if TYPE_CHECKING:
    from gpumod.models import Mode, ModeResult

mode_app = typer.Typer(name="mode", help="Manage service modes.")

_console = Console()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mode_to_dict(mode: Mode) -> dict[str, Any]:
    """Convert a Mode to a JSON-serialisable dict."""
    return {
        "id": mode.id,
        "name": mode.name,
        "description": mode.description,
        "services": mode.services,
        "total_vram_mb": mode.total_vram_mb,
    }


def _mode_result_to_dict(result: ModeResult) -> dict[str, Any]:
    """Convert a ModeResult to a JSON-serialisable dict."""
    return {
        "success": result.success,
        "mode_id": result.mode_id,
        "started": result.started,
        "stopped": result.stopped,
        "message": result.message,
        "errors": result.errors,
    }


def _slugify(name: str) -> str:
    """Generate a mode ID from a human-readable name.

    Lowercases, replaces non-alphanumeric chars with hyphens, and strips
    leading/trailing hyphens.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower())
    return slug.strip("-")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@mode_app.command("list")
def list_modes(
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
) -> None:
    """List all registered service modes."""
    from gpumod.cli import cli_context, error_handler, json_output, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                modes: list[Mode] = await ctx.db.list_modes()

                if not modes:
                    if as_json:
                        json_output([], as_json=True)
                    else:
                        _console.print("[dim]No modes defined.[/dim]")
                    return

                rows = [_mode_to_dict(m) for m in modes]

                if json_output(rows, as_json=as_json) is None:
                    return

                # Rich table output
                table = Table(title="Service Modes")
                table.add_column("ID", style="cyan")
                table.add_column("Name", style="bold")
                table.add_column("Description")
                table.add_column("Total VRAM (MB)", justify="right")

                for row in rows:
                    table.add_row(
                        row["id"],
                        sanitize_name(row["name"]),
                        sanitize_name(row["description"]) if row["description"] else "-",
                        str(row["total_vram_mb"]) if row["total_vram_mb"] is not None else "-",
                    )

                _console.print(table)

    run_async(_cmd())


@mode_app.command("status")
def mode_status(
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
) -> None:
    """Show the currently active service mode."""
    from gpumod.cli import cli_context, error_handler, json_output, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                current_mode_id: str | None = await ctx.db.get_current_mode()

                if current_mode_id is None:
                    if as_json:
                        json_output({"active": False, "mode": None}, as_json=True)
                    else:
                        _console.print("[dim]No active mode.[/dim]")
                    return

                mode: Mode | None = await ctx.db.get_mode(current_mode_id)
                if mode is None:
                    _console.print(
                        f"[yellow]Current mode '{current_mode_id}' not found in database.[/yellow]"
                    )
                    return

                data = _mode_to_dict(mode)
                if json_output(data, as_json=as_json) is None:
                    return

                # Rich panel output
                lines = [
                    f"[bold]Name:[/bold]        {sanitize_name(mode.name)}",
                    f"[bold]Description:[/bold] {mode.description or '-'}",
                    f"[bold]Services:[/bold]    "
                    f"{', '.join(mode.services) if mode.services else '-'}",
                    f"[bold]Total VRAM:[/bold]  {mode.total_vram_mb} MB"
                    if mode.total_vram_mb is not None
                    else "-",
                ]

                panel = Panel(
                    "\n".join(lines),
                    title=f"Active Mode: {mode.id}",
                    border_style="green",
                )
                _console.print(panel)

    run_async(_cmd())


def _print_switch_result(result: ModeResult) -> None:
    """Print mode switch result as rich output."""
    if result.success:
        _console.print(
            f"[green]Switched to mode [bold]{result.mode_id}[/bold] successfully.[/green]"
        )
    else:
        _console.print(f"[red]Failed to switch to mode [bold]{result.mode_id}[/bold].[/red]")

    if result.message:
        _console.print(f"  {result.message}")

    if result.started:
        _console.print("[green]Started:[/green]")
        for svc in result.started:
            _console.print(f"  [green]+[/green] {sanitize_name(svc)}")

    if result.stopped:
        _console.print("[red]Stopped:[/red]")
        for svc in result.stopped:
            _console.print(f"  [red]-[/red] {sanitize_name(svc)}")

    if result.errors:
        _console.print("[yellow]Errors:[/yellow]")
        for err in result.errors:
            _console.print(f"  [yellow]![/yellow] {err}")


@mode_app.command("switch")
def switch_mode(
    mode_id: str = typer.Argument(help="Mode ID to switch to."),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
) -> None:
    """Switch to a different service mode."""
    from gpumod.cli import cli_context, error_handler, json_output, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                result: ModeResult = await ctx.manager.switch_mode(mode_id)

                data = _mode_result_to_dict(result)
                if json_output(data, as_json=as_json) is not None:
                    _print_switch_result(result)

                # gpumod-99qy: a failed switch exits non-zero (JSON and rich output alike)
                # so scripts, preflight wrappers and gate CHECKs can detect it.
                if not result.success:
                    raise typer.Exit(code=1)

    run_async(_cmd())


@mode_app.command("create")
def create_mode(
    name: str = typer.Argument(help="Name for the new mode."),
    services: str = typer.Option("", "--services", help="Comma-separated service IDs."),
    description: str = typer.Option("", "--description", help="Mode description."),
) -> None:
    """Create a new service mode."""
    from gpumod.cli import cli_context, error_handler, run_async
    from gpumod.models import Mode as ModeModel

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                # Parse service IDs
                service_ids: list[str] = [s.strip() for s in services.split(",") if s.strip()]

                # Validate service IDs exist
                invalid_ids: list[str] = []
                for sid in service_ids:
                    svc = await ctx.db.get_service(sid)
                    if svc is None:
                        invalid_ids.append(sid)

                if invalid_ids:
                    _console.print(
                        f"[red]Error: Services not found: {', '.join(invalid_ids)}[/red]"
                    )
                    return

                # Generate mode ID from name
                mode_id = _slugify(name)

                mode = ModeModel(
                    id=mode_id,
                    name=name,
                    description=description or None,
                    services=service_ids,
                )

                await ctx.db.insert_mode(mode)
                # gpumod-hs69.25: DB-only mode -> sync keeps it silently, prune skips it.
                await ctx.db.set_sync_origin("mode", mode_id, MANUAL_ORIGIN)

                if service_ids:
                    await ctx.db.set_mode_services(mode_id, service_ids)

                _console.print(f"[green]Created mode [bold]{mode_id}[/bold] ({name}).[/green]")
                if service_ids:
                    _console.print(
                        f"  Services: {', '.join(sanitize_name(s) for s in service_ids)}"
                    )

    run_async(_cmd())


@mode_app.command("sync")
def sync_modes_cmd(
    db_path: str = typer.Option(
        None,
        "--db-path",
        help="Path to the SQLite database file.",
    ),
) -> None:
    """Sync YAML mode files into the database.

    Compares each mode YAML file against the DB and inserts new
    modes or updates changed ones. Unchanged modes are skipped.
    Calculates total_vram_mb from service VRAM values.
    """
    from pathlib import Path

    from gpumod.cli import _kept_message, cli_context, error_handler, run_async
    from gpumod.templates.modes import sync_modes
    from gpumod.templates.presets import sync_presets

    async def _cmd() -> None:
        resolved_path = Path(db_path) if db_path is not None else None
        # gpumod-iqxz.1: no_sync so this command's summary counts what it did,
        # not what cli_context's auto-sync already did (init, gpumod-hs69.19).
        async with cli_context(db_path=resolved_path, no_sync=True) as ctx:
            # gpumod-hs69.27: presets first — mode sync reads the services table.
            # Unprinted; only the mode summary is user-facing.
            await sync_presets(ctx.db, ctx.preset_loader)
            result = await sync_modes(ctx.db, ctx.mode_loader)

            _console.print(
                f"[bold green]Mode sync:[/bold green] "
                f"{result.inserted} inserted, "
                f"{result.updated} updated, "
                f"{result.unchanged} unchanged, "
                f"{result.deleted} deleted."
            )
            if result.deletes_skipped:
                _console.print(f"[yellow]{_kept_message(result, 'mode')}[/yellow]")

            if result.warnings:
                _console.print("[yellow]Warnings:[/yellow]")
                for warning in result.warnings:
                    _console.print(f"  [yellow]![/yellow] {warning}")

    with error_handler(console=_console):
        run_async(_cmd())
