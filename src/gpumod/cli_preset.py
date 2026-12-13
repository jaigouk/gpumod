"""Preset CLI commands -- gpumod preset sync."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Coroutine

import typer
from rich.console import Console

preset_app = typer.Typer(name="preset", help="Manage service presets.")

_console = Console()


def _run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine from synchronous CLI code."""
    import asyncio

    return asyncio.run(coro)


@preset_app.command()
def sync(
    db_path: str = typer.Option(
        None,
        "--db-path",
        help="Path to the SQLite database file.",
    ),
) -> None:
    """Sync YAML preset files into the database.

    Compares each preset YAML file against the DB and inserts new
    services or updates changed ones. Unchanged services are skipped.
    """
    from gpumod.cli import _kept_message, cli_context, error_handler
    from gpumod.templates.modes import sync_modes
    from gpumod.templates.presets import sync_presets

    async def _cmd() -> None:
        resolved_path = Path(db_path) if db_path is not None else None
        # gpumod-iqxz.1: no_sync so this command's summary counts what it did,
        # not what cli_context's auto-sync already did (init, gpumod-hs69.19).
        async with cli_context(db_path=resolved_path, no_sync=True) as ctx:
            result = await sync_presets(ctx.db, ctx.preset_loader)

            _console.print(
                f"[bold green]Preset sync:[/bold green] "
                f"{result.inserted} inserted, "
                f"{result.updated} updated, "
                f"{result.unchanged} unchanged, "
                f"{result.deleted} deleted."
            )
            if result.deletes_skipped:
                _console.print(f"[yellow]{_kept_message(result, 'service')}[/yellow]")

            # gpumod-hs69.27: leave modes in step too; a preset sync error raises
            # above and error_handler exits before modes run.
            await sync_modes(ctx.db, ctx.mode_loader)

    with error_handler(console=_console):
        _run_async(_cmd())
