"""``gpumod prune`` -- remove services/modes whose YAML origin is gone (gpumod-hs69.25)."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from gpumod.services.systemd import get_unit_state
from gpumod.templates.prune import apply_prune, plan_prune

_console = Console()


def prune(
    db_path: str = typer.Option(None, "--db-path", help="Path to the SQLite database file."),
    yes: bool = typer.Option(False, "--yes", help="Delete the listed items (default: list only)."),
) -> None:
    """Remove services and modes whose YAML is gone and whose origin dir is not configured.

    Sync keeps such items (e.g. after a run without GPUMOD_EXTRA_PRESET_DIRS),
    so removing an extra dir from the setting on purpose needs this explicit
    step. Lists first; deletes only with --yes. Services whose systemd unit is
    not stopped, and the current mode, are refused. Items from a configured
    but missing dir are never pruned.
    """
    from gpumod.cli import cli_context, error_handler, run_async

    async def _cmd() -> int:
        resolved = Path(db_path) if db_path is not None else None
        async with cli_context(db_path=resolved) as ctx:
            plan = await plan_prune(ctx.db, ctx.preset_loader, ctx.mode_loader)
            if plan.is_empty:
                _console.print("Nothing to prune.")
                return 0

            _console.print(
                f"[bold]Prunable:[/bold] {len(plan.services)} service(s), "
                f"{len(plan.modes)} mode(s)"
            )
            for item in (*plan.services, *plan.modes):
                used = (
                    f" (in modes: {escape(', '.join(item.referenced_by))})"
                    if item.referenced_by
                    else ""
                )
                _console.print(
                    f"  {item.kind} {escape(item.item_id)}: {escape(item.reason)}{used}"
                )
            _console.print(
                "Only database rows are removed; installed unit files are left in place "
                "(check them with `gpumod doctor units`)."
            )

            if not yes:
                _console.print(
                    "Re-run with --yes to delete them from the database "
                    "(running services and the current mode are refused)."
                )
                return 0

            outcome = await apply_prune(ctx.db, plan, unit_state=get_unit_state)
            for sid in outcome.deleted_services:
                _console.print(f"[green]Deleted service {escape(sid)}[/green]")
            for mid in outcome.deleted_modes:
                _console.print(f"[green]Deleted mode {escape(mid)}[/green]")
            for item_id, why in outcome.refused:
                _console.print(f"[bold red]Refused {escape(item_id)}:[/bold red] {escape(why)}")
            return 1 if outcome.refused else 0

    with error_handler(console=_console):
        code = run_async(_cmd())
    if code:
        raise typer.Exit(code=code)
