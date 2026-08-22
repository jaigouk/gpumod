"""Template CLI commands -- gpumod template list|show|generate|install|install-all."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from gpumod.services.unit_installer import atomic_write_text
from gpumod.services.unit_ownership import (
    UnitOwnershipError,
    UnitShadowError,
    WriteDecision,
    backup_unit_file,
    check_can_write,
    check_not_shadowing,
    user_unit_dir,
)
from gpumod.validation import safe_unit_stem

template_app = typer.Typer(name="template", help="Manage service templates.")

_console = Console()

# Default systemd unit install directory (user-level units).
# gpumod-hs69.26: one shared helper for every unit writer.
_SYSTEMD_UNIT_DIR = user_unit_dir()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_install_path(target: Path, base_dir: Path) -> None:
    """Validate that the install path is safe (no path traversal).

    Args:
        target: The resolved target file path.
        base_dir: The directory files must reside in.

    Raises:
        ValueError: If the path is outside the allowed directory.
    """
    resolved_target = target.resolve()
    resolved_base = base_dir.resolve()
    is_under_base = str(resolved_target).startswith(str(resolved_base) + "/")
    is_direct_child = resolved_target.parent == resolved_base
    if not is_under_base and not is_direct_child:
        msg = f"Unsafe install path: {target} is outside {base_dir}"
        raise ValueError(msg)


def _check_writable(target_path: Path, rendered: str, *, adopt: bool) -> WriteDecision:
    """gpumod-hs69.26: refuse shadowing units and unit files gpumod does not own.

    Raises ``UnitShadowError`` / ``UnitOwnershipError`` (both ``ValueError``).
    """
    check_not_shadowing(target_path.name, own_dir=_SYSTEMD_UNIT_DIR)
    return check_can_write(target_path, rendered, adopt=adopt)


def _write_unit(target_path: Path, rendered: str, decision: WriteDecision) -> Path | None:
    """Write a checked unit file; an explicit adoption backs the old file up first.

    Returns the backup path for ``WriteDecision.ADOPTED``, else None.
    """
    backup = backup_unit_file(target_path) if decision is WriteDecision.ADOPTED else None
    target_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target_path, rendered)
    return backup


def _adopted_line(path: object, backup: object) -> str:
    return f"[yellow]Adopted (overwrote unmarked file): {path}[/yellow] (backup: {backup})"


def _get_unit_name(service: Any) -> str:
    """Derive the unit file name for a service.

    Uses service.unit_name if set, otherwise defaults to
    ``gpumod-{service.id}``.

    Args:
        service: The service object.

    Returns:
        The unit name (without .service suffix).

    Raises:
        ValueError: If the derived unit name is unsafe (shared rule,
            :func:`gpumod.validation.safe_unit_stem`, gpumod-hs69.16).
    """
    unit_name: str = service.unit_name or f"gpumod-{service.id}"
    # The .service suffix is stripped here and appended by the caller.
    return safe_unit_stem(unit_name)


async def _build_settings(ctx: Any) -> dict[str, str]:
    """Build a settings dict from DB settings for template rendering.

    Automatically resolves binary paths (vllm, llama-server, uvicorn)
    via ``shutil.which`` so that user-level systemd units get absolute
    paths even when the shell PATH isn't inherited. Binary resolution is
    shared with the auto-installer via ``resolve_binary_settings`` so the
    two render paths cannot drift (gpumod-7gna).
    """
    from gpumod.binary_settings import resolve_binary_settings

    settings: dict[str, str] = {}
    for key in ("user", "cuda_devices", "working_dir"):
        val: str | None = await ctx.db.get_setting(key)
        if val is not None:
            settings[key] = val

    settings.update(await resolve_binary_settings(ctx.db))
    return settings


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@template_app.command("list")
def list_templates(
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
) -> None:
    """List available Jinja2 service templates."""
    from gpumod.cli import cli_context, error_handler, json_output, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                templates = ctx.template_engine.available_templates()

                if not templates:
                    if as_json:
                        json_output([], as_json=True)
                    else:
                        _console.print("[dim]No templates available.[/dim]")
                    return

                if json_output(templates, as_json=as_json) is None:
                    return

                table = Table(title="Available Templates")
                table.add_column("Template Name", style="cyan")

                for name in templates:
                    table.add_row(name)

                _console.print(table)

    run_async(_cmd())


@template_app.command("show")
def show_template(
    template_name: str = typer.Argument(help="Name of the template file to render."),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
) -> None:
    """Show a rendered template with sample context."""
    from gpumod.cli import cli_context, error_handler, json_output, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                rendered = ctx.template_engine.render(template_name, {})

                if as_json:
                    json_output(
                        {"template_name": template_name, "rendered": rendered},
                        as_json=True,
                    )
                    return

                _console.print(
                    Panel(
                        Syntax(rendered, "ini", theme="monokai"),
                        title=f"Template: {template_name}",
                        border_style="blue",
                    )
                )

    run_async(_cmd())


@template_app.command("generate")
def generate_template(
    service_id: str = typer.Argument(help="Service ID to generate a unit file for."),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
    output: str | None = typer.Option(None, "--output", "-o", help="Write rendered unit to file."),
) -> None:
    """Generate a systemd unit file for a registered service."""
    from gpumod.cli import cli_context, error_handler, json_output, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                service = await ctx.db.get_service(service_id)
                if service is None:
                    msg = f"Service not found: {service_id!r}"
                    raise KeyError(msg)

                settings = await _build_settings(ctx)
                unit_vars = service.extra_config.get("unit_vars")
                rendered = ctx.template_engine.render_service_unit(
                    service, settings, unit_vars=unit_vars
                )

                if output is not None:
                    out_path = Path(output)
                    await asyncio.to_thread(
                        out_path.parent.mkdir,
                        parents=True,
                        exist_ok=True,
                    )
                    await asyncio.to_thread(out_path.write_text, rendered)
                    _console.print(f"[green]Wrote unit file to [bold]{out_path}[/bold][/green]")
                    return

                if as_json:
                    json_output(
                        {"service_id": service_id, "rendered": rendered},
                        as_json=True,
                    )
                    return

                _console.print(
                    Panel(
                        Syntax(rendered, "ini", theme="monokai"),
                        title=f"Unit file for service: {service_id}",
                        border_style="blue",
                    )
                )

    run_async(_cmd())


@template_app.command("install")
def install_template(
    service_id: str = typer.Argument(help="Service ID to install a unit file for."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
    adopt: bool = typer.Option(
        False,
        "--adopt",
        help=(
            "Take over an existing unit file gpumod cannot prove it wrote "
            "(no gpumod marker for this service and not identical to the current "
            "render). The old file is backed up to <name>.gpumod-bak."
        ),
    ),
) -> None:
    """Install a systemd unit file for a registered service.

    Renders the unit and writes it to the systemd directory.
    Requires --yes for confirmation unless previewing.
    """
    from gpumod.cli import cli_context, error_handler, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                service = await ctx.db.get_service(service_id)
                if service is None:
                    msg = f"Service not found: {service_id!r}"
                    raise KeyError(msg)

                settings = await _build_settings(ctx)
                unit_vars = service.extra_config.get("unit_vars")
                rendered = ctx.template_engine.render_service_unit(
                    service, settings, unit_vars=unit_vars
                )

                unit_name = _get_unit_name(service)
                target_path = _SYSTEMD_UNIT_DIR / f"{unit_name}.service"

                if not yes:
                    _console.print(
                        Panel(
                            Syntax(rendered, "ini", theme="monokai"),
                            title=f"Preview: {target_path}",
                            border_style="yellow",
                        )
                    )
                    _console.print("[yellow]Pass --yes to confirm installation.[/yellow]")
                    return

                # Validate target path is safe
                _validate_install_path(target_path, _SYSTEMD_UNIT_DIR)
                try:
                    decision = _check_writable(target_path, rendered, adopt=adopt)
                except (UnitOwnershipError, UnitShadowError) as exc:
                    # Printed here (unwrapped) so the path and the suggested
                    # `--adopt` command stay copy-pasteable.
                    _console.print(f"[bold red]Error:[/bold red] {exc}", soft_wrap=True)
                    raise typer.Exit(code=1) from exc

                # Write the unit file (backing up an explicitly adopted one)
                backup = _write_unit(target_path, rendered, decision)
                if backup is not None:
                    _console.print(_adopted_line(target_path, backup), soft_wrap=True)
                else:
                    _console.print(
                        f"[green]Installed unit file: [bold]{target_path}[/bold][/green]"
                    )
                # gpumod-kdz5: writing the file is NOT installing it. systemd keeps
                # executing its cached copy until daemon-reload runs, and says nothing —
                # so without this the command reports success while the change has no
                # effect. `install-all` has always reloaded; this path silently did not,
                # which cost a benchmark run measuring a superseded config on 2026-08-22.
                _daemon_reload()

    run_async(_cmd())


# ---------------------------------------------------------------------------
# Helpers (systemd)
# ---------------------------------------------------------------------------


def _daemon_reload() -> None:
    """Run `systemctl --user daemon-reload` to pick up changed unit files."""
    subprocess.run(
        ["systemctl", "--user", "daemon-reload"],  # noqa: S607
        check=False,
        capture_output=True,
    )


# ---------------------------------------------------------------------------
# install-all
# ---------------------------------------------------------------------------


@template_app.command("install-all")
def install_all_templates(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
    as_json: bool = typer.Option(False, "--json", help="Output as JSON."),
    adopt: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--adopt",
        help=(
            "Service id whose existing, unowned unit file gpumod may take over "
            "(backed up to <name>.gpumod-bak). Repeatable."
        ),
    ),
    adopt_all: bool = typer.Option(
        False,
        "--adopt-all",
        help=(
            "Take over every existing unit file gpumod cannot prove it wrote. "
            "Lists the files first; writes only with --yes."
        ),
    ),
) -> None:
    """Re-render and install unit files for ALL registered services.

    Without --yes: prints dry-run summary, then exits.
    With --yes: renders all, writes to systemd dir, daemon-reload once at end.
    A service that cannot be installed (unsafe unit name, render failure, ...)
    is reported and skipped; the others are still installed (gpumod-hs69.16).
    Exit codes: 0 success, 1 if any service was skipped or any other failure.
    """
    from gpumod.cli import cli_context, error_handler, json_output, run_async

    async def _cmd() -> None:
        async with cli_context() as ctx:
            with error_handler(console=_console):
                services = await ctx.registry.list_all()

                if not services:
                    if as_json:
                        json_output([], as_json=True)
                    else:
                        _console.print("[dim]No services registered.[/dim]")
                    return

                adopt_ids = _validated_adopt_ids(adopt, services)
                settings = await _build_settings(ctx)

                def wants_adopt(service: Any) -> bool:
                    return adopt_all or service.id in adopt_ids

                if (adopt_all or adopt_ids) and not as_json:
                    _print_adoption_plan(ctx, services, settings, wants_adopt)

                if not yes:
                    items = [_dry_run_item(s) for s in services]
                    _print_dry_run(items, as_json=as_json, json_output=json_output)
                    _exit_if_skipped(items)
                    return

                # With --yes: render and write each, skipping (not aborting on) bad ones
                results = [
                    _install_one(ctx, service, settings, adopt=wants_adopt(service))
                    for service in services
                ]
                installed = [r for r in results if not r.get("skipped")]
                skipped = [r for r in results if r.get("skipped")]

                if installed:
                    _daemon_reload()

                if as_json:
                    json_output(results, as_json=True)
                    _exit_if_skipped(results)
                    return

                _print_install_summary(installed, skipped)
                _exit_if_skipped(results)

    run_async(_cmd())


def _print_install_summary(installed: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> None:
    """Human-readable install-all summary (gpumod-hs69.16/24)."""
    for item in installed:
        if item.get("adopted"):
            _console.print(_adopted_line(item["path"], item["backup"]), soft_wrap=True)
        else:
            _console.print(f"[green]Installed: [bold]{item['path']}[/bold][/green]")
    for item in skipped:
        # soft_wrap: keep paths and the suggested command copy-pasteable
        _console.print(
            f"[bold red]Skipped:[/bold red] {item['service_id']}: {item['error']}",
            soft_wrap=True,
        )
    if installed:
        msg = f"daemon-reload done. {len(installed)} unit(s) installed."
        _console.print(f"[green]{msg}[/green]")
    else:
        _console.print("[yellow]No unit files installed.[/yellow]")
    if skipped:
        n_skipped = len(skipped)
        _console.print(f"[bold red]{n_skipped} service(s) skipped; see errors above.[/bold red]")


def _install_one(
    ctx: Any, service: Any, settings: dict[str, str], *, adopt: bool = False
) -> dict[str, Any]:
    """Render and write one unit file; on failure return a ``skipped`` record."""
    try:
        unit_name = _get_unit_name(service)
        unit_vars = service.extra_config.get("unit_vars")
        rendered = ctx.template_engine.render_service_unit(service, settings, unit_vars=unit_vars)
        target_path = _SYSTEMD_UNIT_DIR / f"{unit_name}.service"
        _validate_install_path(target_path, _SYSTEMD_UNIT_DIR)
        decision = _check_writable(target_path, rendered, adopt=adopt)
        backup = _write_unit(target_path, rendered, decision)
    except Exception as exc:
        return {"service_id": service.id, "skipped": True, "error": str(exc)}
    return {
        "service_id": service.id,
        "unit_name": unit_name,
        "path": str(target_path),
        "adopted": backup is not None,
        "backup": str(backup) if backup is not None else None,
    }


def _validated_adopt_ids(adopt: list[str] | None, services: list[Any]) -> set[str]:
    """``--adopt`` ids must name registered services (fail before writing anything)."""
    adopt_ids = set(adopt or [])
    unknown = sorted(adopt_ids - {s.id for s in services})
    if unknown:
        msg = f"--adopt names unregistered service id(s): {', '.join(unknown)}"
        raise ValueError(msg)
    return adopt_ids


def _print_adoption_plan(
    ctx: Any, services: list[Any], settings: dict[str, str], wants_adopt: Any
) -> None:
    """List the unit files an explicit adoption would overwrite (nothing written)."""
    planned: list[Path] = []
    for service in services:
        if not wants_adopt(service):
            continue
        try:
            target = _SYSTEMD_UNIT_DIR / f"{_get_unit_name(service)}.service"
            rendered = ctx.template_engine.render_service_unit(
                service, settings, unit_vars=service.extra_config.get("unit_vars")
            )
            if check_can_write(target, rendered, adopt=True) is WriteDecision.ADOPTED:
                planned.append(target)
        except Exception:  # noqa: S112 - reported as a skip by the install itself
            continue
    _console.print(
        "[yellow]Will adopt (overwrite unmarked file; old file backed up to "
        f"*.gpumod-bak): {len(planned)} file(s)[/yellow]",
        soft_wrap=True,
    )
    for target in planned:
        _console.print(f"  {target}", soft_wrap=True, highlight=False)


def _dry_run_item(service: Any) -> dict[str, Any]:
    """Dry-run row for one service; an unsafe unit name becomes a ``skipped`` record."""
    try:
        return {"service_id": service.id, "unit_name": _get_unit_name(service)}
    except ValueError as exc:
        return {"service_id": service.id, "skipped": True, "error": str(exc)}


def _print_dry_run(items: list[dict[str, Any]], *, as_json: bool, json_output: Any) -> None:
    if as_json:
        json_output(items, as_json=True)
        return
    table = Table(title="Services to install (dry-run)")
    table.add_column("Service ID", style="cyan")
    table.add_column("Unit Name", style="green")
    for item in items:
        unit = f"[red]SKIPPED: {item['error']}[/red]" if item.get("skipped") else item["unit_name"]
        table.add_row(item["service_id"], unit)
    _console.print(table)
    _console.print("[yellow]Pass --yes to confirm installation.[/yellow]")


def _exit_if_skipped(items: list[dict[str, Any]]) -> None:
    """Exit 1 when any service was skipped (after everything else was handled)."""
    if any(item.get("skipped") for item in items):
        raise typer.Exit(code=1)
