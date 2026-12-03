"""Doctor CLI — `gpumod doctor venv|sysctl|oom-protection|units`.

``units`` (gpumod-hs69.28) audits the systemd user unit directory; see
:mod:`gpumod.services.unit_audit`. The rest of this docstring is about
``venv`` (gpumod-ng7).

Validates a service's driver venv against the PEP 440 specifiers declared
in either the service's inline ``compat`` field, or a shipped profile
loaded via ``--profile <name>``.

Designed to be invoked both interactively (operator runs it after editing
the venv) and from systemd ``ExecStartPre=`` hooks (template integration
lands in gpumod-l20).

Exit codes:
  0 — venv is OK (or no contract declared)
  1 — DRIFT / MISSING with diagnostic on stderr
  2 — unknown service id
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import typer

from gpumod.services.venv_compat import (
    CompatStatus,
    check_compat,
    find_venv_root,
    read_installed_versions,
)

if TYPE_CHECKING:
    from gpumod.models import Service

doctor_app = typer.Typer(
    name="doctor",
    help="System health checks (venv compat, etc.).",
)


@doctor_app.command("venv")
def venv_command(
    service_id: str = typer.Option(
        ...,
        "--service-id",
        help="ID of the service whose driver venv to validate.",
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        help=(
            "Override the service's inline compat with a shipped profile "
            "(e.g. 'vllm-0.11'). See `gpumod compat list` for available "
            "profiles."
        ),
    ),
) -> None:
    """Validate the installed packages in a service's driver venv."""
    from gpumod.cli import cli_context, run_async
    from gpumod.services.unit_installer import _build_settings

    async def _cmd() -> None:
        async with cli_context(no_sync=True) as ctx:
            try:
                service = await ctx.registry.get(service_id)
            except KeyError as exc:
                sys.stderr.write(f"{exc!s}\n")
                raise typer.Exit(code=2) from None

            declared = _resolve_declared(service, profile)
            if not declared:
                # No contract — no-op success
                raise typer.Exit(code=0)

            # Load settings from DB so settings.vllm_bin (operator-set, points
            # at the dedicated venv) participates in the resolution order.
            # Without this, find_venv_root falls through to shutil.which() and
            # checks the wrong venv — turning the safeguard into a false alarm.
            settings = await _build_settings(ctx.db)
            venv = find_venv_root(service, settings=settings)
            if venv is None:
                sys.stderr.write(
                    f"doctor venv: could not resolve venv root for "
                    f"service {service_id!r}. Set unit_vars.vllm_bin in "
                    "the preset or settings.vllm_bin globally.\n"
                )
                raise typer.Exit(code=1)

            installed = read_installed_versions(venv)
            result = check_compat(declared, installed)
            if result.ok:
                raise typer.Exit(code=0)

            for v in result.violations:
                label = "MISSING" if v.status == CompatStatus.MISSING else "DRIFT"
                installed_str = "(not installed)" if v.installed is None else v.installed
                sys.stderr.write(
                    f"[{label}] {v.package}: installed={installed_str} constraint={v.constraint}\n"
                )
            raise typer.Exit(code=1)

    run_async(_cmd())


def _resolve_declared(service: Service, profile_name: str | None) -> dict[str, str]:
    """Pick the active compat contract: --profile wins; else service.compat."""
    if profile_name is not None:
        from gpumod.cli_compat import load_profile

        try:
            return load_profile(profile_name)
        except FileNotFoundError as exc:
            sys.stderr.write(f"{exc!s}\n")
            raise typer.Exit(code=1) from None
    return service.compat or {}


@doctor_app.command("sysctl")
def sysctl_command(
    threshold: int = typer.Option(
        None,
        "--threshold",
        help=(
            "Minimum acceptable vm.min_free_kbytes (kB). Defaults to the "
            "module-level RECOMMENDED_MIN_FREE_KBYTES (1 GiB)."
        ),
    ),
) -> None:
    """Verify kernel sysctl tuning for GPU stability (gpumod-ej0).

    Currently checks ``vm.min_free_kbytes``. Reads /proc/sys/vm/min_free_kbytes
    and refuses with actionable remediation when the value is below the
    recommended threshold.

    Exit codes:
      0 — sysctl is OK
      1 — below threshold or unreadable
    """
    from gpumod.services.sysctl_check import (
        RECOMMENDED_MIN_FREE_KBYTES,
        check_min_free_kbytes,
        read_min_free_kbytes,
    )

    current = read_min_free_kbytes()
    actual_threshold = threshold if threshold is not None else RECOMMENDED_MIN_FREE_KBYTES
    result = check_min_free_kbytes(current, threshold=actual_threshold)

    if result.ok:
        typer.echo(
            f"sysctl OK: vm.min_free_kbytes={result.current} kB "
            f"(>= recommended {result.threshold} kB)"
        )
        raise typer.Exit(code=0)

    sys.stderr.write(f"[sysctl] {result.remediation}\n")
    raise typer.Exit(code=1)


@doctor_app.command("oom-protection")
def oom_protection_command() -> None:
    """Verify OOM protection drop-ins are installed (gpumod-1lpe).

    Checks that code-server and systemd-oomd drop-in configs are present
    and contain the expected directives.

    Exit codes:
      0 — protection is correctly installed
      1 — missing or misconfigured
    """
    from gpumod.services.oom_protection_check import check_oom_protection

    result = check_oom_protection()

    if result.ok:
        typer.echo("oom-protection OK: drop-ins installed and directives correct")
        raise typer.Exit(code=0)

    sys.stderr.write(f"[oom-protection] {result.remediation}\n")
    raise typer.Exit(code=1)


@doctor_app.command("units")
def units_command(
    unit_dir: str = typer.Option(
        None,
        "--unit-dir",
        help="systemd user unit directory to audit (default: ~/.config/systemd/user).",
    ),
) -> None:
    """Audit unit files against registered services (gpumod-hs69.28). Report only.

    Findings: gpumod-marked unit files with no registered service (orphaned),
    registered services with no unit file (missing), and unmarked files at a
    registered service's path that gpumod will not overwrite without
    ``--adopt``. Unmarked, unregistered files (not gpumod's) are only counted.
    Nothing is modified or deleted.

    Exit codes:
      0 — no findings
      1 — at least one finding
    """
    from pathlib import Path

    from gpumod.cli import cli_context, run_async
    from gpumod.services.unit_audit import RegisteredUnit, audit_units
    from gpumod.services.unit_installer import _SYSTEMD_UNIT_DIR, _build_settings
    from gpumod.validation import safe_unit_stem

    target = Path(unit_dir).expanduser() if unit_dir else _SYSTEMD_UNIT_DIR

    async def _cmd() -> None:
        async with cli_context(no_sync=True) as ctx:
            services = await ctx.registry.list_all()
            settings = await _build_settings(ctx.db)
            registered: dict[str, RegisteredUnit] = {}
            for svc in services:
                if not svc.unit_name:
                    continue
                try:
                    name = f"{safe_unit_stem(svc.unit_name)}.service"
                except ValueError:
                    continue
                try:
                    rendered: str | None = ctx.template_engine.render_service_unit(
                        svc, settings, unit_vars=svc.extra_config.get("unit_vars")
                    )
                except Exception:
                    rendered = None
                registered[name] = RegisteredUnit(svc.id, rendered)

        result = audit_units(target, registered)
        typer.echo(f"unit dir: {_display_path(target)}")
        for ref in result.orphaned:
            owner = ref.service_id or "unknown"
            typer.echo(f"[orphaned] {ref.file} (gpumod marker, service {owner} not registered)")
        for ref in result.missing:
            typer.echo(f"[missing] {ref.service_id}: no unit file {ref.file}")
        for ref in result.needs_adopt:
            typer.echo(
                f"[needs-adopt] {ref.file} (service {ref.service_id}): not gpumod-marked; "
                f"run `gpumod template install {ref.service_id} --yes --adopt` to take it over"
            )
        if result.auto_adoptable:
            typer.echo(
                f"[info] {len(result.auto_adoptable)} unmarked unit(s) match the current "
                "render and will be adopted automatically on the next install"
            )
        typer.echo(
            f"units: {len(result.managed)} managed, {len(result.orphaned)} orphaned, "
            f"{len(result.missing)} missing, {len(result.needs_adopt)} need --adopt; "
            f"ignored {result.ignored_count} unmarked, unregistered unit file(s) "
            "(not managed by gpumod)"
        )
        raise typer.Exit(code=0 if result.ok else 1)

    run_async(_cmd())


def _display_path(path: object) -> str:
    """Show the home directory as ``~`` (output may be pasted into public issues)."""
    from pathlib import Path

    text = str(path)
    home = str(Path.home())
    return "~" + text[len(home) :] if home not in ("", "/") and text.startswith(home) else text
