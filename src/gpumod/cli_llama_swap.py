"""``gpumod llama-swap`` — one LAN port that routes by model name (gpumod-no7z.1).

llama-swap (pinned v282) runs as the infrastructure unit
``gpumod-llama-swap.service`` in front of existing gpumod units. Its config is
rendered from the tracked routing file (``GPUMOD_LLAMA_SWAP_ROUTING``, default
``routing/llama-swap.yaml`` beside ``presets/``) and the preset YAML files; the
DB is not touched.

Exit codes: 0 ok; 1 a bad routing file, an unsafe member, a refused unit
write, a declined prompt, or a failed systemctl call.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import typer

llama_swap_app = typer.Typer(
    name="llama-swap",
    help="llama-swap router: one port, routes by model name to gpumod units.",
    no_args_is_help=True,
)

_SYSTEMCTL = "/usr/bin/systemctl"

_ROUTING_HELP = "Routing file (default: GPUMOD_LLAMA_SWAP_ROUTING, routing/llama-swap.yaml)."


def _systemctl(*args: str) -> subprocess.CompletedProcess[str]:
    from gpumod.services.systemd import get_systemd_env

    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        [_SYSTEMCTL, "--user", *args],
        check=False,
        capture_output=True,
        text=True,
        env=get_systemd_env(),
    )


def _fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(1)


def _render(routing_path: str | None) -> tuple[str, str]:
    """Render the config from the routing file; returns ``(yaml, listen)``."""
    from gpumod.config import get_settings
    from gpumod.services.llama_swap import (
        LlamaSwapConfigError,
        load_routing,
        render_llama_swap_config,
    )
    from gpumod.templates.presets import PresetLoader, build_preset_dirs

    settings = get_settings()
    path = Path(routing_path).expanduser() if routing_path else settings.llama_swap_routing
    try:
        routing = load_routing(path)
        found = build_preset_dirs(settings.presets_dir, settings.extra_preset_dirs)
        loader = PresetLoader(preset_dirs=found.dirs, missing_dirs=found.missing)
        services = [loader.to_service(p) for p in loader.discover_presets()]
        return render_llama_swap_config(routing, services), routing.listen
    except (LlamaSwapConfigError, ValueError) as exc:
        raise _fail(str(exc)) from exc


@llama_swap_app.command("render")
def render_command(
    routing: str | None = typer.Option(None, "--routing", help=_ROUTING_HELP),
) -> None:
    """Print the llama-swap config rendered from the routing file and presets."""
    text, _ = _render(routing)
    typer.echo(text, nl=False)


@llama_swap_app.command("install")
def install_command(
    routing: str | None = typer.Option(None, "--routing", help=_ROUTING_HELP),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
    unit_dir: str | None = typer.Option(None, "--unit-dir", help="Target unit directory."),
    adopt: bool = typer.Option(
        False, "--adopt", help="Take over an existing unit file gpumod cannot prove it wrote."
    ),
) -> None:
    """Write the config and gpumod-llama-swap.service, then enable --now it."""
    from gpumod.config import get_settings
    from gpumod.services.llama_swap import LLAMA_SWAP_UNIT, install_llama_swap
    from gpumod.services.unit_ownership import UnitOwnershipError, UnitShadowError

    settings = get_settings()
    text, listen = _render(routing)
    if not yes and not typer.confirm(
        f"Install {LLAMA_SWAP_UNIT} on {listen} and start it now?", default=False
    ):
        raise _fail("aborted")

    try:
        written = install_llama_swap(
            config_text=text,
            config_path=settings.llama_swap_config,
            llama_swap_bin=str(settings.llama_swap_bin),
            listen=listen,
            unit_dir=Path(unit_dir) if unit_dir else None,
            adopt=adopt,
        )
    except (UnitOwnershipError, UnitShadowError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    for path in written:
        typer.echo(f"Installed: {path}")

    _systemctl("daemon-reload")
    result = _systemctl("enable", "--now", "--", LLAMA_SWAP_UNIT)
    if result.returncode != 0:
        raise _fail(f"enabling {LLAMA_SWAP_UNIT} failed: {result.stderr.strip()}")
    typer.echo(f"Enabled and started {LLAMA_SWAP_UNIT} on {listen}")


@llama_swap_app.command("uninstall")
def uninstall_command(
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation."),
    unit_dir: str | None = typer.Option(None, "--unit-dir", help="Target unit directory."),
) -> None:
    """Disable --now gpumod-llama-swap.service and remove it and its config.

    Member units are not touched: a member llama-swap started keeps running.
    """
    from gpumod.config import get_settings
    from gpumod.services.llama_swap import LLAMA_SWAP_UNIT, owned_llama_swap_files
    from gpumod.services.unit_ownership import UnitOwnershipError

    try:
        files = owned_llama_swap_files(
            config_path=get_settings().llama_swap_config,
            unit_dir=Path(unit_dir) if unit_dir else None,
        )
    except UnitOwnershipError as exc:
        raise _fail(str(exc)) from exc
    if not files:
        typer.echo("Nothing to uninstall.")
        return
    if not yes and not typer.confirm(f"Stop and remove {LLAMA_SWAP_UNIT}?", default=False):
        raise _fail("aborted")

    if files[0].name == LLAMA_SWAP_UNIT:
        result = _systemctl("disable", "--now", "--", LLAMA_SWAP_UNIT)
        if result.returncode != 0:
            raise _fail(f"disabling {LLAMA_SWAP_UNIT} failed: {result.stderr.strip()}")
    for path in files:
        path.unlink()
        typer.echo(f"Removed: {path}")
    _systemctl("daemon-reload")
