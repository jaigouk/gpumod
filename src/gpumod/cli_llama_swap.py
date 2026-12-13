"""``gpumod llama-swap`` — one LAN port that routes by model name (gpumod-no7z.1).

llama-swap (pinned v282) runs as the infrastructure unit
``gpumod-llama-swap.service`` in front of existing gpumod units. Its config is
rendered from the tracked routing file (``GPUMOD_LLAMA_SWAP_ROUTING``, default
``routing/llama-swap.yaml`` beside ``presets/``) and the preset YAML files; the
DB is not touched.

Exit codes: 0 ok; 1 a bad routing file, an unsafe member, a refused unit
write, a declined prompt, or a failed systemctl call. ``check-concurrency``
(gpumod-cfxs.1) differs: 0 PASS, 1 FAIL, 2 refused or usage error.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from urllib.parse import urlparse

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


async def _endpoint_model_status(base_url: str, model: str) -> str | None:
    """llama-swap's load status for ``model`` (read-only ``/v1/models``)."""
    import httpx

    from gpumod.services.concurrency_check import model_status

    async with httpx.AsyncClient(timeout=10.0) as client:
        return await model_status(client, base_url, model)


def _usage(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(2)


_LOOPBACK_URL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _member_expectations(target: str) -> tuple[int | None, str | None]:
    """``(expected_slots, slots_url)`` from the member preset; ``(None, None)`` if none."""
    from gpumod.config import get_settings
    from gpumod.services.llama_swap import member_probe
    from gpumod.templates.presets import PresetLoader, build_preset_dirs

    settings = get_settings()
    try:
        found = build_preset_dirs(settings.presets_dir, settings.extra_preset_dirs)
        loader = PresetLoader(preset_dirs=found.dirs, missing_dirs=found.missing)
        services = {p.id: loader.to_service(p) for p in loader.discover_presets()}
    except ValueError as exc:
        raise _usage(str(exc)) from exc
    service = services.get(target)
    if service is None:
        return None, None
    return member_probe(service)


def _refuse_unless_loaded(base_url: str, target: str, *, allow_swap: bool) -> None:
    """Exit 2 unless ``target`` is resident (or ``allow_swap``); never sends load."""
    import asyncio

    import httpx

    try:
        status = asyncio.run(_endpoint_model_status(base_url, target))
    except (httpx.HTTPError, ValueError) as exc:
        raise _usage(f"cannot read {base_url}/v1/models: {exc!r}") from exc
    if status is None:
        raise _usage(f"model {target!r} is not served at {base_url} (see /v1/models)")
    if status != "loaded" and not allow_swap:
        raise _usage(
            f"model {target!r} is {status}, not loaded; sending load would make llama-swap "
            "swap it in and evict the resident model. Re-run with --allow-swap to accept that."
        )


@llama_swap_app.command("check-concurrency")
def check_concurrency_command(  # noqa: PLR0913 — one option per CLI flag
    routing: str | None = typer.Option(None, "--routing", help=_ROUTING_HELP),
    url: str | None = typer.Option(
        None, "--url", help="Endpoint base URL (default: http://127.0.0.1:<routing listen port>)."
    ),
    model: str | None = typer.Option(
        None, "--model", help="Model id to send (default: the routing file's preload)."
    ),
    clients: int = typer.Option(16, "--clients", help="Concurrent requests to send (1-128)."),
    max_tokens: int = typer.Option(64, "--max-tokens", help="max_tokens per request (1-512)."),
    allow_swap: bool = typer.Option(
        False,
        "--allow-swap",
        help="Send load even if the model is not loaded (llama-swap swaps it in, ~60-70 s, "
        "evicting the resident model).",
    ),
    json_out: str | None = typer.Option(None, "--json-out", help="Write the full report here."),
    timeout: float = typer.Option(300.0, "--timeout", help="Per-request timeout in seconds."),
) -> None:
    """Send N concurrent chat completions, as N clients would, and judge the result.

    PASS needs every request to return 200 with tokens (or, above the routing
    file's concurrency_limit, only 200/429 with at least one 429), and, when the
    model is a member whose preset sets --parallel N, N slots seen decoding at
    once on the member's /slots.

    Exit codes: 0 PASS; 1 FAIL; 2 refused or usage error (bad routing file,
    endpoint unreadable, model not loaded without --allow-swap).
    """
    import asyncio

    from pydantic import ValidationError

    from gpumod.config import get_settings
    from gpumod.services import concurrency_check
    from gpumod.services.llama_swap import LlamaSwapConfigError, load_routing

    settings = get_settings()
    path = Path(routing).expanduser() if routing else settings.llama_swap_routing
    try:
        routes = load_routing(path)
    except (LlamaSwapConfigError, ValueError) as exc:
        raise _usage(str(exc)) from exc

    aliases = {a: m.preset for m in routes.members for a in m.aliases}
    target = aliases.get(model, model) if model else routes.preload
    base_url = url or f"http://127.0.0.1:{routes.listen_port}"
    expected_slots: int | None = None
    slots_url: str | None = None
    if target in {m.preset for m in routes.members}:
        expected_slots, slots_url = _member_expectations(target)
    if slots_url is not None and urlparse(base_url).hostname not in _LOOPBACK_URL_HOSTS:
        # Members bind loopback only: from here their /slots belongs to another host.
        typer.echo(f"note: {base_url} is not this host; slot parallelism is not checked")
        slots_url = None

    out = Path(json_out).expanduser() if json_out else None
    if out is not None and not out.parent.is_dir():
        raise _usage(f"--json-out directory does not exist: {out.parent}")

    try:
        plan = concurrency_check.CheckPlan(
            base_url=base_url,
            model=target,
            clients=clients,
            max_tokens=max_tokens,
            concurrency_limit=routes.concurrency_limit,
            expected_slots=expected_slots,
            slots_url=slots_url,
            timeout_s=timeout,
        )
    except ValidationError as exc:
        raise _usage(str(exc)) from exc

    _refuse_unless_loaded(base_url, target, allow_swap=allow_swap)

    typer.echo(
        f"Sending {plan.clients} concurrent requests to {target} at {base_url} "
        f"(max_tokens {plan.max_tokens}, limit {plan.concurrency_limit}, "
        f"expected slots {expected_slots if expected_slots is not None else '?'})"
    )
    report = asyncio.run(concurrency_check.run_check(plan))
    for note in report.notes:
        typer.echo(f"note: {note}")
    if out is not None:
        try:
            out.write_text(report.model_dump_json(indent=1))
        except OSError as exc:
            typer.echo(report.summary_line())
            raise _usage(f"cannot write {out}: {exc}") from exc
        typer.echo(f"Report: {out}")
    typer.echo(report.summary_line())
    if report.verdict != "PASS":
        raise typer.Exit(1)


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
