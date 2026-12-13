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
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import typer

if TYPE_CHECKING:
    import httpx

    from gpumod.models import Service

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


def _read_if_exists(*paths: Path) -> tuple[bytes | None, ...]:
    """Read each file's bytes, or None where it does not exist (gpumod-hrtf)."""
    return tuple(path.read_bytes() if path.exists() else None for path in paths)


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
    """Write the config and gpumod-llama-swap.service, then enable/start it.

    Changed config or unit bytes (gpumod-hrtf): enable + restart, which
    restarts a running router. Unchanged: enable --now only (never restarts).
    """
    from gpumod.config import get_settings
    from gpumod.services.llama_swap import LLAMA_SWAP_UNIT, install_llama_swap
    from gpumod.services.unit_ownership import UnitOwnershipError, UnitShadowError, user_unit_dir

    settings = get_settings()
    unit_path = (Path(unit_dir) if unit_dir else user_unit_dir()) / LLAMA_SWAP_UNIT
    before = _read_if_exists(settings.llama_swap_config, unit_path)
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
    changed = _read_if_exists(settings.llama_swap_config, unit_path) != before
    if changed:
        result = _systemctl("enable", "--", LLAMA_SWAP_UNIT)
        if result.returncode != 0:
            raise _fail(f"enabling {LLAMA_SWAP_UNIT} failed: {result.stderr.strip()}")
        result = _systemctl("restart", "--", LLAMA_SWAP_UNIT)
        if result.returncode != 0:
            raise _fail(f"restarting {LLAMA_SWAP_UNIT} failed: {result.stderr.strip()}")
        typer.echo(f"Restarted {LLAMA_SWAP_UNIT} on {listen} (config changed)")
    else:
        result = _systemctl("enable", "--now", "--", LLAMA_SWAP_UNIT)
        if result.returncode != 0:
            raise _fail(f"enabling {LLAMA_SWAP_UNIT} failed: {result.stderr.strip()}")
        typer.echo(
            f"Enabled and started {LLAMA_SWAP_UNIT} on {listen} (config unchanged; not restarted)"
        )


async def _endpoint_model_statuses(base_url: str) -> dict[str, str]:
    """llama-swap's load status for every ``/v1/models`` entry (read-only)."""
    import httpx

    from gpumod.services.concurrency_check import model_statuses

    async with httpx.AsyncClient(timeout=10.0) as client:
        return await model_statuses(client, base_url)


def _usage(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(2)


_LOOPBACK_URL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _member_service(target: str) -> Service | None:
    """The member's ``Service`` from the presets, or None for an unknown preset."""
    from gpumod.config import get_settings
    from gpumod.templates.presets import PresetLoader, build_preset_dirs

    settings = get_settings()
    try:
        found = build_preset_dirs(settings.presets_dir, settings.extra_preset_dirs)
        loader = PresetLoader(preset_dirs=found.dirs, missing_dirs=found.missing)
        services = {p.id: loader.to_service(p) for p in loader.discover_presets()}
    except ValueError as exc:
        raise _usage(str(exc)) from exc
    return services.get(target)


def _member_expectations(service: Service | None) -> tuple[int | None, str | None]:
    """``(expected_slots, slots_url)`` from the member preset; ``(None, None)`` if none."""
    from gpumod.services.llama_swap import member_probe

    if service is None:
        return None, None
    return member_probe(service)


async def _member_live(
    service: Service, *, transport: httpx.AsyncBaseTransport | None = None
) -> bool:
    """True when the member's unit is ``active`` and its own /health answers 200."""
    import httpx

    from gpumod.services.llama_swap import member_health_url, member_unit
    from gpumod.services.systemd import get_unit_state

    url = member_health_url(service)
    if url is None or await get_unit_state(member_unit(service)) != "active":
        return False
    try:
        async with httpx.AsyncClient(timeout=10.0, transport=transport) as client:
            resp = await client.get(url)
    except httpx.HTTPError:
        return False
    return resp.status_code == 200


async def _readopt(
    base_url: str,
    target: str,
    timeout_s: float,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> float:
    """One non-stream ``max_tokens: 1`` request through llama-swap, in seconds.

    The request makes llama-swap re-run the member's ``start --wait`` cmd, which
    on an already-active unit is a no-op that re-registers the member as loaded
    (gpumod-c5k1).
    """
    import httpx

    body = {
        "model": target,
        "max_tokens": 1,
        "stream": False,
        "messages": [{"role": "user", "content": "one token to re-adopt the member."}],
    }
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=timeout_s, transport=transport) as client:
        await client.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=body)
    return time.perf_counter() - t0


def _read_statuses(base_url: str) -> dict[str, str]:
    """llama-swap's ``/v1/models`` status map; exit 2 when it cannot be read."""
    import asyncio

    import httpx

    try:
        return asyncio.run(_endpoint_model_statuses(base_url))
    except (httpx.HTTPError, ValueError) as exc:
        raise _usage(f"cannot read {base_url}/v1/models: {exc!r}") from exc


def _readopt_member(
    base_url: str,
    target: str,
    member: Service,
    others: list[str],
    statuses: dict[str, str],
    status: str,
) -> None:
    """Re-adopt ``target`` (gpumod-c5k1) or exit 2; returns only once it is loaded.

    Re-adoption is refused (an unknown other-member status such as ``starting``
    refuses too) unless the member's unit is ``active`` and its own /health
    answers 200, so the one ``max_tokens: 1`` request can never evict a
    resident model.
    """
    import asyncio

    import httpx

    for other in others:
        other_status = statuses.get(other)
        if other_status is not None and other_status != "unloaded":
            raise _usage(
                f"model {target!r} is {status}, not loaded; member {other!r} is "
                f"{other_status!r}, resident, so a re-adopting request would evict it. "
                "Re-run with --allow-swap to accept that."
            )
    if not asyncio.run(_member_live(member)):
        raise _usage(
            f"model {target!r} is {status}, not loaded; its unit is not active or its own "
            "/health is not 200, so re-adoption was not tried. Re-run with --allow-swap "
            "to accept that."
        )
    try:
        elapsed = asyncio.run(_readopt(base_url, target, float(member.startup_timeout)))
    except (httpx.HTTPError, ValueError) as exc:
        raise _usage(f"re-adopt request failed: {exc!r}") from exc
    new_status = _read_statuses(base_url).get(target)
    if new_status == "loaded":
        typer.echo(
            f"note: re-adopted {target} (unit active, /health 200; llama-swap showed "
            f"{status}) in {elapsed:.1f} s"
        )
        return
    raise _usage(
        f"model {target!r} is {new_status!r}, not loaded, even after a re-adopting "
        "request. Re-run with --allow-swap to accept that."
    )


def _refuse_unless_loaded(
    base_url: str,
    target: str,
    *,
    allow_swap: bool,
    member: Service | None,
    others: list[str],
) -> None:
    """Exit 2 unless ``target`` is resident (or ``allow_swap``); never sends a swap.

    A routing member that llama-swap shows as not ``loaded`` (after
    ``gpumod service restart`` or a mode switch stopped and started its unit
    outside llama-swap) is re-adopted with one ``max_tokens: 1`` request (see
    ``_readopt_member``); any other model gets today's refusal.
    """
    statuses = _read_statuses(base_url)
    status = statuses.get(target)
    if status is None:
        raise _usage(f"model {target!r} is not served at {base_url} (see /v1/models)")
    if status == "loaded" or allow_swap:
        return
    if member is None:
        raise _usage(
            f"model {target!r} is {status}, not loaded; sending load would make llama-swap "
            "swap it in and evict the resident model. Re-run with --allow-swap to accept that."
        )
    _readopt_member(base_url, target, member, others, statuses, status)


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
    member_ids = {m.preset for m in routes.members}
    member: Service | None = None
    expected_slots: int | None = None
    slots_url: str | None = None
    if target in member_ids:
        member = _member_service(target)
        expected_slots, slots_url = _member_expectations(member)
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

    _refuse_unless_loaded(
        base_url,
        target,
        allow_swap=allow_swap,
        member=member,
        others=[m.preset for m in routes.members if m.preset != target],
    )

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
