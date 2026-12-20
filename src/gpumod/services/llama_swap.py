"""llama-swap in front of gpumod units: routing model, renderer, unit, installer.

gpumod-no7z.1, design (b) of spike gpumod-7ggy.1
(``docs/research/20261212_router_mode_spike/FINDINGS.md`` Q1, Q5, Q6). One LAN
port routes by the request's ``model`` name. llama-swap never starts a model
process itself: each member's ``cmd`` is ``/bin/sh -c 'systemctl --user
is-failed --quiet <unit> && systemctl --user reset-failed <unit>; exec systemctl
--user start --wait <unit>'``, so every load still goes through the member's
gpumod unit (``GGML_CUDA_NO_PINNED=1``, ``ExecStartPre`` preflight). The
``reset-failed`` step (gpumod-l3i4) clears a unit that tripped its start limit,
which would otherwise refuse swaps for up to ``StartLimitIntervalSec``; ``exec``
keeps the ``start --wait`` process semantics. ``start --wait`` on an
already-active unit is a no-op that blocks until the unit stops, and survives a
``systemctl restart`` (slot-watchdog ``try-restart``), measured 2026-12-12.

Pinned release: **llama-swap v282** (commit d7950a9). Every key emitted here was
checked against v282's ``docs/config.example.yaml`` and the flags against the
v282 binary's ``--help``:

- ``models.<id>.{cmd, cmdStop, proxy, checkEndpoint, aliases}``;
- ``routing.router.use: group`` with
  ``routing.router.settings.groups.<name>.{swap, exclusive, members}`` (v282's
  current form; a top-level ``groups:`` is the legacy spelling);
- ``hooks.on_startup.preload`` (a list of model ids);
- ``healthCheckTimeout`` (seconds, global, minimum 15, default 120);
- ``models.<id>.concurrencyLimit`` (in-flight requests per model, default 10;
  above it v282 answers an immediate 429 instead of queueing);
- ``performance.disabled`` (``true`` stops every monitor; auto-detect would poll
  ``nvidia-smi`` while a model is loaded);
- ``apiKeys`` entries as ``${env.NAME}`` macros (v282 refuses to load the
  config if ``NAME`` is unset);
- CLI ``--config <file> --listen <host:port>``.

v282 ``-validate`` accepts unknown keys silently, so the spelling above is
pinned by tests, not by the binary.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gpumod.models import DriverType, Service
from gpumod.services.unit_installer import atomic_write_text
from gpumod.services.unit_ownership import (
    UnitOwnershipError,
    WriteDecision,
    _read_exact,
    backup_unit_file,
    check_can_write,
    check_not_shadowing,
    marker_service_id,
    user_unit_dir,
)
from gpumod.templates.engine import TemplateEngine
from gpumod.validation import safe_unit_stem, validate_service_id

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

LLAMA_SWAP_UNIT = "gpumod-llama-swap.service"
#: Marker id of the unit and the rendered config (``unit_audit`` infrastructure).
LLAMA_SWAP_MARKER_ID = "llama-swap"
#: The one swap group every member belongs to.
SWAP_GROUP = "gpumod"
#: llama-swap v282 clamps healthCheckTimeout below this.
_MIN_HEALTH_CHECK_TIMEOUT = 15
#: Per-member in-flight cap rendered when the routing file sets none. v282's own
#: default is 10, past which it answers 429 at once; the bare llama-server it replaces
#: queued without limit beyond ``--parallel``. 32 keeps LAN fan-out queueing in
#: llama-server (gpumod-no7z.2 review) while still bounding a runaway client.
DEFAULT_CONCURRENCY_LIMIT = 32

_CONFIG_HEADER = (
    f"# Managed by gpumod (service: {LLAMA_SWAP_MARKER_ID}). Rendered by gpumod llama-swap "
    "install from the routing file; edit that instead.\n"
    "# llama-swap v282 config: one swap group of gpumod units on loopback.\n"
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
#: Drivers whose template binds ``unit_vars.host`` (default shown). The others
#: (vllm, fastapi) hard-code ``--host 0.0.0.0``; docker is not a host process.
_HOST_HONOURING_DRIVERS: dict[DriverType, str] = {
    DriverType.LLAMACPP: "127.0.0.1",
    DriverType.WHISPER: "127.0.0.1",
}

# host:port, host may be empty (all interfaces), a name/IPv4, or [IPv6].
_LISTEN_RE = re.compile(r"(?P<host>[A-Za-z0-9.\-]*|\[[0-9A-Fa-f:.]+\]):(?P<port>[0-9]{1,5})")
# POSIX env var name; a key value (lowercase, '-', '$') can never match.
_ENV_NAME_RE = re.compile(r"[A-Z_][A-Z0-9_]{0,127}")
# Client-facing model names: alnum, '-', '_' only (gpumod-4wpo). No '.' (hence no
# '..' traversal), no '/' (path syntax), no ':' (collides with v282 macro syntax and
# host:port), no whitespace, no '$' (llama-swap macro syntax).
_ALIAS_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_-]{0,127})?")
# An absolute path safe as one ExecStart argument: no whitespace, '%' or '$'.
_EXEC_PATH_RE = re.compile(r"/[A-Za-z0-9_.+@=/\-]*")


class LlamaSwapConfigError(ValueError):
    """The routing file and the presets cannot form a safe llama-swap config."""


def _listen_port(listen: str) -> int | None:
    match = _LISTEN_RE.fullmatch(listen)
    if match is None:
        return None
    port = int(match.group("port"))
    return port if 1 <= port <= 65535 else None


class LlamaSwapMember(BaseModel):
    """One routed preset and the extra model names clients may send for it."""

    model_config = ConfigDict(extra="forbid")

    preset: str
    aliases: list[str] = Field(default_factory=list)

    @field_validator("preset")
    @classmethod
    def _valid_preset_id(cls, v: str) -> str:
        return validate_service_id(v)

    @field_validator("aliases")
    @classmethod
    def _valid_aliases(cls, v: list[str]) -> list[str]:
        bad = [a for a in v if not _ALIAS_RE.fullmatch(a)]
        if bad:
            msg = f"invalid alias(es): {bad!r}"
            raise ValueError(msg)
        return v


class LlamaSwapRouting(BaseModel):
    """The tracked routing file (``routing/llama-swap.yaml``, operator ruling L3)."""

    model_config = ConfigDict(extra="forbid")

    listen: str = "0.0.0.0:7140"
    members: list[LlamaSwapMember] = Field(min_length=1)
    preload: str
    #: At most one member resident. Only ``true`` is supported for now.
    swap_group: Literal[True] = True
    #: Name of an env var holding the API key (ruling L1); never a literal key.
    api_keys_env: str | None = None
    #: In-flight requests per member before llama-swap answers 429 (v282 default 10).
    concurrency_limit: int = Field(default=DEFAULT_CONCURRENCY_LIMIT, ge=1)

    @field_validator("listen")
    @classmethod
    def _valid_listen(cls, v: str) -> str:
        if _listen_port(v) is None:
            msg = f"listen must be host:port with a port in 1-65535, got {v!r}"
            raise ValueError(msg)
        return v

    @field_validator("api_keys_env")
    @classmethod
    def _valid_env_name(cls, v: str | None) -> str | None:
        if v is not None and not _ENV_NAME_RE.fullmatch(v):
            msg = (
                "api_keys_env must be the NAME of an environment variable "
                "([A-Z_][A-Z0-9_]*), never a key"
            )
            raise ValueError(msg)
        return v

    @model_validator(mode="after")
    def _unique_names_and_member_preload(self) -> LlamaSwapRouting:
        seen: set[str] = set()
        for name in (n for m in self.members for n in (m.preset, *m.aliases)):
            if name in seen:
                msg = f"duplicate model name or alias: {name!r}"
                raise ValueError(msg)
            seen.add(name)
        if self.preload not in {m.preset for m in self.members}:
            msg = f"preload {self.preload!r} must be one of the members' presets"
            raise ValueError(msg)
        return self

    @property
    def listen_port(self) -> int:
        port = _listen_port(self.listen)
        assert port is not None  # validated
        return port


def load_routing(path: Path) -> LlamaSwapRouting:
    """Parse and validate a routing file.

    Raises
    ------
    LlamaSwapConfigError
        The file is missing, not YAML, or fails validation.
    """
    try:
        data = yaml.safe_load(path.read_text())
    except FileNotFoundError as exc:
        msg = f"routing file not found: {path}"
        raise LlamaSwapConfigError(msg) from exc
    except yaml.YAMLError as exc:
        msg = f"routing file {path} is not valid YAML: {exc}"
        raise LlamaSwapConfigError(msg) from exc
    try:
        return LlamaSwapRouting.model_validate(data)
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        msg = f"invalid routing file {path}: {exc}"
        raise LlamaSwapConfigError(msg) from exc


# ---------------------------------------------------------------------------
# Config renderer
# ---------------------------------------------------------------------------


def _bound_host(service: Service) -> str | None:
    """The host the member's unit binds, or None if it binds all interfaces."""
    default = _HOST_HONOURING_DRIVERS.get(service.driver)
    if default is None:
        return None
    unit_vars = service.extra_config.get("unit_vars")
    host = unit_vars.get("host", default) if isinstance(unit_vars, dict) else default
    return str(host)


def member_probe(service: Service) -> tuple[int, str | None]:
    """``(expected_slots, slots_url)`` for a member, as seen from this host.

    The slot count comes from ``--parallel N`` / ``-np N`` in
    ``unit_vars.extra_args`` (default 1). The ``/slots`` URL uses the same
    loopback host llama-swap proxies to (``[::1]`` for an ``::1`` member), or
    is None for a member with no port (gpumod-cfxs.1).
    """
    from gpumod.services.concurrency_check import expected_slots_from_args

    unit_vars = service.extra_config.get("unit_vars")
    extra = str(unit_vars.get("extra_args", "")) if isinstance(unit_vars, dict) else ""
    if service.port is None:
        return expected_slots_from_args(extra), None
    return expected_slots_from_args(
        extra
    ), f"http://{_loopback_host(service)}:{service.port}/slots"


def _loopback_host(service: Service) -> str:
    """The loopback host llama-swap proxies to: ``[::1]`` for an ``::1`` member."""
    return "[::1]" if _bound_host(service) == "::1" else "127.0.0.1"


def member_health_url(service: Service) -> str | None:
    """The member's own health URL as seen from this host; None with no port."""
    if service.port is None:
        return None
    return f"http://{_loopback_host(service)}:{service.port}{service.health_endpoint}"


def member_unit(service: Service) -> str:
    """The member's systemd unit name, as llama-swap's ``cmd`` starts it."""
    return safe_unit_stem(service.unit_name or f"{service.id}.service") + ".service"


def _model_entry(
    service: Service, member: LlamaSwapMember, listen_port: int, concurrency_limit: int
) -> dict[str, Any]:
    host = _bound_host(service)
    if host not in _LOOPBACK_HOSTS:
        bound = host if host is not None else f"all interfaces ({service.driver} template)"
        msg = (
            f"member {service.id!r} binds {bound}; members must be on loopback "
            f"({', '.join(sorted(_LOOPBACK_HOSTS))}) behind llama-swap"
        )
        raise LlamaSwapConfigError(msg)
    if service.port is None:
        msg = f"member {service.id!r} has no port"
        raise LlamaSwapConfigError(msg)
    if service.port == listen_port:
        msg = f"member {service.id!r} port {service.port} equals the listen port {listen_port}"
        raise LlamaSwapConfigError(msg)
    unit = member_unit(service)
    proxy_host = _loopback_host(service)
    entry: dict[str, Any] = {
        # gpumod-l3i4: clear a unit that tripped its start limit, then start --wait.
        # v282 splits cmd with POSIX shlex -> three argv entries; `unit` is a safe stem.
        "cmd": (
            f"/bin/sh -c 'systemctl --user is-failed --quiet {unit} && "
            f"systemctl --user reset-failed {unit}; exec systemctl --user start --wait {unit}'"
        ),
        "cmdStop": f"systemctl --user stop {unit}",
        "proxy": f"http://{proxy_host}:{service.port}",
        "checkEndpoint": service.health_endpoint,
        "concurrencyLimit": concurrency_limit,
    }
    if member.aliases:
        entry["aliases"] = list(member.aliases)
    return entry


def render_llama_swap_config(routing: LlamaSwapRouting, presets: Iterable[Service]) -> str:
    """Render the llama-swap v282 config YAML for *routing* over *presets*.

    The model name of each member is its preset id (today's ``--alias``).

    Raises
    ------
    LlamaSwapConfigError
        An unknown preset, a member not bound to loopback, a member without a
        port, or a member on the listen port.
    """
    by_id = {s.id: s for s in presets}
    unknown = [m.preset for m in routing.members if m.preset not in by_id]
    if unknown:
        msg = f"unknown preset(s) in members: {', '.join(unknown)}"
        raise LlamaSwapConfigError(msg)

    members = [(by_id[m.preset], m) for m in routing.members]
    models = {
        svc.id: _model_entry(svc, m, routing.listen_port, routing.concurrency_limit)
        for svc, m in members
    }
    slowest = max(svc.startup_timeout for svc, _ in members)

    config: dict[str, Any] = {
        "healthCheckTimeout": max(_MIN_HEALTH_CHECK_TIMEOUT, slowest),
        # Operator ruling (gpumod-no7z.2): no monitor polling nvidia-smi on the Gen1
        # eGPU; the GPU's only clients are the member processes.
        "performance": {"disabled": True},
    }
    if routing.api_keys_env:
        config["apiKeys"] = [f"${{env.{routing.api_keys_env}}}"]
    config["models"] = models
    config["routing"] = {
        "router": {
            "use": "group",
            "settings": {
                "groups": {
                    SWAP_GROUP: {
                        "swap": routing.swap_group,
                        "exclusive": True,
                        "members": list(models),
                    }
                }
            },
        }
    }
    config["hooks"] = {"on_startup": {"preload": [routing.preload]}}
    return _CONFIG_HEADER + yaml.safe_dump(config, sort_keys=False, default_flow_style=False)


# ---------------------------------------------------------------------------
# Infrastructure unit + installer
# ---------------------------------------------------------------------------


def render_llama_swap_unit(*, llama_swap_bin: str, config_path: str, listen: str) -> str:
    """Render ``gpumod-llama-swap.service`` via the sandboxed TemplateEngine.

    Raises
    ------
    ValueError
        An argument would not be exactly one ExecStart word.
    """
    for name, value in (("llama_swap_bin", llama_swap_bin), ("config_path", config_path)):
        if not _EXEC_PATH_RE.fullmatch(value):
            msg = f"{name} must be an absolute path without whitespace, '%' or '$': {value!r}"
            raise ValueError(msg)
    if _listen_port(listen) is None:
        msg = f"listen must be host:port, got {listen!r}"
        raise ValueError(msg)
    return TemplateEngine().render(
        "llama-swap.service.j2",
        {"llama_swap_bin": llama_swap_bin, "config_path": config_path, "listen": listen},
    )


def install_llama_swap(
    *,
    config_text: str,
    config_path: Path,
    llama_swap_bin: str,
    listen: str,
    unit_dir: Path | None = None,
    adopt: bool = False,
) -> list[Path]:
    """Write the rendered config and the unit; returns ``[config, unit]``.

    All checks run before anything is written, so a refusal never leaves a
    half-installed pair. Does not run systemctl.

    Raises
    ------
    ValueError
        A unit argument is unsafe (see :func:`render_llama_swap_unit`).
    UnitShadowError
        A unit with the same name exists in another systemd user unit dir.
    UnitOwnershipError
        The existing unit file is not gpumod's and *adopt* is False.
    """
    unit_text = render_llama_swap_unit(
        llama_swap_bin=llama_swap_bin, config_path=str(config_path), listen=listen
    )
    target_dir = unit_dir or user_unit_dir()
    unit_path = target_dir / LLAMA_SWAP_UNIT
    check_not_shadowing(LLAMA_SWAP_UNIT, own_dir=target_dir)
    decision = check_can_write(
        unit_path, unit_text, adopt=adopt, adopt_command="gpumod llama-swap install --adopt"
    )

    config_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(config_path, config_text)
    target_dir.mkdir(parents=True, exist_ok=True)
    if decision is WriteDecision.ADOPTED:
        backup_unit_file(unit_path)
    atomic_write_text(unit_path, unit_text)
    return [config_path, unit_path]


def owned_llama_swap_files(*, config_path: Path, unit_dir: Path | None = None) -> list[Path]:
    """Existing files ``gpumod llama-swap uninstall`` would remove (unit first).

    A file is only listed if its marker names llama-swap.

    Raises
    ------
    UnitOwnershipError
        The unit file exists but is not gpumod's llama-swap unit.
    """
    unit_path = (unit_dir or user_unit_dir()) / LLAMA_SWAP_UNIT
    owned: list[Path] = []
    for path in (unit_path, config_path):
        if not path.exists() or path.is_symlink():
            if path == unit_path and path.is_symlink():
                msg = f"Refusing to remove {path}: a symlink is never gpumod's"
                raise UnitOwnershipError(msg)
            continue
        if marker_service_id(_read_exact(path)) == LLAMA_SWAP_MARKER_ID:
            owned.append(path)
        elif path == unit_path:
            msg = f"Refusing to remove {path}: it is not gpumod's llama-swap unit"
            raise UnitOwnershipError(msg)
    return owned
