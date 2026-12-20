"""Tests for the llama-swap routing renderer, unit and installer (gpumod-no7z.1).

llama-swap (pinned v282) sits on one LAN port in front of the existing gpumod
units. Each member's ``cmd`` clears a failed unit (``reset-failed``) and then runs
``systemctl --user start --wait <unit>``, so every load still runs the member
unit's preflight.
"""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
import yaml
from pydantic import ValidationError

from gpumod.models import DriverType, Service
from gpumod.services.llama_swap import (
    LLAMA_SWAP_MARKER_ID,
    LLAMA_SWAP_UNIT,
    LlamaSwapConfigError,
    LlamaSwapRouting,
    install_llama_swap,
    render_llama_swap_config,
    render_llama_swap_unit,
)
from gpumod.services.unit_ownership import UnitOwnershipError, marker_service_id

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _no_shadow_scan() -> object:
    """The host's real unit dirs must not influence these tests."""
    with patch("gpumod.services.unit_ownership.unit_search_dirs", return_value=()):
        yield


def _svc(sid: str, port: int, host: str | None = "127.0.0.1", **kw: Any) -> Service:
    unit_vars: dict[str, Any] = {} if host is None else {"host": host}
    return Service(
        id=sid,
        name=sid,
        driver=kw.pop("driver", DriverType.LLAMACPP),
        port=port,
        vram_mb=1000,
        unit_name=f"{sid}.service",
        extra_config={"unit_vars": unit_vars},
        **kw,
    )


CODE = _svc("code-a", 7141, startup_timeout=300)
PI = _svc("pi-b", 7122)


def _routing(**over: Any) -> LlamaSwapRouting:
    data: dict[str, Any] = {
        "listen": "0.0.0.0:7140",
        "members": [
            {"preset": "code-a", "aliases": ["coder"]},
            {"preset": "pi-b", "aliases": ["pi", "qwen-pi"]},
        ],
        "preload": "code-a",
    }
    data.update(over)
    return LlamaSwapRouting.model_validate(data)


def _render(routing: LlamaSwapRouting | None = None, presets: list[Service] | None = None) -> Any:
    text = render_llama_swap_config(routing or _routing(), presets or [CODE, PI])
    return yaml.safe_load(text)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------


def _member_cmd(unit: str) -> str:
    return (
        f"/bin/sh -c 'systemctl --user is-failed --quiet {unit} && "
        f"systemctl --user reset-failed {unit}; exec systemctl --user start --wait {unit}'"
    )


def test_render_member_cmd_uses_start_wait_and_stop() -> None:
    models = _render()["models"]

    assert set(models) == {"code-a", "pi-b"}
    assert models["code-a"]["cmd"] == _member_cmd("code-a.service")
    assert models["code-a"]["cmdStop"] == "systemctl --user stop code-a.service"
    assert models["pi-b"]["cmd"] == _member_cmd("pi-b.service")
    assert models["pi-b"]["cmdStop"] == "systemctl --user stop pi-b.service"


def test_render_member_cmd_resets_failed_unit_then_start_wait() -> None:
    # gpumod-l3i4: llama-swap v282 splits cmd with POSIX shlex, so this is three argv
    # entries. A unit that tripped its start limit is cleared before start --wait.
    cmd = _render()["models"]["code-a"]["cmd"]

    assert shlex.split(cmd) == [
        "/bin/sh",
        "-c",
        "systemctl --user is-failed --quiet code-a.service && "
        "systemctl --user reset-failed code-a.service; "
        "exec systemctl --user start --wait code-a.service",
    ]


def test_render_member_unit_defaults_to_preset_convention() -> None:
    svc = _svc("code-a", 7141).model_copy(update={"unit_name": None})
    models = _render(presets=[svc, PI])["models"]
    assert models["code-a"]["cmd"] == _member_cmd("code-a.service")


def test_render_proxy_is_loopback_member_port() -> None:
    models = _render()["models"]

    assert models["code-a"]["proxy"] == "http://127.0.0.1:7141"
    assert models["pi-b"]["proxy"] == "http://127.0.0.1:7122"
    for model in models.values():
        assert model["checkEndpoint"] == "/health"


def test_render_ipv6_loopback_member_proxy() -> None:
    models = _render(presets=[_svc("code-a", 7141, host="::1"), PI])["models"]
    assert models["code-a"]["proxy"] == "http://[::1]:7141"


def test_render_preload_and_single_swap_group() -> None:
    cfg = _render()

    assert cfg["hooks"] == {"on_startup": {"preload": ["code-a"]}}
    router = cfg["routing"]["router"]
    assert router["use"] == "group"
    groups = router["settings"]["groups"]
    assert len(groups) == 1
    (group,) = groups.values()
    assert group == {"swap": True, "exclusive": True, "members": ["code-a", "pi-b"]}
    assert "groups" not in cfg  # v282's legacy top-level form is not used


def test_render_health_check_timeout_covers_slowest_member() -> None:
    # llama-swap's default (120 s) would give up on a 300 s cold load.
    assert _render()["healthCheckTimeout"] == 300


def test_render_disables_performance_monitoring() -> None:
    # Operator ruling (gpumod-no7z.2): v282 auto-detects nvidia-smi and polls it while a
    # model is loaded; no extra GPU client on the Gen1 eGPU, so all monitors are off.
    assert _render()["performance"] == {"disabled": True}


def test_render_concurrency_limit_default_on_every_member() -> None:
    # v282's per-model default is 10 and the 11th in-flight request gets an immediate
    # 429; a bare llama-server queued them all. Render it explicitly (review, no7z.2).
    for model in _render()["models"].values():
        assert model["concurrencyLimit"] == 32


def test_render_concurrency_limit_from_routing() -> None:
    for model in _render(_routing(concurrency_limit=4))["models"].values():
        assert model["concurrencyLimit"] == 4


@pytest.mark.parametrize("bad", [0, -1])
def test_routing_rejects_concurrency_limit_below_one(bad: int) -> None:
    # 0 would mean "v282 default", silently undoing the explicit cap.
    with pytest.raises(ValidationError):
        _routing(concurrency_limit=bad)


def test_render_aliases_carried() -> None:
    models = _render()["models"]

    assert models["code-a"]["aliases"] == ["coder"]
    assert models["pi-b"]["aliases"] == ["pi", "qwen-pi"]


def test_render_without_aliases_omits_key() -> None:
    routing = _routing(members=[{"preset": "code-a"}, {"preset": "pi-b"}])
    assert "aliases" not in _render(routing)["models"]["code-a"]


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.20", "::"])  # noqa: S104
def test_reject_member_not_on_loopback(host: str) -> None:
    with pytest.raises(LlamaSwapConfigError, match="loopback"):
        render_llama_swap_config(_routing(), [_svc("code-a", 7141, host=host), PI])


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_accepted(host: str) -> None:
    render_llama_swap_config(_routing(), [_svc("code-a", 7141, host=host), PI])


def test_llamacpp_default_host_is_loopback() -> None:
    # llamacpp.service.j2 defaults --host to 127.0.0.1.
    render_llama_swap_config(_routing(), [_svc("code-a", 7141, host=None), PI])


def test_reject_driver_that_binds_all_interfaces() -> None:
    # vllm.service.j2 hard-codes --host 0.0.0.0 and ignores unit_vars.host.
    svc = _svc("code-a", 7141, driver=DriverType.VLLM)
    with pytest.raises(LlamaSwapConfigError, match="loopback"):
        render_llama_swap_config(_routing(), [svc, PI])


def test_reject_member_without_port() -> None:
    svc = _svc("code-a", 7141).model_copy(update={"port": None})
    with pytest.raises(LlamaSwapConfigError, match="port"):
        render_llama_swap_config(_routing(), [svc, PI])


def test_reject_member_port_equals_listen() -> None:
    with pytest.raises(LlamaSwapConfigError, match="7140"):
        render_llama_swap_config(_routing(), [_svc("code-a", 7140), PI])


def test_reject_unknown_preset_and_duplicate_alias() -> None:
    with pytest.raises(LlamaSwapConfigError, match="unknown preset.*pi-b"):
        render_llama_swap_config(_routing(), [CODE])

    dup_alias = [{"preset": "code-a", "aliases": ["x"]}, {"preset": "pi-b", "aliases": ["x"]}]
    with pytest.raises(ValidationError, match="duplicate"):
        _routing(members=dup_alias)

    alias_is_other_member = [{"preset": "code-a", "aliases": ["pi-b"]}, {"preset": "pi-b"}]
    with pytest.raises(ValidationError, match="duplicate"):
        _routing(members=alias_is_other_member)

    dup_member = [{"preset": "code-a"}, {"preset": "code-a"}]
    with pytest.raises(ValidationError, match="duplicate"):
        _routing(members=dup_member)


@pytest.mark.parametrize(
    ("bad_alias"),
    ["..", "a/b", "a:b", ".x", "a b", "a$b", "a.b"],
)
def test_alias_rejects_path_and_protocol_characters(bad_alias: str) -> None:
    """gpumod-4wpo: client-facing aliases allow only alnum, '_', '-' (info-3).

    '.' (hence '..' traversal), '/' (path syntax) and ':' (v282 macro / host:port
    collision) must be rejected at the LlamaSwapMember boundary so an odd alias
    in a future cutover cannot reach the rendered v282 config.
    """
    with pytest.raises(ValidationError, match="invalid alias"):
        _routing(members=[{"preset": "code-a", "aliases": [bad_alias]}, {"preset": "pi-b"}])


@pytest.mark.parametrize(("alias"), ["code", "code-1x", "a_b", "a-b_c9"])
def test_alias_accepts_conservative_charset(alias: str) -> None:
    """The tracked routing files' 'code' alias style keeps validating."""
    routing = _routing(members=[{"preset": "code-a", "aliases": [alias]}, {"preset": "pi-b"}])
    assert routing.members[0].aliases == [alias]


def test_preload_must_be_member() -> None:
    with pytest.raises(ValidationError, match="preload"):
        _routing(preload="other")


def test_routing_model_forbids_extra_keys() -> None:
    with pytest.raises(ValidationError, match="extra"):
        _routing(bogus=1)
    with pytest.raises(ValidationError, match="extra"):
        _routing(members=[{"preset": "code-a", "cmd": "rm -rf ~"}, {"preset": "pi-b"}])


def test_swap_group_only_true_for_now() -> None:
    assert _routing().swap_group is True
    with pytest.raises(ValidationError):
        _routing(swap_group=False)


@pytest.mark.parametrize(
    "listen",
    [
        "7140",
        "0.0.0.0",  # noqa: S104 -- a host without a port is invalid
        "0.0.0.0:0",
        "0.0.0.0:70000",
        "0.0.0.0:7140 --x",
        "a\nb:1",
    ],
)
def test_listen_must_be_host_port(listen: str) -> None:
    with pytest.raises(ValidationError, match="listen"):
        _routing(listen=listen)


def test_api_key_never_literal(monkeypatch: pytest.MonkeyPatch) -> None:
    # A literal key has no field to go in: the only key field takes an env var NAME.
    for literal in ({"apiKeys": ["sk-secret"]}, {"api_keys": ["sk-secret"]}):
        with pytest.raises(ValidationError, match="extra"):
            _routing(**literal)
    for bad in ("sk-secret-123", "has space", "1STARTS_WITH_DIGIT", "${env.X}", ""):
        with pytest.raises(ValidationError, match="api_keys_env"):
            _routing(api_keys_env=bad)

    # Without keys, no apiKeys block at all (trusted LAN, ruling L1).
    assert "apiKeys" not in _render()

    # With a name, the config references it via v282's env macro; the value
    # never reaches the rendered text.
    monkeypatch.setenv("GPUMOD_LLAMA_SWAP_KEY", "sk-the-real-secret")
    text = render_llama_swap_config(_routing(api_keys_env="GPUMOD_LLAMA_SWAP_KEY"), [CODE, PI])
    assert yaml.safe_load(text)["apiKeys"] == ["${env.GPUMOD_LLAMA_SWAP_KEY}"]
    assert "sk-the-real-secret" not in text


# ---------------------------------------------------------------------------
# Infrastructure unit + installer
# ---------------------------------------------------------------------------

_UNIT_ARGS = {
    "llama_swap_bin": "/opt/llama-swap/llama-swap",
    "config_path": "/opt/gpumod/llama-swap.yaml",
    "listen": "0.0.0.0:7140",
}


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()]


def test_unit_render_has_start_limits_and_marker() -> None:
    text = render_llama_swap_unit(**_UNIT_ARGS)
    lines = _lines(text)

    assert marker_service_id(text) == LLAMA_SWAP_MARKER_ID == "llama-swap"
    assert "gpumod llama-swap install" in lines[0]
    unit_section = lines[lines.index("[Unit]") : lines.index("[Service]")]
    assert "StartLimitBurst=5" in unit_section
    assert "StartLimitIntervalSec=60" in unit_section
    assert (
        "ExecStart=/opt/llama-swap/llama-swap --config /opt/gpumod/llama-swap.yaml "
        "--listen 0.0.0.0:7140"
    ) in lines
    assert "Restart=on-failure" in lines
    assert "WantedBy=default.target" in lines
    assert not any(line.startswith("User=") for line in lines)


@pytest.mark.parametrize(
    "field", ["llama_swap_bin", "config_path", "listen"], ids=["bin", "config", "listen"]
)
def test_unit_render_rejects_whitespace_in_execstart_args(field: str) -> None:
    args = {**_UNIT_ARGS, field: _UNIT_ARGS[field] + "\nExecStartPre=/bin/sh"}
    with pytest.raises(ValueError, match=field):
        render_llama_swap_unit(**args)


def test_installer_writes_config_and_unit(tmp_path: Path) -> None:
    config_path = tmp_path / "cfg" / "llama-swap.yaml"
    written = install_llama_swap(
        config_text="models: {}\n",
        config_path=config_path,
        llama_swap_bin="/opt/llama-swap/llama-swap",
        listen="0.0.0.0:7140",
        unit_dir=tmp_path / "units",
    )

    unit = tmp_path / "units" / LLAMA_SWAP_UNIT
    assert written == [config_path, unit]
    assert config_path.read_text() == "models: {}\n"
    assert unit.read_text() == render_llama_swap_unit(
        llama_swap_bin="/opt/llama-swap/llama-swap",
        config_path=str(config_path),
        listen="0.0.0.0:7140",
    )
    # Re-install over our own unit is allowed.
    install_llama_swap(
        config_text="models: {}\n",
        config_path=config_path,
        llama_swap_bin="/opt/llama-swap/llama-swap",
        listen="0.0.0.0:7150",
        unit_dir=tmp_path / "units",
    )
    assert "--listen 0.0.0.0:7150" in unit.read_text()


def test_installer_refuses_foreign_unit(tmp_path: Path) -> None:
    foreign = tmp_path / LLAMA_SWAP_UNIT
    foreign.write_text("[Service]\nExecStart=/usr/bin/true\n")
    config_path = tmp_path / "llama-swap.yaml"
    kwargs: dict[str, Any] = {
        "config_text": "models: {}\n",
        "config_path": config_path,
        "llama_swap_bin": "/opt/llama-swap/llama-swap",
        "listen": "0.0.0.0:7140",
        "unit_dir": tmp_path,
    }

    with pytest.raises(UnitOwnershipError):
        install_llama_swap(**kwargs)

    assert foreign.read_text() == "[Service]\nExecStart=/usr/bin/true\n"
    assert not config_path.exists()  # nothing half-installed

    install_llama_swap(**kwargs, adopt=True)
    assert marker_service_id(foreign.read_text()) == "llama-swap"
    assert config_path.exists()
