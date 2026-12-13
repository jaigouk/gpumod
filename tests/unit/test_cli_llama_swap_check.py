"""Tests for ``gpumod llama-swap check-concurrency`` (gpumod-cfxs.1).

No network: the CLI's endpoint helpers (``_endpoint_model_status``,
``run_check``) are patched. Presets and the routing file live in tmp dirs.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from gpumod.cli import app
from gpumod.services.concurrency_check import CheckPlan, RequestResult, evaluate

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

runner = CliRunner()

_CMD = ["llama-swap", "check-concurrency"]


def _preset(sid: str, port: int, extra_args: str = "") -> str:
    text = f"id: {sid}\nname: {sid}\ndriver: llamacpp\nport: {port}\nvram_mb: 1000\n"
    text += "unit_vars:\n  host: 127.0.0.1\n"
    if extra_args:
        text += f'  extra_args: "{extra_args}"\n'
    return text


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[dict[str, Path]]:
    from gpumod.config import _clear_settings_cache

    presets = tmp_path / "presets"
    presets.mkdir()
    (presets / "code-a.yaml").write_text(_preset("code-a", 7145, "--parallel 2 -kvu"))
    (presets / "pi-b.yaml").write_text(_preset("pi-b", 7121))
    routing = tmp_path / "routing.yaml"
    routing.write_text(
        "listen: 0.0.0.0:7140\n"
        "members:\n"
        "  - preset: code-a\n"
        "    aliases: [coder]\n"
        "  - preset: pi-b\n"
        "preload: code-a\n"
        "concurrency_limit: 32\n"
    )
    monkeypatch.setenv("GPUMOD_PRESETS_DIR", str(presets))
    monkeypatch.setenv("GPUMOD_EXTRA_PRESET_DIRS", "")
    monkeypatch.setenv("GPUMOD_DB_PATH", str(tmp_path / "gpumod.db"))
    monkeypatch.setenv("GPUMOD_LLAMA_SWAP_ROUTING", str(routing))
    _clear_settings_cache()
    yield {"tmp": tmp_path, "routing": routing}
    _clear_settings_cache()


def _report_for(plan: CheckPlan, *, fail: bool = False) -> Any:
    results = [
        RequestResult(index=i, stream=i % 2 == 0, status=200, total_s=1.0, completion_tokens=8)
        for i in range(plan.clients)
    ]
    if fail:
        results[-1] = RequestResult(index=plan.clients - 1, stream=False, status=500, total_s=0.1)
    return evaluate(plan, results, wall_s=2.0, max_busy_slots=plan.expected_slots)


def _patches(status: str | None = "loaded", *, fail: bool = False) -> tuple[Any, Any, list]:
    plans: list[CheckPlan] = []

    async def fake_run(plan: CheckPlan, **_: object) -> Any:
        plans.append(plan)
        return _report_for(plan, fail=fail)

    status_patch = patch(
        "gpumod.cli_llama_swap._endpoint_model_status", AsyncMock(return_value=status)
    )
    run_patch = patch("gpumod.services.concurrency_check.run_check", side_effect=fake_run)
    return status_patch, run_patch, plans


def test_defaults_come_from_routing_and_member_preset(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, _CMD)
    assert result.exit_code == 0, result.output
    (plan,) = plans
    assert plan.base_url == "http://127.0.0.1:7140"
    assert plan.model == "code-a"
    assert plan.clients == 16
    assert plan.concurrency_limit == 32
    assert plan.expected_slots == 2
    assert plan.slots_url == "http://127.0.0.1:7145/slots"
    assert "PASS" in result.output.splitlines()[-1]


def test_options_override_defaults(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(
            app,
            [
                *_CMD,
                "--url",
                "http://10.0.0.5:9000",
                "--model",
                "pi-b",
                "--clients",
                "3",
                "--max-tokens",
                "8",
            ],
        )
    assert result.exit_code == 0, result.output
    (plan,) = plans
    assert plan.base_url == "http://10.0.0.5:9000"
    assert plan.model == "pi-b"
    assert plan.clients == 3
    assert plan.max_tokens == 8
    assert plan.expected_slots == 1
    # Review M1: members bind loopback, so a remote --url cannot see their /slots.
    assert plan.slots_url is None
    assert "slots" in result.output


def test_loopback_url_keeps_member_slots(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, [*_CMD, "--url", "http://localhost:7140"])
    assert result.exit_code == 0, result.output
    assert plans[0].slots_url == "http://127.0.0.1:7145/slots"


def test_ipv6_loopback_member_slots_url(env: dict[str, Path]) -> None:
    presets = env["tmp"] / "presets"
    (presets / "code-a.yaml").write_text(
        _preset("code-a", 7145, "--parallel 2").replace("127.0.0.1", '"::1"')
    )
    status_patch, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, _CMD)
    assert result.exit_code == 0, result.output
    assert plans[0].slots_url == "http://[::1]:7145/slots"


def test_alias_resolves_to_member_preset(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches()
    with status_patch as status_mock, run_patch:
        result = runner.invoke(app, [*_CMD, "--model", "coder"])
    assert result.exit_code == 0, result.output
    assert plans[0].model == "code-a"
    assert plans[0].expected_slots == 2
    assert status_mock.await_args.args[1] == "code-a"


def test_json_out_in_missing_dir_is_refused_before_load(env: dict[str, Path]) -> None:
    out = env["tmp"] / "no-such-dir" / "report.json"
    status_patch, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, [*_CMD, "--json-out", str(out)])
    assert result.exit_code == 2
    assert plans == []


def test_unloaded_model_is_refused_without_sending_load(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches(status="unloaded")
    with status_patch, run_patch:
        result = runner.invoke(app, [*_CMD, "--model", "pi-b"])
    assert result.exit_code == 2
    assert plans == []
    assert "--allow-swap" in result.output


def test_unknown_model_is_refused(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches(status=None)
    with status_patch, run_patch:
        result = runner.invoke(app, [*_CMD, "--model", "nope"])
    assert result.exit_code == 2
    assert plans == []


def test_allow_swap_sends_load_to_unloaded_model(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches(status="unloaded")
    with status_patch, run_patch:
        result = runner.invoke(app, [*_CMD, "--model", "pi-b", "--allow-swap"])
    assert result.exit_code == 0, result.output
    assert len(plans) == 1


def test_endpoint_down_exits_2(env: dict[str, Path]) -> None:
    status_patch = patch(
        "gpumod.cli_llama_swap._endpoint_model_status",
        AsyncMock(side_effect=httpx.ConnectError("refused")),
    )
    _, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, _CMD)
    assert result.exit_code == 2
    assert plans == []


def test_fail_verdict_exits_1(env: dict[str, Path]) -> None:
    status_patch, run_patch, _ = _patches(fail=True)
    with status_patch, run_patch:
        result = runner.invoke(app, _CMD)
    assert result.exit_code == 1
    assert result.output.splitlines()[-1].startswith("FAIL")


def test_json_out_writes_report(env: dict[str, Path]) -> None:
    out = env["tmp"] / "report.json"
    status_patch, run_patch, _ = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, [*_CMD, "--json-out", str(out)])
    assert result.exit_code == 0, result.output
    data = json.loads(out.read_text())
    assert data["verdict"] == "PASS"
    assert len(data["results"]) == 16


def test_clients_over_cap_is_a_usage_error(env: dict[str, Path]) -> None:
    status_patch, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, [*_CMD, "--clients", "500"])
    assert result.exit_code == 2
    assert plans == []


def test_bad_routing_file_exits_2(env: dict[str, Path]) -> None:
    env["routing"].write_text("listen: nonsense\n")
    status_patch, run_patch, plans = _patches()
    with status_patch, run_patch:
        result = runner.invoke(app, _CMD)
    assert result.exit_code == 2
    assert plans == []
