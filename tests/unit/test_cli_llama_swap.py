"""Tests for ``gpumod llama-swap render|install|uninstall`` (gpumod-no7z.1).

Presets come from a tmp ``GPUMOD_PRESETS_DIR``; no DB is touched. systemctl is
never run: ``subprocess.run`` in the CLI module is patched, and the unit dir is
always a tmp dir.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from gpumod.cli import app
from gpumod.services.llama_swap import LLAMA_SWAP_UNIT
from gpumod.services.unit_ownership import marker_service_id

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

runner = CliRunner()

_BIN = "/opt/llama-swap/llama-swap"


def _preset(sid: str, port: int, host: str = "127.0.0.1") -> str:
    return (
        f"id: {sid}\nname: {sid}\ndriver: llamacpp\nport: {port}\nvram_mb: 1000\n"
        f"unit_vars:\n  host: {host}\n"
    )


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[dict[str, Path]]:
    from gpumod.config import _clear_settings_cache

    presets = tmp_path / "presets"
    presets.mkdir()
    (presets / "code-a.yaml").write_text(_preset("code-a", 7141))
    (presets / "pi-b.yaml").write_text(_preset("pi-b", 7122))
    routing = tmp_path / "routing.yaml"
    routing.write_text(
        "listen: 0.0.0.0:7140\n"
        "members:\n"
        "  - preset: code-a\n    aliases: [coder]\n"
        "  - preset: pi-b\n"
        "preload: code-a\n"
    )
    config = tmp_path / "rendered" / "llama-swap.yaml"
    monkeypatch.setenv("GPUMOD_PRESETS_DIR", str(presets))
    monkeypatch.setenv("GPUMOD_EXTRA_PRESET_DIRS", "")
    monkeypatch.setenv("GPUMOD_DB_PATH", str(tmp_path / "gpumod.db"))
    monkeypatch.setenv("GPUMOD_LLAMA_SWAP_BIN", _BIN)
    monkeypatch.setenv("GPUMOD_LLAMA_SWAP_CONFIG", str(config))
    monkeypatch.setenv("GPUMOD_LLAMA_SWAP_ROUTING", str(routing))
    _clear_settings_cache()
    with patch("gpumod.services.unit_ownership.unit_search_dirs", return_value=()):
        yield {"presets": presets, "routing": routing, "config": config, "units": tmp_path / "u"}
    _clear_settings_cache()


def _ok() -> MagicMock:
    return MagicMock(returncode=0, stdout="", stderr="")


def _argv(mock: MagicMock) -> list[list[str]]:
    return [list(c.args[0]) for c in mock.call_args_list]


def test_render_prints_yaml(env: dict[str, Path]) -> None:
    result = runner.invoke(app, ["llama-swap", "render"])

    assert result.exit_code == 0, result.output
    cfg = yaml.safe_load(result.stdout)
    assert set(cfg["models"]) == {"code-a", "pi-b"}
    assert cfg["models"]["code-a"]["aliases"] == ["coder"]
    assert cfg["hooks"]["on_startup"]["preload"] == ["code-a"]


def test_render_explicit_routing_path(env: dict[str, Path], tmp_path: Path) -> None:
    other = tmp_path / "other.yaml"
    other.write_text("members:\n  - preset: pi-b\npreload: pi-b\n")
    result = runner.invoke(app, ["llama-swap", "render", "--routing", str(other)])

    assert result.exit_code == 0, result.output
    assert set(yaml.safe_load(result.stdout)["models"]) == {"pi-b"}


@pytest.mark.parametrize(
    ("routing_text", "match"),
    [
        ("members: [{preset: nope}]\npreload: nope\n", "unknown preset"),
        ("members: [{preset: pi-b}]\npreload: pi-b\nbogus: 1\n", "bogus"),
        (": : not yaml", "routing"),
    ],
)
def test_render_bad_routing_exits_1(env: dict[str, Path], routing_text: str, match: str) -> None:
    env["routing"].write_text(routing_text)
    result = runner.invoke(app, ["llama-swap", "render"])

    assert result.exit_code == 1
    assert match in result.output


def test_render_missing_routing_file_exits_1(env: dict[str, Path], tmp_path: Path) -> None:
    result = runner.invoke(app, ["llama-swap", "render", "--routing", str(tmp_path / "none")])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_render_rejects_non_loopback_preset(env: dict[str, Path]) -> None:
    (env["presets"] / "pi-b.yaml").write_text(_preset("pi-b", 7122, host="0.0.0.0"))  # noqa: S104
    result = runner.invoke(app, ["llama-swap", "render"])
    assert result.exit_code == 1
    assert "loopback" in result.output


def test_install_writes_unit_and_config_and_enables(env: dict[str, Path]) -> None:
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )

    assert result.exit_code == 0, result.output
    cfg = yaml.safe_load(env["config"].read_text())
    assert set(cfg["models"]) == {"code-a", "pi-b"}
    unit = (env["units"] / LLAMA_SWAP_UNIT).read_text()
    assert marker_service_id(unit) == "llama-swap"
    assert f"ExecStart={_BIN} --config {env['config']} --listen 0.0.0.0:7140" in unit
    assert _argv(run) == [
        ["/usr/bin/systemctl", "--user", "daemon-reload"],
        ["/usr/bin/systemctl", "--user", "enable", "--", LLAMA_SWAP_UNIT],
        ["/usr/bin/systemctl", "--user", "restart", "--", LLAMA_SWAP_UNIT],
    ]
    assert "Restarted" in result.output


def test_install_restarts_when_changed(env: dict[str, Path]) -> None:
    """A fresh install (files are new) runs enable + restart (gpumod-hrtf)."""
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )

    assert result.exit_code == 0, result.output
    assert _argv(run) == [
        ["/usr/bin/systemctl", "--user", "daemon-reload"],
        ["/usr/bin/systemctl", "--user", "enable", "--", LLAMA_SWAP_UNIT],
        ["/usr/bin/systemctl", "--user", "restart", "--", LLAMA_SWAP_UNIT],
    ]
    assert "Restarted" in result.output


def test_install_restarts_running_router_on_config_change(env: dict[str, Path]) -> None:
    """Second install with changed routing restarts the running router."""
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        first = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )
    assert first.exit_code == 0, first.output
    run.reset_mock()
    env["routing"].write_text(
        "listen: 0.0.0.0:7140\nmembers:\n  - preset: code-a\npreload: code-a\n"
    )
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )

    assert result.exit_code == 0, result.output
    assert _argv(run) == [
        ["/usr/bin/systemctl", "--user", "daemon-reload"],
        ["/usr/bin/systemctl", "--user", "enable", "--", LLAMA_SWAP_UNIT],
        ["/usr/bin/systemctl", "--user", "restart", "--", LLAMA_SWAP_UNIT],
    ]
    assert "pi-b" not in env["config"].read_text()


def test_install_unchanged_does_not_restart(env: dict[str, Path]) -> None:
    """Second install with identical routing keeps enable --now, no restart."""
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        first = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )
    assert first.exit_code == 0, first.output
    run.reset_mock()
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )

    assert result.exit_code == 0, result.output
    assert _argv(run) == [
        ["/usr/bin/systemctl", "--user", "daemon-reload"],
        ["/usr/bin/systemctl", "--user", "enable", "--now", "--", LLAMA_SWAP_UNIT],
    ]
    assert "not restarted" in result.output


def test_install_restart_failure_exits_1(env: dict[str, Path]) -> None:
    def fake_run(argv: list[str], **_: Any) -> MagicMock:
        if "restart" in argv:
            return MagicMock(returncode=1, stdout="", stderr="boom")
        return _ok()

    with patch("gpumod.cli_llama_swap.subprocess.run", side_effect=fake_run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )
    assert result.exit_code == 1
    assert "boom" in result.output


def test_install_without_yes_asks_and_aborts(env: dict[str, Path]) -> None:
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--unit-dir", str(env["units"])], input="n\n"
        )

    assert result.exit_code == 1
    assert not env["config"].exists()
    assert not (env["units"] / LLAMA_SWAP_UNIT).exists()
    run.assert_not_called()


def test_install_refuses_foreign_unit(env: dict[str, Path]) -> None:
    env["units"].mkdir()
    (env["units"] / LLAMA_SWAP_UNIT).write_text("[Service]\nExecStart=/usr/bin/true\n")
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )

    assert result.exit_code == 1
    assert "Error" in result.output
    run.assert_not_called()


def test_install_enable_failure_exits_1(env: dict[str, Path]) -> None:
    """A failed enable still exits 1 on the changed path (gpumod-hrtf)."""

    def fake_run(argv: list[str], **_: Any) -> MagicMock:
        if "enable" in argv:
            return MagicMock(returncode=1, stdout="", stderr="boom")
        return _ok()

    with patch("gpumod.cli_llama_swap.subprocess.run", side_effect=fake_run):
        result = runner.invoke(
            app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])]
        )
    assert result.exit_code == 1
    assert "boom" in result.output


def test_uninstall_disables_and_removes_own_files(env: dict[str, Path]) -> None:
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        runner.invoke(app, ["llama-swap", "install", "--yes", "--unit-dir", str(env["units"])])
        run.reset_mock()
        result = runner.invoke(
            app, ["llama-swap", "uninstall", "--yes", "--unit-dir", str(env["units"])]
        )

    assert result.exit_code == 0, result.output
    assert not (env["units"] / LLAMA_SWAP_UNIT).exists()
    assert not env["config"].exists()
    assert _argv(run) == [
        ["/usr/bin/systemctl", "--user", "disable", "--now", "--", LLAMA_SWAP_UNIT],
        ["/usr/bin/systemctl", "--user", "daemon-reload"],
    ]


def test_uninstall_leaves_foreign_unit(env: dict[str, Path]) -> None:
    env["units"].mkdir()
    foreign = env["units"] / LLAMA_SWAP_UNIT
    foreign.write_text("[Service]\nExecStart=/usr/bin/true\n")
    run = MagicMock(return_value=_ok())
    with patch("gpumod.cli_llama_swap.subprocess.run", run):
        result = runner.invoke(
            app, ["llama-swap", "uninstall", "--yes", "--unit-dir", str(env["units"])]
        )

    assert result.exit_code == 1
    assert foreign.exists()
    run.assert_not_called()
