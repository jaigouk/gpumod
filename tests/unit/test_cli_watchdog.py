"""Tests for ``gpumod watchdog slots|install`` (gpumod-4vcz, Lane C).

Each invocation gets a fresh tmp DB (``GPUMOD_DB_PATH``) and runs with
``no_sync``, so the registry is empty unless a test registers services.
systemctl is never run: the installer and ``subprocess.run`` are patched.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from gpumod.cli import app
from gpumod.services.slot_progress import PlannedAction, ProbeOutcome
from gpumod.services.slot_watchdog import TickResult
from gpumod.services.watchdog_installer import WATCHDOG_SERVICE, WATCHDOG_TIMER

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()

_PATHS = {
    "python_bin": "/opt/gpumod/.venv/bin/python",
    "venv_bin": "/opt/gpumod/.venv/bin",
    "working_dir": "/opt/gpumod",
}


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from gpumod.config import _clear_settings_cache

    monkeypatch.setenv("GPUMOD_DB_PATH", str(tmp_path / "gpumod.db"))
    monkeypatch.setenv("GPUMOD_SLOT_WATCHDOG_STATE_DIR", str(tmp_path / "wd-state"))
    _clear_settings_cache()


def test_slots_json_empty_when_nothing_opted_in() -> None:
    result = runner.invoke(app, ["watchdog", "slots", "--json"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == []


@pytest.mark.parametrize(
    ("results", "code"),
    [
        ([], 0),
        (
            [
                TickResult(
                    service_id="a", outcome=ProbeOutcome.OK, verdict="wedged",
                    action=PlannedAction.RESTART, action_result="ok",
                )
            ],
            0,
        ),
        ([TickResult(service_id="a", outcome=None, verdict="config_error", detail="bad")], 1),
        (
            [
                TickResult(
                    service_id="a", outcome=ProbeOutcome.UNRESPONSIVE, verdict="wedged",
                    action=PlannedAction.RESTART, action_result="failed",
                )
            ],
            1,
        ),
    ],
)  # fmt: skip
def test_slots_exit_code_from_results(
    results: list[TickResult], code: int, tmp_path: Path
) -> None:
    tick = AsyncMock(return_value=results)
    with patch("gpumod.services.slot_watchdog.SlotWatchdog.tick", new=tick):
        result = runner.invoke(
            app, ["watchdog", "slots", "--json", "--state-dir", str(tmp_path / "s")]
        )

    assert result.exit_code == code, result.output
    assert [r["service_id"] for r in json.loads(result.stdout)] == [r.service_id for r in results]
    tick.assert_awaited_once()


def test_slots_overrides_passed_to_tick(tmp_path: Path) -> None:
    from gpumod.models import DriverType, Service

    svc = Service(
        id="drill", name="drill", driver=DriverType.LLAMACPP, port=7001, vram_mb=1,
        unit_name="drill.service",
    )  # fmt: skip
    tick = AsyncMock(return_value=[])
    list_all = AsyncMock(return_value=[svc])
    with (
        patch("gpumod.services.registry.ServiceRegistry.list_all", new=list_all),
        patch("gpumod.services.slot_watchdog.SlotWatchdog.tick", new=tick),
    ):
        result = runner.invoke(
            app,
            [
                "watchdog", "slots", "--service-id", "drill", "--action", "restart",
                "--stall-seconds", "60", "--state-dir", str(tmp_path / "s"),
            ],
        )  # fmt: skip

    assert result.exit_code == 0, result.output
    pairs, overrides = tick.await_args.args
    assert [s.id for s, _ in pairs] == ["drill"]
    assert overrides.service_ids == ("drill",)
    assert overrides.action == "restart"
    assert overrides.stall_seconds == 60.0


def test_slots_unknown_service_id_exits_2() -> None:
    result = runner.invoke(app, ["watchdog", "slots", "--service-id", "nope"])

    assert result.exit_code == 2
    assert "nope" in result.stderr


@pytest.mark.parametrize("args", [["--action", "off"], ["--stall-seconds", "30"]])
def test_slots_bad_override_rejected(args: list[str]) -> None:
    result = runner.invoke(app, ["watchdog", "slots", *args])

    assert result.exit_code == 2


@pytest.mark.parametrize("bad", ["/etc/gpumod-wd", "/var/lib/gpumod-wd", "/tmp/../etc/x"])
def test_slots_state_dir_outside_home_rejected(bad: str) -> None:
    tick = AsyncMock(return_value=[])
    with patch("gpumod.services.slot_watchdog.SlotWatchdog.tick", new=tick):
        result = runner.invoke(
            app, ["watchdog", "slots", "--state-dir", bad], env={"COLUMNS": "250"}
        )

    assert result.exit_code == 2
    assert "$HOME or /tmp" in result.output
    tick.assert_not_awaited()


def test_install_dry_run_prints_both_units() -> None:
    install = MagicMock()
    with (
        patch("gpumod.services.mcp_installer.detect_server_paths", return_value=_PATHS),
        patch("gpumod.services.watchdog_installer.install_watchdog_units", new=install),
        patch("subprocess.run") as run,
    ):
        result = runner.invoke(app, ["watchdog", "install", "--dry-run", "--interval", "45"])

    assert result.exit_code == 0, result.output
    assert f"# {WATCHDOG_SERVICE}" in result.stdout
    assert f"# {WATCHDOG_TIMER}" in result.stdout
    assert "[Unit]" in result.stdout  # raw text, not eaten as rich markup
    assert "ExecStart=/opt/gpumod/.venv/bin/python -m gpumod watchdog slots" in result.stdout
    assert "OnUnitActiveSec=45s" in result.stdout
    install.assert_not_called()
    run.assert_not_called()


def test_install_interval_below_floor_rejected() -> None:
    with patch("gpumod.services.mcp_installer.detect_server_paths", return_value=_PATHS):
        result = runner.invoke(app, ["watchdog", "install", "--dry-run", "--interval", "10"])

    assert result.exit_code == 2


def _run_ok(*args: object, **kwargs: object) -> MagicMock:
    return MagicMock(returncode=0, stdout="", stderr="")


def test_install_no_enable_skips_timer_start(tmp_path: Path) -> None:
    written = [tmp_path / WATCHDOG_SERVICE, tmp_path / WATCHDOG_TIMER]
    install = MagicMock(return_value=written)
    with (
        patch("gpumod.services.mcp_installer.detect_server_paths", return_value=_PATHS),
        patch("gpumod.services.watchdog_installer.install_watchdog_units", new=install),
        patch("subprocess.run", side_effect=_run_ok) as run,
    ):
        result = runner.invoke(
            app, ["watchdog", "install", "--no-enable", "--unit-dir", str(tmp_path)]
        )

    assert result.exit_code == 0, result.output
    assert install.call_args.kwargs["unit_dir"] == tmp_path
    argvs = [call.args[0] for call in run.call_args_list]
    assert argvs == [["/usr/bin/systemctl", "--user", "daemon-reload"]]


def test_install_enables_and_starts_timer(tmp_path: Path) -> None:
    install = MagicMock(return_value=[tmp_path / WATCHDOG_SERVICE, tmp_path / WATCHDOG_TIMER])
    with (
        patch("gpumod.services.mcp_installer.detect_server_paths", return_value=_PATHS),
        patch("gpumod.services.watchdog_installer.install_watchdog_units", new=install),
        patch("subprocess.run", side_effect=_run_ok) as run,
    ):
        result = runner.invoke(app, ["watchdog", "install", "--adopt"])

    assert result.exit_code == 0, result.output
    assert install.call_args.kwargs["adopt"] is True
    assert install.call_args.kwargs["interval_seconds"] == 30
    argvs = [call.args[0] for call in run.call_args_list]
    assert argvs == [
        ["/usr/bin/systemctl", "--user", "daemon-reload"],
        ["/usr/bin/systemctl", "--user", "enable", "--now", "--", WATCHDOG_TIMER],
    ]


def test_install_refusal_exits_1(tmp_path: Path) -> None:
    from gpumod.services.unit_ownership import UnitOwnershipError

    install = MagicMock(side_effect=UnitOwnershipError("not gpumod's; use --adopt"))
    with (
        patch("gpumod.services.mcp_installer.detect_server_paths", return_value=_PATHS),
        patch("gpumod.services.watchdog_installer.install_watchdog_units", new=install),
        patch("subprocess.run") as run,
    ):
        result = runner.invoke(app, ["watchdog", "install"])

    assert result.exit_code == 1
    assert "--adopt" in result.output
    run.assert_not_called()
