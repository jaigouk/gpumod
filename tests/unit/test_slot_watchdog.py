"""Tests for the slot-watchdog tick orchestration (gpumod-4vcz, Lane B).

Fakes only: a scripted ``SlotWatchTarget``, a recording ``UnitControl``,
``FileKernelLog`` for the kernel log, an injected clock and a tmp state dir.
Nothing here talks to HTTP, systemd or journalctl.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.models import DriverType, Service
from gpumod.services.kernel_log import FileKernelLog, KernelLogError
from gpumod.services.slot_progress import (
    PlannedAction,
    ProbeOutcome,
    SlotProbeResult,
    WatchAction,
    parse_slots,
)
from gpumod.services.slot_watchdog import (
    SlotWatchdog,
    TickResult,
    WatchOverrides,
    WatchStateStore,
    tick_exit_code,
)
from gpumod.services.systemd import SystemctlResult, SystemdError

if TYPE_CHECKING:
    from pathlib import Path

T0 = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
POLL = 30

XID_LINE = (
    "2026-12-12T11:59:00+00:00 host kernel: nvidia_rs: GSP-RM error log: "
    "Xid 31 Out Of Range Address\n"
)


def _service(
    service_id: str = "svc",
    *,
    unit_vars: dict[str, Any] | None = None,
    driver: DriverType = DriverType.LLAMACPP,
) -> Service:
    return Service(
        id=service_id,
        name=service_id,
        driver=driver,
        port=7140,
        vram_mb=1000,
        unit_name=f"{service_id}.service",
        extra_config={"unit_vars": unit_vars if unit_vars is not None else {}},
    )


def _slots_payload(n_decoded: int = 86, *, id_task: int = 7) -> list[dict[str, Any]]:
    return [
        {
            "id": 0,
            "id_task": id_task,
            "n_ctx": 262144,
            "is_processing": True,
            "n_prompt_tokens": 1000,
            "n_prompt_tokens_processed": 1000,
            "prompt": "SECRET PROMPT TEXT",
            "generated": "SECRET OUTPUT",
            "next_token": [{"n_decoded": n_decoded}],
        }
    ]


def _ok(n_decoded: int = 86) -> SlotProbeResult:
    return SlotProbeResult(
        outcome=ProbeOutcome.OK, slots=parse_slots(_slots_payload(n_decoded)), http_status=200
    )


class FakeTarget:
    def __init__(self, results: list[SlotProbeResult] | SlotProbeResult, health: bool = True):
        self._results = results
        self.health = health
        self.probes = 0

    async def probe_slots(self, service: Service, *, model: str | None = None) -> SlotProbeResult:
        self.probes += 1
        if isinstance(self._results, list):
            return self._results.pop(0)
        return self._results

    async def health_check(self, service: Service) -> bool:
        return self.health


class FakeUnits:
    def __init__(
        self, active: bool | list[bool] = True, restart_error: Exception | None = None
    ) -> None:
        self._active = active
        self.restart_error = restart_error
        self.restarts: list[str] = []

    async def is_active(self, unit: str) -> bool:
        if isinstance(self._active, list):
            return self._active.pop(0)
        return self._active

    async def try_restart(self, unit: str) -> None:
        self.restarts.append(unit)
        if self.restart_error is not None:
            raise self.restart_error


class BrokenKernelLog:
    def since(self, iso_ts: str) -> str:
        msg = "journalctl failed (rc=1): no permission"
        raise KernelLogError(msg)


class Clock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def kernel_log(tmp_path: Path) -> FileKernelLog:
    path = tmp_path / "kern.log"
    path.write_text("2026-12-12T11:00:00+00:00 host kernel: usb 1-1: new device\n" + XID_LINE)
    return FileKernelLog(path)


@pytest.fixture
def state_dir(tmp_path: Path) -> Path:
    return tmp_path / "state"


def _watchdog(
    state_dir: Path,
    units: FakeUnits,
    kernel_log: Any,
    clock: Clock,
) -> SlotWatchdog:
    return SlotWatchdog(
        store=WatchStateStore(state_dir), units=units, kernel_log=kernel_log, clock=clock
    )


async def _ticks(
    n: int,
    service: Service,
    target: FakeTarget,
    *,
    state_dir: Path,
    units: FakeUnits,
    kernel_log: Any,
    clock: Clock,
    overrides: WatchOverrides | None = None,
) -> list[list[TickResult]]:
    """Run *n* ticks, each from a fresh SlotWatchdog (state lives only on disk)."""
    out = []
    for i in range(n):
        if i:
            clock.advance(POLL)
        wd = _watchdog(state_dir, units, kernel_log, clock)
        out.append(await wd.tick([(service, target)], overrides))
    return out


def _records(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "wedges.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------------------


async def test_skips_services_not_opted_in(state_dir: Path, kernel_log: FileKernelLog) -> None:
    target = FakeTarget(_ok())
    wd = _watchdog(state_dir, FakeUnits(), kernel_log, Clock())

    results = await wd.tick(
        [
            (_service("a"), target),
            (_service("b", unit_vars={"slot_watchdog": "off"}), target),
        ]
    )

    assert results == []
    assert target.probes == 0
    assert tick_exit_code(results) == 0


async def test_skips_inactive_unit_and_resets_state(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})
    clock = Clock()
    await _ticks(
        3, service, FakeTarget(_ok()), state_dir=state_dir, units=FakeUnits(),
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip
    assert WatchStateStore(state_dir).load("svc").tracks

    target = FakeTarget(_ok())
    clock.advance(POLL)
    results = await _watchdog(state_dir, FakeUnits(active=False), kernel_log, clock).tick(
        [(service, target)]
    )

    assert results[0].verdict == "skipped"
    assert results[0].outcome is None
    assert target.probes == 0
    assert WatchStateStore(state_dir).load("svc").tracks == {}


async def test_state_persists_across_watchdog_instances(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})

    ticks = await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=FakeUnits(),
        kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    assert [t[0].verdict for t in ticks] == ["healthy"] * 4 + ["wedged"]
    assert ticks[-1][0].action is PlannedAction.ALERT
    assert (state_dir / "svc.state.json").is_file()


@pytest.fixture
def corrupt_state(state_dir: Path) -> Path:
    state_dir.mkdir(parents=True)
    path = state_dir / "svc.state.json"
    path.write_text("{not json")
    return path


async def test_corrupt_state_file_starts_fresh(
    state_dir: Path,
    kernel_log: FileKernelLog,
    corrupt_state: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})

    with caplog.at_level(logging.WARNING, logger="gpumod.services.slot_watchdog"):
        results = await _watchdog(state_dir, FakeUnits(), kernel_log, Clock()).tick(
            [(service, FakeTarget(_ok()))]
        )

    assert results[0].verdict == "healthy"
    assert any("corrupt" in r.getMessage() for r in caplog.records)
    assert WatchStateStore(state_dir).load("svc").tracks[0].progress == 1086


async def test_alert_writes_record_with_xid_count(
    state_dir: Path, kernel_log: FileKernelLog, caplog: pytest.LogCaptureFixture
) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})
    units = FakeUnits()

    with caplog.at_level(logging.WARNING, logger="gpumod.services.slot_watchdog"):
        ticks = await _ticks(
            6, service, FakeTarget(_ok()), state_dir=state_dir, units=units,
            kernel_log=kernel_log, clock=Clock(),
        )  # fmt: skip

    records = _records(state_dir)
    assert len(records) == 1  # once per episode: tick 6 does not repeat it
    rec = records[0]
    assert rec["record_type"] == "wedge"
    assert rec["kind"] == "stalled"
    assert rec["planned_action"] == "alert"
    assert rec["service_id"] == "svc"
    assert rec["unit_name"] == "svc.service"
    assert rec["port"] == 7140
    assert rec["health_ok"] is True
    assert rec["xid"]["xid_events"] == 1
    assert rec["xid"]["error"] is None
    assert rec["xid"]["since"] == T0.isoformat().replace("+00:00", "Z")
    assert rec["wedged_slots"][0]["slot"]["n_decoded"] == 86
    assert rec["wedged_slots"][0]["stalled_polls"] == 4
    assert rec["snapshot"]["slots"][0]["id"] == 0
    assert rec["in_flight_requests"] == 1
    assert rec["config"]["stall_seconds"] == 120.0
    assert units.restarts == []
    assert ticks[-1][0].action is PlannedAction.NONE
    assert sum("wedged" in r.getMessage() for r in caplog.records) == 1


async def test_xid_read_error_recorded_null_not_zero(state_dir: Path) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})

    await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=FakeUnits(),
        kernel_log=BrokenKernelLog(), clock=Clock(),
    )  # fmt: skip

    xid = _records(state_dir)[0]["xid"]
    assert xid["xid_events"] is None
    assert "journalctl failed" in xid["error"]


async def test_record_contains_no_prompt_text(state_dir: Path, kernel_log: FileKernelLog) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})

    await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=FakeUnits(),
        kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    text = (state_dir / "wedges.jsonl").read_text()
    assert text
    assert "SECRET" not in text
    assert "SECRET" not in (state_dir / "svc.state.json").read_text()


async def test_restart_calls_try_restart_and_appends_outcome(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "restart"})
    units = FakeUnits()
    clock = Clock()

    ticks = await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip

    assert units.restarts == ["svc.service"]
    wedge, outcome = _records(state_dir)
    assert wedge["planned_action"] == "restart"
    assert outcome["record_type"] == "action_outcome"
    assert outcome["record_id"] == wedge["record_id"]
    assert outcome["result"] == "ok"
    last = ticks[-1][0]
    assert last.action is PlannedAction.RESTART
    assert last.action_result == "ok"
    assert tick_exit_code(ticks[-1]) == 0
    state = WatchStateStore(state_dir).load("svc")
    assert state.tracks == {}
    assert state.last_action_at == clock.now


async def test_restart_cooldown_downgrades_second_wedge(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "restart"})
    units = FakeUnits()
    clock = Clock()
    await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip

    # Right after the restart the same GPU wedges again (new task id).
    frozen = SlotProbeResult(
        outcome=ProbeOutcome.OK, slots=parse_slots(_slots_payload(5, id_task=99))
    )
    clock.advance(POLL)
    ticks = await _ticks(
        5, service, FakeTarget(frozen), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip

    assert ticks[-1][0].action is PlannedAction.ALERT_COOLDOWN
    assert units.restarts == ["svc.service"]
    assert _records(state_dir)[-1]["planned_action"] == "alert_cooldown"


async def test_restart_skipped_when_unit_went_inactive(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "restart"})
    # Active for every tick-start check; inactive at the re-check before acting.
    units = FakeUnits(active=[True] * 5 + [False])

    ticks = await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    assert units.restarts == []
    assert _records(state_dir)[-1]["result"] == "skipped_inactive"
    assert ticks[-1][0].action_result == "skipped_inactive"
    assert tick_exit_code(ticks[-1]) == 0


@pytest.mark.parametrize(
    "error",
    [
        SystemdError("try-restart", SystemctlResult(1, "", "Job failed")),
        TimeoutError(),
    ],
)
async def test_restart_failure_sets_exit_code_1(
    state_dir: Path, kernel_log: FileKernelLog, error: Exception
) -> None:
    service = _service(unit_vars={"slot_watchdog": "restart"})

    ticks = await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=FakeUnits(restart_error=error),
        kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    assert _records(state_dir)[-1]["result"] == "failed"
    assert ticks[-1][0].action_result == "failed"
    assert tick_exit_code(ticks[-1]) == 1


@pytest.mark.parametrize(
    "unit_vars",
    [
        {"slot_watchdog": "true"},
        {"slot_watchdog": True},
        {"slot_watchdog": "alert", "slot_watchdog_stall_seconds": 10},
    ],
)
async def test_config_error_sets_exit_code_1(
    state_dir: Path,
    kernel_log: FileKernelLog,
    unit_vars: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    target = FakeTarget(_ok())

    with caplog.at_level(logging.ERROR, logger="gpumod.services.slot_watchdog"):
        results = await _watchdog(state_dir, FakeUnits(), kernel_log, Clock()).tick(
            [(_service(unit_vars=unit_vars), target), (_service("ok"), target)]
        )

    assert [r.verdict for r in results] == ["config_error"]
    assert target.probes == 0
    assert tick_exit_code(results) == 1
    assert any(r.levelno == logging.ERROR for r in caplog.records)


@pytest.mark.parametrize(
    "unit_vars",
    [
        {"slot_watchdog": "alert", "models_dir": "~/bin/models"},
        {"slot_watchdog": "alert", "extra_args": "--parallel 2 --no-slots"},
    ],
)
async def test_router_service_skipped(
    state_dir: Path, kernel_log: FileKernelLog, unit_vars: dict[str, Any]
) -> None:
    target = FakeTarget(_ok())

    results = await _watchdog(state_dir, FakeUnits(), kernel_log, Clock()).tick(
        [(_service(unit_vars=unit_vars), target)]
    )

    assert results[0].verdict == "skipped"
    assert target.probes == 0
    assert tick_exit_code(results) == 0


async def test_overrides_watch_unopted_service_with_alert(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service("drill")
    other = _service("other", unit_vars={"slot_watchdog": "alert"})
    target = FakeTarget(_ok())
    other_target = FakeTarget(_ok())
    units = FakeUnits()
    clock = Clock()
    overrides = WatchOverrides(service_ids=("drill",), stall_seconds=60.0)

    for i in range(4):  # t=0,30,60,90 -> 3 stalled polls and 90 s >= 60 s
        if i:
            clock.advance(POLL)
        results = await _watchdog(state_dir, units, kernel_log, clock).tick(
            [(service, target), (other, other_target)], overrides
        )

    assert [r.service_id for r in results] == ["drill"]
    assert results[0].verdict == "wedged"
    assert results[0].action is PlannedAction.ALERT
    assert other_target.probes == 0
    assert units.restarts == []
    assert _records(state_dir)[0]["config"]["action"] == WatchAction.ALERT.value


async def test_unresponsive_record_uses_last_ok_as_xid_since(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "restart"})
    idle = SlotProbeResult(
        outcome=ProbeOutcome.OK,
        slots=parse_slots([{"id": 0, "is_processing": False}]),
    )
    timeout = SlotProbeResult(outcome=ProbeOutcome.UNRESPONSIVE, detail="ReadTimeout")
    target = FakeTarget([idle] + [timeout] * 5, health=True)
    units = FakeUnits()

    ticks = await _ticks(
        6, service, target, state_dir=state_dir, units=units, kernel_log=kernel_log,
        clock=Clock(),
    )  # fmt: skip

    wedge, outcome = _records(state_dir)
    assert wedge["kind"] == "unresponsive"
    assert wedge["unresponsive_seconds"] == 120.0
    assert wedge["health_ok"] is True
    assert wedge["xid"]["since"] == T0.isoformat().replace("+00:00", "Z")
    assert wedge["xid"]["xid_events"] == 1
    assert outcome["result"] == "ok"
    assert units.restarts == ["svc.service"]
    assert ticks[-1][0].outcome is ProbeOutcome.UNRESPONSIVE


async def test_unsupported_logged_once(
    state_dir: Path, kernel_log: FileKernelLog, caplog: pytest.LogCaptureFixture
) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})
    unsupported = SlotProbeResult(outcome=ProbeOutcome.UNSUPPORTED, http_status=501)

    with caplog.at_level(logging.WARNING, logger="gpumod.services.slot_watchdog"):
        ticks = await _ticks(
            3, service, FakeTarget(unsupported), state_dir=state_dir, units=FakeUnits(),
            kernel_log=kernel_log, clock=Clock(),
        )  # fmt: skip

    assert [t[0].verdict for t in ticks] == ["skipped"] * 3
    assert sum("unsupported" in r.getMessage() for r in caplog.records) == 1


async def test_reserved_id_on_unwatched_service_is_ignored(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    # Ids are validated only for watched services (they become state file names).
    reserved = _service().model_copy(update={"id": "mcp-server"})
    target = FakeTarget(_ok())

    results = await _watchdog(state_dir, FakeUnits(), kernel_log, Clock()).tick(
        [(reserved, target)]
    )

    assert results == []
    assert tick_exit_code(results) == 0


async def test_systemd_unit_control_delegates() -> None:
    from unittest.mock import AsyncMock, patch

    from gpumod.services.slot_watchdog import SystemdUnitControl

    with (
        patch("gpumod.services.systemd.is_active", new=AsyncMock(return_value=True)) as active,
        patch("gpumod.services.systemd.try_restart", new=AsyncMock()) as restart,
    ):
        control = SystemdUnitControl()
        assert await control.is_active("svc.service") is True
        await control.try_restart("svc.service")

    active.assert_awaited_once_with("svc.service")
    restart.assert_awaited_once_with("svc.service", timeout_s=90.0)


# --- gpumod-w71w: cooldown must defer a restart, not cancel it -----------------


def _frozen(id_task: int, n_decoded: int = 5) -> SlotProbeResult:
    return SlotProbeResult(
        outcome=ProbeOutcome.OK,
        slots=parse_slots(_slots_payload(n_decoded, id_task=id_task)),
        http_status=200,
    )


async def test_wedge_starting_in_cooldown_is_restarted_after_cooldown(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "restart"})
    units = FakeUnits()
    clock = Clock()
    await _ticks(
        5, service, FakeTarget(_ok()), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip
    assert units.restarts == ["svc.service"]

    # The GPU wedges again right after the restart and stays frozen for 20 min.
    clock.advance(POLL)
    ticks = await _ticks(
        40, service, FakeTarget(_frozen(99)), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip

    actions = [t[0].action for t in ticks]
    assert PlannedAction.ALERT_COOLDOWN in actions
    assert units.restarts == ["svc.service", "svc.service"]
    # One cooldown alert per episode, not one per tick.
    planned = [r["planned_action"] for r in _records(state_dir) if r["record_type"] == "wedge"]
    assert planned[:3] == ["restart", "alert_cooldown", "restart"]
    outcomes = [r for r in _records(state_dir) if r["record_type"] == "action_outcome"]
    assert len(outcomes) == 2  # at most one restart per 900 s cooldown: no restart loop


async def test_reused_task_id_after_restart_is_a_new_episode(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    # llama.cpp task ids restart at 0 in each process, so the restarted server can
    # wedge on the same slot:id_task as the episode that triggered the restart.
    service = _service(unit_vars={"slot_watchdog": "restart"})
    units = FakeUnits()
    clock = Clock()
    await _ticks(
        5, service, FakeTarget(_frozen(7)), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip
    assert units.restarts == ["svc.service"]

    clock.advance(1000)  # past the 900 s cooldown
    await _ticks(
        5, service, FakeTarget(_frozen(7)), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip

    assert units.restarts == ["svc.service", "svc.service"]


async def test_xid_window_not_older_than_current_observation_run(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    service = _service(unit_vars={"slot_watchdog": "alert"})
    clock = Clock()
    idle = SlotProbeResult(outcome=ProbeOutcome.OK, slots=(), http_status=200)
    await _ticks(
        1, service, FakeTarget(idle), state_dir=state_dir, units=FakeUnits(),
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip
    clock.advance(6 * 3600)  # timer stopped for 6 h: history is not comparable
    hung = SlotProbeResult(outcome=ProbeOutcome.UNRESPONSIVE, detail="ReadTimeout")
    await _ticks(
        5, service, FakeTarget(hung), state_dir=state_dir, units=FakeUnits(),
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip

    (rec,) = _records(state_dir)
    assert rec["xid"]["since"] >= (T0 + timedelta(hours=6)).isoformat().replace("+00:00", "Z")
    assert rec["snapshot"]["taken_at"] is None


# --- gpumod-t90k: bounded is_active and per-service exception guard ------------


async def test_is_active_timeout_raises() -> None:
    import asyncio
    from unittest.mock import patch

    from gpumod.services.slot_watchdog import SystemdUnitControl

    async def hang(unit: str) -> bool:
        await asyncio.sleep(1)
        return True

    with patch("gpumod.services.systemd.is_active", new=hang):
        control = SystemdUnitControl(is_active_timeout_s=0.01)
        with pytest.raises(TimeoutError):
            await control.is_active("svc.service")


class RaisingTarget(FakeTarget):
    async def probe_slots(self, service: Service, *, model: str | None = None) -> SlotProbeResult:
        msg = "decoder exploded"
        raise RuntimeError(msg)


async def _one_raising_tick(state_dir: Path, kernel_log: FileKernelLog) -> list[TickResult]:
    watched = {"slot_watchdog": "alert"}
    wd = _watchdog(state_dir, FakeUnits(), kernel_log, Clock())
    return await wd.tick(
        [
            (_service("a", unit_vars=watched), RaisingTarget(_ok())),
            (_service("b", unit_vars=watched), FakeTarget(_ok())),
        ]
    )


async def test_one_service_raising_does_not_abort_tick(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    results = await _one_raising_tick(state_dir, kernel_log)

    assert [r.service_id for r in results] == ["a", "b"]
    assert results[0].verdict == "error"
    assert results[0].outcome is None
    assert results[0].detail == "RuntimeError: decoder exploded"
    assert results[1].verdict in ("healthy", "idle")


async def test_one_service_raising_exit_code_1(state_dir: Path, kernel_log: FileKernelLog) -> None:
    results = await _one_raising_tick(state_dir, kernel_log)

    assert tick_exit_code(results) == 1


# --- gpumod-xljs: a server stuck answering /slots with 503 (load/warmup hang) ---

#: startup_timeout 60 s + NOT_READY_MARGIN_SECONDS 300 s.
NOT_READY_THRESHOLD = 360.0


def _not_ready_service(action: str = "restart") -> Service:
    service = _service(unit_vars={"slot_watchdog": action})
    return service.model_copy(update={"startup_timeout": 60})


def _not_ready() -> SlotProbeResult:
    return SlotProbeResult(outcome=ProbeOutcome.NOT_READY, http_status=503)


async def test_not_ready_past_startup_timeout_restarts(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    units = FakeUnits()

    ticks = await _ticks(
        13, _not_ready_service(), FakeTarget(_not_ready()), state_dir=state_dir,
        units=units, kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    assert units.restarts == ["svc.service"]
    wedge, outcome = _records(state_dir)
    assert wedge["kind"] == "not_ready_timeout"
    assert wedge["not_ready_seconds"] >= NOT_READY_THRESHOLD
    assert wedge["config"]["not_ready_seconds"] == NOT_READY_THRESHOLD
    assert wedge["planned_action"] == "restart"
    assert outcome["record_type"] == "action_outcome"
    assert outcome["record_id"] == wedge["record_id"]
    assert outcome["result"] == "ok"
    assert ticks[-1][0].verdict == "wedged"


async def test_not_ready_within_startup_timeout_is_skipped(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    units = FakeUnits()

    ticks = await _ticks(
        12, _not_ready_service(), FakeTarget(_not_ready()), state_dir=state_dir,
        units=units, kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    assert all(t[0].verdict == "skipped" for t in ticks)
    assert all(t[0].detail == "not_ready" for t in ticks)
    assert _records(state_dir) == []
    assert units.restarts == []


async def test_not_ready_record_xid_since_is_streak_start(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    await _ticks(
        13, _not_ready_service(), FakeTarget(_not_ready()), state_dir=state_dir,
        units=FakeUnits(), kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    wedge = _records(state_dir)[0]
    assert wedge["xid"]["since"] == T0.isoformat().replace("+00:00", "Z")


async def test_not_ready_alert_mode_alerts_once(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    units = FakeUnits()

    await _ticks(
        20, _not_ready_service("alert"), FakeTarget(_not_ready()), state_dir=state_dir,
        units=units, kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    wedges = [r for r in _records(state_dir) if r["record_type"] == "wedge"]
    assert len(wedges) == 1
    assert wedges[0]["kind"] == "not_ready_timeout"
    assert wedges[0]["planned_action"] == "alert"
    assert units.restarts == []


async def test_not_ready_restart_honours_cooldown(
    state_dir: Path, kernel_log: FileKernelLog
) -> None:
    # The server stays at 503 after the restart: at most one restart per 900 s.
    units = FakeUnits()

    await _ticks(
        44, _not_ready_service(), FakeTarget(_not_ready()), state_dir=state_dir,
        units=units, kernel_log=kernel_log, clock=Clock(),
    )  # fmt: skip

    assert units.restarts == ["svc.service", "svc.service"]
    planned = [r["planned_action"] for r in _records(state_dir) if r["record_type"] == "wedge"]
    assert planned[:3] == ["restart", "alert_cooldown", "restart"]


async def test_restart_resets_not_ready_streak(state_dir: Path, kernel_log: FileKernelLog) -> None:
    units = FakeUnits()
    clock = Clock()
    service = _not_ready_service()
    await _ticks(
        13, service, FakeTarget(_not_ready()), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip
    assert units.restarts == ["svc.service"]
    records_after_restart = len(_records(state_dir))

    clock.advance(POLL)
    ticks = await _ticks(
        11, service, FakeTarget(_not_ready()), state_dir=state_dir, units=units,
        kernel_log=kernel_log, clock=clock,
    )  # fmt: skip

    assert all(t[0].verdict == "skipped" for t in ticks)
    assert len(_records(state_dir)) == records_after_restart
    assert units.restarts == ["svc.service"]
