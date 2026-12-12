"""End-to-end slot watchdog against a fake llama-server (gpumod-4vcz, W3).

A stdlib ``ThreadingHTTPServer`` bound to 127.0.0.1 (loopback only, free
port) plays llama-server's ``/health`` and ``/slots``. The real
``LlamaCppDriver.probe_slots`` talks HTTP to it; systemd is a fake
``UnitControl``; the kernel log is a ``FileKernelLog`` holding one
``GSP-RM error log: Xid`` line; the clock is injected (30 s per tick).
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.benchmarks.host_events import FileKernelLog
from gpumod.models import DriverType, Service
from gpumod.services.drivers.llamacpp import LlamaCppDriver
from gpumod.services.slot_progress import PlannedAction, ProbeOutcome
from gpumod.services.slot_watchdog import SlotWatchdog, WatchStateStore, tick_exit_code

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

T0 = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
POLL = 30


class FakeLlamaServer:
    """Scriptable /health + /slots; ``mode`` is frozen | prefill | hang | idle."""

    def __init__(self) -> None:
        self.mode = "idle"
        self.slots_requests = 0
        self.release = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _json(self, body: object) -> None:
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._json({"status": "ok"})  # always 200: the 2026-12-11 signature
                    return
                if self.path.startswith("/slots"):
                    fake.slots_requests += 1
                    if fake.mode == "hang":
                        fake.release.wait(timeout=5)
                        return
                    self._json(fake.slots_payload())
                    return
                self.send_error(404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def slots_payload(self) -> list[dict[str, Any]]:
        if self.mode == "idle":
            return [{"id": 0, "n_ctx": 262144, "speculative": False, "is_processing": False}]
        if self.mode == "frozen":
            processed, n_decoded = 4000, 86
        else:  # prefill: 262144-token prompt, ~26 batches of 2048 per 30 s tick, then decode
            fed = 2048 * 26 * self.slots_requests
            processed, n_decoded = min(262144, fed), max(0, fed - 262144) // 1000
        return [
            {
                "id": 0,
                "id_task": 7,
                "n_ctx": 262144,
                "speculative": False,
                "is_processing": True,
                "n_prompt_tokens": 262144 if self.mode == "prefill" else 4000,
                "n_prompt_tokens_processed": processed,
                "params": {},
                "next_token": [{"has_next_token": True, "n_remain": -1, "n_decoded": n_decoded}],
            }
        ]

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


class FakeUnits:
    def __init__(self) -> None:
        self.restarts: list[str] = []

    async def is_active(self, unit: str) -> bool:
        return True

    async def try_restart(self, unit: str) -> None:
        self.restarts.append(unit)


@pytest.fixture
def server() -> Iterator[FakeLlamaServer]:
    srv = FakeLlamaServer()
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def kernel_log(tmp_path: Path) -> FileKernelLog:
    path = tmp_path / "kern.log"
    path.write_text(
        "2026-12-12T12:00:10+00:00 host kernel: nvidia_rs: GSP-RM error log: "
        "Xid 31 Out Of Range Address\n"
    )
    return FileKernelLog(path)


def _service(port: int, action: str) -> Service:
    return Service(
        id="fake-llama",
        name="fake llama-server",
        driver=DriverType.LLAMACPP,
        port=port,
        vram_mb=100,
        unit_name="fake-llama.service",
        extra_config={"unit_vars": {"slot_watchdog": action}},
    )


async def _run_ticks(
    n: int, service: Service, *, state_dir: Path, units: FakeUnits, kernel_log: FileKernelLog
) -> list[Any]:
    driver = LlamaCppDriver(http_timeout=0.5)
    results = []
    for i in range(n):
        now = T0 + timedelta(seconds=POLL * i)
        watchdog = SlotWatchdog(
            store=WatchStateStore(state_dir),
            units=units,
            kernel_log=kernel_log,
            clock=lambda now=now: now,
        )
        results.append(await watchdog.tick([(service, driver)]))
    return results


def _records(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / "wedges.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


async def test_frozen_decode_detected_and_restarted(
    server: FakeLlamaServer, kernel_log: FileKernelLog, tmp_path: Path
) -> None:
    server.mode = "frozen"
    units = FakeUnits()
    state_dir = tmp_path / "state"

    ticks = await _run_ticks(
        5,
        _service(server.port, "restart"),
        state_dir=state_dir,
        units=units,
        kernel_log=kernel_log,
    )

    assert [t[0].verdict for t in ticks] == ["healthy"] * 4 + ["wedged"]
    assert ticks[-1][0].action is PlannedAction.RESTART
    assert units.restarts == ["fake-llama.service"]
    wedge, outcome = _records(state_dir)
    assert wedge["kind"] == "stalled"
    assert wedge["health_ok"] is True
    assert wedge["xid"]["xid_events"] == 1
    assert wedge["wedged_slots"][0]["slot"]["n_decoded"] == 86
    assert outcome["result"] == "ok"
    assert tick_exit_code(ticks[-1]) == 0


async def test_hung_slots_with_health_200_detected_unresponsive(
    server: FakeLlamaServer, kernel_log: FileKernelLog, tmp_path: Path
) -> None:
    units = FakeUnits()
    state_dir = tmp_path / "state"
    service = _service(server.port, "alert")

    first = await _run_ticks(1, service, state_dir=state_dir, units=units, kernel_log=kernel_log)
    assert first[0][0].verdict == "idle"

    server.mode = "hang"
    ticks = []
    driver = LlamaCppDriver(http_timeout=0.5)
    for i in range(1, 6):
        now = T0 + timedelta(seconds=POLL * i)
        watchdog = SlotWatchdog(
            store=WatchStateStore(state_dir),
            units=units,
            kernel_log=kernel_log,
            clock=lambda now=now: now,
        )
        ticks.append(await watchdog.tick([(service, driver)]))

    assert all(t[0].outcome is ProbeOutcome.UNRESPONSIVE for t in ticks)
    assert ticks[-1][0].verdict == "wedged"
    (wedge,) = _records(state_dir)
    assert wedge["kind"] == "unresponsive"
    assert wedge["health_ok"] is True  # /health 200 while /slots hangs
    assert wedge["unresponsive_seconds"] == 120.0
    assert wedge["xid"]["xid_events"] == 1
    assert units.restarts == []


async def test_long_prefill_not_flagged(
    server: FakeLlamaServer, kernel_log: FileKernelLog, tmp_path: Path
) -> None:
    server.mode = "prefill"
    units = FakeUnits()
    state_dir = tmp_path / "state"

    ticks = await _run_ticks(
        8,
        _service(server.port, "restart"),
        state_dir=state_dir,
        units=units,
        kernel_log=kernel_log,
    )

    assert [t[0].verdict for t in ticks] == ["healthy"] * 8
    assert _records(state_dir) == []
    assert units.restarts == []
