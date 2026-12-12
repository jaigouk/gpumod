"""The real pinned llama-swap routes a rendered config by model name (gpumod-no7z.1, AC4).

Skipped unless ``GPUMOD_LLAMA_SWAP_BIN`` names an executable (the pinned v282
build). Everything binds 127.0.0.1 on ephemeral ports; systemd is not used.

The config is rendered by :func:`render_llama_swap_config` and checked with
``llama-swap -validate`` as rendered. For the routing run only each member's
``cmd`` is swapped for a fake llama-server (the stdlib ``ThreadingHTTPServer``
pattern of ``test_slot_watchdog_e2e.py``, run as its own process) and
``cmdStop`` is dropped, so llama-swap SIGTERMs the fake on a swap. Proxy,
checkEndpoint, aliases, the swap group, the preload hook and the disabled
performance monitors (so neither prod nor this test polls the GPU) stay as rendered.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from gpumod.models import DriverType, Service
from gpumod.services.llama_swap import LlamaSwapRouting, render_llama_swap_config

if TYPE_CHECKING:
    from collections.abc import Iterator

_BIN = os.environ.get("GPUMOD_LLAMA_SWAP_BIN", "")
pytestmark = pytest.mark.skipif(
    not (_BIN and os.access(_BIN, os.X_OK)),
    reason="GPUMOD_LLAMA_SWAP_BIN is not set to an executable llama-swap",
)

#: Live gpumod ports this test must never take.
_FORBIDDEN_PORTS = frozenset({7121, 7140, 7145})

_FAKE_SERVER = r"""
import argparse, json, os, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--pidfile", required=True)
args = ap.parse_args()
with open(args.pidfile, "w") as fh:
    fh.write(str(os.getpid()))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *a):
        return

    def _json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
            return
        self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/v1/chat/completions":
            delay = float(body.get("delay_s", 0))  # holds the request in flight
            if delay:
                time.sleep(delay)
            self._json({
                "id": "x", "object": "chat.completion", "model": body.get("model"),
                "served_by": args.name,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": args.name}}],
            })
            return
        self.send_error(404)


# Python's default listen backlog (5) resets a burst of upstream connects; that is
# this fake's limit, not llama-swap's, so the concurrency test raises it.
ThreadingHTTPServer.request_queue_size = 128
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
"""


def _free_port() -> int:
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        if port not in _FORBIDDEN_PORTS:
            return port


def _member(sid: str, port: int) -> Service:
    return Service(
        id=sid,
        name=sid,
        driver=DriverType.LLAMACPP,
        port=port,
        vram_mb=1,
        unit_name=f"{sid}.service",
        startup_timeout=30,
        extra_config={"unit_vars": {"host": "127.0.0.1"}},
    )


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie child of llama-swap still answers kill(0); treat it as gone.
    with contextlib.suppress(OSError):
        if Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].startswith("Z"):
            return False
    return True


def _chat(port: int, model: str, delay_s: float = 0.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(
            {"model": model, "messages": [{"role": "user", "content": "hi"}], "delay_s": delay_s}
        ).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 -- loopback
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, {}


class _Stack:
    def __init__(self, proc: subprocess.Popen[bytes], port: int, pidfiles: dict[str, Path]):
        self.proc = proc
        self.port = port
        self.pidfiles = pidfiles

    def pid(self, name: str) -> int | None:
        path = self.pidfiles[name]
        return int(path.read_text()) if path.exists() and path.read_text() else None


@pytest.fixture
def stack(tmp_path: Path) -> Iterator[_Stack]:
    listen_port, port_a, port_b = _free_port(), _free_port(), _free_port()
    routing = LlamaSwapRouting.model_validate(
        {
            "listen": f"127.0.0.1:{listen_port}",
            "members": [
                {"preset": "fake-a", "aliases": ["alias-a"]},
                {"preset": "fake-b"},
            ],
            "preload": "fake-a",
        }
    )
    rendered = render_llama_swap_config(
        routing, [_member("fake-a", port_a), _member("fake-b", port_b)]
    )
    as_rendered = tmp_path / "rendered.yaml"
    as_rendered.write_text(rendered)
    validate = subprocess.run(  # noqa: S603 -- pinned binary, fixed argv
        [_BIN, "-validate", "-config", str(as_rendered)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert validate.returncode == 0, validate.stdout + validate.stderr

    script = tmp_path / "fake_llama_server.py"
    script.write_text(_FAKE_SERVER)
    pidfiles = {"fake-a": tmp_path / "a.pid", "fake-b": tmp_path / "b.pid"}
    cfg = yaml.safe_load(rendered)
    for name, port in (("fake-a", port_a), ("fake-b", port_b)):
        model = cfg["models"][name]
        model["cmd"] = (
            f"{sys.executable} -I {script} --port {port} --name {name} --pidfile {pidfiles[name]}"
        )
        del model["cmdStop"]
    # As rendered (operator ruling, gpumod-no7z.2): no monitor polls nvidia-smi.
    assert cfg["performance"] == {"disabled": True}
    config = tmp_path / "llama-swap.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))

    log = (tmp_path / "llama-swap.log").open("wb")
    proc = subprocess.Popen(  # noqa: S603 -- pinned binary, fixed argv
        [_BIN, "--config", str(config), "--listen", f"127.0.0.1:{listen_port}"],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            assert proc.poll() is None, (tmp_path / "llama-swap.log").read_text()
            with contextlib.suppress(OSError):
                urllib.request.urlopen(
                    f"http://127.0.0.1:{listen_port}/v1/models", timeout=2
                ).close()
                break
            assert time.monotonic() < deadline, "llama-swap did not come up"
            time.sleep(0.2)
        yield _Stack(proc, listen_port, pidfiles)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        for path in pidfiles.values():
            if path.exists() and path.read_text():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(path.read_text()), signal.SIGKILL)
        log.close()


def _wait_gone(pid: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return False


def test_routes_by_model_name_and_swaps(stack: _Stack) -> None:
    # model=A reaches A (preloaded at startup), also via its alias.
    status, body = _chat(stack.port, "fake-a")
    assert (status, body.get("served_by")) == (200, "fake-a")
    status, body = _chat(stack.port, "alias-a")
    assert (status, body.get("served_by")) == (200, "fake-a")
    pid_a = stack.pid("fake-a")
    assert pid_a is not None
    assert _alive(pid_a)

    # model=B swaps: B serves and A is stopped (one swap group).
    status, body = _chat(stack.port, "fake-b")
    assert (status, body.get("served_by")) == (200, "fake-b")
    assert _wait_gone(pid_a), "A still running after swapping to B"

    # An unknown model is a client error, and starts nothing.
    status, _ = _chat(stack.port, "not-a-member")
    assert 400 <= status < 500
    pid_b = stack.pid("fake-b")
    assert pid_b is not None
    assert _alive(pid_b)


def test_concurrency_queues_past_v282_default(stack: _Stack) -> None:
    # v282's per-model concurrencyLimit defaults to 10 and answers the 11th in-flight
    # request with an immediate 429. The render sets it explicitly (default 32), so 16
    # requests held in flight at once all complete (review of gpumod-no7z.2).
    n = 16
    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(lambda _: _chat(stack.port, "fake-a", delay_s=2.0), range(n)))
    statuses = sorted(status for status, _ in results)
    assert statuses == [200] * n, statuses
    assert {body.get("served_by") for _, body in results} == {"fake-a"}
