"""Tests for the Cohere Transcribe 2.0 ASR FastAPI wrapper (gpumod-njtb).

Mirrors tests/unit/test_moonshine_stt_app.py. Tests the FastAPI surface
(/health config-resolvability, /transcribe 400/503/502/504, serialization,
fixture parsing) WITHOUT the transcribe.cpp binary — every CLI interaction
goes through the module's ``_spawn_cli`` seam.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import gpumod.audio_apps.transcribe_asr as mod

# Captured from the CPU-backend probe (gpumod-njtb Background): safe-run 10G,
# --backend cpu, jfk.wav, rc=0. The parser seam is the single place the
# transcribe.cpp output format is known — this fixture pins it.
_JFK_TEXT = (
    "And so, my fellow Americans, ask not what your country can do for you, "
    "ask what you can do for your country."
)

_FIXTURE_LINES = [
    "audio: /home/operator/bin/models/jfk.wav",
    "  samples:    176000",
    "  duration:   11.000 s",
    "  sample rate 16000 Hz mono float32",
    "model: /home/operator/bin/models/cohere-transcribe-2.0-Q8_0.gguf -> ok",
    "  backend:    CPU",
    "  name:       Cohere Transcribe 2.0",
    "  license:    apache-2.0",
    "  max audio:  unbounded (long audio chunked internally)",
    "run: ok",
    f"text: {_JFK_TEXT}",
    "segments: 1",
    "  [   0.00 ->   11.00] And so, my fellow Americans, ...",
    "words: 22",
    "  [   0.32 ->    0.58] And",
    "realtime:   2x (5157.5 ms for 11.0 s)",
]
_FIXTURE_STDOUT = "\n".join(_FIXTURE_LINES) + "\n"


class _FakeProc:
    """Minimal asyncio.subprocess.Process stand-in for the spawn seam."""

    def __init__(
        self,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
        *,
        delay: float = 0.0,
    ) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode = returncode
        self._delay = delay
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._delay:
            await asyncio.sleep(self._delay)
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return self.returncode


def _client() -> TestClient:
    return TestClient(mod.app)


@pytest.fixture
def fake_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Point TRANSCRIBE_BIN/MODEL at fake on-disk files (bin executable)."""
    bin_path = tmp_path / "transcribe-cli"
    bin_path.write_text("#!/bin/sh\n")
    bin_path.chmod(0o755)
    model_path = tmp_path / "cohere-transcribe-2.0-Q8_0.gguf"
    model_path.write_bytes(b"ggml")
    monkeypatch.setenv("TRANSCRIBE_BIN", str(bin_path))
    monkeypatch.setenv("TRANSCRIBE_MODEL", str(model_path))
    monkeypatch.delenv("TRANSCRIBE_TIMEOUT_S", raising=False)
    return {"bin": bin_path, "model": model_path}


def test_module_importable_without_transcribe_bin(monkeypatch: pytest.MonkeyPatch) -> None:
    """Conditional-config pattern: import must not fail when env/bin absent."""
    monkeypatch.delenv("TRANSCRIBE_BIN", raising=False)
    monkeypatch.delenv("TRANSCRIBE_MODEL", raising=False)
    assert hasattr(mod, "app")
    assert mod._DEFAULT_TIMEOUT_S == 600


def test_health_returns_503_when_bin_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRANSCRIBE_BIN", str(tmp_path / "nonexistent-cli"))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"ggml")
    monkeypatch.setenv("TRANSCRIBE_MODEL", str(model))
    r = _client().get("/health")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "unavailable"
    assert "error" in body


def test_health_returns_503_when_model_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_path = tmp_path / "transcribe-cli"
    bin_path.write_text("#!/bin/sh\n")
    bin_path.chmod(0o755)
    monkeypatch.setenv("TRANSCRIBE_BIN", str(bin_path))
    monkeypatch.setenv("TRANSCRIBE_MODEL", str(tmp_path / "nonexistent.gguf"))
    r = _client().get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable"


def test_health_returns_ok_when_bin_and_model_present(fake_config: dict[str, Path]) -> None:
    r = _client().get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == fake_config["model"].name
    assert body["mode"] == "subprocess"


def test_transcribe_returns_400_when_no_audio_provided(fake_config: dict[str, Path]) -> None:
    r = _client().post("/transcribe", json={"language": "en"})
    assert r.status_code == 400


def test_transcribe_returns_503_when_config_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRANSCRIBE_BIN", raising=False)
    monkeypatch.delenv("TRANSCRIBE_MODEL", raising=False)
    r = _client().post("/transcribe", json={"audio_path": "/tmp/x.wav"})
    assert r.status_code == 503


def test_transcribe_builds_expected_cli_command(
    fake_config: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The argv contract: -m model -l en --timestamps word -q wav; no --backend
    forced (default auto -> cuda on the sm_89 host)."""
    captured: list[list[str]] = []

    async def fake_spawn(argv: list[str]) -> _FakeProc:
        captured.append(argv)
        return _FakeProc(stdout=_FIXTURE_STDOUT.encode())

    monkeypatch.setattr(mod, "_spawn_cli", fake_spawn)
    wav = fake_config["bin"].parent / "jfk.wav"
    wav.write_bytes(b"riff")
    r = _client().post("/transcribe", json={"audio_path": str(wav), "language": "en"})
    assert r.status_code == 200
    argv = captured[0]
    assert argv == [
        str(fake_config["bin"]),
        "-m",
        str(fake_config["model"]),
        "-l",
        "en",
        "--timestamps",
        "word",
        "-q",
        str(wav),
    ]
    assert "--backend" not in argv


def test_transcribe_rejects_malformed_language(fake_config: dict[str, Path]) -> None:
    """Malformed -l value is a silent quality regression — invalid shape -> 400."""
    r = _client().post(
        "/transcribe", json={"audio_path": "/tmp/x.wav", "language": "not-a-language!!"}
    )
    assert r.status_code == 400


def test_transcribe_parses_fixture_from_smoke(
    fake_config: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The captured CPU-probe stdout parses to the known text + timing."""
    monkeypatch.setattr(mod, "_spawn_cli", _fake_spawn_ok(_FIXTURE_STDOUT.encode()))
    wav = fake_config["bin"].parent / "jfk.wav"
    wav.write_bytes(b"riff")
    r = _client().post("/transcribe", json={"audio_path": str(wav)})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == _JFK_TEXT
    assert body["language"] == "en"
    assert body["duration_s"] == pytest.approx(11.0)
    assert body["realtime_x"] == pytest.approx(2.0)


def test_transcribe_returns_502_on_cli_failure(
    fake_config: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure shape from the 6G safe-run probe: rc=1, 'run: out of memory'."""
    stderr = b"ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer"
    monkeypatch.setattr(
        mod, "_spawn_cli", _fake_spawn_ok(b"run: out of memory\n", stderr, returncode=1)
    )
    r = _client().post("/transcribe", json={"audio_path": "/tmp/x.wav"})
    assert r.status_code == 502
    assert "failed to allocate buffer" in r.json()["detail"]


def _fake_spawn_ok(
    stdout: bytes,
    stderr: bytes = b"",
    returncode: int = 0,
    *,
    delay: float = 0.0,
) -> Any:
    async def fake_spawn(argv: list[str]) -> _FakeProc:
        return _FakeProc(stdout=stdout, stderr=stderr, returncode=returncode, delay=delay)

    return fake_spawn


def test_transcribe_b64_materializes_temp_wav_and_cleans_up(
    fake_config: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[list[str]] = []

    async def fake_spawn(argv: list[str]) -> _FakeProc:
        captured.append(argv)
        return _FakeProc(stdout=_FIXTURE_STDOUT.encode())

    monkeypatch.setattr(mod, "_spawn_cli", fake_spawn)
    wav_bytes = b"RIFF...."
    r = _client().post(
        "/transcribe",
        json={"audio_bytes_b64": base64.b64encode(wav_bytes).decode()},
    )
    assert r.status_code == 200
    wav_path = Path(captured[0][-1])
    assert wav_path.suffix == ".wav"
    assert not wav_path.exists(), "temp wav must be cleaned up after the request"


def test_transcribe_serializes_concurrent_requests(
    fake_config: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The module lock bounds CLI bursts to one at a time."""
    state = {"active": 0, "max_active": 0}

    async def fake_spawn(argv: list[str]) -> _FakeProc:
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        await asyncio.sleep(0.05)
        state["active"] -= 1
        return _FakeProc(stdout=_FIXTURE_STDOUT.encode())

    monkeypatch.setattr(mod, "_spawn_cli", fake_spawn)

    async def two_requests() -> list[int]:
        req = mod.TranscribeRequest(audio_path="/tmp/x.wav")

        async def one() -> int:
            result = await mod.transcribe(req)
            assert result["text"] == _JFK_TEXT
            return 200

        results = await asyncio.gather(one(), one())
        return [int(r) for r in results]

    asyncio.run(two_requests())
    assert state["max_active"] == 1, "CLI bursts must never overlap"


def test_transcribe_timeout_kills_proc_returns_504(
    fake_config: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRANSCRIBE_TIMEOUT_S", "0.1")
    procs: list[_FakeProc] = []

    async def fake_spawn(argv: list[str]) -> _FakeProc:
        proc = _FakeProc(delay=30.0)  # hangs past the 0.1 s timeout
        procs.append(proc)
        return proc

    monkeypatch.setattr(mod, "_spawn_cli", fake_spawn)
    r = _client().post("/transcribe", json={"audio_path": "/tmp/x.wav"})
    assert r.status_code == 504
    assert procs
    assert procs[0].killed


def test_parse_transcript_and_timing_are_pure() -> None:
    """Parser functions are the narrow seam against the CLI text contract."""
    assert mod._parse_transcript(_FIXTURE_STDOUT) == _JFK_TEXT
    assert mod._parse_transcript("no text line here\n") is None
    duration_s, realtime_x = mod._parse_timing(_FIXTURE_STDOUT)
    assert duration_s == pytest.approx(11.0)
    assert realtime_x == pytest.approx(2.0)
    assert mod._parse_timing("run: ok\n") == (None, None)


def test_resolvers_expand_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """PresetLoader expands $HOME only in TOP-LEVEL unit_vars strings; the
    nested env dict stays literal — the resolvers are the expansion point."""
    monkeypatch.setenv("HOME", str(tmp_path))
    bin_path = tmp_path / "bin" / "transcribe-cli"
    bin_path.parent.mkdir(parents=True)
    bin_path.write_text("#!/bin/sh\n")
    bin_path.chmod(0o755)
    model_path = tmp_path / "m.gguf"
    model_path.write_bytes(b"ggml")
    monkeypatch.setenv("TRANSCRIBE_BIN", "$HOME/bin/transcribe-cli")
    monkeypatch.setenv("TRANSCRIBE_MODEL", "$HOME/m.gguf")
    assert mod._resolve_bin() == str(bin_path)
    assert mod._resolve_model() == str(model_path)


def test_resolvers_reject_non_executable_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    not_exec = tmp_path / "not-exec"
    not_exec.write_text("data")
    monkeypatch.setenv("TRANSCRIBE_BIN", str(not_exec))
    monkeypatch.setenv("TRANSCRIBE_MODEL", str(tmp_path / "m.gguf"))
    assert mod._resolve_bin() == ""
    assert mod._resolve_model() == ""
