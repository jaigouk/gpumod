"""Cohere Transcribe 2.0 ASR FastAPI wrapper (gpumod-njtb).

Each /transcribe request spawns ONE transcribe-cli subprocess (CUDA backend;
--backend is NOT forced — the default auto backend resolves to cuda on the
sm_89 host), serialized by a module-level asyncio lock so at most one CLI
burst (≈2.9 GB VRAM) is in flight at a time. Nothing is loaded at process
start: the uvicorn unit holds ≈0 VRAM until the first transcription, which is
what lets the ASR service co-reside with the coding member on the 16 GB dGPU
host. Model load per request is cheap (mmap, page-cache warm; 162 ms probe).

/health reflects CONFIG resolvability (TRANSCRIBE_BIN exists + executable,
TRANSCRIBE_MODEL exists) — NOT a loaded model, because nothing is loaded at
start by design (unlike whisper/moonshine, which load in lifespan).

Config is read PER CALL (not at import): the preset loader expands $HOME only
in TOP-LEVEL unit_vars strings (templates/presets.py), so the nested
unit_vars.env dict reaches the systemd unit as literal '$HOME/...' values.
systemd expansion of $ in Environment= is version-dependent; these resolvers
apply os.path.expandvars at read time — the single deterministic, unit-tested
expansion point.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import tempfile
from contextlib import suppress
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

_DEFAULT_TIMEOUT_S = 600.0
_BIN_ENV = "TRANSCRIBE_BIN"
_MODEL_ENV = "TRANSCRIBE_MODEL"
_TIMEOUT_ENV = "TRANSCRIBE_TIMEOUT_S"
_STDERR_TAIL_CHARS = 2000

# The -l value goes into an exec-list argv (no shell risk), but a malformed
# value is a silent quality regression — invalid shape -> 400.
_LANGUAGE_RE = re.compile(r"^[a-zA-Z]{2,3}(-[A-Za-z0-9]{2,8})?$")

# transcribe.cpp output text contract, pinned by the CPU-backend probe
# fixture in tests/unit/test_transcribe_asr_app.py.
_TEXT_RE = re.compile(r"^text: (.*)$", re.MULTILINE)
_REALTIME_RE = re.compile(r"realtime:\s*([0-9.]+)x \(([0-9.]+) ms for ([0-9.]+) s\)")


class TranscribeRequest(BaseModel):
    audio_path: str | None = None  # path to a 16 kHz mono .wav on disk
    audio_bytes_b64: str | None = None  # base64 WAV bytes (alternative)
    language: str = "en"  # BCP-47 hint passed as -l


class TranscribeResult(BaseModel):
    text: str
    language: str
    duration_s: float | None = None  # from the 'realtime: Nx (T ms for D s)' line
    realtime_x: float | None = None  # speedup-over-realtime from the same line


def _resolve_bin() -> str:
    """env TRANSCRIBE_BIN, expandvars FIRST; '' when unset/missing/non-executable."""
    raw = os.environ.get(_BIN_ENV, "")
    path = os.path.expandvars(raw) if raw else ""
    if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
        return ""
    return path


def _resolve_model() -> str:
    """env TRANSCRIBE_MODEL, expandvars FIRST; '' when unset/missing."""
    raw = os.environ.get(_MODEL_ENV, "")
    path = os.path.expandvars(raw) if raw else ""
    if not path or not os.path.isfile(path):
        return ""
    return path


def _timeout_s() -> float:
    raw = os.environ.get(_TIMEOUT_ENV, "")
    if not raw:
        return _DEFAULT_TIMEOUT_S
    try:
        return float(raw)
    except ValueError:
        return _DEFAULT_TIMEOUT_S


def _build_cmd(bin_path: str, model_path: str, wav_path: str, language: str) -> list[str]:
    """CLI argv contract (transcribe.cpp --help; auto-language yields no
    language label, so -l is ALWAYS passed)."""
    return [
        bin_path,
        "-m",
        model_path,
        "-l",
        language,
        "--timestamps",
        "word",
        "-q",
        wav_path,
    ]


def _parse_transcript(stdout: str) -> str | None:
    match = _TEXT_RE.search(stdout)
    if match is None:
        return None
    return match.group(1).strip()


def _parse_timing(stdout: str) -> tuple[float | None, float | None]:
    match = _REALTIME_RE.search(stdout)
    if match is None:
        return (None, None)
    return (float(match.group(3)), float(match.group(1)))


async def _spawn_cli(argv: list[str]) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


_run_lock = asyncio.Lock()  # serialize CLI bursts: max one transcription at a time

app = FastAPI(title="gpumod Transcribe ASR")


@app.get("/health")
async def health(response: Response) -> dict[str, str]:
    bin_path = _resolve_bin()
    model_path = _resolve_model()
    if bin_path and model_path:
        return {
            "status": "ok",
            "model": os.path.basename(model_path),
            "mode": "subprocess",
        }
    response.status_code = 503
    missing: list[str] = []
    if not bin_path:
        missing.append(f"{_BIN_ENV} unset, missing, or not executable")
    if not model_path:
        missing.append(f"{_MODEL_ENV} unset or missing")
    return {"status": "unavailable", "error": "; ".join(missing)}


async def _run_cli(
    bin_path: str, model_path: str, wav_path: str, language: str
) -> TranscribeResult:
    argv = _build_cmd(bin_path, model_path, wav_path, language)
    proc = await _spawn_cli(argv)
    timeout_s = _timeout_s()
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise HTTPException(
            504,
            detail=f"transcribe-cli timed out after {timeout_s:g} s; process killed",
        ) from None
    stdout = stdout_b.decode(errors="replace")
    stderr = stderr_b.decode(errors="replace")
    if proc.returncode != 0:
        tail = stderr[-_STDERR_TAIL_CHARS:]
        raise HTTPException(
            502,
            detail=f"transcribe-cli failed rc={proc.returncode}: {tail}",
        )
    text = _parse_transcript(stdout)
    if text is None:
        tail = stdout[-_STDERR_TAIL_CHARS:]
        raise HTTPException(
            502,
            detail=f"transcribe-cli output unparseable (no 'text:' line): {tail}",
        )
    duration_s, realtime_x = _parse_timing(stdout)
    return TranscribeResult(
        text=text, language=language, duration_s=duration_s, realtime_x=realtime_x
    )


@app.post("/transcribe")
async def transcribe(req: TranscribeRequest) -> dict[str, Any]:
    if not req.audio_path and not req.audio_bytes_b64:
        raise HTTPException(400, detail="audio_path or audio_bytes_b64 required")
    if not _LANGUAGE_RE.match(req.language):
        raise HTTPException(
            400,
            detail=(
                f"malformed language {req.language!r}: expected BCP-47 shape "
                "(e.g. 'en' or 'en-US')"
            ),
        )
    bin_path = _resolve_bin()
    model_path = _resolve_model()
    missing: list[str] = []
    if not bin_path:
        missing.append(f"{_BIN_ENV} unset, missing, or not executable")
    if not model_path:
        missing.append(f"{_MODEL_ENV} unset or missing")
    if missing:
        raise HTTPException(503, detail=f"transcribe config missing: {'; '.join(missing)}")

    wav_path = req.audio_path
    temp_created = False
    if wav_path is None:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(base64.b64decode(req.audio_bytes_b64 or ""))
            wav_path = f.name
        temp_created = True

    try:
        async with _run_lock:
            result = await _run_cli(bin_path, model_path, wav_path, req.language)
    finally:
        if temp_created and wav_path != req.audio_path:
            with suppress(FileNotFoundError):
                os.unlink(wav_path)

    return {
        "text": result.text,
        "language": result.language,
        "duration_s": result.duration_s,
        "realtime_x": result.realtime_x,
    }
