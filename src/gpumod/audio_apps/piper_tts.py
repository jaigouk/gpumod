"""Piper-1 ONNX TTS FastAPI wrapper (gpumod-bqe5).

Latency/footprint floor alternative to Kokoro: RTF 0.02-0.03, 163 MiB RSS,
60-310ms to first audio. Quality is lower (DNSMOS 3.47 vs Kokoro 3.49) —
use for push-to-talk / low-latency prompts where Kokoro's bigger footprint
is the wrong shape. Spike gpumod-vkst.

Conditional imports: if piper isn't installed (gpumod's core venv), the app
exposes /health=503 + /synthesize=503 with a clear message — same pattern as
kokoro_tts.py (gpumod-3tzc).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)

_MODEL_PATH = Path(
    os.environ.get(
        "PIPER_MODEL_PATH",
        str(Path.home() / "bin/models/piper-voices/en_US-lessac-medium.onnx"),
    )
)

_piper: Any = None
_load_error: str | None = None


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _piper, _load_error
    try:
        from piper import PiperVoice  # type: ignore[import-not-found]

        _piper = PiperVoice.load(str(_MODEL_PATH))
        logger.info("Piper loaded from %s", _MODEL_PATH)
    except Exception as exc:
        _load_error = f"{type(exc).__name__}: {exc}"
        logger.error("Piper failed to load from %s: %s", _MODEL_PATH, _load_error)
    yield
    _piper = None


app = FastAPI(title="gpumod Piper TTS", lifespan=_lifespan)


class SynthesizeRequest(BaseModel):
    text: str
    length_scale: float | None = None  # 1.0 default; lower = faster speech


@app.get("/health")
async def health(response: Response) -> dict[str, str]:
    if _piper is not None:
        return {"status": "ok"}
    response.status_code = 503
    return {"status": "unavailable", "error": _load_error or "not loaded"}


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest) -> dict[str, Any]:
    if _piper is None:
        raise HTTPException(503, detail=f"Piper not loaded: {_load_error}")

    # Piper.synthesize returns Iterable[AudioChunk] (one per sentence); collect
    # them and read the sample_rate from the config. Different shape from
    # Kokoro's (audio, sample_rate) tuple return.
    chunks = list(_piper.synthesize(req.text))
    audio_bytes = b"".join(c.audio_bytes for c in chunks)
    sample_rate = _piper.config.sample_rate if hasattr(_piper, "config") else 22050
    return {
        "audio": list(audio_bytes),
        "sample_rate": sample_rate,
        "voice": "en_US-lessac-medium",
    }
