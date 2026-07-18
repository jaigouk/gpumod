"""Kokoro-82M ONNX TTS FastAPI wrapper (gpumod-3tzc).

Conditional imports: if kokoro_onnx isn't installed (gpumod's core venv),
the app exposes /health=503 and /synthesize=503 with a clear message. This
lets `gpumod template install` render the unit even without the audio
venv, and lets `gpumod doctor venv` detect the missing deps at start.

Runtime venv (operator): ~/bin/audio-venv with kokoro_onnx, onnxruntime,
espeakng_loader. Models: ~/bin/models/kokoro-onnx/.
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

_MODEL_DIR = Path(os.environ.get("KOKORO_MODEL_DIR", str(Path.home() / "bin/models/kokoro-onnx")))
_DEFAULT_VOICE = os.environ.get("KOKORO_DEFAULT_VOICE", "af_heart")

_kokoro: Any = None
_load_error: str | None = None


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _kokoro, _load_error
    try:
        from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

        _kokoro = Kokoro(
            model_path=str(_MODEL_DIR / "kokoro-v1.0.onnx"),
            voices_path=str(_MODEL_DIR / "voices-v1.0.bin"),
        )
        logger.info("Kokoro loaded from %s", _MODEL_DIR)
    except Exception as exc:
        _load_error = f"{type(exc).__name__}: {exc}"
        logger.error("Kokoro failed to load from %s: %s", _MODEL_DIR, _load_error)
    yield
    _kokoro = None


app = FastAPI(title="gpumod Kokoro TTS", lifespan=_lifespan)


class SynthesizeRequest(BaseModel):
    text: str
    voice: str | None = None
    speed: float = 1.0


@app.get("/health")
async def health(response: Response) -> dict[str, str]:
    if _kokoro is not None:
        return {"status": "ok"}
    response.status_code = 503
    return {"status": "unavailable", "error": _load_error or "not loaded"}


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest) -> dict[str, Any]:
    if _kokoro is None:
        raise HTTPException(503, detail=f"Kokoro not loaded: {_load_error}")
    voice = req.voice or _DEFAULT_VOICE
    audio, sample_rate = _kokoro.create(req.text, voice=voice, speed=req.speed)
    return {
        "audio": audio.tolist(),
        "sample_rate": sample_rate,
        "voice": voice,
    }
