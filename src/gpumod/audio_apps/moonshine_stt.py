"""Moonshine base ONNX STT FastAPI wrapper (gpumod-f7gj).

Low-latency champion for short-utterance push-to-talk: corpus RTF 0.072, ~150 ms
transcribe for a 2 s command (no whisper's 30 s encoder padding). English only.

Spike gpumod-vkst measured ~846 MiB RSS (inflated by shared bench venv; ~150-200
MiB in a clean runtime). Use this STANDALONE for push-to-talk; do NOT bundle into
the production `voice` mode — vkcc FINDINGS (in gpumod-3bh5 NOTES) show moving STT
to CPU frees the Vulkan queue but saturates CPU and breaks Kokoro real-time.

Conditional import: if moonshine_onnx isn't installed in gpumod's core venv,
the app exposes /health=503 + /transcribe=503 — same pattern as kokoro_tts.py
and piper_tts.py.
"""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = os.environ.get("MOONSHINE_MODEL", "moonshine/base")

_model: Any = None
_tokenizer: Any = None
_load_error: str | None = None


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _model, _tokenizer, _load_error
    try:
        import moonshine_onnx  # type: ignore[import-not-found]

        _model = moonshine_onnx.MoonshineOnnxModel(model_name=_DEFAULT_MODEL)
        _tokenizer = moonshine_onnx.load_tokenizer()
        logger.info("Moonshine model '%s' loaded", _DEFAULT_MODEL)
    except Exception as exc:
        _load_error = f"{type(exc).__name__}: {exc}"
        logger.error("Moonshine failed to load '%s': %s", _DEFAULT_MODEL, _load_error)
    yield
    _model = None
    _tokenizer = None


app = FastAPI(title="gpumod Moonshine STT", lifespan=_lifespan)


class TranscribeRequest(BaseModel):
    audio_path: str | None = None  # path to a .wav file on disk
    audio_bytes_b64: str | None = None  # base64-encoded WAV bytes (alternative)


@app.get("/health")
async def health(response: Response) -> dict[str, str]:
    if _model is not None:
        return {"status": "ok", "model": _DEFAULT_MODEL}
    response.status_code = 503
    return {"status": "unavailable", "error": _load_error or "not loaded"}


@app.post("/transcribe")
async def transcribe(req: TranscribeRequest) -> dict[str, Any]:
    if _model is None:
        raise HTTPException(503, detail=f"Moonshine not loaded: {_load_error}")

    # Resolve audio: either a file path on disk (operator's PTT capture target)
    # or a base64-encoded WAV payload (caller uploaded). Decode to a temp wav
    # if b64, then moonshine_onnx.load_audio() handles the path.
    if req.audio_path:
        wav_path = req.audio_path
    elif req.audio_bytes_b64:
        import base64

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(base64.b64decode(req.audio_bytes_b64))
            wav_path = f.name
    else:
        raise HTTPException(400, detail="audio_path or audio_bytes_b64 required")

    try:
        import moonshine_onnx

        audio = moonshine_onnx.load_audio(wav_path)
        tokens = _model.generate(audio)
        if isinstance(tokens, list):
            text = _tokenizer.decode_batch(tokens)[0]
        else:
            text = _tokenizer.decode_batch([tokens])[0]
    except Exception as exc:
        raise HTTPException(500, detail=f"Transcription failed: {exc}") from exc
    finally:
        # Clean up the temp file if we created one
        if req.audio_bytes_b64 and wav_path != req.audio_path:
            with suppress(FileNotFoundError):
                os.unlink(wav_path)

    return {
        "text": text,
        "model": _DEFAULT_MODEL,
    }
