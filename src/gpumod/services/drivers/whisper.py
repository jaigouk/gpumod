"""WhisperDriver -- manages whisper.cpp STT services via systemd.

whisper-server (whisper.cpp built with -DGGML_VULKAN=1) is OpenAI-compatible
on /health and /inference. It has no sleep/wake semantics; reuse the FastAPI
driver contract (start/stop via systemd, health via /health).

See also:
- src/gpumod/services/drivers/fastapi.py (parent; supports_sleep=False inherited)
- src/gpumod/templates/systemd/whisper.service.j2 (template)
- presets/speech/whisper-vulkan.yaml (first consumer)
- docs/internal/presets.md "Vulkan / iGPU binary" section (env-var resolution)
"""

from __future__ import annotations

from gpumod.services.drivers.fastapi import FastAPIDriver


class WhisperDriver(FastAPIDriver):
    """Driver for whisper.cpp STT services (OpenAI-compatible /health)."""
