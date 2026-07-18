"""Tests for the Kokoro TTS FastAPI wrapper (gpumod-3tzc).

Lightweight: tests the FastAPI surface (lifespan error handling, /health,
/synthesize 503 path) WITHOUT the heavy kokoro_onnx deps. Uses FastAPI's
TestClient which doesn't need a real uvicorn server.
"""

from __future__ import annotations

import importlib
import sys


def test_module_importable_without_kokoro_onnx_installed() -> None:
    """Conditional import: importing the module works even without
    kokoro_onnx.

    The lifespan loader catches the ImportError; /health returns 503.
    """
    # Ensure kokoro_onnx is NOT importable (simulate missing dep).
    saved = sys.modules.pop("kokoro_onnx", None)
    sys.modules["kokoro_onnx"] = None  # type: ignore[assignment]
    try:
        if "gpumod.audio_apps.kokoro_tts" in sys.modules:
            del sys.modules["gpumod.audio_apps.kokoro_tts"]
        mod = importlib.import_module("gpumod.audio_apps.kokoro_tts")
        assert hasattr(mod, "app")
        assert mod._kokoro is None
    finally:
        sys.modules.pop("kokoro_onnx", None)
        if saved is not None:
            sys.modules["kokoro_onnx"] = saved
        sys.modules.pop("gpumod.audio_apps.kokoro_tts", None)


def test_health_endpoint_returns_503_when_kokoro_not_loaded() -> None:
    if "gpumod.audio_apps.kokoro_tts" in sys.modules:
        del sys.modules["gpumod.audio_apps.kokoro_tts"]
    saved = sys.modules.pop("kokoro_onnx", None)
    sys.modules["kokoro_onnx"] = None
    try:
        from fastapi.testclient import TestClient

        import gpumod.audio_apps.kokoro_tts as mod

        with TestClient(mod.app) as client:
            r = client.get("/health")
            assert r.status_code == 503
            assert r.json()["status"] == "unavailable"
    finally:
        sys.modules.pop("kokoro_onnx", None)
        if saved is not None:
            sys.modules["kokoro_onnx"] = saved
        sys.modules.pop("gpumod.audio_apps.kokoro_tts", None)


def test_synthesize_returns_503_when_kokoro_not_loaded() -> None:
    if "gpumod.audio_apps.kokoro_tts" in sys.modules:
        del sys.modules["gpumod.audio_apps.kokoro_tts"]
    saved = sys.modules.pop("kokoro_onnx", None)
    sys.modules["kokoro_onnx"] = None
    try:
        from fastapi.testclient import TestClient

        import gpumod.audio_apps.kokoro_tts as mod

        with TestClient(mod.app) as client:
            r = client.post("/synthesize", json={"text": "hello"})
            assert r.status_code == 503
    finally:
        sys.modules.pop("kokoro_onnx", None)
        if saved is not None:
            sys.modules["kokoro_onnx"] = saved
        sys.modules.pop("gpumod.audio_apps.kokoro_tts", None)


def test_kokoro_preset_parses_via_presetconfig() -> None:
    from pathlib import Path

    from gpumod.models import DriverType
    from gpumod.templates.presets import PresetLoader

    PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"  # noqa: N806
    loader = PresetLoader(preset_dirs=[PRESETS_DIR])
    presets = loader.discover_presets()
    preset = next((p for p in presets if p.id == "kokoro-tts"), None)
    assert preset is not None, "kokoro-tts preset missing"
    assert preset.driver == DriverType.FASTAPI
    assert preset.port == 8221
    assert preset.unit_vars.get("app_module") == "gpumod.audio_apps.kokoro_tts:app"
    assert preset.unit_vars.get("working_dir", "").endswith("/bin/audio-venv")
