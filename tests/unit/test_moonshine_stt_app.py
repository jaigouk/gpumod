"""Tests for the Moonshine STT FastAPI wrapper (gpumod-f7gj).

Mirrors tests/unit/test_piper_tts_app.py (gpumod-bqe5). Tests the FastAPI
surface (lifespan error handling, /health, /transcribe 503 path) WITHOUT
the heavy moonshine_onnx deps.
"""

from __future__ import annotations

import importlib
import sys


def _setup_no_moonshine() -> object | None:
    """Set sys.modules['moonshine_onnx'] = None to simulate missing dep.
    Returns the saved value (or None) for cleanup.
    """
    saved = sys.modules.pop("moonshine_onnx", None)
    sys.modules["moonshine_onnx"] = None  # type: ignore[assignment]
    return saved


def _cleanup(saved: object | None) -> None:
    sys.modules.pop("moonshine_onnx", None)
    if saved is not None:
        sys.modules["moonshine_onnx"] = saved
    sys.modules.pop("gpumod.audio_apps.moonshine_stt", None)


def test_module_importable_without_moonshine_installed() -> None:
    saved = _setup_no_moonshine()
    try:
        if "gpumod.audio_apps.moonshine_stt" in sys.modules:
            del sys.modules["gpumod.audio_apps.moonshine_stt"]
        mod = importlib.import_module("gpumod.audio_apps.moonshine_stt")
        assert hasattr(mod, "app")
        assert mod._model is None
    finally:
        _cleanup(saved)


def test_health_endpoint_returns_503_when_moonshine_not_loaded() -> None:
    saved = _setup_no_moonshine()
    sys.modules.pop("gpumod.audio_apps.moonshine_stt", None)
    try:
        from fastapi.testclient import TestClient

        import gpumod.audio_apps.moonshine_stt as mod

        with TestClient(mod.app) as client:
            r = client.get("/health")
            assert r.status_code == 503
            assert r.json()["status"] == "unavailable"
    finally:
        _cleanup(saved)


def test_transcribe_returns_503_when_moonshine_not_loaded() -> None:
    saved = _setup_no_moonshine()
    sys.modules.pop("gpumod.audio_apps.moonshine_stt", None)
    try:
        from fastapi.testclient import TestClient

        import gpumod.audio_apps.moonshine_stt as mod

        with TestClient(mod.app) as client:
            r = client.post("/transcribe", json={"audio_path": "/tmp/x.wav"})
            assert r.status_code == 503
    finally:
        _cleanup(saved)


def test_transcribe_returns_400_when_no_audio_provided() -> None:
    """Even if Moonshine is loaded, missing both audio_path + audio_bytes_b64
    returns 400 before hitting the model."""
    saved = _setup_no_moonshine()
    sys.modules.pop("gpumod.audio_apps.moonshine_stt", None)
    try:
        from fastapi.testclient import TestClient

        import gpumod.audio_apps.moonshine_stt as mod

        # Force-load state so /transcribe hits the 400 path before the 503
        mod._model = object()  # truthy: not loaded-for-real but passes the `is None` check
        with TestClient(mod.app) as client:
            r = client.post("/transcribe", json={})
            assert r.status_code == 400  # exactly: missing audio_path + audio_bytes_b64
    finally:
        mod._model = None  # reset
        _cleanup(saved)


def test_moonshine_preset_parses_via_presetconfig() -> None:
    from pathlib import Path

    from gpumod.models import DriverType
    from gpumod.templates.presets import PresetLoader

    PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"  # noqa: N806
    loader = PresetLoader(preset_dirs=[PRESETS_DIR])
    presets = loader.discover_presets()
    preset = next((p for p in presets if p.id == "moonshine-stt"), None)
    assert preset is not None, "moonshine-stt preset missing"
    assert preset.driver == DriverType.FASTAPI
    assert preset.port == 8223
    assert preset.unit_vars.get("app_module") == "gpumod.audio_apps.moonshine_stt:app"
    assert preset.unit_vars.get("working_dir", "").endswith("/bin/audio-venv")
