"""Tests for the Piper TTS FastAPI wrapper (gpumod-bqe5).

Mirrors tests/unit/test_kokoro_tts_app.py (gpumod-3tzc). Tests the FastAPI
surface (lifespan error handling, /health, /synthesize 503 path) WITHOUT
the heavy piper deps. Uses FastAPI's TestClient.
"""

from __future__ import annotations

import importlib
import sys


def test_module_importable_without_piper_installed() -> None:
    """Conditional import: importing the module works even without piper."""
    saved = sys.modules.pop("piper", None)
    sys.modules["piper"] = None  # type: ignore[assignment]
    try:
        if "gpumod.audio_apps.piper_tts" in sys.modules:
            del sys.modules["gpumod.audio_apps.piper_tts"]
        mod = importlib.import_module("gpumod.audio_apps.piper_tts")
        assert hasattr(mod, "app")
        assert mod._piper is None
    finally:
        sys.modules.pop("piper", None)
        if saved is not None:
            sys.modules["piper"] = saved
        sys.modules.pop("gpumod.audio_apps.piper_tts", None)


def test_health_endpoint_returns_503_when_piper_not_loaded() -> None:
    if "gpumod.audio_apps.piper_tts" in sys.modules:
        del sys.modules["gpumod.audio_apps.piper_tts"]
    saved = sys.modules.pop("piper", None)
    sys.modules["piper"] = None
    try:
        from fastapi.testclient import TestClient

        import gpumod.audio_apps.piper_tts as mod

        with TestClient(mod.app) as client:
            r = client.get("/health")
            assert r.status_code == 503
            assert r.json()["status"] == "unavailable"
    finally:
        sys.modules.pop("piper", None)
        if saved is not None:
            sys.modules["piper"] = saved
        sys.modules.pop("gpumod.audio_apps.piper_tts", None)


def test_synthesize_returns_503_when_piper_not_loaded() -> None:
    if "gpumod.audio_apps.piper_tts" in sys.modules:
        del sys.modules["gpumod.audio_apps.piper_tts"]
    saved = sys.modules.pop("piper", None)
    sys.modules["piper"] = None
    try:
        from fastapi.testclient import TestClient

        import gpumod.audio_apps.piper_tts as mod

        with TestClient(mod.app) as client:
            r = client.post("/synthesize", json={"text": "hello"})
            assert r.status_code == 503
    finally:
        sys.modules.pop("piper", None)
        if saved is not None:
            sys.modules["piper"] = saved
        sys.modules.pop("gpumod.audio_apps.piper_tts", None)


def test_piper_preset_parses_via_presetconfig() -> None:
    from pathlib import Path

    from gpumod.models import DriverType
    from gpumod.templates.presets import PresetLoader

    PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"  # noqa: N806
    loader = PresetLoader(preset_dirs=[PRESETS_DIR])
    presets = loader.discover_presets()
    preset = next((p for p in presets if p.id == "piper-tts"), None)
    assert preset is not None, "piper-tts preset missing"
    assert preset.driver == DriverType.FASTAPI
    assert preset.port == 8222
    assert preset.unit_vars.get("app_module") == "gpumod.audio_apps.piper_tts:app"
    assert preset.unit_vars.get("working_dir", "").endswith("/bin/audio-venv")
