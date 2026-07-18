"""Render tests for whisper.service.j2 (gpumod-nugg)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gpumod.models import DriverType, Service
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"


def _service(preset_id: str = "whisper-vulkan", port: int = 8220) -> Service:
    return Service(
        id=preset_id,
        name="test",
        driver=DriverType.WHISPER,
        port=port,
        vram_mb=900,
    )


class TestWhisperTemplateRenders:
    def test_vulkan_backend_emits_vk_env_and_dev_flag(self) -> None:
        engine = TemplateEngine()
        settings = {"whisper_bin": "/opt/whisper.cpp/build/bin/whisper-server"}
        unit_vars: dict[str, Any] = {
            "model_path": "/models/ggml-large-v3-turbo-q8_0.bin",
            "backend": "vulkan",
        }
        result = engine.render_service_unit(_service(), settings, unit_vars=unit_vars)
        assert 'Environment="GGML_VK_VISIBLE_DEVICES=0"' in result
        assert "-dev 0" in result
        assert "--model /models/ggml-large-v3-turbo-q8_0.bin" in result
        assert "--port 8220" in result
        assert "--language auto" in result
        assert "CUDA_VISIBLE_DEVICES" not in result
        assert "GGML_CUDA_NO_PINNED" not in result

    def test_vulkan_backend_uses_whisper_bin_setting(self) -> None:
        engine = TemplateEngine()
        settings = {"whisper_bin": "/opt/whisper.cpp/build/bin/whisper-server"}
        unit_vars = {"model_path": "/models/x.bin", "backend": "vulkan"}
        result = engine.render_service_unit(_service(), settings, unit_vars=unit_vars)
        assert "ExecStart=/opt/whisper.cpp/build/bin/whisper-server" in result

    def test_cuda_backend_emits_cuda_env(self) -> None:
        engine = TemplateEngine()
        unit_vars = {"model_path": "/models/x.bin"}  # no backend=vulkan
        result = engine.render_service_unit(_service(), {}, unit_vars=unit_vars)
        assert 'Environment="CUDA_VISIBLE_DEVICES=0"' in result
        assert "GGML_VK_VISIBLE_DEVICES" not in result

    def test_unit_vars_whisper_bin_overrides_settings(self) -> None:
        engine = TemplateEngine()
        settings = {"whisper_bin": "/settings/whisper-server"}
        unit_vars = {
            "model_path": "/m.bin",
            "backend": "vulkan",
            "whisper_bin": "/opt/v/env-path/whisper-server",
        }
        result = engine.render_service_unit(_service(), settings, unit_vars=unit_vars)
        assert "ExecStart=/opt/v/env-path/whisper-server" in result


class TestWhisperPresetParses:
    def test_parses_via_presetconfig(self) -> None:
        loader = PresetLoader(preset_dirs=[PRESETS_DIR])
        presets = loader.discover_presets()
        preset = next((p for p in presets if p.id == "whisper-vulkan"), None)
        assert preset is not None, "whisper-vulkan preset missing"
        assert preset.driver == DriverType.WHISPER
        assert preset.port == 8220
        assert preset.unit_vars.get("backend") == "vulkan"
