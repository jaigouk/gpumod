"""Tests for the iGPU/Vulkan rerank presets (gpumod-92td).
Mirrors tests/unit/test_preset_igpu_embedding.py (gpumod-5jmb).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gpumod.models import DriverType
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"

_BGE_PATH_SUFFIX = "/bin/models/bge-reranker-v2-m3-GGUF/bge-reranker-v2-m3-Q8_0.gguf"
_QWEN_PATH_SUFFIX = "/bin/models/Qwen3-Reranker-0.6B-GGUF/qwen3-reranker-0.6b-q8_0.gguf"


def _load_preset(preset_id: str) -> Any:
    loader = PresetLoader(preset_dirs=[PRESETS_DIR])
    presets = loader.discover_presets()
    preset = next((p for p in presets if p.id == preset_id), None)
    assert preset is not None, f"Preset {preset_id!r} not found"
    return preset


class TestBgeRerankerPreset:
    def test_parses_via_presetconfig(self) -> None:
        preset = _load_preset("bge-reranker-v2-m3")
        assert preset.driver == DriverType.LLAMACPP
        assert preset.port == 8212
        assert preset.unit_vars.get("backend") == "vulkan"
        assert preset.unit_vars.get("model_path", "").endswith(_BGE_PATH_SUFFIX)

    def test_renders_vulkan_branch_with_rerank_flags(self) -> None:
        preset = _load_preset("bge-reranker-v2-m3")
        loader = PresetLoader(preset_dirs=[PRESETS_DIR])
        service = loader.to_service(preset)
        settings = {"llamacpp_vulkan_bin": "/opt/vulkan-llama/build/bin/llama-server"}
        result = TemplateEngine().render_service_unit(
            service, settings, unit_vars=preset.unit_vars
        )
        assert 'Environment="GGML_VK_VISIBLE_DEVICES=0"' in result
        assert "--device Vulkan0" in result
        assert "--reranking --pooling rank" in result
        assert "CUDA_VISIBLE_DEVICES" not in result
        assert "GGML_CUDA_NO_PINNED" not in result


class TestQwen3RerankerPreset:
    def test_parses_via_presetconfig(self) -> None:
        preset = _load_preset("qwen3-reranker-0_6b")
        assert preset.driver == DriverType.LLAMACPP
        assert preset.port == 8213
        assert preset.unit_vars.get("backend") == "vulkan"
        assert preset.unit_vars.get("model_path", "").endswith(_QWEN_PATH_SUFFIX)

    def test_renders_vulkan_branch_with_rerank_flags(self) -> None:
        preset = _load_preset("qwen3-reranker-0_6b")
        loader = PresetLoader(preset_dirs=[PRESETS_DIR])
        service = loader.to_service(preset)
        settings = {"llamacpp_vulkan_bin": "/opt/vulkan-llama/build/bin/llama-server"}
        result = TemplateEngine().render_service_unit(
            service, settings, unit_vars=preset.unit_vars
        )
        assert 'Environment="GGML_VK_VISIBLE_DEVICES=0"' in result
        assert "--device Vulkan0" in result
        assert "--reranking --pooling rank" in result
        assert "CUDA_VISIBLE_DEVICES" not in result
