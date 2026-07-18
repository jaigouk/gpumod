"""Tests for the iGPU/Vulkan embedding preset (gpumod-5jmb).

Covers: (1) new preset parses via PresetConfig, (2) renders the Vulkan branch
of llamacpp.service.j2 with the right env + flags, (3) the binary path resolves
from settings.llamacpp_vulkan_bin (env GPUMOD_LLAMACPP_VULKAN_BIN), and
(4) regression for the model_path fix on the CUDA twin.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gpumod.models import DriverType
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"


def _load_preset(preset_id: str) -> Any:
    loader = PresetLoader(preset_dirs=[PRESETS_DIR])
    presets = loader.discover_presets()
    preset = next((p for p in presets if p.id == preset_id), None)
    assert preset is not None, f"Preset {preset_id!r} not found in {PRESETS_DIR}"
    return preset


_EXPECTED_PATH_SUFFIX = "/bin/models/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf"


class TestIgpuEmbeddingPresetParses:
    def test_parses_via_presetconfig(self) -> None:
        preset = _load_preset("gguf-embedding-code-igpu")
        assert preset.driver == DriverType.LLAMACPP
        assert preset.port == 8211
        assert preset.unit_vars.get("backend") == "vulkan"
        assert preset.unit_vars.get("model_path", "").endswith(_EXPECTED_PATH_SUFFIX)


class TestIgpuEmbeddingPresetRenders:
    def test_renders_vulkan_branch(self) -> None:
        preset = _load_preset("gguf-embedding-code-igpu")
        loader = PresetLoader(preset_dirs=[PRESETS_DIR])
        service = loader.to_service(preset)
        settings = {"llamacpp_vulkan_bin": "/opt/vulkan-llama/build/bin/llama-server"}
        result = TemplateEngine().render_service_unit(
            service, settings, unit_vars=preset.unit_vars
        )
        assert 'Environment="GGML_VK_VISIBLE_DEVICES=0"' in result
        assert "--device Vulkan0" in result
        assert "--embedding --pooling last --embd-normalize 2" in result
        assert "CUDA_VISIBLE_DEVICES" not in result
        assert "GGML_CUDA_NO_PINNED" not in result

    def test_uses_llamacpp_vulkan_bin_setting(self) -> None:
        # Mirrors tests/unit/test_template_engine.py:812 (gpumod-u4u0).
        preset = _load_preset("gguf-embedding-code-igpu")
        loader = PresetLoader(preset_dirs=[PRESETS_DIR])
        service = loader.to_service(preset)
        settings = {
            "llamacpp_bin": "/usr/bin/llama-server",
            "llamacpp_vulkan_bin": "/opt/vulkan-llama/build/bin/llama-server",
        }
        result = TemplateEngine().render_service_unit(
            service, settings, unit_vars=preset.unit_vars
        )
        assert "ExecStart=/opt/vulkan-llama/build/bin/llama-server" in result
        assert "ExecStart=/usr/bin/llama-server" not in result


class TestCudaEmbeddingPresetPathFix:
    """Regression for the model_path bug found in spike gpumod-vkig."""

    def test_top_level_model_path_uses_models_dir(self) -> None:
        preset = _load_preset("gguf-embedding-code")
        # PresetLoader expands $HOME at load time (presets.py:162); assert on
        # the suffix (the discriminator between the bug and the fix).
        assert preset.model_path, "model_path is missing"
        assert preset.model_path.endswith(_EXPECTED_PATH_SUFFIX)

    def test_unit_vars_model_path_uses_models_dir(self) -> None:
        preset = _load_preset("gguf-embedding-code")
        assert preset.unit_vars["model_path"].endswith(_EXPECTED_PATH_SUFFIX)
