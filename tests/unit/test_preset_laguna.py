"""Guard tests for the Laguna-S-2.1 Q2_K_XL preset + bench registry entry (gpumod-3kf7).

Laguna (poolside, 118B-A8B MoE, 256 routed experts) needs llama.cpp >= b10087 and a
CPU/GPU expert split on this host's 24 GiB eGPU. These tests pin the preset-schema
details that fail silently: PresetConfig is extra="forbid" and llamacpp.service.j2
reads driver flags only from unit_vars, so a flat field passes yaml.safe_load yet is
skipped by PresetLoader.load_directory and then deleted by preset sync.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.templates.presets import PresetLoader

_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets" / "llm"
_PRESET_FILE = _PRESETS_DIR / "laguna-s-2.1-q2kxl.yaml"
_ID = "laguna-s-2.1-q2kxl"


class TestLagunaPreset:
    def test_preset_loads_via_loader(self) -> None:
        preset = PresetLoader().load_file(_PRESET_FILE)
        assert preset.id == _ID
        assert preset.port == 7118
        assert preset.driver == "llamacpp"
        assert preset.preflight_required is True

    def test_driver_flags_nested_under_unit_vars(self) -> None:
        uv = yaml.safe_load(_PRESET_FILE.read_text())["unit_vars"]
        for key in (
            "model_path",
            "n_gpu_layers",
            "llamacpp_bin",
            "extra_args",
            "jinja",
            "flash_attn",
            "no_pinned",
        ):
            assert key in uv, f"{key} must live under unit_vars (template reads it there)"
        assert uv["n_gpu_layers"] == -1
        assert uv["no_pinned"] is False
        # RAM preflight override for the permanent CPU_Mapped split (preset header).
        assert uv["mmap_overhead_factor"] == 0.5
        assert "llama.cpp-latest" in uv["llamacpp_bin"]
        # --fit on (not --n-cpu-moe): measured fit keeps all 49 layers on GPU with 27
        # partially overflowing to host — a per-layer fractional split --n-cpu-moe
        # (whole layers only) cannot express. See the preset header (gpumod-3kf7).
        assert "--fit on" in uv["extra_args"]
        assert "--reasoning on" in uv["extra_args"]

    def test_load_directory_does_not_silently_skip(self) -> None:
        presets = PresetLoader().load_directory(_PRESETS_DIR)
        assert _ID in [p.id for p in presets]

    def test_port_7118_not_taken_by_other_preset(self) -> None:
        # Ports ARE shared between alternative presets (house pattern: 7070 x7),
        # so the guard is "7118 collides with nothing", not global uniqueness.
        others = (p for p in _PRESETS_DIR.glob("*.yaml") if p.name != _PRESET_FILE.name)
        ports = {yaml.safe_load(p.read_text())["port"] for p in others}
        assert 7118 not in ports


class TestLagunaRegistry:
    def test_registry_entry_matches_preset(self) -> None:
        spec = REGISTRY[_ID]
        preset = PresetLoader().load_file(_PRESET_FILE)
        assert spec.port == preset.port
        assert spec.service_id == preset.id
        assert spec.file == "Laguna-S-2.1-UD-Q2_K_XL.gguf"
        # poolside/Laguna-S-2.1 generation_config.json: temp 1.0 / top_p 1.0 / top_k 20.
        assert spec.sampler.temperature == 1.0
        assert spec.sampler.top_p == 1.0
        assert spec.sampler.top_k == 20
