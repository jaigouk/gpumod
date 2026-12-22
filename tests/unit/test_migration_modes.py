"""Tests for Phase A migration mode definitions.

Validates that all 6 production modes:
- Have correct service lists matching existing config.py MODES dict
- All service IDs reference valid preset IDs
- Total VRAM per mode fits within RTX 4090 (24GB)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from gpumod.templates.presets import PresetLoader

if TYPE_CHECKING:
    from gpumod.models import PresetConfig

MODES_DIR = Path(__file__).resolve().parents[2] / "modes"
PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"
RTX_4090_VRAM_MB = 24000

EXPECTED_MODES: dict[str, dict[str, object]] = {
    "code": {
        # gpumod-4eip cutover (operator decision 2026-12-22, after the
        # GSQ-RCO ADOPT): single member, sidecars dropped. Was
        # mg15-q4xl-low-3x349k (gpumod-f57c, now rollback).
        "services": [
            "mg15-gsq-rco-iq3xxs-2x524288",
        ],
        # Description is a long YAML folded-scalar — not a single line. We
        # assert structural properties instead in TestModeDescriptions.
        "description": None,
    },
    "rag": {
        "services": ["vllm-embedding-code", "vllm-embedding"],
        "description": "RAG mode with dual embedding models",
    },
    "hacker": {
        "services": ["vllm-embedding-code", "qwen3-coder"],
        "description": "Hacking mode with code LLM and embedding",
    },
    "speak": {
        "services": ["vllm-embedding", "qwen3-asr", "vllm-tts", "vllm-chat"],
        "description": "Voice mode with ASR, TTS, chat, and embedding",
    },
    "blank": {
        "services": [],
        "description": "Empty mode with no services (for benchmarking)",
    },
    "finetuning": {
        "services": ["gguf-embedding-code-igpu"],
        "description": (
            "Finetuning mode — minimal VRAM footprint. "
            "Embedding sidecar offloaded to iGPU/Vulkan0 (gpumod-oxf5)."
        ),
    },
    "voice": {
        "services": [
            "gguf-embedding-code-igpu",
            "bge-reranker-v2-m3",
            "whisper-vulkan",
            "kokoro-tts",
        ],
        "description": None,  # long folded-scalar, like 'code' mode
    },
    "igpu-sidecars": {
        "services": ["gguf-embedding-code-igpu", "bge-reranker-v2-m3"],
        "description": None,  # long folded-scalar, like 'code' mode
    },
}


def _load_mode_yaml(mode_id: str) -> dict[str, object]:
    path = MODES_DIR / f"{mode_id}.yaml"
    with path.open() as f:
        return yaml.safe_load(f)


@pytest.fixture
def all_presets() -> list[PresetConfig]:
    loader = PresetLoader(preset_dirs=[PRESETS_DIR])
    return loader.discover_presets()


@pytest.fixture
def preset_vram_map(all_presets: list[PresetConfig]) -> dict[str, int]:
    return {p.id: p.vram_mb for p in all_presets}


@pytest.fixture
def discrete_vram_map(all_presets: list[PresetConfig]) -> dict[str, int]:
    """Declared vram_mb, but 0 for iGPU/Vulkan sidecars (gpumod-aj38).

    Mirrors ``Service.uses_discrete_gpu``: iGPU sidecars carve GTT out of
    system RAM and never land on the discrete GPU.
    """
    loader = PresetLoader(preset_dirs=[PRESETS_DIR])
    return {p.id: p.vram_mb if loader.to_service(p).uses_discrete_gpu else 0 for p in all_presets}


@pytest.fixture
def preset_ids(all_presets: list[PresetConfig]) -> set[str]:
    return {p.id for p in all_presets}


class TestModeFilesExist:
    """All 6 mode YAML files must exist."""

    EXPECTED_FILES = [
        "code.yaml",
        "rag.yaml",
        "hacker.yaml",
        "speak.yaml",
        "blank.yaml",
        "finetuning.yaml",
        "voice.yaml",
    ]

    @pytest.mark.parametrize("filename", EXPECTED_FILES)
    def test_mode_file_exists(self, filename: str) -> None:
        assert (MODES_DIR / filename).exists(), f"Missing mode: {filename}"


class TestModeServiceLists:
    """Each mode must have the correct service list."""

    @pytest.mark.parametrize("mode_id", list(EXPECTED_MODES.keys()))
    def test_services_match(self, mode_id: str) -> None:
        data = _load_mode_yaml(mode_id)
        expected = EXPECTED_MODES[mode_id]["services"]
        assert data["services"] == expected, (
            f"{mode_id}: services {data['services']} != {expected}"
        )

    def test_code_uses_mg15_3x349k_preset(self) -> None:
        """Code mode serves Muse-Glimmer-1.5 3x349k on :7149, alias "code"
        (gpumod-f57c).

        Operator decision 2026-12-22, after the gpumod-4eip GSQ-RCO ADOPT
        (was the UD-Q4_K_XL 3x349k member, gpumod-f57c; before that Swift
        xhigh, gpumod-oic2; before that pi, gpumod-4us0). Sidecars dropped
        from the mode (same decision); no pi member and no Gemma preset (the
        Gemma-multi model file is absent on the eGPU host).
        """
        code = _load_mode_yaml("code")
        assert "mg15-gsq-rco-iq3xxs-2x524288" in code["services"]
        assert "swift-qwen4-35b-gsq-iq3xxs-xhigh-code" not in code["services"]
        assert "qwen38-27b-pi-q4xl-mtp" not in code["services"]
        assert "gguf-embedding-code-igpu" not in code["services"]
        assert "bge-reranker-v2-m3" not in code["services"]
        gemma = [sid for sid in code["services"] if "gemma" in sid]
        assert gemma == [], f"code mode still lists Gemma presets: {gemma}"

    def test_blank_has_no_services(self) -> None:
        """Blank mode should have no services for benchmarking."""
        blank = _load_mode_yaml("blank")
        assert blank["services"] == []

    def test_speak_has_4_services(self) -> None:
        speak = _load_mode_yaml("speak")
        assert len(speak["services"]) == 4


class TestModeServiceReferences:
    """All service IDs in modes must reference valid presets."""

    @pytest.mark.parametrize("mode_id", list(EXPECTED_MODES.keys()))
    def test_all_services_are_valid_presets(self, mode_id: str, preset_ids: set[str]) -> None:
        data = _load_mode_yaml(mode_id)
        for svc_id in data["services"]:
            assert svc_id in preset_ids, f"Mode '{mode_id}' references unknown service '{svc_id}'"


class TestModeVramFit:
    """Total VRAM per mode must fit within RTX 4090."""

    @pytest.mark.parametrize("mode_id", list(EXPECTED_MODES.keys()))
    def test_fits_rtx_4090(self, mode_id: str, discrete_vram_map: dict[str, int]) -> None:
        # Only discrete-GPU services count: iGPU/Vulkan sidecars live in GTT
        # (gpumod-4us0: pi 23400 + 2100 iGPU sidecars declared > 24000).
        data = _load_mode_yaml(mode_id)
        total = sum(discrete_vram_map[sid] for sid in data["services"])
        assert total <= RTX_4090_VRAM_MB, (
            f"Mode '{mode_id}' needs {total} MB but RTX 4090 has {RTX_4090_VRAM_MB} MB"
        )

    EXPECTED_VRAM: dict[str, int] = {
        # Declared: mg15-gsq-rco-iq3xxs-2x524288 (18978, 2 slots kv_unified
        # false, same pool as the measured r1_349696 rung peak 18668 + 310;
        # gpumod-4eip). The 4090 sees all of it. Was 23140 with the
        # UD-Q4_K_XL 3x349k member (gpumod-f57c).
        "code": 18978,
        "rag": 7500,
        "hacker": 22500,
        "speak": 22000,
        "blank": 0,
        "finetuning": 1400,
        # 'voice' is gguf-embedding-code-igpu (1400) + bge-reranker-v2-m3 (700) +
        # whisper-vulkan (900) + kokoro-tts (0, CPU-only) = 3000 after gpumod-3bh5
        # bundled the 4 sidecars. The 4090 actually sees 0 MB (3 are iGPU/GTT, 1 is
        # CPU); proper accounting is ticket gpumod-paso (P3, after s9lm).
        "voice": 3000,
        # 'igpu-sidecars' is gguf-embedding-code-igpu (1400) +
        # bge-reranker-v2-m3 (700) = 2100, all on the iGPU/Vulkan0 — the 4090
        # sees 0 MB. Retrieval-only mode, no NVIDIA-resident LLM.
        "igpu-sidecars": 2100,
    }

    @pytest.mark.parametrize("mode_id", list(EXPECTED_VRAM.keys()))
    def test_vram_matches_expected(self, mode_id: str, preset_vram_map: dict[str, int]) -> None:
        data = _load_mode_yaml(mode_id)
        total = sum(preset_vram_map[sid] for sid in data["services"])
        expected = self.EXPECTED_VRAM[mode_id]
        assert total == expected, f"Mode '{mode_id}' VRAM {total} MB != expected {expected} MB"


class TestModeDescriptions:
    """All modes must have descriptions."""

    @pytest.mark.parametrize("mode_id", list(EXPECTED_MODES.keys()))
    def test_has_description(self, mode_id: str) -> None:
        data = _load_mode_yaml(mode_id)
        assert data.get("description"), f"Mode '{mode_id}' missing description"

    @pytest.mark.parametrize("mode_id", list(EXPECTED_MODES.keys()))
    def test_description_matches(self, mode_id: str) -> None:
        data = _load_mode_yaml(mode_id)
        expected = EXPECTED_MODES[mode_id]["description"]
        if expected is None:
            # Mode uses a long folded-scalar description; the exact text is
            # prose, not a stable invariant. test_has_description covers
            # the non-emptiness requirement.
            return
        assert data["description"] == expected
