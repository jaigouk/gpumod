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
        "services": ["gguf-embedding-code-igpu", "bge-reranker-v2-m3", "gemma4-26b-a4b-q4-multi"],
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

    def test_exactly_15_modes(self) -> None:
        # gpumod-6fku: 11 -> 13 after hermes-vibe (gpumod-4rbc) and agentworld-poc.
        # gpumod-zbxn: 13 -> 14 after hermes-vibe-2x (2-deep-slot Gemma+VibeThinker
        # co-tenant mode). All committed, discoverable production modes.
        # gpumod-3bh5: 14 -> 15 after voice mode (iGPU sidecar bundle).
        yamls = list(MODES_DIR.glob("*.yaml")) + list(MODES_DIR.glob("*.yml"))
        assert len(yamls) == 15, f"Expected 15 mode files, found {len(yamls)}"


class TestModeServiceLists:
    """Each mode must have the correct service list."""

    @pytest.mark.parametrize("mode_id", list(EXPECTED_MODES.keys()))
    def test_services_match(self, mode_id: str) -> None:
        data = _load_mode_yaml(mode_id)
        expected = EXPECTED_MODES[mode_id]["services"]
        assert data["services"] == expected, (
            f"{mode_id}: services {data['services']} != {expected}"
        )

    def test_code_uses_gemma4_26b_multi_preset(self) -> None:
        """Code mode uses the Gemma 4 26B-A4B multi-slot preset (gpumod-8xaq).

        Restored multi-agent capacity after the temporary single-slot swap
        (gpumod-yxzt). The gemma4-26b-a4b-q4-multi preset runs N=3
        cont-batching slots at 128K context each — Phase 2 of the capacity
        spike measured 132 TPS aggregate, only 7% TPS regression vs N=1 but
        with the TL + Dev + QA tool-heavy workflow concurrency.
        """
        code = _load_mode_yaml("code")
        assert "gemma4-26b-a4b-q4-multi" in code["services"]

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
    def test_fits_rtx_4090(self, mode_id: str, preset_vram_map: dict[str, int]) -> None:
        data = _load_mode_yaml(mode_id)
        total = sum(preset_vram_map[sid] for sid in data["services"])
        assert total <= RTX_4090_VRAM_MB, (
            f"Mode '{mode_id}' needs {total} MB but RTX 4090 has {RTX_4090_VRAM_MB} MB"
        )

    EXPECTED_VRAM: dict[str, int] = {
        # 22100 after gpumod-oxf5 offloaded embed to iGPU + added bge rerank
        # sidecar; 4090 actually only sees the 20000 multi since iGPU/GTT are
        # separate hardware, but the test sums the declared vram_mb field.
        # Was 20800 with gguf-embedding-code (800) on the 4090 (gpumod-scie).
        "code": 22100,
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
