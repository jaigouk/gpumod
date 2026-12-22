"""Tests for the ModeLoader -- discovers and parses mode YAML files."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

MODES_DIR = Path(__file__).resolve().parents[2] / "modes"
PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"


# ── Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def valid_mode_yaml(tmp_path: Path) -> Path:
    p = tmp_path / "test-mode.yaml"
    p.write_text(
        yaml.dump(
            {
                "id": "test",
                "name": "Test Mode",
                "description": "A test mode",
                "services": ["svc-a", "svc-b"],
            }
        )
    )
    return p


@pytest.fixture
def mode_directory(tmp_path: Path) -> Path:
    (tmp_path / "alpha.yaml").write_text(
        yaml.dump(
            {
                "id": "alpha",
                "name": "Alpha",
                "description": "Alpha mode",
                "services": ["svc-a"],
            }
        )
    )
    (tmp_path / "beta.yml").write_text(
        yaml.dump(
            {
                "id": "beta",
                "name": "Beta",
                "description": "Beta mode",
                "services": ["svc-b"],
            }
        )
    )
    (tmp_path / "README.md").write_text("# Not a mode")
    return tmp_path


# ── load_file ────────────────────────────────────────────────────────────


class TestLoadFile:
    def test_parses_valid_yaml(self, valid_mode_yaml: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        mode = loader.load_file(valid_mode_yaml)
        assert mode.id == "test"
        assert mode.name == "Test Mode"
        assert mode.description == "A test mode"
        assert mode.services == ["svc-a", "svc-b"]

    def test_total_vram_defaults_to_none(self, valid_mode_yaml: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        mode = loader.load_file(valid_mode_yaml)
        assert mode.total_vram_mb is None

    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_file(tmp_path / "nonexistent.yaml")

    def test_raises_on_invalid_yaml(self, tmp_path: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        bad = tmp_path / "bad.yaml"
        bad.write_text("{{not yaml}}: [broken\n")
        loader = ModeLoader()
        with pytest.raises((yaml.YAMLError, ValueError)):
            loader.load_file(bad)

    def test_raises_on_missing_required_fields(self, tmp_path: Path) -> None:
        from pydantic import ValidationError

        from gpumod.templates.modes import ModeLoader

        bad = tmp_path / "missing.yaml"
        bad.write_text(yaml.dump({"name": "No ID"}))
        loader = ModeLoader()
        with pytest.raises(ValidationError, match="id"):
            loader.load_file(bad)


# ── load_directory ───────────────────────────────────────────────────────


class TestLoadDirectory:
    def test_loads_all_yaml_files(self, mode_directory: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        modes = loader.load_directory(mode_directory)
        ids = {m.id for m in modes}
        assert ids == {"alpha", "beta"}

    def test_ignores_non_yaml(self, mode_directory: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        modes = loader.load_directory(mode_directory)
        assert len(modes) == 2

    def test_empty_directory(self, tmp_path: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        empty = tmp_path / "empty"
        empty.mkdir()
        loader = ModeLoader()
        assert loader.load_directory(empty) == []

    def test_nonexistent_directory_raises(self, tmp_path: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_directory(tmp_path / "missing")


# ── discover_modes ───────────────────────────────────────────────────────


class TestDiscoverModes:
    def test_discovers_from_configured_dirs(self, mode_directory: Path) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader(mode_dirs=[mode_directory])
        modes = loader.discover_modes()
        assert len(modes) == 2

    def test_empty_when_no_dirs(self) -> None:
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader(mode_dirs=[])
        assert loader.discover_modes() == []


# ── calculate_vram ───────────────────────────────────────────────────────


class TestCalculateVram:
    def test_sums_service_vram(self) -> None:
        from gpumod.models import Mode, PresetConfig
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        mode = Mode(id="t", name="T", services=["a", "b"])
        presets = [
            PresetConfig(id="a", name="A", driver="vllm", vram_mb=5000),
            PresetConfig(id="b", name="B", driver="fastapi", vram_mb=3000),
        ]
        result = loader.calculate_vram(mode, presets)
        assert result == 8000

    def test_ignores_unlisted_services(self) -> None:
        from gpumod.models import Mode, PresetConfig
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        mode = Mode(id="t", name="T", services=["a"])
        presets = [
            PresetConfig(id="a", name="A", driver="vllm", vram_mb=5000),
            PresetConfig(id="b", name="B", driver="fastapi", vram_mb=3000),
        ]
        assert loader.calculate_vram(mode, presets) == 5000

    def test_raises_on_unknown_service(self) -> None:
        from gpumod.models import Mode, PresetConfig
        from gpumod.templates.modes import ModeLoader

        loader = ModeLoader()
        mode = Mode(id="t", name="T", services=["missing"])
        presets = [
            PresetConfig(id="a", name="A", driver="vllm", vram_mb=5000),
        ]
        with pytest.raises(ValueError, match="missing"):
            loader.calculate_vram(mode, presets)


# ── Production modes from modes/ directory ───────────────────────────────


class TestProductionModes:
    """Validate the production mode YAMLs load via ModeLoader."""

    def test_discovers_all_production_modes(self) -> None:
        from gpumod.templates.modes import ModeLoader

        # ponytail: derive the expected ID set from the parametrized contract
        # (EXPECTED_MODES keys in test_migration_modes.py) plus the small
        # hardcoded set of modes that don't need per-service contract pinning.
        # Adding a new mode means adding it to one of those two surfaces, not
        # bumping a count here. The exact-set assertion (not subset) still
        # catches a stray modes/foo.yaml file slipping in unnoticed.
        from tests.unit.test_migration_modes import EXPECTED_MODES

        unparametrized_modes = {
            "nemotron",
            "hermes-agent",
            "hermes-vibe",  # gpumod-4rbc (VibeThinker 4-role daily driver)
            "hermes-vibe-2x",  # gpumod-zbxn (2 deep Gemma QAT+MTP + 2 VibeThinker slots)
            "agentworld-poc",  # gpumod-6fku (AgentWorld sim + Gemma agent co-host PoC)
            "multi-agent-gpt-oss",
            "multi-agent-qwen3-coder",
            "multi-agent-qwen3-next",
            "multimodal",  # gpumod-gar8 (vision + RAG; iGPU sidecars, gpumod-aj38)
            "qwen38-27b-q4xl-mtp",  # gpumod-hs69.10 (on-demand vllm-sr router leg)
            # gpumod-6npq (bench Code mode, 16 GB dGPU host): committed in 16ce85a6
            # without registering it here — PRE-EXISTING exact-set failure on HEAD,
            # registered mechanically while closing gpumod-jvzz (QG4 needs green).
            "bench-code",
            "code-16gb",  # gpumod-jhz8 (16 GB dGPU host code mode): NEW in
            # gpumod-jhz8 and registered in the same change (QG4 needs green;
            # wording corrected per QA Finding 1 — the bench-code case was the
            # genuinely pre-existing one).
        }
        derived_expected = set(EXPECTED_MODES.keys()) | unparametrized_modes

        loader = ModeLoader(mode_dirs=[MODES_DIR])
        modes = loader.discover_modes()
        ids = {m.id for m in modes}
        assert ids == derived_expected, (
            f"Mode ID set mismatch. Missing: {derived_expected - ids}; "
            f"Unexpected: {ids - derived_expected}"
        )

    def test_vram_calculation_with_real_presets(self) -> None:
        from gpumod.templates.modes import ModeLoader
        from gpumod.templates.presets import PresetLoader

        mode_loader = ModeLoader(mode_dirs=[MODES_DIR])
        preset_loader = PresetLoader(preset_dirs=[PRESETS_DIR])
        modes = mode_loader.discover_modes()
        presets = preset_loader.discover_presets()

        code_mode = next(m for m in modes if m.id == "code")
        vram = mode_loader.calculate_vram(code_mode, presets)
        # gpumod-4us0: code mode uses qwen38-27b-pi-q4xl-mtp (23400) +
        # gguf-embedding-code-igpu (1400, iGPU/Vulkan0 sidecar) +
        # bge-reranker-v2-m3 (700, iGPU/Vulkan0 sidecar) = 25500 declared.
        # calculate_vram sums declared vram_mb, iGPU sidecars included, so the
        # 4090 ceiling is checked on the discrete-GPU share only (gpumod-aj38).
        # Range-bounded, not exact: the exact pin lives in
        # test_migration_modes.py::TestModeVramFit::test_vram_matches_expected
        # (the real regression contract). Here we only assert the 4090 ceiling
        # safety check — a future preset swap that shifts the total within
        # the ceiling should not require editing this test.
        igpu = sum(
            p.vram_mb
            for p in presets
            if p.id in code_mode.services and not preset_loader.to_service(p).uses_discrete_gpu
        )
        # Floor 15000: a full-size LLM member (was 23140 UD-Q4_K_XL 3x349k;
        # now 18978 GSQ-RCO IQ3_XXS 2x524288, gpumod-4eip cutover) — catches
        # accidentally leaving only sidecars in the mode.
        assert 15000 <= vram - igpu <= 24000

        speak_mode = next(m for m in modes if m.id == "speak")
        vram = mode_loader.calculate_vram(speak_mode, presets)
        assert vram == 22000
