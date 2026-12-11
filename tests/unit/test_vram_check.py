"""Tests for VRAM preflight check (gpumod-89z).

Tests cover:
- VRAMCheck preflight validation
- Passing when VRAM fits
- Failing with suggestions when VRAM exceeds capacity
- Handling services without VRAM requirements
- Suggestion generation (reduced n_gpu_layers, smaller quants)
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from gpumod.preflight.vram_check import VRAMCheck, VRAMSuggestion, estimate_kv_mb
from gpumod.templates.presets import PresetLoader

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_service() -> MagicMock:
    """Create a mock llama.cpp service with VRAM config."""
    service = MagicMock()
    service.id = "qwen3-coder"
    service.driver = "llamacpp"
    service.vram_mb = 22000  # Configured VRAM requirement
    service.model_id = "unsloth/Qwen3-Coder-Next-GGUF"
    service.kv_cache_profile = None  # Dense model, no profile
    service.extra_config = {
        "unit_vars": {
            "n_gpu_layers": 45,
            "ctx_size": 8192,
            "models_dir": "/home/user/models",
            "model_file": "Qwen3-Coder-Next-UD-Q2_K_XL.gguf",
        }
    }
    return service


@pytest.fixture
def mock_service_small() -> MagicMock:
    """Create a mock service with small VRAM requirement."""
    service = MagicMock()
    service.id = "embedding"
    service.driver = "fastapi"
    service.vram_mb = 1024  # 1 GB
    service.model_id = None
    service.kv_cache_profile = None
    service.extra_config = {}
    return service


@pytest.fixture
def mock_vram_tracker() -> MagicMock:
    """Create a mock VRAMTracker with 24GB GPU."""
    tracker = MagicMock()
    tracker.get_usage = AsyncMock(
        return_value=MagicMock(
            total_mb=24000,
            used_mb=500,  # System overhead
            free_mb=23500,
        )
    )
    tracker.get_gpu_info = AsyncMock(
        return_value=MagicMock(
            name="NVIDIA GeForce RTX 4090",
            vram_total_mb=24000,
            driver="550.67",
        )
    )
    return tracker


# ---------------------------------------------------------------------------
# VRAMCheck Tests
# ---------------------------------------------------------------------------


class TestVRAMCheck:
    """Tests for VRAMCheck preflight validation."""

    async def test_check_passes_when_vram_fits(
        self, mock_service: MagicMock, mock_vram_tracker: MagicMock
    ) -> None:
        """Check passes when service VRAM fits in available GPU memory."""
        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(mock_service)

        assert result.passed is True
        assert result.severity == "info"
        assert "22000" in result.message or "22 GB" in result.message.lower()

    async def test_check_fails_when_vram_exceeds(self, mock_vram_tracker: MagicMock) -> None:
        """Check fails when service VRAM exceeds available GPU memory."""
        # Service needs 26GB but GPU only has 24GB
        service = MagicMock()
        service.id = "huge-model"
        service.driver = "llamacpp"
        service.vram_mb = 26000  # Exceeds 24GB GPU
        service.model_id = "test/huge-model"
        service.kv_cache_profile = None
        service.extra_config = {
            "unit_vars": {
                "n_gpu_layers": 80,
                "ctx_size": 32768,
            }
        }

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is False
        assert result.severity == "error"
        assert "exceeds" in result.message.lower() or "insufficient" in result.message.lower()
        assert result.remediation is not None
        # Should suggest reducing n_gpu_layers
        assert "n_gpu_layers" in result.remediation.lower()

    async def test_check_passes_for_small_service(
        self, mock_service_small: MagicMock, mock_vram_tracker: MagicMock
    ) -> None:
        """Check passes for services with small VRAM requirements."""
        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(mock_service_small)

        assert result.passed is True
        assert result.severity == "info"

    async def test_check_skipped_for_zero_vram(self, mock_vram_tracker: MagicMock) -> None:
        """Check is skipped for services with 0 VRAM."""
        service = MagicMock()
        service.id = "no-gpu"
        service.driver = "fastapi"
        service.vram_mb = 0
        service.extra_config = {}

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is True
        assert result.severity == "info"
        assert "skipped" in result.message.lower()

    async def test_name_property(self, mock_vram_tracker: MagicMock) -> None:
        """Check has correct name."""
        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        assert check.name == "vram"

    async def test_includes_safety_margin(self, mock_vram_tracker: MagicMock) -> None:
        """VRAM check includes safety margin (default 512 MB)."""
        # Service needs 23500 MB, GPU has 23500 MB free
        # With 512 MB safety margin, this should fail
        service = MagicMock()
        service.id = "tight-fit"
        service.driver = "llamacpp"
        service.vram_mb = 23500  # Exactly free VRAM
        service.model_id = "test/tight"
        service.kv_cache_profile = None
        service.extra_config = {}

        check = VRAMCheck(vram_tracker=mock_vram_tracker, safety_margin_mb=512)
        result = await check.check(service)

        # Should fail because 23500 + 512 > 23500 free
        assert result.passed is False
        assert result.severity == "error"

    async def test_custom_safety_margin(self, mock_vram_tracker: MagicMock) -> None:
        """Safety margin can be customized."""
        service = MagicMock()
        service.id = "tight-fit"
        service.driver = "llamacpp"
        service.vram_mb = 23400  # Fits with 100 MB margin
        service.model_id = "test/tight"
        service.kv_cache_profile = None
        service.extra_config = {}

        check = VRAMCheck(vram_tracker=mock_vram_tracker, safety_margin_mb=100)
        result = await check.check(service)

        assert result.passed is True


# ---------------------------------------------------------------------------
# VRAMSuggestion Tests
# ---------------------------------------------------------------------------


class TestVRAMSuggestion:
    """Tests for VRAM suggestion generation."""

    def test_suggest_reduced_layers(self) -> None:
        """Suggests reducing n_gpu_layers when VRAM is tight."""
        suggestion = VRAMSuggestion.for_llamacpp(
            required_mb=26000,
            available_mb=24000,
            current_layers=80,
            total_layers=80,
            ctx_size=8192,
        )

        assert suggestion is not None
        assert suggestion.suggested_layers < 80
        assert "n_gpu_layers" in suggestion.message.lower()

    def test_suggest_reduced_context(self) -> None:
        """Suggests reducing context size when layers cannot be reduced."""
        suggestion = VRAMSuggestion.for_llamacpp(
            required_mb=26000,
            available_mb=24000,
            current_layers=0,  # Already at minimum - forces context reduction
            total_layers=80,
            ctx_size=32768,  # High context
        )

        assert suggestion is not None
        # With 0 layers, should suggest reducing context
        assert "ctx_size" in suggestion.message.lower() or (
            suggestion.suggested_ctx_size is not None and suggestion.suggested_ctx_size < 32768
        )

    def test_no_suggestion_when_impossible(self) -> None:
        """Returns None when no reasonable suggestion is possible."""
        suggestion = VRAMSuggestion.for_llamacpp(
            required_mb=50000,  # Way too much
            available_mb=24000,
            current_layers=10,  # Already minimal
            total_layers=80,
            ctx_size=2048,  # Already minimal
        )

        # May return None or a message saying it won't fit
        if suggestion is not None:
            assert "won't fit" in suggestion.message.lower() or suggestion.suggested_layers == 0


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge case tests for VRAM check."""

    async def test_handles_vram_tracker_error(self) -> None:
        """Gracefully handles VRAMTracker errors."""
        tracker = MagicMock()
        tracker.get_usage = AsyncMock(side_effect=Exception("nvidia-smi failed"))

        service = MagicMock()
        service.id = "test"
        service.driver = "llamacpp"
        service.vram_mb = 8000
        service.kv_cache_profile = None
        service.extra_config = {}

        check = VRAMCheck(vram_tracker=tracker)
        result = await check.check(service)

        # Should return warning, not crash
        assert result.passed is False
        assert result.severity == "warning"
        assert "unable to check" in result.message.lower() or "error" in result.message.lower()

    async def test_handles_missing_unit_vars(self, mock_vram_tracker: MagicMock) -> None:
        """Handles services without unit_vars in extra_config."""
        service = MagicMock()
        service.id = "no-vars"
        service.driver = "llamacpp"
        service.vram_mb = 8000
        service.model_id = "test/model"
        service.kv_cache_profile = None
        service.extra_config = {}  # No unit_vars

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        # Should still work, just without specific suggestions
        assert result.passed is True  # 8000 < 23500

    async def test_handles_non_llamacpp_driver(self, mock_vram_tracker: MagicMock) -> None:
        """Works correctly for non-llama.cpp drivers."""
        service = MagicMock()
        service.id = "vllm-chat"
        service.driver = "vllm"
        service.vram_mb = 15000
        service.model_id = "meta-llama/Llama-3.1-8B"
        service.kv_cache_profile = None
        service.extra_config = {}

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is True
        assert result.severity == "info"

    async def test_get_suggestions_returns_list(self, mock_vram_tracker: MagicMock) -> None:
        """get_suggestions() returns list of suggestions on failure."""
        service = MagicMock()
        service.id = "huge-model"
        service.driver = "llamacpp"
        service.vram_mb = 30000  # Way over
        service.model_id = "test/huge"
        service.kv_cache_profile = None
        service.extra_config = {
            "unit_vars": {
                "n_gpu_layers": 80,
                "ctx_size": 32768,
            }
        }

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is False
        # Should have stored suggestions
        suggestions = check.get_suggestions()
        assert suggestions is not None


# ---------------------------------------------------------------------------
# gpumod-lgt: MTP-aware VRAM checking
# ---------------------------------------------------------------------------


def _make_mtp_service(vram_mb: int = 22000) -> MagicMock:
    """Service with MTP flags in extra_args (triggers MTP overhead path)."""
    service = MagicMock()
    service.id = "qwen36-35b-a3b-mtp-iq4xs"
    service.driver = "llamacpp"
    service.vram_mb = vram_mb
    service.model_id = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
    service.kv_cache_profile = None
    service.extra_config = {
        "unit_vars": {
            "n_gpu_layers": -1,
            "ctx_size": 32768,
            "extra_args": (
                "--parallel 1 --threads 16 "
                "--spec-type draft-mtp --spec-draft-n-max 2 "
                "--chat-template-kwargs '{\"enable_thinking\":true}'"
            ),
        }
    }
    return service


class TestVRAMCheckMTPOverhead:
    """gpumod-lgt: MTP variants load ~1.5 GB more than declared vram_mb due
    to the draft head + draft KV cache. The preflight check must account
    for it so the service doesn't OOM mid-load on a 24 GB GPU.
    """

    async def test_non_mtp_service_unaffected(
        self, mock_service: MagicMock, mock_vram_tracker: MagicMock
    ) -> None:
        # mock_service has no --spec-type in extra_args -> no MTP overhead
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(mock_service)

        assert result.passed is True
        # Message should NOT mention MTP overhead for non-MTP services
        assert "mtp" not in result.message.lower()

    async def test_mtp_overhead_applied(self, mock_vram_tracker: MagicMock) -> None:
        # Service declares 22000 MB; with default 1500 MB MTP overhead,
        # required = 22000 + 1500 + 512 (safety) = 24012 MB.
        # GPU has 23500 free -> should FAIL with MTP overhead applied.
        service = _make_mtp_service(vram_mb=22000)
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        assert result.passed is False
        # Failure message MUST reference MTP overhead explicitly
        assert "mtp" in result.message.lower() or "mtp" in (result.remediation or "").lower()

    async def test_mtp_overhead_disabled_with_zero(self, mock_vram_tracker: MagicMock) -> None:
        # Override overhead to 0 -> MTP detection has no behavior effect
        service = _make_mtp_service(vram_mb=22000)
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=0)
        result = await check.check(service)

        # 22000 + 0 + 512 = 22512 < 23500 free -> passes
        assert result.passed is True

    async def test_mtp_overhead_configurable_higher_value(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        # Aggressive 3000 MB overhead refuses tighter scenarios that 1500
        # would allow.
        # vram_mb=20000 + 1500 overhead + 512 = 22012 -> passes (< 23500)
        # vram_mb=20000 + 3000 overhead + 512 = 23512 -> fails (> 23500)
        service = _make_mtp_service(vram_mb=20000)

        default = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result_default = await default.check(service)
        assert result_default.passed is True

        aggressive = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=3000)
        result_aggressive = await aggressive.check(service)
        assert result_aggressive.passed is False

    async def test_mtp_detection_via_extra_args_string(self, mock_vram_tracker: MagicMock) -> None:
        # MTP detection should match the exact `--spec-type draft-mtp` token.
        # A random use of "spec" should NOT trigger overhead.
        service = MagicMock()
        service.id = "false-positive-test"
        service.driver = "llamacpp"
        service.vram_mb = 22000
        service.model_id = "test/model"
        service.kv_cache_profile = None
        service.extra_config = {
            "unit_vars": {
                "extra_args": "--threads 16 --no-prefetch --batch-size 512",
            }
        }
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        # No MTP -> 22000 + 512 = 22512 < 23500 -> passes
        assert result.passed is True
        assert "mtp" not in result.message.lower()

    async def test_mtp_overhead_skipped_when_model_path_contains_mtp(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        """When model_path contains 'MTP' (built-in MTP like Qwen3.6-27B-MTP),
        vram_mb already includes the draft model. Don't double-count overhead."""
        service = MagicMock()
        service.id = "qwen36-27b-mtp-q4"
        service.driver = "llamacpp"
        service.vram_mb = 19000
        service.model_id = "unsloth/Qwen3.6-27B-MTP-GGUF"
        service.kv_cache_profile = None
        service.extra_config = {
            "unit_vars": {
                "model_path": "$HOME/bin/models/Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf",
                "extra_args": (
                    "--parallel 1 --threads 16 --spec-type draft-mtp --spec-draft-n-max 2"
                ),
            }
        }
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        # 19000 + 0 (no MTP overhead) + 512 = 19512 < 23500 -> passes
        assert result.passed is True
        # Message should NOT mention MTP overhead since vram_mb includes it
        assert "mtp" not in result.message.lower()

    async def test_mtp_overhead_skipped_when_separate_draft_model(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        """When extra_args contains '-md' (separate draft model path like
        Qwen3.8-27B), vram_mb already includes the draft model. Don't
        double-count overhead."""
        service = MagicMock()
        service.id = "qwen38-27b-q4xl-mtp"
        service.driver = "llamacpp"
        service.vram_mb = 22500
        service.model_id = "unsloth/Qwen3.8-27B-GGUF"
        service.kv_cache_profile = None
        service.extra_config = {
            "unit_vars": {
                "model_path": "$HOME/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf",
                "extra_args": (
                    "-md $HOME/bin/models/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf "
                    "-ngld -1 --spec-type draft-mtp --spec-draft-n-max 2 "
                    "--parallel 1"
                ),
            }
        }
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        # 22500 + 0 (no MTP overhead) + 512 = 23012 < 23500 -> passes
        assert result.passed is True
        # Message should NOT mention MTP overhead since vram_mb includes it
        assert "mtp" not in result.message.lower()


# ---------------------------------------------------------------------------
# gpumod-hs69.1: separate draft-model detection (-md / --model-draft)
# ---------------------------------------------------------------------------

_LLM_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets" / "llm"

_GEMMA_MTP_PRESETS = [
    "gemma4-12b-qat-mtp-q4.yaml",
    "gemma4-12b-qat-mtp-q4-multi2.yaml",
    "gemma4-26b-a4b-qat-mtp-q4.yaml",
    "gemma4-26b-a4b-qat-mtp-q4-multi.yaml",
]


def _make_service_with_args(extra_args: str, model_path: str = "") -> MagicMock:
    """Service whose MTP accounting depends only on the given unit_vars."""
    service = MagicMock()
    service.id = "draft-detection-test"
    service.driver = "llamacpp"
    service.vram_mb = 20000
    service.model_id = "test/model"
    service.kv_cache_profile = None
    unit_vars: dict[str, str] = {"extra_args": extra_args}
    if model_path:
        unit_vars["model_path"] = model_path
    service.extra_config = {"unit_vars": unit_vars}
    return service


class TestVRAMCheckDraftModelDetection:
    """gpumod-hs69.1: a declared draft file (-md / --model-draft) means
    vram_mb already includes the drafter, so no MTP overhead is charged.
    Embedded-MTP models without a draft file still pay the overhead.
    """

    @pytest.mark.parametrize(
        "draft_arg",
        [
            "--model-draft $HOME/bin/models/drafter-Q8_0.gguf",
            "--model-draft=$HOME/bin/models/drafter-Q8_0.gguf",
            # llama.cpp v1.1.0 canonical name; -md / --model-draft are aliases.
            "--spec-draft-model $HOME/bin/models/drafter-Q8_0.gguf",
            "--spec-draft-model=$HOME/bin/models/drafter-Q8_0.gguf",
        ],
    )
    def test_long_model_draft_flag_skips_overhead(self, draft_arg: str) -> None:
        service = _make_service_with_args(
            f"--parallel 1 {draft_arg} --spec-type draft-mtp --spec-draft-n-max 2",
            model_path="$HOME/bin/models/target-UD-Q4_K_XL.gguf",
        )
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0

    @pytest.mark.parametrize("draft_flag", ["-md", "--model-draft"])
    def test_unbalanced_quotes_fall_back_to_overhead(self, draft_flag: str) -> None:
        # Unparseable extra_args (unbalanced quote) must not raise, and must
        # fall back to the conservative path: charge the overhead even though
        # a draft flag appears in the raw string.
        service = _make_service_with_args(
            f"--spec-type draft-mtp {draft_flag} $HOME/bin/models/d.gguf "
            '--chat-template-kwargs \'{"enable_thinking":true}',
            model_path="$HOME/bin/models/target.gguf",
        )
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 1500

    @pytest.mark.parametrize("preset_file", _GEMMA_MTP_PRESETS)
    def test_gemma_mtp_presets_regression(self, preset_file: str) -> None:
        loader = PresetLoader()
        preset = loader.load_file(_LLM_PRESETS_DIR / preset_file)
        service = loader.to_service(preset)
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0

    def test_short_md_flag_skips_overhead(self) -> None:
        # Folded multi-line YAML form: tokens separated by newlines.
        service = _make_service_with_args(
            "--parallel 1\n-md $HOME/bin/models/mtp-drafter-Q4_0.gguf\n"
            "-ngld -1\n--spec-type draft-mtp --spec-draft-n-max 2",
            model_path="$HOME/bin/models/target-UD-Q4_K_XL.gguf",
        )
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0

    def test_spec_type_other_than_draft_mtp_never_charged(self) -> None:
        # Guarded by MTP_FLAG_MARKER, not by draft detection: any --spec-type
        # other than draft-mtp (here draft-dspark) is never charged overhead.
        service = _make_service_with_args(
            "--parallel 1 --model-draft $HOME/bin/models/dspark-Q8_0.gguf "
            "--spec-type draft-dspark",
            model_path="$HOME/bin/models/target-UD-Q4_K_XL.gguf",
        )
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0

    def test_embedded_mtp_without_draft_file_charged(self) -> None:
        service = _make_service_with_args(
            "--parallel 1 --spec-type draft-mtp --spec-draft-n-max 2",
            model_path="$HOME/bin/models/target-UD-Q4_K_XL.gguf",
        )
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 1500

    # -- gpumod-q545.1: unit_vars.mtp_vram_included opt-in -------------------

    _EMBEDDED_MTP_ARGS = "--parallel 1 --spec-type draft-mtp --spec-draft-n-max 2"

    @staticmethod
    def _with_mtp_vram_included(extra_args: str, value: object) -> MagicMock:
        service = _make_service_with_args(extra_args, model_path=_TARGET)
        service.extra_config["unit_vars"]["mtp_vram_included"] = value
        return service

    def test_mtp_vram_included_true_skips_overhead(self) -> None:
        service = self._with_mtp_vram_included(self._EMBEDDED_MTP_ARGS, True)
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0

    def test_mtp_vram_included_false_still_charged(self) -> None:
        service = self._with_mtp_vram_included(self._EMBEDDED_MTP_ARGS, False)
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 1500

    @pytest.mark.parametrize("value", ["true", 1, "yes"])
    def test_mtp_vram_included_non_bool_ignored(self, value: object) -> None:
        # Strict `is True`: anything but a real bool True stays charged.
        service = self._with_mtp_vram_included(self._EMBEDDED_MTP_ARGS, value)
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 1500

    def test_mtp_vram_included_irrelevant_without_draft_mtp(self) -> None:
        service = self._with_mtp_vram_included("--parallel 1", True)
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0

    def test_mtp_vram_included_survives_preset_load(self, tmp_path: Path) -> None:
        # ExecStartPre reads the service from the DB, which is built from the
        # preset YAML: the YAML `true` must arrive as a Python bool True.
        preset_file = tmp_path / "embedded-mtp.yaml"
        preset_file.write_text(
            "id: embedded-mtp-test\n"
            "name: Embedded MTP test\n"
            "driver: llamacpp\n"
            "port: 7999\n"
            "vram_mb: 22000\n"
            "unit_vars:\n"
            "  model_path: $HOME/bin/models/target-UD-IQ4_XS-00001-of-00002.gguf\n"
            "  extra_args: --parallel 1 --spec-type draft-mtp --spec-draft-n-max 2\n"
            "  mtp_vram_included: true\n",
            encoding="utf-8",
        )
        loader = PresetLoader()
        service = loader.to_service(loader.load_file(preset_file))
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0


# ---------------------------------------------------------------------------
# gpumod-hs69.14: --spec-type draft-mtp detected on shell tokens
# ---------------------------------------------------------------------------

_TARGET = "$HOME/bin/models/target-UD-Q4_K_XL.gguf"


def _extra_args_from_yaml(yaml_text: str) -> str:
    """Parse ``extra_args`` exactly as a preset YAML would deliver it."""
    value = yaml.safe_load(yaml_text)["extra_args"]
    assert isinstance(value, str)
    return value


class TestVRAMCheckSpecTypeTokenDetection:
    """gpumod-hs69.14: MTP use is detected from shell tokens, so layouts that
    a raw ``"--spec-type draft-mtp"`` substring test misses are still charged.
    """

    @pytest.mark.parametrize(
        "yaml_text",
        [
            # Folded scalar whose continuation line is more-indented: YAML keeps
            # the newline, so the two tokens are split across lines.
            "extra_args: >-\n  --parallel 1\n  --spec-type\n    draft-mtp\n",
            # Literal block: every line break is kept.
            "extra_args: |-\n  --parallel 1\n  --spec-type\n  draft-mtp\n",
            # Double space between flag and value.
            'extra_args: "--parallel 1 --spec-type  draft-mtp"\n',
            # --flag=value form.
            'extra_args: "--parallel 1 --spec-type=draft-mtp"\n',
        ],
        ids=["folded-more-indented", "literal-block", "double-space", "equals-form"],
    )
    def test_split_or_reformatted_spec_type_charged(self, yaml_text: str) -> None:
        service = _make_service_with_args(_extra_args_from_yaml(yaml_text), model_path=_TARGET)
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 1500

    def test_marker_inside_quoted_value_not_charged(self) -> None:
        # The marker text appears only inside another flag's quoted value; it
        # is not a --spec-type flag, so no MTP accounting.
        service = _make_service_with_args(
            "--parallel 1 --system-prompt-note 'see --spec-type draft-mtp docs'",
            model_path=_TARGET,
        )
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0

    def test_unparseable_args_with_marker_still_charged(self) -> None:
        # ValueError fallback stays conservative: raw marker present -> charged.
        service = _make_service_with_args(
            '--spec-type draft-mtp --chat-template-kwargs \'{"enable_thinking":true}',
            model_path=_TARGET,
        )
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 1500

    def test_folded_split_with_draft_file_not_charged(self) -> None:
        # A declared draft file still wins after token-based MTP detection.
        yaml_text = (
            "extra_args: |-\n  -md $HOME/bin/models/mtp-drafter.gguf\n  --spec-type\n  draft-mtp\n"
        )
        service = _make_service_with_args(_extra_args_from_yaml(yaml_text), model_path=_TARGET)
        assert VRAMCheck(mtp_overhead_mb=1500)._compute_mtp_overhead(service) == 0


# ---------------------------------------------------------------------------
# gpumod-ja0m: Profile-aware KV cache estimation helpers
# ---------------------------------------------------------------------------


def _make_kv_profile(
    *,
    num_sliding_layers: int = 0,
    num_global_layers: int = 0,
    num_shared_sliding_layers: int = 0,
    num_shared_global_layers: int = 0,
    sliding_window: int | None = None,
    triattn_budget: int | None = None,
    per_tok_bytes_local: int = 0,
    per_tok_bytes_global: int = 0,
    base_overhead_mb: float = 0.0,
) -> MagicMock:
    """Create a mock KVCacheProfile with the locked contract fields."""
    profile = MagicMock()
    profile.num_sliding_layers = num_sliding_layers
    profile.num_global_layers = num_global_layers
    profile.num_shared_sliding_layers = num_shared_sliding_layers
    profile.num_shared_global_layers = num_shared_global_layers
    profile.sliding_window = sliding_window
    profile.triattn_budget = triattn_budget
    profile.per_tok_bytes_local = per_tok_bytes_local
    profile.per_tok_bytes_global = per_tok_bytes_global
    profile.base_overhead_mb = base_overhead_mb
    return profile


# Gemma 3 27B reference profile (from cf8 research doc, verified 2026-05-24):
# 52 sliding + 10 global layers, sliding_window=1024, no shared layers
# per_tok_bytes = kv_factor * num_kv_heads * head_dim * bytes_per_elem
#               = 2 * 16 * 128 * 2 = 8192
_GEMMA3_27B_PROFILE = dict(
    num_sliding_layers=52,
    num_global_layers=10,
    num_shared_sliding_layers=0,
    num_shared_global_layers=0,
    sliding_window=1024,
    triattn_budget=None,
    per_tok_bytes_local=8192,
    per_tok_bytes_global=8192,
    base_overhead_mb=0.0,
)


# ---------------------------------------------------------------------------
# gpumod-ja0m: estimate_kv_mb unit tests
# ---------------------------------------------------------------------------


class TestEstimateKvMb:
    """Tests for the estimate_kv_mb compound formula (gpumod-ja0m)."""

    def test_dense_all_global_linear_scaling(self) -> None:
        """Dense model (all global layers) scales linearly with context."""
        # Qwen3 32B: 64 global layers, per_tok = 2*8*128*2 = 4096
        profile = _make_kv_profile(
            num_global_layers=64,
            per_tok_bytes_global=4096,
        )
        result_8k = estimate_kv_mb(profile, 8000)
        result_16k = estimate_kv_mb(profile, 16000)
        # Doubling context doubles KV for purely global models
        assert abs(result_16k - 2 * result_8k) < 0.1

    def test_hybrid_sliding_layers_capped_at_window(self) -> None:
        """Sliding layers are capped at sliding_window tokens."""
        profile = _make_kv_profile(**_GEMMA3_27B_PROFILE)

        at_8k = estimate_kv_mb(profile, 8192)
        at_4k = estimate_kv_mb(profile, 4096)

        # At ctx=8192: sliding=52*1024*8192 + global=10*8192*8192
        #   = 436207616 + 671088640 = 1107296256 B = 1056.0 MB
        assert abs(at_8k - 1056.0) < 0.1

        # At ctx=4096: sliding=52*1024*8192 + global=10*4096*8192
        #   = 436207616 + 335544320 = 771751936 B = 736.0 MB
        assert abs(at_4k - 736.0) < 0.1

        # Savings from halving: 320 MB (~30%), NOT 528 MB (50%)
        savings_pct = (at_8k - at_4k) / at_8k * 100
        assert savings_pct < 40  # Well below 50%

    def test_shared_layers_reduce_kv(self) -> None:
        """Shared layers are excluded from KV total."""
        # 20 sliding, 5 shared sliding → 15 unique sliding
        # 10 global, 2 shared global → 8 unique global
        profile = _make_kv_profile(
            num_sliding_layers=20,
            num_global_layers=10,
            num_shared_sliding_layers=5,
            num_shared_global_layers=2,
            sliding_window=512,
            per_tok_bytes_local=4096,
            per_tok_bytes_global=4096,
        )
        at_8k = estimate_kv_mb(profile, 8192)

        # unique_sliding=15, sliding_tok=512
        # unique_global=8, global_tok=8192
        # bytes = 15*512*4096 + 8*8192*4096 = 31457280 + 268435456 = 299892736
        expected = 299892736 / (1024 * 1024)  # ~286.0 MB
        assert abs(at_8k - expected) < 0.1

    def test_triattn_budget_caps_global_layers(self) -> None:
        """TriAttention budget caps global-layer context."""
        profile = _make_kv_profile(
            num_sliding_layers=20,
            num_global_layers=10,
            sliding_window=512,
            triattn_budget=4096,
            per_tok_bytes_local=4096,
            per_tok_bytes_global=4096,
        )
        at_8k = estimate_kv_mb(profile, 8192)
        at_4k = estimate_kv_mb(profile, 4096)

        # Both are capped: sliding at 512, global at 4096
        # Halving context from 8192→4096 saves nothing
        assert abs(at_8k - at_4k) < 0.1

    def test_base_overhead_added(self) -> None:
        """base_overhead_mb is added to the computed total."""
        profile = _make_kv_profile(
            num_global_layers=10,
            per_tok_bytes_global=4096,
            base_overhead_mb=50.0,
        )
        result = estimate_kv_mb(profile, 1000)
        # bytes = 10 * 1000 * 4096 = 40960000 → ~39.06 MB + 50.0 overhead
        expected = 40960000 / (1024 * 1024) + 50.0
        assert abs(result - expected) < 0.1

    def test_gemma3_27b_reference_values(self) -> None:
        """Verified against cf8 PoC output for Gemma 3 27B at ctx=8000."""
        profile = _make_kv_profile(**_GEMMA3_27B_PROFILE)

        # PoC reference: Gemma 3 27B at ctx=8000 → compound = 1041.0 MB
        at_8k = estimate_kv_mb(profile, 8000)
        assert abs(at_8k - 1041.0) < 1.0


# ---------------------------------------------------------------------------
# gpumod-ja0m: Profile-aware _generate_suggestions tests
# ---------------------------------------------------------------------------


class TestGenerateSuggestionsProfileAware:
    """Tests for profile-aware ctx-reduction in _generate_suggestions."""

    async def test_dense_no_profile_existing_heuristic(self, mock_vram_tracker: MagicMock) -> None:
        """Dense model (no profile) uses existing scalar heuristic unchanged."""
        service = MagicMock()
        service.id = "dense-model"
        service.driver = "llamacpp"
        service.vram_mb = 26000
        service.model_id = "test/dense"
        service.kv_cache_profile = None
        service.extra_config = {
            "unit_vars": {
                "n_gpu_layers": 0,
                "ctx_size": 32768,
            }
        }

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is False
        suggestions = check.get_suggestions()
        assert suggestions is not None

        # With 0 layers, for_llamacpp falls through to context heuristic:
        # overage = 26000 - 23500 = 2500, kv_savings = 2500 // 2 = 1250
        ctx_suggestions = [s for s in suggestions if s.suggested_ctx_size is not None]
        assert len(ctx_suggestions) == 1
        assert ctx_suggestions[0].suggested_ctx_size == 16384  # 32768 // 2
        assert ctx_suggestions[0].estimated_vram_mb == 26000 - 1250

    async def test_gemma3_27b_profile_sufficient_savings(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        """Gemma 3 27B with profile: savings sufficient to cover overage."""
        profile = _make_kv_profile(**_GEMMA3_27B_PROFILE)

        # Overage must be <= 320 MB (savings from halving ctx 8192→4096)
        # vram_mb=23700 → overage = 23700 - 23500 = 200 < 320
        service = MagicMock()
        service.id = "gemma3-27b"
        service.driver = "llamacpp"
        service.vram_mb = 23700
        service.model_id = "google/gemma-3-27b"
        service.kv_cache_profile = profile
        service.extra_config = {
            "unit_vars": {
                "n_gpu_layers": 0,
                "ctx_size": 8192,
            }
        }

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is False
        suggestions = check.get_suggestions()
        assert suggestions is not None

        # Should suggest ctx reduction with ACCURATE savings (~320 MB)
        ctx_suggestions = [s for s in suggestions if s.suggested_ctx_size is not None]
        assert len(ctx_suggestions) == 1
        assert ctx_suggestions[0].suggested_ctx_size == 4096
        assert "320" in ctx_suggestions[0].message  # Accurate, not heuristic

    async def test_gemma3_27b_profile_bounded_case(self, mock_vram_tracker: MagicMock) -> None:
        """Gemma 3 27B above sliding_window: savings < overage → bounded msg."""
        profile = _make_kv_profile(**_GEMMA3_27B_PROFILE)

        # Overage = 26000 - 23500 = 2500 >> 320 (savings from halving)
        service = MagicMock()
        service.id = "gemma3-27b-tight"
        service.driver = "llamacpp"
        service.vram_mb = 26000
        service.model_id = "google/gemma-3-27b"
        service.kv_cache_profile = profile
        service.extra_config = {
            "unit_vars": {
                "n_gpu_layers": 0,
                "ctx_size": 8192,
            }
        }

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is False
        suggestions = check.get_suggestions()
        assert suggestions is not None

        # Should surface bounded-case alternative referencing sliding_window
        all_messages = " ".join(s.message for s in suggestions)
        assert "sliding_window=1024" in all_messages
        assert "smaller quantization" in all_messages.lower()

    async def test_triattn_budget_fully_bounded(self, mock_vram_tracker: MagicMock) -> None:
        """TriAttention budget + sliding window: halving ctx saves nothing."""
        profile = _make_kv_profile(
            num_sliding_layers=20,
            num_global_layers=10,
            sliding_window=512,
            triattn_budget=4096,
            per_tok_bytes_local=4096,
            per_tok_bytes_global=4096,
        )

        service = MagicMock()
        service.id = "triattn-model"
        service.driver = "llamacpp"
        service.vram_mb = 25000
        service.model_id = "test/triattn"
        service.kv_cache_profile = profile
        service.extra_config = {
            "unit_vars": {
                "n_gpu_layers": 0,
                "ctx_size": 8192,
            }
        }

        check = VRAMCheck(vram_tracker=mock_vram_tracker)
        result = await check.check(service)

        assert result.passed is False
        suggestions = check.get_suggestions()
        assert suggestions is not None

        # Savings = 0 (both types fully bounded) → alternative message
        all_messages = " ".join(s.message for s in suggestions)
        assert "smaller quantization" in all_messages.lower()
        # Should NOT suggest reducing ctx_size since it saves nothing
        ctx_suggestions = [s for s in suggestions if s.suggested_ctx_size is not None]
        assert len(ctx_suggestions) == 0


def _make_mtp_service_with_override(vram_mb: int, override: object) -> MagicMock:
    """MTP service carrying an explicit ``unit_vars.mtp_overhead_mb``."""
    service = _make_mtp_service(vram_mb=vram_mb)
    service.extra_config["unit_vars"]["mtp_overhead_mb"] = override
    return service


class TestVRAMCheckMTPOverheadPerService:
    """gpumod-aqap: the flat 1500 MB MTP figure over-counts small drafters.

    The constant is one heuristic ("draft head + draft KV ~= 1.5 GB") applied to
    every MTP service, but real drafters vary: llama.cpp reports 992.72 MiB for
    qwen38-27b-iq3xxs's ``mtp-Qwen3.8-27B-Q4_0.gguf``. On a 16 GB card that 507 MB
    of phantom overhead is the difference between a start preflight allows and one
    it refuses — and the only workaround was zeroing the safety margin, i.e.
    removing a real cushion to compensate for an inflated constant. So the
    overhead must be overridable PER SERVICE, next to the other driver knobs.
    """

    async def test_per_service_override_beats_constructor_default(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        # 22000 + 1500 + 512 = 24012 > 23500 free -> the default refuses.
        # 22000 +  993 + 512 = 23505 ... still over; use 900 to land under.
        service = _make_mtp_service_with_override(vram_mb=22000, override=900)
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        # 22000 + 900 + 512 = 23412 <= 23500 -> passes only if the override won
        assert result.passed is True
        assert "900 MB MTP overhead" in result.message

    async def test_per_service_override_can_be_stricter_than_default(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        # The override must work in BOTH directions, not just downward.
        service = _make_mtp_service_with_override(vram_mb=20000, override=3500)
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        # 20000 + 3500 + 512 = 24012 > 23500 -> refuses despite a lenient default
        assert result.passed is False

    async def test_absent_override_falls_back_to_constructor_value(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        service = _make_mtp_service(vram_mb=20000)
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        assert result.passed is True
        assert "1500 MB MTP overhead" in result.message

    async def test_override_zero_disables_overhead_for_this_service_only(
        self, mock_vram_tracker: MagicMock
    ) -> None:
        service = _make_mtp_service_with_override(vram_mb=22000, override=0)
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        # 22000 + 0 + 512 = 22512 <= 23500
        assert result.passed is True
        assert "mtp" not in result.message.lower()

    @pytest.mark.parametrize("bad", ["1200", 12.5, None, True, -300, [1200]])
    async def test_invalid_override_falls_back_to_default_never_crashes(
        self, mock_vram_tracker: MagicMock, bad: object
    ) -> None:
        """A malformed preset must not silently weaken (or crash) the check.

        ``unit_vars`` is a free-form ``dict[str, Any]``, so a typo'd override is a
        string/float/None rather than an int. Falling back to the constructor value
        is the safe reading: it can only ever be as strict as today's behaviour.
        Note ``True`` is included deliberately — ``isinstance(True, int)`` is True
        in Python, and accepting it would mean a 1 MB overhead.
        """
        service = _make_mtp_service_with_override(vram_mb=20000, override=bad)
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(service)

        assert result.passed is True
        assert "1500 MB MTP overhead" in result.message

    async def test_override_ignored_when_service_is_not_mtp(
        self, mock_service: MagicMock, mock_vram_tracker: MagicMock
    ) -> None:
        """The override tunes the overhead; it must not CREATE one."""
        mock_service.extra_config["unit_vars"]["mtp_overhead_mb"] = 2000
        check = VRAMCheck(vram_tracker=mock_vram_tracker, mtp_overhead_mb=1500)
        result = await check.check(mock_service)

        assert result.passed is True
        assert "mtp" not in result.message.lower()


class TestVramCheckSkipsIgpuServices:
    """iGPU/Vulkan sidecars are not charged against discrete VRAM (gpumod-bf7g)."""

    async def test_vulkan_backend_service_skips_discrete_vram(self) -> None:
        from gpumod.models import DriverType, Service

        service = Service(
            id="bge-reranker-igpu",
            name="rerank sidecar",
            driver=DriverType.LLAMACPP,
            port=8211,
            vram_mb=1400,
            extra_config={"unit_vars": {"backend": "vulkan"}},
        )
        tracker = MagicMock()
        tracker.get_usage = AsyncMock(
            return_value=MagicMock(free_mb=100, total_mb=24564, used_mb=24464)
        )

        result = await VRAMCheck(vram_tracker=tracker).check(service)

        assert result.passed is True
        assert "iGPU" in result.message
        tracker.get_usage.assert_not_awaited()
