"""Tests for Qwen3.5 sampler configuration.

Validates that preset values match Qwen official recommendations from:
https://huggingface.co/Qwen/Qwen3.5-35B-A3B
"""

from __future__ import annotations

import pytest

from gpumod.benchmarks.coding.sampler_config import (
    GEMMA_CODING,
    INKLING_CODING,
    NON_THINKING,
    ORNITH_CODING,
    QWEN4_THINKING,
    THINKING_CODING,
    SamplerConfig,
    get_config,
)


class TestSamplerConfigValues:
    """Test that config values match Qwen recommendations."""

    def test_thinking_coding_temperature(self) -> None:
        assert THINKING_CODING.temperature == 0.6

    def test_thinking_coding_top_p(self) -> None:
        assert THINKING_CODING.top_p == 0.95

    def test_thinking_coding_top_k(self) -> None:
        assert THINKING_CODING.top_k == 20

    def test_thinking_coding_min_p(self) -> None:
        assert THINKING_CODING.min_p == 0.0

    def test_thinking_coding_presence_penalty(self) -> None:
        assert THINKING_CODING.presence_penalty == 0.0

    def test_thinking_coding_repetition_penalty(self) -> None:
        assert THINKING_CODING.repetition_penalty == 1.0

    def test_non_thinking_temperature(self) -> None:
        assert NON_THINKING.temperature == 0.7

    def test_non_thinking_top_p(self) -> None:
        assert NON_THINKING.top_p == 0.8

    def test_non_thinking_top_k(self) -> None:
        assert NON_THINKING.top_k == 20

    def test_non_thinking_min_p(self) -> None:
        assert NON_THINKING.min_p == 0.0

    def test_non_thinking_presence_penalty(self) -> None:
        assert NON_THINKING.presence_penalty == 1.5

    def test_non_thinking_repetition_penalty(self) -> None:
        assert NON_THINKING.repetition_penalty == 1.0

    # gpumod-h6gs: GEMMA_CODING matches Google's Gemma 4 recommendation
    # (https://huggingface.co/google/gemma-4-12B-it). The same sampler is
    # recommended for instruction-following, coding, and reasoning — unlike
    # Qwen, which differentiates between thinking-coding and non-thinking.
    def test_gemma_coding_temperature(self) -> None:
        assert GEMMA_CODING.temperature == 1.0

    def test_gemma_coding_top_p(self) -> None:
        assert GEMMA_CODING.top_p == 0.95

    def test_gemma_coding_top_k(self) -> None:
        assert GEMMA_CODING.top_k == 64

    def test_gemma_coding_min_p(self) -> None:
        assert GEMMA_CODING.min_p == 0.0

    def test_gemma_coding_presence_penalty(self) -> None:
        assert GEMMA_CODING.presence_penalty == 0.0

    def test_gemma_coding_repetition_penalty(self) -> None:
        # gpumod-eods: 1.05 (not the Google default 1.0) to break degeneration
        # loops at temp=1.0 — see iter_06 in gpumod-h6gs run 2 where the model
        # got stuck repeating "If __ename__ import requests" until the response
        # budget was exhausted. 1.05 is the lowest value that breaks the loop
        # without measurably suppressing legitimate code repetition.
        assert GEMMA_CODING.repetition_penalty == 1.05

    # gpumod-y2l8: ORNITH_CODING is the Ornith-1.0 card sampler (temp 0.6 /
    # top_p 0.95 / top_k 20, == THINKING_CODING) PLUS repetition_penalty 1.05.
    # The card omits a repetition penalty, but a 9B run looped on iter 2 L1
    # (15K+ tokens for a ~250-token task, grinding to the max_tokens cap), the
    # same degeneration failure GEMMA_CODING's 1.05 fixes. 1.05 also restores
    # parity with the reused gemma baseline (which is loop-protected at 1.05).
    def test_ornith_coding_temperature(self) -> None:
        assert ORNITH_CODING.temperature == 0.6

    def test_ornith_coding_top_p(self) -> None:
        assert ORNITH_CODING.top_p == 0.95

    def test_ornith_coding_top_k(self) -> None:
        assert ORNITH_CODING.top_k == 20

    def test_ornith_coding_min_p(self) -> None:
        assert ORNITH_CODING.min_p == 0.0

    def test_ornith_coding_presence_penalty(self) -> None:
        assert ORNITH_CODING.presence_penalty == 0.0

    def test_ornith_coding_repetition_penalty(self) -> None:
        assert ORNITH_CODING.repetition_penalty == 1.05


class TestSamplerConfigModel:
    """Test SamplerConfig dataclass behavior."""

    def test_config_is_frozen(self) -> None:
        """Config should be immutable."""
        with pytest.raises(AttributeError):
            THINKING_CODING.temperature = 0.9  # type: ignore[misc]

    def test_config_to_dict(self) -> None:
        """Config should convert to dict for API calls."""
        d = THINKING_CODING.to_dict()
        assert d["temperature"] == 0.6
        assert d["top_p"] == 0.95
        assert d["top_k"] == 20

    def test_config_to_dict_excludes_defaults(self) -> None:
        """to_dict with exclude_defaults skips repetition_penalty=1.0."""
        d = THINKING_CODING.to_dict(exclude_defaults=True)
        assert "repetition_penalty" not in d


class TestGetConfig:
    """Test get_config factory function."""

    def test_get_thinking_coding(self) -> None:
        config = get_config("thinking_coding")
        assert config == THINKING_CODING

    def test_get_non_thinking(self) -> None:
        config = get_config("non_thinking")
        assert config == NON_THINKING

    def test_get_gemma_coding(self) -> None:
        config = get_config("gemma_coding")
        assert config == GEMMA_CODING

    def test_get_ornith_coding(self) -> None:
        config = get_config("ornith_coding")
        assert config == ORNITH_CODING

    def test_get_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown config"):
            get_config("invalid")


class TestInklingCoding:
    """gpumod-hs69.7: Inkling-2-Mini / Caveling-2-Mini official recipe
    (--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0; top_k=0 disables top-k
    in llama.cpp). No repetition or presence penalty in the recipe.
    """

    def test_inkling_coding_matches_official_recipe(self) -> None:
        assert SamplerConfig(1.0, 1.0, 0, 0.0, 0.0, 1.0) == INKLING_CODING

    def test_configs_registry_has_new_keys(self) -> None:
        assert get_config("inkling_coding") == INKLING_CODING


class TestQwen4Thinking:
    """gpumod-q545.3: Qwen4-35B-A3B thinking recipe from https://unsloth.ai/docs/models/qwen4
    (--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0, no penalties). The non-thinking
    recipe (0.7 / 0.8 / 20 / 0.0, presence 1.5) is NON_THINKING unchanged.
    """

    def test_qwen4_thinking_matches_official_recipe(self) -> None:
        assert SamplerConfig(1.0, 0.95, 20, 0.0, 0.0, 1.0) == QWEN4_THINKING

    def test_configs_registry_has_qwen4_thinking(self) -> None:
        assert get_config("qwen4_thinking") == QWEN4_THINKING

    def test_qwen4_nothink_recipe_is_non_thinking(self) -> None:
        assert SamplerConfig(0.7, 0.8, 20, 0.0, 1.5, 1.0) == NON_THINKING
