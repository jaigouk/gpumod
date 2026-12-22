"""Sampler configuration presets for chat-completion models.

Originally built for Qwen 3.5 (THINKING_CODING / NON_THINKING per
https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and extended for Gemma 4
(GEMMA_CODING per https://huggingface.co/google/gemma-4-12B-it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SamplerConfig:
    """Immutable sampler configuration for LLM generation."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float = 1.0

    def to_dict(self, *, exclude_defaults: bool = False) -> dict[str, Any]:
        """Convert to dict for API calls.

        Args:
            exclude_defaults: If True, omit repetition_penalty when 1.0
        """
        d: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
        }
        if not (exclude_defaults and self.repetition_penalty == 1.0):
            d["repetition_penalty"] = self.repetition_penalty
        return d


# Qwen-recommended settings for thinking mode with precise coding tasks
THINKING_CODING = SamplerConfig(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# Qwen-recommended settings for non-thinking (instruct) mode
NON_THINKING = SamplerConfig(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    min_p=0.0,
    presence_penalty=1.5,
    repetition_penalty=1.0,
)

# Google-recommended settings for Gemma 4 (all use cases, including coding).
# Per the google/gemma-4-12B-it model card the same sampler is recommended
# for instruction-following, coding, and reasoning. Differs from Qwen's
# THINKING_CODING (temp 0.6, top_k 20) — Gemma's thinking-mode is tuned for
# broader exploration during CoT and converges in the final answer.
#
# gpumod-eods: repetition_penalty=1.05 (NOT Google's default 1.0) — breaks
# degeneration loops at temp=1.0 without measurably suppressing legitimate
# code repetition. Observed in gpumod-h6gs run 2 iter_06 where the 12B Q8
# repeated "If __ename__ import requests" 6+ times until token budget was
# exhausted. 1.05 is the lowest non-trivial value; standard llama.cpp
# guidance for catching runaway repetition without quality cost.
GEMMA_CODING = SamplerConfig(
    temperature=1.0,
    top_p=0.95,
    top_k=64,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.05,
)

# VibeThinker-3B settings (gpumod-msy8). Per the WeiboAI/VibeThinker-3B card +
# technical report the recommended sampler is temp 1.0 / top_p 0.95 / top_k -1
# (top-k disabled). We keep top_k=20 (the project coding default) rather than
# disabling it — bounding the candidate set guards against the degeneration
# loops a temp=1.0 reasoning model can fall into during very long generations.
# The divergence from the card's top_k=-1 is flagged in the bench README.
# repetition_penalty stays at 1.0 (card recommends nothing else); if a run shows
# the GEMMA_CODING-style runaway-repetition failure, bump to 1.05 and re-run.
VIBETHINKER_CODING = SamplerConfig(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# Ornith-1.0 settings (gpumod-y2l8). The deepreinforce-ai/Ornith-1.0 cards
# recommend temp 0.6 / top_p 0.95 / top_k 20 (identical to THINKING_CODING) and
# do NOT specify a repetition penalty. We add repetition_penalty=1.05 because the
# 9B Q8 arm fell into a degeneration loop on the coding suite (iter 2 L1 generated
# 15K+ tokens for a ~250-token task, grinding to the max_tokens cap at ~88 t/s) —
# the same runaway-repetition failure GEMMA_CODING's 1.05 was added to break
# (gpumod-eods). 1.05 is the lowest value that breaks the loop without measurably
# suppressing legitimate code repetition. It also restores parity with the reused
# gemma baseline (gemma4-26b-a4b-qat-mtp-q4, GEMMA_CODING, already loop-protected
# at 1.05), so the Ornith-vs-gemma comparison is apples-to-apples on this axis.
ORNITH_CODING = SamplerConfig(
    temperature=0.6,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.05,
)

# Laguna S 2.1 settings (gpumod-3kf7). poolside/Laguna-S-2.1 generation_config.json:
# temp 1.0 / top_p 1.0 / top_k 20 / min_p 0.0 (their published bench used exactly
# these with thinking enabled). repetition_penalty=1.05 is NOT from the card — it
# follows the house precedent for temp-1.0 reasoning models (GEMMA_CODING/gpumod-eods,
# ORNITH_CODING/gpumod-y2l8): breaks degeneration loops in long 32K-budget generations
# and keeps parity with the reused gemma4-26b-a4b-qat-q4 baseline (also 1.05), so the
# comparison is apples-to-apples on this axis.
LAGUNA_CODING = SamplerConfig(
    temperature=1.0,
    top_p=1.0,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.05,
)

# Inkling-2-Mini / Caveling-2-Mini settings (gpumod-hs69.7). Source: the official
# recipe in unsloth/Inkling-2-Mini-GGUF Mainline_Support/README.md — "Recommended
# sampling is temperature 1.0 with no truncation (top-p 1.0, top-k off, min-p 0)",
# i.e. --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 (top_k=0 DISABLES top-k in
# llama.cpp). thinkingmachines/Inkling-2-Mini generation_config.json also sets
# temperature 1.0, and the Caveling-2-Mini card evaluated with the same sampler.
# The recipe sets no repetition or presence penalty, so both stay neutral; if a
# run shows runaway repetition, follow the GEMMA_CODING precedent (1.05).
INKLING_CODING = SamplerConfig(
    temperature=1.0,
    top_p=1.0,
    top_k=0,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# Qwen4-35B-A3B thinking recipe (gpumod-q545.3), https://unsloth.ai/docs/models/qwen4:
# --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0, no penalties. The non-thinking
# recipe (0.7 / 0.8 / 20 / 0.0, presence 1.5) is NON_THINKING unchanged.
QWEN4_THINKING = SamplerConfig(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# pi-adapted adapter sampling (gpumod-ru5q). Source: the harness-hub/
# Qwen3.8-27B-pi-adapted card — training AND evaluation used temp 0.8 / top-p 1.0
# ("the training sampling"), with no top-k, min-p or penalties mentioned. top_k=0
# DISABLES top-k in llama.cpp (same convention as INKLING_CODING). The production
# pi arm keeps NON_THINKING; this config exists for the S1 pi-sampler08 arm only.
PI_TRAINING = SamplerConfig(
    temperature=0.8,
    top_p=1.0,
    top_k=0,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# Muse-Glimmer-1.5 settings (gpumod-9gci). Meta's published defaults
# (meta-models/Muse-Glimmer-1.5-30B generation_config.json): temp 1.0 /
# top_p 0.95 / top_k 64, no penalties. Same as GEMMA_CODING except
# repetition_penalty stays at the card's 1.0 (no house 1.05 runaway-guard —
# the card value is kept and flagged in the bench README; if a run shows the
# GEMMA_CODING-style runaway-repetition failure, bump to 1.05 and re-run per
# the VIBETHINKER/ORNITH precedent).
MUSE_CODING = SamplerConfig(
    temperature=1.0,
    top_p=0.95,
    top_k=64,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# (PatriotOSS Cascade-3 30B-A3B model card): the card's recommended sampling —
# temp 1.0 / top_p 0.95 / top_k 0 / min_p 0, no penalties. top_k=0 DISABLES
# top-k in llama.cpp (same convention as NON_THINKING above).
NEMOTRON_CASCADE = SamplerConfig(
    temperature=1.0,
    top_p=0.95,
    top_k=0,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# SmolSwarm-9B settings (gpumod-38l2.1). The model card's serving recipe:
# temp 1.0 / top_p 1.0 / top_k 40 / min_p 0.0, no penalties. Thinking is OFF
# server-side (`--reasoning off`), not a sampler field — the model was trained
# and evaluated with thinking disabled.
SMOLSWARM_CODING = SamplerConfig(
    temperature=1.0,
    top_p=1.0,
    top_k=40,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)

# Registry of available configs
_CONFIGS: dict[str, SamplerConfig] = {
    "nemotron_cascade": NEMOTRON_CASCADE,
    "thinking_coding": THINKING_CODING,
    "non_thinking": NON_THINKING,
    "gemma_coding": GEMMA_CODING,
    "vibethinker_coding": VIBETHINKER_CODING,
    "ornith_coding": ORNITH_CODING,
    "laguna_coding": LAGUNA_CODING,
    "inkling_coding": INKLING_CODING,
    "qwen4_thinking": QWEN4_THINKING,
    "pi_training": PI_TRAINING,
    "muse_default": MUSE_CODING,
    "smolswarm_coding": SMOLSWARM_CODING,
}


def config_names() -> list[str]:
    """Sorted names accepted by :func:`get_config` (e.g. for CLI ``choices``)."""
    return sorted(_CONFIGS)


def get_config(name: str) -> SamplerConfig:
    """Get a sampler config by name.

    Args:
        name: Config name ("thinking_coding" or "non_thinking")

    Returns:
        The corresponding SamplerConfig

    Raises:
        ValueError: If name is not recognized
    """
    if name not in _CONFIGS:
        valid = ", ".join(_CONFIGS.keys())
        msg = f"Unknown config: {name}. Valid options: {valid}"
        raise ValueError(msg)
    return _CONFIGS[name]
