"""Adapter-based benchmark model registry (gpumod-nor9).

A KNOWN-architecture benchmark model is ONE data entry in ``REGISTRY`` — no
runner edit, no duplicate CLI ``choices`` list. The runner derives its
``--model`` choices from ``sorted(REGISTRY)`` and selects a model by id.

Each entry is a frozen ``ModelSpec`` carrying the model's identity plus its
sampler and (optionally) a ``ResponseNormalizer`` for non-default response
handling. ``normalizer=None`` means "use the suite default" — every model
migrated from the original ``MODELS`` dict keeps ``None`` so behavior is
identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpumod.benchmarks.coding.sampler_config import (
    GEMMA_CODING,
    INKLING_CODING,
    LAGUNA_CODING,
    MUSE_CODING,
    NEMOTRON_CASCADE,
    NON_THINKING,
    ORNITH_CODING,
    PI_TRAINING,
    QWEN4_THINKING,
    SMOLSWARM_CODING,
    THINKING_CODING,
    VIBETHINKER_CODING,
    SamplerConfig,
)

if TYPE_CHECKING:
    from gpumod.benchmarks.normalizers import ResponseNormalizer


@dataclass(frozen=True)
class ModelSpec:
    """Immutable benchmark model definition.

    ``SamplerConfig`` is frozen (hashable) so ``sampler=THINKING_CODING`` is a
    valid direct default — no ``field(default_factory=...)`` needed.
    """

    id: str
    name: str
    architecture: str
    repo: str
    quant: str
    file: str
    port: int
    service_id: str
    # gpumod-h6gs: per-model sampler. Defaults to Qwen's THINKING_CODING so
    # existing entries behave unchanged. Gemma 4 overrides with GEMMA_CODING
    # (temp=1.0, top_p=0.95, top_k=64) per Google's model card recommendation.
    sampler: SamplerConfig = THINKING_CODING
    # None -> suite default (CodeAnswerNormalizer for the coding suite). A NEW
    # architecture gets its own normalizer here without touching the runner.
    normalizer: ResponseNormalizer | None = None
    max_tokens: int = 32768


# gpumod-bqt2: the model id the Strata engine serves on /v1/models (hand smoke,
# 2026-12-06). Any runner that sends a `model` field to a Strata arm (AW --model)
# uses this, not the registry id.
STRATA_SERVED_MODEL_ID = "qwen4-35b-a3b-balanced"


REGISTRY: dict[str, ModelSpec] = {
    "qwen36-27b": ModelSpec(
        id="qwen36-27b",
        name="Qwen3.6-27B",
        architecture="dense-27B",
        repo="unsloth/Qwen3.6-27B-GGUF",
        quant="Q4_K_M",
        file="Qwen3.6-27B-Q4_K_M.gguf",
        port=7100,
        service_id="qwen36-27b-q4",
    ),
    "qwen36-35b-a3b": ModelSpec(
        id="qwen36-35b-a3b",
        name="Qwen3.6-35B-A3B",
        architecture="moe-35B-A3B",
        repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        quant="UD-Q4_K_S",
        file="Qwen3.6-35B-A3B-UD-Q4_K_S.gguf",
        port=7101,
        service_id="qwen36-35b-a3b-q4",
    ),
    "qwen36-35b-a3b-iq4xs": ModelSpec(
        id="qwen36-35b-a3b-iq4xs",
        name="Qwen3.6-35B-A3B",
        architecture="moe-35B-A3B",
        repo="unsloth/Qwen3.6-35B-A3B-GGUF",
        quant="UD-IQ4_XS",
        file="Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
        port=7099,
        service_id="qwen36-35b-a3b-iq4xs",
    ),
    "qwen36-27b-mtp-q4": ModelSpec(
        id="qwen36-27b-mtp-q4",
        name="Qwen3.6-27B MTP",
        architecture="dense-27B+mtp",
        repo="unsloth/Qwen3.6-27B-MTP-GGUF",
        quant="UD-Q4_K_XL",
        file="Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf",
        port=7102,
        service_id="qwen36-27b-mtp-q4",
    ),
    "qwen36-35b-a3b-mtp-iq4xs": ModelSpec(
        id="qwen36-35b-a3b-mtp-iq4xs",
        name="Qwen3.6-35B-A3B MTP",
        architecture="moe-35B-A3B+mtp",
        repo="unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
        quant="UD-IQ4_XS",
        file="Qwen3.6-35B-A3B-MTP-UD-IQ4_XS.gguf",
        port=7103,
        service_id="qwen36-35b-a3b-mtp-iq4xs",
    ),
    "qwen36-35b-a3b-mtp-iq4xs-preserve": ModelSpec(
        id="qwen36-35b-a3b-mtp-iq4xs-preserve",
        name="Qwen3.6-35B-A3B MTP (preserve_thinking)",
        architecture="moe-35B-A3B+mtp",
        repo="unsloth/Qwen3.6-35B-A3B-MTP-GGUF",
        quant="UD-IQ4_XS",
        file="Qwen3.6-35B-A3B-MTP-UD-IQ4_XS.gguf",
        port=7104,
        service_id="qwen36-35b-a3b-mtp-iq4xs-preserve",
    ),
    "qwen35-35b-a3b-heretic-mtp-q3kl-preserve": ModelSpec(
        id="qwen35-35b-a3b-heretic-mtp-q3kl-preserve",
        name="Qwen3.5-35B-A3B heretic MTP (preserve_thinking)",
        architecture="moe-35B-A3B+mtp",
        repo="llmfan46/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GGUF",
        quant="Q3_K_L",
        file="Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-Q3_K_L.gguf",
        port=7105,
        service_id="qwen35-35b-a3b-heretic-mtp-q3kl-preserve",
    ),
    "gemma4-e4b": ModelSpec(
        id="gemma4-e4b",
        name="Gemma 4 E4B",
        architecture="dense-E4B",
        repo="unsloth/gemma-4-E4B-it-GGUF",
        quant="BF16",
        file="gemma-4-E4B-it-BF16.gguf",
        port=7098,
        service_id="gemma4-e4b-bf16",
    ),
    # gpumod-kpmq.2: small Gemma 4 E2B QAT (2-bit mobile) — fast harness dev model.
    "gemma4-e2b-qat-q2": ModelSpec(
        id="gemma4-e2b-qat-q2",
        name="Gemma 4 E2B IT QAT UD-Q2_K_XL",
        architecture="dense-E2B",
        repo="unsloth/gemma-4-E2B-it-qat-mobile-GGUF",
        quant="QAT UD-Q2_K_XL",
        file="gemma-4-E2B-it-qat-UD-Q2_K_XL.gguf",
        port=7112,
        service_id="gemma4-e2b-qat-q2",
        sampler=GEMMA_CODING,
    ),
    # gpumod-kpmq.5: standard (non-mobile) Gemma 4 E2B QAT — UD-Q4_K_XL (recommended
    # tier). The proper E2B benchmark model; the q2 mobile (2-bit) above is degenerate.
    "gemma4-e2b-qat-q4": ModelSpec(
        id="gemma4-e2b-qat-q4",
        name="Gemma 4 E2B IT QAT UD-Q4_K_XL",
        architecture="dense-E2B",
        repo="unsloth/gemma-4-E2B-it-qat-GGUF",
        quant="QAT UD-Q4_K_XL",
        file="gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
        port=7113,
        service_id="gemma4-e2b-qat-q4",
        sampler=GEMMA_CODING,
    ),
    # gpumod-h6gs: Gemma 4 12B presets, non-speculative (no Gemma 4 12B MTP
    # drafter exists upstream; ggml-org/llama.cpp PR #23398 WIP).
    "gemma4-12b-q4": ModelSpec(
        id="gemma4-12b-q4",
        name="Gemma 4 12B IT UD-Q4_K_XL",
        architecture="dense-12B",
        repo="unsloth/gemma-4-12b-it-GGUF",
        quant="UD-Q4_K_XL",
        file="gemma-4-12b-it-UD-Q4_K_XL.gguf",
        port=7106,
        service_id="gemma4-12b-q4",
        sampler=GEMMA_CODING,
    ),
    "gemma4-12b-q5": ModelSpec(
        id="gemma4-12b-q5",
        name="Gemma 4 12B IT Q5_K_M",
        architecture="dense-12B",
        repo="unsloth/gemma-4-12b-it-GGUF",
        quant="Q5_K_M",
        file="gemma-4-12b-it-Q5_K_M.gguf",
        port=7107,
        service_id="gemma4-12b-q5",
        sampler=GEMMA_CODING,
    ),
    "gemma4-12b-q8": ModelSpec(
        id="gemma4-12b-q8",
        name="Gemma 4 12B IT UD-Q8_K_XL",
        architecture="dense-12B",
        repo="unsloth/gemma-4-12b-it-GGUF",
        quant="UD-Q8_K_XL",
        file="gemma-4-12b-it-UD-Q8_K_XL.gguf",
        port=7108,
        service_id="gemma4-12b-q8",
        sampler=GEMMA_CODING,
    ),
    # gpumod-zbxn: QAT + MTP Gemma 4 12B — the model chosen for the hermes-vibe-2x
    # mode (gemma4-12b-qat-mtp-q4-multi2 preset). QAT UD-Q4_K_XL (6.72 GB,
    # near-bf16 at 4-bit, lighter than Q5_K_M) + MTP speculative decoding (faster,
    # quality-neutral). Benchmarked single-slot here in place of the plain
    # gemma4-12b-q5. GEMMA_CODING sampler (temp 1.0/top_p 0.95/top_k 64 + rep_pen
    # 1.05), same as the other Gemma arms.
    "gemma4-12b-qat-mtp-q4": ModelSpec(
        id="gemma4-12b-qat-mtp-q4",
        name="Gemma 4 12B IT QAT UD-Q4_K_XL + MTP",
        architecture="dense-12B+mtp",
        repo="unsloth/gemma-4-12B-it-qat-GGUF",
        quant="QAT UD-Q4_K_XL",
        file="gemma-4-12B-it-qat-UD-Q4_K_XL.gguf",
        port=7107,
        service_id="gemma4-12b-qat-mtp-q4",
        sampler=GEMMA_CODING,
    ),
    "gemma4-26b-a4b-q4": ModelSpec(
        id="gemma4-26b-a4b-q4",
        name="Gemma 4 26B-A4B IT UD-IQ4_XS",
        architecture="moe-26B-A4B",
        repo="unsloth/gemma-4-26B-A4B-it-GGUF",
        quant="UD-IQ4_XS",
        file="gemma-4-26B-A4B-it-UD-IQ4_XS.gguf",
        port=7109,
        service_id="gemma4-26b-a4b-q4",
        sampler=GEMMA_CODING,
    ),
    "gemma4-26b-a4b-qat-q4": ModelSpec(
        id="gemma4-26b-a4b-qat-q4",
        name="Gemma 4 26B-A4B IT QAT UD-Q4_K_XL",
        architecture="moe-26B-A4B",
        repo="unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        quant="QAT UD-Q4_K_XL",
        file="gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        port=7110,
        service_id="gemma4-26b-a4b-qat-q4",
        sampler=GEMMA_CODING,
    ),
    # gpumod-clvg: dense 31B QAT arm for the 15-iter coding bench. Shares port
    # 7111 with agentworld-35b-a3b-q4 (alternative preset; run one at a time).
    "gemma4-31b-qat-q4": ModelSpec(
        id="gemma4-31b-qat-q4",
        name="Gemma 4 31B IT QAT UD-Q4_K_XL",
        architecture="dense-31B",
        repo="unsloth/gemma-4-31B-it-qat-GGUF",
        quant="QAT UD-Q4_K_XL",
        file="gemma-4-31B-it-qat-UD-Q4_K_XL.gguf",
        port=7111,
        service_id="gemma4-31b-qat-q4",
        sampler=GEMMA_CODING,
    ),
    # gpumod-kpmq.5: MTP (speculative) variant of the gemma4-26b-a4b-qat — same base
    # GGUF + an MTP drafter (faster gen). Served on the same port 7110 (alternative
    # preset; run one at a time).
    "gemma4-26b-a4b-qat-mtp-q4": ModelSpec(
        id="gemma4-26b-a4b-qat-mtp-q4",
        name="Gemma 4 26B-A4B IT QAT UD-Q4_K_XL + MTP",
        architecture="moe-26B-A4B+mtp",
        repo="unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        quant="QAT UD-Q4_K_XL",
        file="gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf",
        port=7110,
        service_id="gemma4-26b-a4b-qat-mtp-q4",
        sampler=GEMMA_CODING,
    ),
    # gpumod-nq8v spike: SIQ-1-35B Q4_K_M direct llama-server (no preset
    # landed). The runner connects via --base-url override; service_id is
    # metadata only here.
    "siq1-35b-q4km": ModelSpec(
        id="siq1-35b-q4km",
        name="SIQ-1-35B Q4_K_M (no MTP — weights unpublished)",
        architecture="qwen35moe-hybrid-35B-A3B",
        repo="AlexWortega/SIQ-1-35B",
        quant="Q4_K_M",
        file="SIQ-1-35B.Q4_K_M.gguf",
        port=18210,
        service_id="siq1-35b-q4km",
        sampler=THINKING_CODING,
    ),
    # gpumod-qsgl: Qwen-AgentWorld-35B-A3B — hybrid Gated-DeltaNet MoE, llama.cpp arch
    # qwen35moe (same family as siq1 above). Refreshed 2026-06-25 to the official Unsloth
    # Dynamic GGUF (UD-Q4_K_S). The old gguf-my-repo quant needed two --override-kv flags
    # for a conversion defect (declared block_count=41 but shipped 40 blocks); the Unsloth
    # build declares block_count=40 with no nextn key (verified from the GGUF header), so
    # no override is needed. Still started via its preset (`gpumod service start
    # agentworld-35b-a3b-q4`) for the 131072 context + card sampling, not a bare server.
    "agentworld-35b-a3b-q4": ModelSpec(
        id="agentworld-35b-a3b-q4",
        name="Qwen-AgentWorld-35B-A3B UD-Q4_K_S",
        architecture="qwen35moe-hybrid-35B-A3B",
        repo="unsloth/Qwen-AgentWorld-35B-A3B-GGUF",
        quant="UD-Q4_K_S",
        file="Qwen-AgentWorld-35B-A3B-UD-Q4_K_S.gguf",
        port=7111,
        service_id="agentworld-35b-a3b-q4",
        sampler=THINKING_CODING,
    ),
    # gpumod-msy8: VibeThinker-3B — dense Qwen2 3B reasoning-tuned model, Q8_0
    # near-lossless. Architecture/size A/B vs the 26B QAT MoE baseline (NOT a
    # same-model quant A/B). Card caveat: NOT trained for tool-calling/agents;
    # the coding suite is single-turn codegen so the comparison is valid.
    # VIBETHINKER_CODING sampler honors the card's temp=1.0 (top_k 20, see
    # sampler_config.py for the top_k=-1 divergence note).
    "vibethinker-3b-q8": ModelSpec(
        id="vibethinker-3b-q8",
        name="VibeThinker-3B Q8_0",
        architecture="dense-3B",
        repo="prithivMLmods/VibeThinker-3B-GGUF",
        quant="Q8_0",
        file="VibeThinker-3B.Q8_0.gguf",
        port=7115,
        service_id="vibethinker-3b-q8",
        sampler=VIBETHINKER_CODING,
    ),
    # gpumod-y2l8: Ornith-1.0 (deepreinforce-ai) agentic-coding family. Both arms
    # use ORNITH_CODING (Ornith card sampler 0.6/0.95/20 PLUS repetition_penalty
    # 1.05 — the card omits a rep penalty but the 9B looped on the coding suite;
    # 1.05 breaks it and matches the gemma baseline's loop protection) and
    # normalizer=None. Both arms route reasoning to the API reasoning_content field
    # (verified at smoke; the <reasoning_content>/<content> tags in artifacts are the
    # runner's wrapper, not model output); CodeAnswerNormalizer/TextAnswerNormalizer
    # extract from content and fall back to reasoning_content. GGUF headers
    # (gguf-dump): 9B = arch qwen35 (dense, 32 blocks, head_count_kv=4); 35B = arch
    # qwen35moe (256 experts/8 used, 40 blocks, head_count_kv=2, no nextn/MTP). Both
    # 262144 native ctx; presets cap ctx (9B 131072, 35B 65536).
    # id/service_id use "ornith1" (no dot). Dotted ids have been valid since
    # gpumod-hs69.16 (shared SERVICE_ID_RE / UNIT_NAME_RE rule in validation.py);
    # the dot-free id predates that and matches the repo convention of folding
    # the version into the prefix (siq1, qwen36, gemma4). The display name keeps
    # the real "Ornith-1.0" version.
    "ornith1-9b-q8": ModelSpec(
        id="ornith1-9b-q8",
        name="Ornith-1.0-9B Q8_0",
        architecture="dense-9B",
        repo="deepreinforce-ai/Ornith-1.0-9B-GGUF",
        quant="Q8_0",
        file="ornith-1.0-9b-Q8_0.gguf",
        port=7116,
        service_id="ornith1-9b-q8",
        sampler=ORNITH_CODING,
    ),
    "ornith1-35b-q4km": ModelSpec(
        id="ornith1-35b-q4km",
        name="Ornith-1.0-35B Q4_K_M",
        architecture="moe-35B-A3B",
        repo="deepreinforce-ai/Ornith-1.0-35B-GGUF",
        quant="Q4_K_M",
        file="ornith-1.0-35b-Q4_K_M.gguf",
        port=7117,
        service_id="ornith1-35b-q4km",
        sampler=ORNITH_CODING,
    ),
    # gpumod-ijec: poolside Laguna XS 2.1 (33B total, 3B active, laguna arch —
    # needs llama.cpp >= b10087). Q4_K_M, fully GPU-resident on the 24 GB card
    # (no CPU split, unlike the 118B Laguna S). Reuses LAGUNA_CODING (gpumod-3kf7).
    # normalizer=None -> suite default (reasoning_content fallback).
    "laguna-xs-2.1-q4km": ModelSpec(
        id="laguna-xs-2.1-q4km",
        name="Laguna XS 2.1 Q4_K_M",
        architecture="moe-33B-A3B",
        repo="poolside/Laguna-XS-2.1-GGUF",
        quant="Q4_K_M",
        file="Laguna-XS-2.1-Q4_K_M.gguf",
        port=7119,
        service_id="laguna-xs-2.1-q4km",
        sampler=LAGUNA_CODING,
    ),
    # gpumod-hs69.7: bench arms of epic gpumod-hs69, all on the common bench block
    # (--parallel 1, llama.cpp v1.1.0; per-arm ctx/KV from hs69.8/hs69.30 live in the
    # presets); id == service_id == preset id. Bench twin of qwen36-27b-mtp-q4 (prod
    # preset untouched).
    "qwen36-27b-mtp-q4-b96k": ModelSpec(
        id="qwen36-27b-mtp-q4-b96k",
        name="Qwen3.6-27B MTP (bench twin, 192K q4_0)",
        architecture="dense-27B+mtp",
        repo="unsloth/Qwen3.6-27B-MTP-GGUF",
        quant="UD-Q4_K_XL",
        file="Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf",
        port=7125,
        service_id="qwen36-27b-mtp-q4-b96k",
    ),
    # Qwen3.8-27B + pi LoRA (harness-hub/Qwen3.8-27B-pi-adapted-GGUF) on the
    # Unsloth UD-Q4_K_XL base, thinking OFF as in the adapter's training. Sampler:
    # the existing NON_THINKING (0.7/0.8/20/pp1.5); the adapter card's 0.8 eval
    # temperature was NOT adopted, so no new variant (recorded in gpumod-hs69.7).
    "qwen38-27b-pi-q4xl-mtp": ModelSpec(
        id="qwen38-27b-pi-q4xl-mtp",
        name="Qwen3.8-27B + pi LoRA UD-Q4_K_XL MTP",
        architecture="dense-27B+mtp+lora",
        repo="unsloth/Qwen3.8-27B-GGUF",
        quant="UD-Q4_K_XL",
        file="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        port=7121,
        service_id="qwen38-27b-pi-q4xl-mtp",
        sampler=NON_THINKING,
    ),
    # Inkling-2-Mini family (26B total / 3.4B active looped MoE), mainline-layout
    # GGUFs + dspark drafter, needs llama.cpp >= b12611. INKLING_CODING is the
    # official recipe (temp 1.0 / top_p 1.0 / top-k off / min_p 0). normalizer=None
    # -> suite default (reasoning_content fallback).
    "inkling2-mini-q4xl-dspark": ModelSpec(
        id="inkling2-mini-q4xl-dspark",
        name="Inkling-2-Mini UD-Q4_K_XL + dspark",
        architecture="looped-moe-26B-A3.4B+dspark",
        repo="unsloth/Inkling-2-Mini-GGUF",
        quant="UD-Q4_K_XL",
        file="Inkling-2-Mini-UD-Q4_K_XL.gguf",
        port=7122,
        service_id="inkling2-mini-q4xl-dspark",
        sampler=INKLING_CODING,
    ),
    # Caveling-2-Mini: attention-only fine-tune of Inkling-2-Mini (claims ~43%
    # fewer reasoning tokens); same sampler as the base.
    "caveling2-mini-nvfp4-dspark": ModelSpec(
        id="caveling2-mini-nvfp4-dspark",
        name="Caveling-2-Mini NVFP4 + dspark",
        architecture="looped-moe-26B-A3.4B+dspark",
        repo="caveman-so/caveling-2-mini-GGUF",
        quant="NVFP4",
        file="Caveling-2-Mini-NVFP4.gguf",
        port=7123,
        service_id="caveling2-mini-nvfp4-dspark",
        sampler=INKLING_CODING,
    ),
    # Quant control: same base + quant as Caveling, so Caveling vs this arm
    # isolates the fine-tune.
    "inkling2-mini-nvfp4-dspark": ModelSpec(
        id="inkling2-mini-nvfp4-dspark",
        name="Inkling-2-Mini NVFP4 + dspark (quant control)",
        architecture="looped-moe-26B-A3.4B+dspark",
        repo="ggml-org/Inkling-2-Mini-GGUF",
        quant="NVFP4",
        file="Inkling-2-Mini-NVFP4.gguf",
        port=7124,
        service_id="inkling2-mini-nvfp4-dspark",
        sampler=INKLING_CODING,
    ),
    # gpumod-q545 bench arms, all on the side-by-side llama.cpp v1.1.1 build.
    # pi twin: same model/sampler as qwen38-27b-pi-q4xl-mtp, new build and port only.
    "qwen38-27b-pi-q4xl-mtp-nb": ModelSpec(
        id="qwen38-27b-pi-q4xl-mtp-nb",
        name="Qwen3.8-27B + pi LoRA UD-Q4_K_XL MTP (v1.1.1 twin)",
        architecture="dense-27B+mtp+lora",
        repo="unsloth/Qwen3.8-27B-GGUF",
        quant="UD-Q4_K_XL",
        file="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        port=7128,
        service_id="qwen38-27b-pi-q4xl-mtp-nb",
        sampler=NON_THINKING,
    ),
    # Qwen4-35B-A3B (MoE, 3B active; engram = shard 2, mmapped on the CPU). No MTP:
    # the q545.2 smoke ladder rejected it. file = shard 1 (llama.cpp finds shard 2).
    "qwen4-35b-a3b-iq4xs": ModelSpec(
        id="qwen4-35b-a3b-iq4xs",
        name="Qwen4-35B-A3B UD-IQ4_XS (thinking)",
        architecture="moe-35B-A3B+engram",
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        quant="UD-IQ4_XS",
        file="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        port=7126,
        service_id="qwen4-35b-a3b-iq4xs",
        sampler=QWEN4_THINKING,
    ),
    "qwen4-35b-a3b-iq4xs-nothink": ModelSpec(
        id="qwen4-35b-a3b-iq4xs-nothink",
        name="Qwen4-35B-A3B UD-IQ4_XS (non-thinking)",
        architecture="moe-35B-A3B+engram",
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        quant="UD-IQ4_XS",
        file="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        port=7127,
        service_id="qwen4-35b-a3b-iq4xs-nothink",
        sampler=NON_THINKING,
    ),
    # gpumod-w9of: Qwen3.8-27B UD-IQ3_XXS (~3-bit) + in-repo mmproj-BF16 vision head
    # + MTP drafter, on the 16 GB dGPU host. Hybrid attention (64 layers,
    # full_attention_interval=4 -> 16 full-attention + 48 linear/SSM), llama.cpp arch
    # string `qwen35`. Benchmarked against the resident gemma4-12b-qat-mtp-q4 k3s pod.
    # sampler=THINKING_CODING (temp 0.6) NOT the card's thinking sampler (temp 1.0):
    # every prior Qwen arm was benchmarked with THINKING_CODING, and cross-benchmark
    # comparability wins here. The preset's server-side flags keep the card values;
    # the runner's per-request sampler overrides them.
    # normalizer=None -> suite default (CodeAnswerNormalizer, reasoning_content fallback).
    "qwen38-27b-iq3xxs": ModelSpec(
        id="qwen38-27b-iq3xxs",
        name="Qwen3.8-27B UD-IQ3_XXS + MTP + vision",
        architecture="dense-27B-hybrid-linear+mtp",
        repo="unsloth/Qwen3.8-27B-GGUF",
        quant="UD-IQ3_XXS",
        file="Qwen3.8-27B-UD-IQ3_XXS.gguf",
        port=7129,
        service_id="qwen38-27b-iq3xxs",
        sampler=THINKING_CODING,
    ),
    # gpumod-bqt2 retune arms (epic arms table). Ctx is not a registry field: E2
    # reads it from each arm's adopted smoke/probes.jsonl row.
    # S1: q545 thinking arm + --chat-template-kwargs reasoning_effort low (preset).
    "qwen4-35b-a3b-iq4xs-low": ModelSpec(
        id="qwen4-35b-a3b-iq4xs-low",
        name="Qwen4-35B-A3B UD-IQ4_XS (thinking, effort low)",
        architecture="moe-35B-A3B+engram",
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        quant="UD-IQ4_XS",
        file="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        port=7131,
        service_id="qwen4-35b-a3b-iq4xs-low",
        sampler=QWEN4_THINKING,
    ),
    # S2: registry-only. The unchanged q545 thinking preset (service + port 7126)
    # driven with the 0.6 sampler, i.e. the q545 AW protocol as the deciding one.
    "qwen4-35b-a3b-iq4xs-t06": ModelSpec(
        id="qwen4-35b-a3b-iq4xs-t06",
        name="Qwen4-35B-A3B UD-IQ4_XS (thinking, temp 0.6)",
        architecture="moe-35B-A3B+engram",
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        quant="UD-IQ4_XS",
        file="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        port=7126,
        service_id="qwen4-35b-a3b-iq4xs",
        sampler=THINKING_CODING,
    ),
    # S3: UD-IQ4_XS weights + the Q8_0 engram via --ple (lazy, CPU-resident).
    "qwen4-35b-a3b-iq4xs-e8": ModelSpec(
        id="qwen4-35b-a3b-iq4xs-e8",
        name="Qwen4-35B-A3B UD-IQ4_XS + Q8_0 engram (thinking)",
        architecture="moe-35B-A3B+engram-q8",
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        quant="UD-IQ4_XS + engram Q8_0",
        file="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        port=7132,
        service_id="qwen4-35b-a3b-iq4xs-e8",
        sampler=QWEN4_THINKING,
    ),
    # S4: UD-IQ4_NL weights (~1 GB more VRAM, so ctx 147456 in the preset) + the
    # Q8_0 engram via --ple. The C1 ladder kept Q8_0 (MemAvailable never < 2 GiB),
    # hence -e8, not -e5.
    "qwen4-35b-a3b-iq4nl-e8": ModelSpec(
        id="qwen4-35b-a3b-iq4nl-e8",
        name="Qwen4-35B-A3B UD-IQ4_NL + Q8_0 engram (thinking)",
        architecture="moe-35B-A3B+engram-q8",
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        quant="UD-IQ4_NL + engram Q8_0",
        file="Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf",
        port=7133,
        service_id="qwen4-35b-a3b-iq4nl-e8",
        sampler=QWEN4_THINKING,
    ),
    # S5/S6: Strata v0.2.28 Balanced pack, run as transient systemd-run user units
    # named after the registry id (no preset). Served model id on the wire is
    # STRATA_SERVED_MODEL_ID ("qwen4-35b-a3b-balanced"), not these keys; Strata also
    # accepts requests with no `model` field and ignores any `model` string
    # (smoke/strata.md, "Answers to the API questions"), so no request_model is
    # needed (item 5 abandoned).
    # Both arms were ABANDONED by C2 (no rung kept >= 1000 MiB VRAM free; abandon
    # rows in smoke/probes.jsonl). The entries stay because the ticket lists S1-S6;
    # verdict.py marks an abandoned arm ineligible with its reason.
    "qwen4-35b-a3b-strata-bal": ModelSpec(
        id="qwen4-35b-a3b-strata-bal",
        name="Qwen4-35B-A3B Strata Balanced (thinking)",
        architecture="moe-35B-A3B+engram",
        repo="strata-engine/Qwen4-35B-A3B-Strata",
        quant="Strata-Balanced",
        file="Qwen4-35B-A3B-Balanced.strata",
        port=7153,  # 7130 is the iq2s-bench preset's; registry-only arms get their own
        service_id="qwen4-35b-a3b-strata-bal",
        sampler=QWEN4_THINKING,
    ),
    # S6: S5 + --loop on (forces MTP off, one slot).
    "qwen4-35b-a3b-strata-bal-loop": ModelSpec(
        id="qwen4-35b-a3b-strata-bal-loop",
        name="Qwen4-35B-A3B Strata Balanced + Loop (thinking)",
        architecture="moe-35B-A3B+engram",
        repo="strata-engine/Qwen4-35B-A3B-Strata",
        quant="Strata-Balanced",
        file="Qwen4-35B-A3B-Balanced.strata",
        port=7136,
        service_id="qwen4-35b-a3b-strata-bal-loop",
        sampler=QWEN4_THINKING,
    ),
    # gpumod-6npq bench: Strata Compact pack. Balanced (23.2 GB) overflowed bench
    # RAM on engine load and hung the box; Compact (15.3 GB pack, ~11.5 GB weights)
    # fits the 16 GB card whole, so VRAM-resident with no RAM overflow. Served on
    # :7154 (7131 is qwen4-35b-a3b-iq4xs-low's, 7140 is q6xl's); Strata ignores the request model
    # field; QWEN4_THINKING sampler.
    "qwen4-35b-a3b-strata-compact": ModelSpec(
        id="qwen4-35b-a3b-strata-compact",
        name="Qwen4-35B-A3B Strata Compact (thinking)",
        architecture="moe-35B-A3B+engram",
        repo="strata-engine/Qwen4-35B-A3B-Strata",
        quant="Strata-Compact",
        file="Qwen4-35B-A3B-Compact.strata",
        port=7154,
        service_id="qwen4-35b-a3b-strata-compact",
        sampler=QWEN4_THINKING,
    ),
    # gpumod-95i6 GSQ-RCO IQ3_XXS bench arms (3-bit class, sibling of the bqt2
    # retune epic). Non-uniform 3.25 bpw quant; the n-gram table (20.5B params)
    # ships separately and is attached via --ple (Q8_0 build; card measured the
    # BF16 one). Token embd and n-gram table stay on CPU for any -ngl (card).
    # Thinking ON; A1 effort = template default high, A2 effort low via the
    # preset's --chat-template-kwargs. No MTP: the smoke ladder rejected it
    # (< 1000 MiB VRAM free at every ctx where it loads).
    "qwen4-35b-gsq-iq3xxs": ModelSpec(
        id="qwen4-35b-gsq-iq3xxs",
        name="Qwen4-35B-A3B GSQ-RCO IQ3_XXS (thinking)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7134,
        service_id="qwen4-35b-gsq-iq3xxs",
        sampler=QWEN4_THINKING,
    ),
    # A2: A1 + reasoning_effort low (preset carries the kwarg; ladder (a): low
    # 386.0 vs high 1550.6 mean reasoning tokens).
    # A3: A1 + reasoning_effort xhigh — post-hoc disclosure arm (gpumod-us6p): the
    # card's numbers are measured at xhigh; the pre-registered screen ran A1 at the
    # template default high. Template accepts xhigh natively (system line renders
    # "Reasoning effort is set to xhigh.").
    "qwen4-35b-gsq-iq3xxs-low": ModelSpec(
        id="qwen4-35b-gsq-iq3xxs-low",
        name="Qwen4-35B-A3B GSQ-RCO IQ3_XXS (thinking, effort low)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7135,
        service_id="qwen4-35b-gsq-iq3xxs-low",
        sampler=QWEN4_THINKING,
    ),
    "qwen4-35b-gsq-iq3xxs-xhigh": ModelSpec(
        id="qwen4-35b-gsq-iq3xxs-xhigh",
        name="Qwen4-35B-A3B GSQ-RCO IQ3_XXS (thinking, effort xhigh)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7136,
        service_id="qwen4-35b-gsq-iq3xxs-xhigh",
        sampler=QWEN4_THINKING,
    ),
    # gpumod-n34r Swift GSQ-RCO IQ3_XXS arms: ukisai's reasoning-efficient post-train
    # of Qwen4-35B-A3B on the exact ISTA per-tensor allocation (only the weights differ;
    # the --ple n-gram table is ISTA's Q8_0 file, byte-identical to Swift's). Card
    # sampler = QWEN4_THINKING. Adopted block for all three arms (operator, 2026-12-12,
    # after probe M): ctx 262144 + MTP n1 (embedded head, q8_0 draft KV).
    # S-h = template default high, S-x = reasoning_effort xhigh (the card's setting).
    "swift-qwen4-35b-gsq-iq3xxs": ModelSpec(
        id="swift-qwen4-35b-gsq-iq3xxs",
        name="Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS (thinking, MTP n1)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7142,
        service_id="swift-qwen4-35b-gsq-iq3xxs",
        sampler=QWEN4_THINKING,
    ),
    "swift-qwen4-35b-gsq-iq3xxs-xhigh": ModelSpec(
        id="swift-qwen4-35b-gsq-iq3xxs-xhigh",
        name="Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS (thinking, effort xhigh, MTP n1)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7141,
        service_id="swift-qwen4-35b-gsq-iq3xxs-xhigh",
        sampler=QWEN4_THINKING,
    ),
    # gpumod-6npq follow-up: same weights/sampler as -xhigh but served from bench with
    # PARTIAL MoE offload (-n-cpu-moe 20 + --moe-cache-mib 2048) instead of -ot exps=CPU.
    # Isolates the offload lever: baseline ~31 t/s (all experts DDR5) vs this arm.
    "swift-qwen4-35b-gsq-iq3xxs-xhigh-moe": ModelSpec(
        id="swift-qwen4-35b-gsq-iq3xxs-xhigh-moe",
        name="Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS (thinking, effort xhigh, partial MoE offload)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7129,
        service_id="qwen4-35b-a3b-gsq-rco-iq3xxs-bench-moe",
        sampler=QWEN4_THINKING,
    ),
    # gpumod-6npq speed probe: IQ2_S FULL-GPU offload (all experts on the 4060 Ti).
    # Tests whether dropping to Q2 buys decode speed over the ~56 t/s partial-MoE arm.
    "swift-qwen4-35b-gsq-iq2s-xhigh": ModelSpec(
        id="swift-qwen4-35b-gsq-iq2s-xhigh",
        name="Swift Qwen4-35B-A3B GSQ-RCO IQ2_S (thinking, effort xhigh, full MoE offload)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ukisai/Swift-Qwen4-35B-A3B-GGUF",
        quant="IQ2_S + ngram Q8_0",
        file="Swift-Qwen4-35B-A3B-GSQ-RCO-IQ2_S.gguf",
        port=7130,
        service_id="qwen4-35b-a3b-gsq-rco-iq2s-bench",
        sampler=QWEN4_THINKING,
    ),
    # gpumod-t7rl: the prod code-mode preset (modes/code.yaml, presets/llm/...-code.yaml)
    # as the hard-suite pilot's evaluated arm: the S-x weights and sampler on the prod
    # endpoint (loopback :7145, --parallel 2 -kvu, 262144 ctx, MTP n1).
    "swift-qwen4-35b-gsq-iq3xxs-xhigh-code": ModelSpec(
        id="swift-qwen4-35b-gsq-iq3xxs-xhigh-code",
        name="Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS xhigh (code mode, --parallel 2 -kvu, MTP n1)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7145,
        service_id="swift-qwen4-35b-gsq-iq3xxs-xhigh-code",
        sampler=QWEN4_THINKING,
    ),
    # Knowledge arm K for the Swift screen: ISTA xhigh on the Swift arms' block
    # (262144 + MTP n1), so S-x vs K is a weights-only comparison. Never adoptable.
    "qwen4-35b-gsq-iq3xxs-xhigh-mtp": ModelSpec(
        id="qwen4-35b-gsq-iq3xxs-xhigh-mtp",
        name="Qwen4-35B-A3B GSQ-RCO IQ3_XXS (thinking, effort xhigh, MTP n1, 256K)",
        architecture="moe-35B-A3B+engram-ngram",
        repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        quant="IQ3_XXS + ngram Q8_0",
        file="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        port=7144,
        service_id="qwen4-35b-gsq-iq3xxs-xhigh-mtp",
        sampler=QWEN4_THINKING,
    ),
    # gpumod-ru5q pi-adapted options arms — the incumbent pi stack (qwen38-27b-pi-
    # q4xl-mtp-nb, NON_THINKING, thinking off, Q4_K_XL base) unchanged; every arm
    # differs from it in exactly ONE thing:
    # - sampler08: the adapter card's training sampling (PI_TRAINING), thinking off.
    # - xhigh: thinking ON at effort xhigh via the preset's --chat-template-kwargs
    #   (pre-registered KNOWLEDGE arm: it cannot be adopted — its Tc will exceed
    #   the 2x speed cap; measured to answer "does xhigh help the pi stack at all?").
    # - q5xl / q6xl: base quant higher (UD-Q5_K_XL / UD-Q6_K_XL), the card's
    #   "closer to the BF16 it trained on" claim; LoRA + MTP n2 unchanged.
    "qwen38-27b-pi-q4xl-mtp-sampler08": ModelSpec(
        id="qwen38-27b-pi-q4xl-mtp-sampler08",
        name="Qwen3.8-27B + pi LoRA UD-Q4_K_XL MTP (training sampling)",
        architecture="dense-27B+mtp+lora",
        repo="unsloth/Qwen3.8-27B-GGUF",
        quant="UD-Q4_K_XL",
        file="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        port=7137,
        service_id="qwen38-27b-pi-q4xl-mtp-sampler08",
        sampler=PI_TRAINING,
    ),
    "qwen38-27b-pi-q4xl-mtp-xhigh": ModelSpec(
        id="qwen38-27b-pi-q4xl-mtp-xhigh",
        name="Qwen3.8-27B + pi LoRA UD-Q4_K_XL MTP (thinking, effort xhigh)",
        architecture="dense-27B+mtp+lora",
        repo="unsloth/Qwen3.8-27B-GGUF",
        quant="UD-Q4_K_XL",
        file="Qwen3.8-27B-UD-Q4_K_XL.gguf",
        port=7138,
        service_id="qwen38-27b-pi-q4xl-mtp-xhigh",
        sampler=NON_THINKING,
    ),
    "qwen38-27b-pi-q4xl-mtp-q5xl": ModelSpec(
        id="qwen38-27b-pi-q4xl-mtp-q5xl",
        name="Qwen3.8-27B + pi LoRA UD-Q5_K_XL MTP",
        architecture="dense-27B+mtp+lora",
        repo="unsloth/Qwen3.8-27B-GGUF",
        quant="UD-Q5_K_XL",
        file="Qwen3.8-27B-UD-Q5_K_XL.gguf",
        port=7139,
        service_id="qwen38-27b-pi-q4xl-mtp-q5xl",
        sampler=NON_THINKING,
    ),
    # Pre-registered OPTIONAL; the smoke rung is expected to REJECT it: the
    # UD-Q6_K_XL weights alone (23.56 GiB) leave ~1.0 GiB of the 24564 MiB card
    # before the 0.3 GiB LoRA, KV and compute buffers.
    "qwen38-27b-pi-q4xl-mtp-q6xl": ModelSpec(
        id="qwen38-27b-pi-q4xl-mtp-q6xl",
        name="Qwen3.8-27B + pi LoRA UD-Q6_K_XL MTP",
        architecture="dense-27B+mtp+lora",
        repo="unsloth/Qwen3.8-27B-GGUF",
        quant="UD-Q6_K_XL",
        file="Qwen3.8-27B-UD-Q6_K_XL.gguf",
        port=7140,
        service_id="qwen38-27b-pi-q4xl-mtp-q6xl",
        sampler=NON_THINKING,
    ),
    # gpumod-9gci: Meta Muse-Glimmer-1.5-30B screen arms vs qwen38-27b-pi-q4xl-mtp.
    # Dense 29.6B (52 layers, GQA 2 KV heads, SWA 2048 on 39 of 52 layers — tiny
    # KV), served text-only (no mmproj; vision out of scope). Reasoning effort is a
    # server-side preset kwarg, not a sampler field, like the Qwen4 -low arm.
    # Both arms share MUSE_CODING (Meta defaults, PREREG gpumod-9gci).
    "mg15-q4xl-xhigh": ModelSpec(
        id="mg15-q4xl-xhigh",
        name="Muse-Glimmer-1.5-30B UD-Q4_K_XL (effort xhigh)",
        architecture="dense-30B+swa",
        repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        quant="UD-Q4_K_XL",
        file="Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        port=7143,
        service_id="mg15-q4xl-xhigh",
        sampler=MUSE_CODING,
    ),
    "mg15-q4xl-low": ModelSpec(
        id="mg15-q4xl-low",
        name="Muse-Glimmer-1.5-30B UD-Q4_K_XL (effort low)",
        architecture="dense-30B+swa",
        repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        quant="UD-Q4_K_XL",
        file="Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        port=7146,
        service_id="mg15-q4xl-low",
        sampler=MUSE_CODING,
    ),
    # gpumod-4eip: Muse-Glimmer-1.5-30B GSQ-RCO challenger arm (ISTA-DASLab
    # IQ3_XXS, 3.00 bpw, 12.63 GB file; 9.94 GB on GPU at -ngl 99, 2.69 GB BF16
    # token_embd in system RAM). Same base/dense+SWA arch as the incumbent arms —
    # sampler MUSE_CODING (the card embeds the base model's template + sampling);
    # reasoning effort low is the preset kwarg, like mg15-q4xl-low.
    # Port 7157: first free after 7156.
    "mg15-gsq-rco-iq3xxs": ModelSpec(
        id="mg15-gsq-rco-iq3xxs",
        name="Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS (effort low)",
        architecture="dense-30B+swa",
        repo="ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF",
        quant="IQ3_XXS",
        file="Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
        port=7157,
        service_id="mg15-gsq-rco-iq3xxs",
        sampler=MUSE_CODING,
    ),
    # gpumod-38l2.1: the ONE declared SmolSwarm-9B arm (PREREG frozen 2026-12-21):
    # Qwen3.5-9B self-distilled for 4-agent collaboration, served as a 4-slot
    # swarm — Q8_0 weights (9.53 GB), pool 524288 = 4 x 131072 per-agent slots,
    # q4_0 K/V, thinking off server-side (--reasoning off), model card sampler.
    # id == service_id == the frozen preset id.
    "smolswarm-9b-q8-4x131072-kv4": ModelSpec(
        id="smolswarm-9b-q8-4x131072-kv4",
        name="SmolSwarm-9B Q8_0 (4-agent swarm, 131072 per agent)",
        architecture="qwen35-hybrid-9B",
        repo="HuggingFaceSwarms/SmolSwarm-9B-GGUF",
        quant="Q8_0",
        file="SmolSwarm-9B-Q8_0.gguf",
        port=7155,
        service_id="smolswarm-9b-q8-4x131072-kv4",
        sampler=SMOLSWARM_CODING,
    ),
    # gpumod-fbx6: Cascade-3 30B-A3B challenger arm (Patriot imatrix IQ4_NL,
    # revision 9ef754b4). 52-layer hybrid: 23 Mamba-2 + 23 MoE (128 experts,
    # top-6) + 6 attention (2 KV heads, head_dim 128) — KV ~6 KiB/token f16,
    # stays f16 (card requirement). Sampler = the card recipe (NEMOTRON_CASCADE);
    # thinking ON is the template default (requires >= 4096 max_tokens; both
    # suites use 32768). Serves text-only; the incumbent arm is mg15-q4xl-low.
    # Port 7156: the SmolSwarm arm (gpumod-38l2.1) landed on 7155 first; the
    # 20261221_cascade3_vs_mg15 window was measured at :7155 — port is
    # transport-only, the errata note in the report records the move.
    "cascade3-30b-iq4nl": ModelSpec(
        id="cascade3-30b-iq4nl",
        name="Nemotron-Labs Cascade-3 30B-A3B IQ4_NL (Patriot imatrix)",
        architecture="moe-hybrid-mamba2",
        repo="PatriotOSS/Patriot-Nemotron-Cascade-3-30B-A3B-GGUF",
        quant="IQ4_NL",
        file="Patriot-Nemotron-Cascade-3-30B-A3B-IQ4_NL.gguf",
        port=7156,
        service_id="cascade3-30b-iq4nl",
        sampler=NEMOTRON_CASCADE,
    ),
}
