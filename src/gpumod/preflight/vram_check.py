"""VRAM preflight check for gpumod services (gpumod-89z, gpumod-ja0m).

Validates that a service's VRAM requirements fit within available GPU
memory BEFORE attempting to start the service.

Key Features:
- Compares configured vram_mb against free GPU memory
- Includes configurable safety margin (default 512 MB)
- Generates actionable suggestions when VRAM doesn't fit
- llama.cpp-specific: suggests reduced n_gpu_layers or ctx_size
- gpumod-ja0m: profile-aware KV cache savings via compound formula
"""

from __future__ import annotations

import logging
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from gpumod.preflight.base import CheckResult

if TYPE_CHECKING:
    from gpumod.models import Service
    from gpumod.services.vram import VRAMTracker

logger = logging.getLogger(__name__)

# Default safety margin in MB
DEFAULT_SAFETY_MARGIN_MB = 512
# gpumod-lgt: MTP (Multi-Token Prediction) variants load ~1.5 GB more than
# the declared vram_mb because of the draft head + draft KV cache. The
# overhead is charged only when the preset's vram_mb cannot already include
# the drafter: it is skipped for MTP checkpoints (model_path contains "MTP")
# and, since gpumod-hs69.1, whenever a separate draft file is declared via
# -md / --model-draft (the preset's vram_mb then budgets the drafter), and,
# since gpumod-q545.1, when unit_vars.mtp_vram_included is True (vram_mb is a
# measured peak that already includes an embedded MTP head + its KV).
DEFAULT_MTP_OVERHEAD_MB = 1500
# Raw text that marks a service as MTP-using. Only consulted when extra_args
# cannot be shell-tokenized (gpumod-hs69.14 fallback); normal detection is
# token-based (_uses_mtp).
MTP_FLAG_MARKER = "--spec-type draft-mtp"
_SPEC_TYPE_FLAG = "--spec-type"
_MTP_SPEC_TYPE = "draft-mtp"
# gpumod-hs69.1: llama-server flags that declare a separate draft-model file.
# Add new drafter flags here (Open/Closed) rather than in the detection logic.
# --spec-draft-model is the canonical name in llama.cpp v1.1.0; -md and
# --model-draft are its aliases.
_DRAFT_MODEL_FLAGS = frozenset({"-md", "--model-draft", "--spec-draft-model"})


def _tokenize(extra_args: str) -> list[str] | None:
    """Shell-split ``extra_args``; None when unparseable (e.g. unbalanced quotes)."""
    try:
        return shlex.split(extra_args)
    except ValueError:
        return None


def _uses_mtp(extra_args: str) -> bool:
    """Return True if ``extra_args`` selects ``--spec-type draft-mtp``.

    Matches ``--spec-type draft-mtp`` and ``--spec-type=draft-mtp`` as shell
    tokens, so any whitespace (newlines from YAML literal/folded blocks,
    double spaces) between flag and value is handled, and text inside another
    flag's quoted value is not. Unparseable input falls back to the raw
    MTP_FLAG_MARKER substring test (conservative: charge when it appears).
    """
    tokens = _tokenize(extra_args)
    if tokens is None:
        return MTP_FLAG_MARKER in extra_args
    for i, token in enumerate(tokens):
        if token == f"{_SPEC_TYPE_FLAG}={_MTP_SPEC_TYPE}":
            return True
        if token == _SPEC_TYPE_FLAG and tokens[i + 1 : i + 2] == [_MTP_SPEC_TYPE]:
            return True
    return False


def _declares_draft_model(extra_args: str) -> bool:
    """Return True if ``extra_args`` loads a separate draft-model file.

    Matches ``-md <path>``, ``--model-draft <path>``,
    ``--spec-draft-model <path>`` and the ``--flag=<path>`` forms as whole
    shell tokens. Unparseable input
    (e.g. unbalanced quotes) returns False so the caller falls back to
    the conservative path (charging the MTP overhead).
    """
    tokens = _tokenize(extra_args)
    if tokens is None:
        return False
    return any(token.split("=", 1)[0] in _DRAFT_MODEL_FLAGS for token in tokens)


# ---------------------------------------------------------------------------
# gpumod-ja0m: KV cache profile protocol and compound formula
# ---------------------------------------------------------------------------


class KVCacheProfileLike(Protocol):
    """Structural interface for KVCacheProfile (Dependency Inversion).

    Consumers depend on this protocol, not on the concrete Pydantic model
    in ``models.py``. Any object with matching attributes satisfies this.
    """

    num_sliding_layers: int
    num_shared_sliding_layers: int
    num_global_layers: int
    num_shared_global_layers: int
    sliding_window: int | None
    triattn_budget: int | None
    per_tok_bytes_local: int
    per_tok_bytes_global: int
    base_overhead_mb: float


def estimate_kv_mb(profile: KVCacheProfileLike, ctx: int) -> float:
    """Compute KV cache size in MB using the compound formula.

    The compound formula accounts for sliding-window capping, KV sharing,
    and TriAttention budgets — unlike the linear ``kv_cache_per_1k_tokens_mb``
    heuristic which assumes all layers scale identically with context.

    Parameters:
        profile: KV cache profile with per-layer-type parameters.
        ctx: Context size in tokens.

    Returns:
        Estimated KV cache size in MB.
    """
    unique_sliding = profile.num_sliding_layers - profile.num_shared_sliding_layers
    unique_global = profile.num_global_layers - profile.num_shared_global_layers

    sliding_tok = min(ctx, profile.sliding_window) if profile.sliding_window else ctx
    global_tok = min(ctx, profile.triattn_budget) if profile.triattn_budget else ctx

    bytes_total = (
        unique_sliding * sliding_tok * profile.per_tok_bytes_local
        + unique_global * global_tok * profile.per_tok_bytes_global
    )
    return bytes_total / (1024 * 1024) + profile.base_overhead_mb


# ---------------------------------------------------------------------------
# VRAMSuggestion
# ---------------------------------------------------------------------------


@dataclass
class VRAMSuggestion:
    """Suggestion for reducing VRAM usage.

    Attributes:
        message: Human-readable suggestion text.
        suggested_layers: Suggested n_gpu_layers value (llama.cpp).
        suggested_ctx_size: Suggested ctx_size value.
        estimated_vram_mb: Estimated VRAM after applying suggestion.
    """

    message: str
    suggested_layers: int | None = None
    suggested_ctx_size: int | None = None
    estimated_vram_mb: int | None = None

    @classmethod
    def for_llamacpp(
        cls,
        required_mb: int,
        available_mb: int,
        current_layers: int,
        total_layers: int,
        ctx_size: int,
    ) -> VRAMSuggestion | None:
        """Generate suggestion for llama.cpp service.

        Parameters:
            required_mb: Required VRAM in MB.
            available_mb: Available VRAM in MB.
            current_layers: Current n_gpu_layers setting.
            total_layers: Total layers in the model.
            ctx_size: Current context size.

        Returns:
            VRAMSuggestion or None if no reasonable suggestion.
        """
        if required_mb <= 0 or available_mb <= 0:
            return None

        overage = required_mb - available_mb
        if overage <= 0:
            return None

        # Strategy 1: Reduce n_gpu_layers
        # Rough estimate: each layer uses (required_mb / total_layers) MB
        if current_layers > 0 and total_layers > 0:
            mb_per_layer = required_mb / total_layers
            layers_to_remove = int(overage / mb_per_layer) + 1
            suggested_layers = max(0, current_layers - layers_to_remove)

            if suggested_layers > 0:
                estimated = required_mb - (layers_to_remove * mb_per_layer)
                return cls(
                    message=(
                        f"Reduce n_gpu_layers from {current_layers} to {suggested_layers} "
                        f"to save ~{layers_to_remove * mb_per_layer:.0f} MB"
                    ),
                    suggested_layers=suggested_layers,
                    estimated_vram_mb=int(estimated),
                )

        # Strategy 2: Reduce context size
        # KV cache roughly scales with context size
        if ctx_size > 4096:
            # Halving context roughly halves KV cache
            suggested_ctx = ctx_size // 2
            kv_savings = overage // 2  # Conservative estimate

            return cls(
                message=(
                    f"Reduce ctx_size from {ctx_size} to {suggested_ctx} "
                    f"to save ~{kv_savings} MB of KV cache"
                ),
                suggested_ctx_size=suggested_ctx,
                estimated_vram_mb=required_mb - kv_savings,
            )

        # No reasonable suggestion
        return cls(
            message=(
                f"Model won't fit even with minimal settings. "
                f"Required: {required_mb} MB, Available: {available_mb} MB. "
                f"Consider a smaller quantization."
            ),
            suggested_layers=0,
        )


# ---------------------------------------------------------------------------
# VRAMCheck
# ---------------------------------------------------------------------------


class VRAMCheck:
    """Preflight check that validates VRAM requirements.

    Compares the service's configured vram_mb against available GPU
    memory and provides actionable suggestions when VRAM doesn't fit.

    Usage:
        tracker = VRAMTracker()
        check = VRAMCheck(vram_tracker=tracker)
        result = await check.check(service)
        if not result.passed:
            suggestions = check.get_suggestions()
    """

    def __init__(
        self,
        vram_tracker: VRAMTracker | None = None,
        safety_margin_mb: int = DEFAULT_SAFETY_MARGIN_MB,
        mtp_overhead_mb: int = DEFAULT_MTP_OVERHEAD_MB,
    ) -> None:
        """Initialize VRAMCheck.

        Parameters:
            vram_tracker: VRAMTracker instance (creates one if not provided).
            safety_margin_mb: Extra VRAM buffer required (default 512 MB).
            mtp_overhead_mb: Additional VRAM required for MTP draft head +
                draft KV cache when ``--spec-type draft-mtp`` is in the
                service's ``extra_args`` and vram_mb does not already
                include the drafter (no MTP checkpoint, no ``-md`` /
                ``--model-draft`` file, no ``unit_vars.mtp_vram_included:
                true``; default 1500 MB). Pass 0 to disable MTP-aware
                accounting.
        """
        self._vram_tracker = vram_tracker
        self._safety_margin_mb = safety_margin_mb
        self._mtp_overhead_mb = mtp_overhead_mb
        self._last_suggestions: list[VRAMSuggestion] | None = None

    @property
    def name(self) -> str:
        """Return check name."""
        return "vram"

    def _get_tracker(self) -> VRAMTracker:
        """Get or create VRAMTracker."""
        if self._vram_tracker is None:
            from gpumod.services.vram import VRAMTracker

            self._vram_tracker = VRAMTracker()
        return self._vram_tracker

    async def check(self, service: Service) -> CheckResult:
        """Check if service VRAM fits in available GPU memory.

        Parameters:
            service: Service to validate.

        Returns:
            CheckResult indicating pass/fail with suggestions.
        """
        self._last_suggestions = None

        # Skip for services with no VRAM requirement
        if service.vram_mb <= 0:
            return CheckResult(
                passed=True,
                severity="info",
                message="VRAM check skipped (no VRAM requirement configured)",
            )

        # gpumod-bf7g: iGPU/Vulkan sidecars carve GTT out of system RAM
        # (RAMCheck budgets that); charging them against the discrete GPU's
        # free VRAM blocks a sidecar restart whenever the LLM fills the card.
        if not service.uses_discrete_gpu:
            return CheckResult(
                passed=True,
                severity="info",
                message="VRAM check skipped (iGPU/Vulkan service uses GTT, not discrete VRAM)",
            )

        # Get current VRAM usage
        try:
            tracker = self._get_tracker()
            usage = await tracker.get_usage()
            free_mb = usage.free_mb
            total_mb = usage.total_mb
        except Exception as exc:
            logger.warning("VRAM check failed: %s", exc)
            return CheckResult(
                passed=False,
                severity="warning",
                message=f"Unable to check VRAM: {exc}",
                remediation="Ensure nvidia-smi is available and GPU is accessible.",
            )

        required_mb = service.vram_mb
        # gpumod-lgt: detect embedded MTP and add its draft-context overhead
        # (~1.5 GB for the draft head + draft KV cache). Zero when vram_mb
        # already includes the drafter (MTP checkpoint or a declared
        # -md / --model-draft file, gpumod-hs69.1).
        mtp_overhead = self._compute_mtp_overhead(service)
        required_with_margin = required_mb + mtp_overhead + self._safety_margin_mb

        # Check if it fits
        if required_with_margin <= free_mb:
            msg_parts = [f"VRAM OK: {required_mb} MB required"]
            if mtp_overhead > 0:
                msg_parts.append(f"+{mtp_overhead} MB MTP overhead")
            msg_parts.append(f"+{self._safety_margin_mb} MB margin fits in {free_mb} MB free")
            return CheckResult(
                passed=True,
                severity="info",
                message=" ".join(msg_parts),
            )

        # Doesn't fit - generate suggestions
        suggestions = self._generate_suggestions(service, required_mb, free_mb, total_mb)
        self._last_suggestions = suggestions

        remediation_lines = [
            f"Required: {required_with_margin} MB "
            f"({required_mb} declared"
            + (f" + {mtp_overhead} MTP overhead" if mtp_overhead > 0 else "")
            + f" + {self._safety_margin_mb} margin)",
            f"Available: {free_mb} MB (of {total_mb} MB total)",
            "",
            "Suggestions:",
        ]
        for i, suggestion in enumerate(suggestions, 1):
            remediation_lines.append(f"  {i}. {suggestion.message}")
        remediation_lines.append(
            "  See docs/research/20260525_oom_protection_findings/FINDINGS.md "
            "for the broader pinned-memory freeze class."
        )

        msg = f"VRAM insufficient: {required_with_margin} MB required ({required_mb} declared"
        if mtp_overhead > 0:
            msg += f" + {mtp_overhead} MB MTP overhead"
        msg += f") exceeds {free_mb} MB available"

        return CheckResult(
            passed=False,
            severity="error",
            message=msg,
            remediation="\n".join(remediation_lines),
        )

    def _compute_mtp_overhead(self, service: Service) -> int:
        """Return MTP overhead in MB if the service uses MTP, else 0.

        Detection looks for ``--spec-type draft-mtp`` (or
        ``--spec-type=draft-mtp``) as shell tokens in
        ``extra_config['unit_vars']['extra_args']`` (gpumod-hs69.14; see
        ``_uses_mtp``). Configurable via the
        ``mtp_overhead_mb`` constructor arg; pass 0 to disable entirely.

        A service may override the amount with
        ``unit_vars.mtp_overhead_mb`` (gpumod-aqap) — real drafters are not
        all ~1.5 GB, and over-counting a small one costs the same headroom
        as a real allocation would. The constructor value 0 stays a global
        kill-switch and is checked FIRST, so disabling MTP accounting cannot
        be re-enabled by a preset. The override tunes an existing overhead;
        it must never create one.

        However, if the preset's vram_mb already accounts for the drafter,
        we return 0 to avoid double-counting. That is the case when
        model_path contains "MTP" (MTP checkpoint) or extra_args declares a
        separate draft file via ``-md``, ``--model-draft`` or
        ``--model-draft=`` (gpumod-hs69.1; see ``_declares_draft_model``).

        A preset whose MTP head is embedded in the GGUF can opt out with
        ``unit_vars.mtp_vram_included: true`` (gpumod-q545.1), declaring that
        vram_mb is a measured peak already including the head and its KV.
        The check is strict ``is True``: strings and ints are ignored and the
        overhead is still charged (conservative). Only valid with a measured
        peak; on an estimated vram_mb it under-budgets.
        """
        if self._mtp_overhead_mb <= 0:
            return 0
        try:
            unit_vars = service.extra_config.get("unit_vars", {})
        except AttributeError:
            return 0
        if not isinstance(unit_vars, dict):
            return 0
        extra_args = unit_vars.get("extra_args", "")
        if not isinstance(extra_args, str):
            return 0
        if not _uses_mtp(extra_args):
            # The override tunes an existing overhead; it must never create one.
            return 0
        return self._resolve_mtp_overhead_mb(service, unit_vars)

    def _resolve_mtp_overhead_mb(self, service: Service, unit_vars: dict[str, Any]) -> int:
        """Resolve the effective MTP overhead for one service.

        ``unit_vars`` is a free-form ``dict[str, Any]``, so a typo'd override
        arrives as a string, float or None. Any malformed value falls back to the
        configured default, which can only ever be as strict as current behaviour
        — the alternative (treating garbage as 0) would silently weaken a
        safeguard. ``bool`` is rejected explicitly: ``isinstance(True, int)`` is
        True in Python, so ``mtp_overhead_mb: true`` would otherwise mean 1 MB.
        """
        raw = unit_vars.get("mtp_overhead_mb")
        if raw is None:
            return self._default_mtp_overhead_mb(unit_vars)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            logger.warning(
                "Service %s: ignoring invalid unit_vars.mtp_overhead_mb=%r "
                "(want a non-negative int); using the default",
                getattr(service, "id", "<unknown>"),
                raw,
            )
            return self._default_mtp_overhead_mb(unit_vars)
        # int() rather than a bare `return raw`: unit_vars is dict[str, Any], so mypy
        # --strict sees Any here even after the isinstance guard above.
        return int(raw)

    def _default_mtp_overhead_mb(self, unit_vars: dict[str, Any]) -> int:
        """Default MTP overhead when no valid per-service override is set.

        vram_mb already covers the draft model when the model itself is an
        MTP checkpoint (path contains "MTP", e.g. Qwen3.6-27B-MTP) or a
        separate draft file is declared via -md / --model-draft (e.g.
        Qwen3.8-27B, the Gemma 4 QAT+MTP presets). Adding the overhead
        again would double-count. gpumod-q545.1: an embedded MTP head is
        covered only by an explicit, strictly-boolean opt-in
        (mtp_vram_included is True); strings/ints stay charged.
        """
        extra_args = unit_vars.get("extra_args", "")
        model_path = unit_vars.get("model_path", "")
        vram_already_includes_mtp = (
            unit_vars.get("mtp_vram_included") is True
            or (isinstance(model_path, str) and "MTP" in model_path)
            or _declares_draft_model(extra_args)
        )
        return 0 if vram_already_includes_mtp else self._mtp_overhead_mb

    def get_suggestions(self) -> list[VRAMSuggestion] | None:
        """Get suggestions from last failed check.

        Returns:
            List of VRAMSuggestion if last check failed, else None.
        """
        return self._last_suggestions

    def _generate_suggestions(
        self,
        service: Service,
        required_mb: int,
        available_mb: int,
        total_mb: int,
    ) -> list[VRAMSuggestion]:
        """Generate VRAM reduction suggestions.

        Branches on ``kv_cache_profile`` (gpumod-ja0m):
        - If profile is ``None``: existing scalar heuristic (``for_llamacpp``).
        - If profile present: compound formula for accurate KV savings.
        - When savings insufficient (bounded case): alternative remediation.

        Parameters:
            service: Service that doesn't fit.
            required_mb: Required VRAM in MB.
            available_mb: Available VRAM in MB.
            total_mb: Total GPU VRAM in MB.

        Returns:
            List of suggestions.
        """
        suggestions: list[VRAMSuggestion] = []

        # Extract llama.cpp-specific config
        unit_vars = service.extra_config.get("unit_vars", {})
        kv_cache_profile: Any = getattr(service, "kv_cache_profile", None)

        if isinstance(unit_vars, dict):
            n_gpu_layers = unit_vars.get("n_gpu_layers")
            ctx_size = unit_vars.get("ctx_size")

            if kv_cache_profile is not None:
                # --- Profile-aware path (hybrid models, gpumod-ja0m) ---
                overage = required_mb - available_mb

                # Strategy 1: Layer reduction (same heuristic, always valid)
                if n_gpu_layers is not None and int(n_gpu_layers) > 0 and overage > 0:
                    total_layers = 80  # Default assumption
                    mb_per_layer = required_mb / total_layers
                    layers_to_remove = int(overage / mb_per_layer) + 1
                    suggested_layers = max(0, int(n_gpu_layers) - layers_to_remove)
                    if suggested_layers > 0:
                        estimated = required_mb - (layers_to_remove * mb_per_layer)
                        suggestions.append(
                            VRAMSuggestion(
                                message=(
                                    f"Reduce n_gpu_layers from {n_gpu_layers} "
                                    f"to {suggested_layers} to save "
                                    f"~{layers_to_remove * mb_per_layer:.0f} MB"
                                ),
                                suggested_layers=suggested_layers,
                                estimated_vram_mb=int(estimated),
                            )
                        )

                # Strategy 2: Context reduction via compound formula
                ctx = int(ctx_size or 8192)
                if ctx > 4096 and overage > 0:
                    self._add_profile_ctx_suggestion(
                        suggestions, kv_cache_profile, ctx, required_mb, overage
                    )

            elif n_gpu_layers is not None:
                # --- Existing scalar path (dense models) — UNCHANGED ---
                total_layers = 80  # Default assumption
                suggestion = VRAMSuggestion.for_llamacpp(
                    required_mb=required_mb,
                    available_mb=available_mb,
                    current_layers=int(n_gpu_layers),
                    total_layers=total_layers,
                    ctx_size=int(ctx_size or 8192),
                )
                if suggestion:
                    suggestions.append(suggestion)

        # Generic suggestions
        suggestions.append(
            VRAMSuggestion(
                message="Use a smaller quantization (e.g., Q4_K_S instead of Q4_K_M)",
            )
        )

        suggestions.append(
            VRAMSuggestion(
                message=f"Reduce vram_mb in preset (current: {required_mb} MB)",
            )
        )

        return suggestions

    def _add_profile_ctx_suggestion(
        self,
        suggestions: list[VRAMSuggestion],
        profile: KVCacheProfileLike,
        ctx: int,
        required_mb: int,
        overage: int,
    ) -> None:
        """Add a profile-aware context-reduction suggestion (gpumod-ja0m).

        Uses the compound formula to compute actual KV cache savings from
        halving context. When savings are insufficient because sliding-window
        or TriAttention bounds cap the KV cache, surfaces an alternative
        remediation message instead.

        Parameters:
            suggestions: List to append suggestion to (mutated in place).
            profile: KV cache profile with compound formula fields.
            ctx: Current context size in tokens.
            required_mb: Required VRAM in MB.
            overage: How many MB over available VRAM.
        """
        current_kv = estimate_kv_mb(profile, ctx)
        halved_kv = estimate_kv_mb(profile, ctx // 2)
        savings_mb = current_kv - halved_kv

        if savings_mb >= overage:
            # Sufficient: suggest ctx reduction with accurate savings
            suggestions.append(
                VRAMSuggestion(
                    message=(
                        f"Reduce ctx_size from {ctx} to {ctx // 2} "
                        f"to save ~{savings_mb:.0f} MB of KV cache"
                    ),
                    suggested_ctx_size=ctx // 2,
                    estimated_vram_mb=int(required_mb - savings_mb),
                )
            )
        else:
            # Bounded: ctx reduction insufficient due to architecture limits
            sw = profile.sliding_window
            if sw is not None:
                suggestions.append(
                    VRAMSuggestion(
                        message=(
                            f"This model's KV cache is bounded by "
                            f"sliding_window={sw}; reducing ctx below "
                            f"{sw} saves nothing more — consider a "
                            f"smaller quantization instead."
                        ),
                    )
                )
            else:
                suggestions.append(
                    VRAMSuggestion(
                        message=(
                            "Context reduction insufficient — consider "
                            "a smaller quantization instead."
                        ),
                    )
                )
