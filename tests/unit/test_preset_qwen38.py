"""Guard tests for the Qwen3.8-27B UD-IQ3_XXS + MTP preset + bench registry entry (gpumod-w9of).

Three failure classes these tests exist to catch, all of which are SILENT without them:

1. **Silent skip.** ``PresetConfig`` is ``extra="forbid"`` and ``name`` has no default, so a
   stray or missing key raises ``ValidationError`` — which ``PresetLoader.load_directory``
   catches, logs as a warning and *skips*. Preset sync then deletes the service. Nothing
   fails loudly. Hence ``test_load_directory_does_not_silently_skip``.
2. **Unstartable VRAM declaration.** ``VRAMCheck`` adds an MTP overhead for any service
   whose ``extra_args`` contains ``--spec-type draft-mtp``, plus a safety margin, and
   compares the sum against *free* VRAM — so a too-large ``vram_mb`` fails every start
   forever. This preset overrides the flat 1500 MB default down to the drafter's real
   993 MB (gpumod-aqap). Hence ``test_vram_declaration_is_satisfiable_on_this_card`` and
   ``test_mtp_override_is_cheaper_than_the_flat_default``.
3. **Over-configured llama.cpp recipe.** Forcing ``--flash-attn`` + q8 KV + ``--parallel``
   collapsed Gemma 12B decode to ~4 t/s on 2026-07-17. The Unsloth recipe is sampler-only.
   Hence ``test_minimal_recipe_*``.
4. **Silent CPU fallback.** ``-ngl`` reads as *auto* on llama.cpp b9784, so the ``-fit``
   auto-fitter picks the layer count. Measured 2026-08-21: it left this 27B mostly on CPU
   at 2.07 t/s / 37 s TTFT / 0-100 on every level, with no error — an entire benchmark run
   wasted. Hence ``test_full_offload_is_forced_and_never_left_to_the_auto_fitter``
   (gpumod-cq3p).

Plus flat-vs-nested (the template reads driver flags *only* from ``unit_vars``), the stale
``llama.cpp-latest`` path that does not exist on this host, and the public-repo PII rule
($HOME, never a literal home path).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gpumod.benchmarks.coding.sampler_config import THINKING_CODING
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.preflight.vram_check import (
    DEFAULT_MTP_OVERHEAD_MB,
    DEFAULT_SAFETY_MARGIN_MB,
    MTP_FLAG_MARKER,
)
from gpumod.templates.presets import PresetLoader
from tests.unit.bench_port_allowance import assert_no_unallowed_port_collisions

_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets" / "llm"
_PRESET_FILE = _PRESETS_DIR / "qwen38-27b-iq3xxs.yaml"
_ID = "qwen38-27b-iq3xxs"
_PORT = 7129
_MODEL_DIR = "$HOME/bin/models/qwen38-27b/"
_CTX = 49152
_VRAM_MB = 14350
_MTP_OVERHEAD_MB = 993  # llama.cpp's own load-time estimate for this drafter
# GPUMOD_VRAM_SAFETY_MARGIN_MB the operator must set for this preset to pass preflight.
# At the 512 default the requirement is 15855 > 15680 free and the service never starts.
_REQUIRED_MARGIN_MB = 256

# The preflight ceiling is FREE VRAM, not the card total. VRAMCheck compares against
# `memory.free`, and on this card `used + free` never reaches the 16380 MiB total —
# several hundred MiB are driver-reserved and never show up as free. Asserting against
# the 16380 total would let an unstartable vram_mb pass this test forever.
# 15806 MiB is the value MEASURED on 2026-08-21 with both k3s GPU pods scaled to 0
# ("card ready: free=15806 MiB"), replacing an earlier 15897 assumption. Deliberately the
# conservative of the two readings — llama.cpp's own device_info reported 15680 MiB free
# a moment later, so anything that only fits at 15897 does not really fit.
IDLE_FREE_MB = 15806

# The 2026-07-17 incident set: this exact combination collapsed Gemma 12B decode
# to ~4 t/s. None of it may appear in extra_args.
_FORBIDDEN_FLAGS = (
    "--flash-attn",
    "--cache-type-k",
    "--cache-type-v",
    "--parallel 2",
    "--cont-batching",
)


def _unit_vars() -> dict[str, object]:
    """Raw ``unit_vars`` mapping, BEFORE ``expandvars`` — so ``$HOME`` is still literal."""
    return dict(yaml.safe_load(_PRESET_FILE.read_text())["unit_vars"])


class TestQwen38Preset:
    def test_preset_loads_via_loader(self) -> None:
        preset = PresetLoader().load_file(_PRESET_FILE)
        assert preset.id == _ID
        assert preset.port == _PORT
        assert preset.driver == "llamacpp"
        assert preset.preflight_required is True
        # ctx 49152, not the native 262144: at 64 MiB/1k the native context would ask
        # for ~16 GiB of KV alone. 49152 is the smallest value that covers the measured
        # AgentWorld prompts PLUS their 2048-token answer budget (mcp 44517 + 2048).
        assert preset.context_size == _CTX
        assert preset.kv_cache_per_1k == 64
        assert preset.vram_mb == _VRAM_MB
        assert preset.startup_timeout == 240

    def test_load_directory_does_not_silently_skip(self) -> None:
        """extra="forbid" guard: an unknown/missing key is a warning + skip, not an error."""
        presets = PresetLoader().load_directory(_PRESETS_DIR)
        assert _ID in [p.id for p in presets]

    def test_driver_flags_nested_under_unit_vars(self) -> None:
        uv = _unit_vars()
        for key in (
            "model_path",
            "context_size",
            "n_gpu_layers",
            "jinja",
            "llamacpp_bin_tag",
            "extra_args",
        ):
            assert key in uv, f"{key} must live under unit_vars (the template reads it there)"
        assert uv["n_gpu_layers"] == -1
        assert uv["jinja"] is True
        # to_service() drops the top-level context_size, so the unit_vars copy is the
        # one that reaches --ctx-size.
        assert uv["context_size"] == _CTX

    def test_vram_declaration_is_satisfiable_on_this_card(self) -> None:
        """The test that would have caught the brief's 15000.

        ``--spec-type draft-mtp`` in extra_args is what makes VRAMCheck add an MTP
        overhead (vram_check.py ``_compute_mtp_overhead``), on top of which the safety
        margin is applied — so the declared vram_mb must EXCLUDE the drafter. Constants
        are imported, never retyped, so a change upstream fails here.
        """
        preset = PresetLoader().load_file(_PRESET_FILE)
        assert preset.vram_mb is not None
        override = _unit_vars()["mtp_overhead_mb"]
        assert override == _MTP_OVERHEAD_MB
        required = preset.vram_mb + _MTP_OVERHEAD_MB + _REQUIRED_MARGIN_MB
        assert required <= IDLE_FREE_MB, (
            f"preflight would require {required} MB against {IDLE_FREE_MB} MB of free VRAM"
            " — unstartable"
        )
        # Never ask the operator for a LOOSER margin than gpumod's own default: that would
        # mean the preset only fits by weakening a safeguard, which is the trade gpumod-aqap
        # exists to avoid.
        assert _REQUIRED_MARGIN_MB <= DEFAULT_SAFETY_MARGIN_MB

    def test_mtp_override_is_cheaper_than_the_flat_default(self) -> None:
        """gpumod-aqap: the override only earns its keep by being honest AND smaller.

        If it ever equalled or exceeded DEFAULT_MTP_OVERHEAD_MB the declaration could just
        use the default, and this preset would not fit at all.
        """
        override = _unit_vars()["mtp_overhead_mb"]
        assert isinstance(override, int)
        # bool is an int subclass, and `mtp_overhead_mb: true` would mean 1 MB.
        assert not isinstance(override, bool)
        assert 0 < override < DEFAULT_MTP_OVERHEAD_MB

    def test_full_offload_is_forced_and_never_left_to_the_auto_fitter(self) -> None:
        """gpumod-cq3p, measured the hard way: the fitter cost a whole benchmark run.

        With ``-ngl`` reading as ``auto`` on b9784, the fitter left a 27B mostly on CPU —
        2.07 t/s, 37 s TTFT, 0/100 on every coding level, and no error message. ``--fit off``
        makes llama.cpp honour these arguments or fail loudly instead of degrading silently,
        and ``--spec-draft-ngl`` must then be pinned too because the drafter's layer count
        ALSO defaults to ``auto`` — drafting on CPU would erase MTP's benefit while still
        paying its VRAM.
        """
        args = str(_unit_vars()["extra_args"])
        assert "--fit off" in args
        assert "--spec-draft-ngl 999" in args

    def test_benchmark_overheads_are_disabled(self) -> None:
        """The prompt cache and context checkpoints are pure cost for this workload.

        The 2026-08-21 run logged repeated 150-800 MiB checkpoint save/restore cycles
        between unrelated benchmark prompts, on top of an 8192 MiB host-RAM prompt-cache
        budget — on a host where RAM, not VRAM, is usually the binding constraint.
        """
        args = str(_unit_vars()["extra_args"])
        assert "--cache-ram 0" in args
        assert "--ctx-checkpoints 0" in args

    def test_mtp_marker_present_for_overhead_detection(self) -> None:
        assert MTP_FLAG_MARKER in _unit_vars()["extra_args"]  # type: ignore[operator]

    @pytest.mark.parametrize("flag", _FORBIDDEN_FLAGS)
    def test_minimal_recipe_forbids_flag(self, flag: str) -> None:
        """2026-07-17: FA on + q8 KV + --parallel collapsed Gemma 12B decode to ~4 t/s.

        The Unsloth recipe is sampler-only; every flag here is a known regression.
        """
        assert flag not in _unit_vars()["extra_args"]  # type: ignore[operator]

    def test_minimal_recipe_keeps_parallel_1_and_leaves_flash_attn_unset(self) -> None:
        """``--parallel 1`` is not decorative, and ``flash_attn`` must stay unset.

        ``--parallel`` on the pinned b9784 defaults to ``-1`` (auto), NOT 1 — so dropping
        the flag as "redundant" changes behaviour twice over on this hybrid-linear model:
        the 48 linear/SSM layers allocate their recurrent state PER SLOT (150 MiB at one
        slot, 299 MiB at two, against ~337 MiB of projected VRAM slack), and ``--ctx-size``
        is the total KV budget shared across slots, so >1 slot shrinks the per-request
        context below the 49152 the measured mcp/swe prompts need. Hence an explicit
        assertion rather than trusting the default.

        ``flash_attn`` unset => the template emits nothing => llama.cpp's own ``auto``.
        """
        uv = _unit_vars()
        assert "--parallel 1" in uv["extra_args"]  # type: ignore[operator]
        assert "flash_attn" not in uv

    def test_no_stale_llamacpp_latest_path(self) -> None:
        """The preset names its build by TAG; the laguna build's stale tree name
        ($HOME/bin/llama.cpp-latest, laguna's binary) never leaks into this file."""
        uv = _unit_vars()
        assert uv["llamacpp_bin_tag"] == "reasoning-5839ba3"
        assert "llamacpp_bin" not in uv  # the escape hatch stays unused here
        # Also catch it leaking into extra_args or a header comment.
        assert "llama.cpp-latest" not in _PRESET_FILE.read_text()

    def test_paths_use_home_variable_not_literal_home(self) -> None:
        """PII: the remote is a PUBLIC repo and a force-push does not un-publish."""
        text = _PRESET_FILE.read_text()
        assert "/home/" not in text
        uv = _unit_vars()
        assert str(uv["model_path"]).startswith("$HOME/")
        for token in str(uv["extra_args"]).split():
            if token.endswith(".gguf"):
                assert token.startswith("$HOME/"), f"{token} must be $HOME-relative"
        # Local-only benchmark: keep the default 127.0.0.1 bind.
        assert "0.0.0.0" not in text  # noqa: S104
        # dGPU keeps the template's GGML_CUDA_NO_PINNED=1 default (anti-freeze);
        # laguna's no_pinned: false is eGPU-specific. Fully offloaded => CUDA's
        # default mmap_overhead_factor 0.9 is the honest one.
        assert "no_pinned" not in uv
        assert "mmap_overhead_factor" not in uv

    def test_port_7129_not_taken_by_other_preset(self) -> None:
        # Ports ARE intentionally shared between mutually exclusive twins (7070 x7),
        # so the guard is "7129 collides with nothing", not global uniqueness.
        # Recursive over presets/ and over BOTH extensions: the loader accepts .yml too,
        # and presets/embedding + presets/speech bind ports on the same host, so a
        # non-recursive presets/llm/*.yaml glob would miss a real collision.
        others = (
            p
            for ext in ("*.yaml", "*.yml")
            for p in _PRESETS_DIR.parent.rglob(ext)
            if p != _PRESET_FILE
        )
        # Tolerate a non-mapping YAML under presets/ (a list, a scalar, an empty file):
        # this test exists to catch a PORT COLLISION, so it must not turn an unrelated
        # stray file into an AttributeError and hide that signal.
        # gpumod-jbi3: uniqueness holds EXCEPT the declared bench shared-twin
        # ports (tests/unit/bench_port_allowance.py, operator ruling).
        taken: dict[str, int] = {}
        for other in others:
            doc = yaml.safe_load(other.read_text())
            if isinstance(doc, dict) and isinstance(doc.get("port"), int):
                taken[other.stem] = doc["port"]
        assert_no_unallowed_port_collisions(_PORT, _PRESET_FILE.stem, taken)

    def test_model_files_referenced_are_consistent(self) -> None:
        """The MTP drafter must sit beside the weights (string-only, never stat())."""
        uv = _unit_vars()
        args = str(uv["extra_args"]).split()
        assert str(uv["model_path"]).startswith(_MODEL_DIR)
        draft = args[args.index("--model-draft") + 1]
        assert draft.startswith(_MODEL_DIR)
        assert "MTP/" in draft

    def test_vision_is_deliberately_off(self) -> None:
        """Vision was REMOVED 2026-08-21 and must not drift back in silently.

        ``mmproj-BF16`` costs 1161 MiB by llama.cpp's own worst-case estimate, and neither
        benchmark suite sends an image: the coding levels are text prompts and
        AgentWorldBench is text-only. That 1161 MiB is exactly what buys ctx 24576 -> 49152,
        which is what brings the measured mcp (44517) and swe (41938) prompts into scope.
        So re-adding vision is not a free change — it costs two AgentWorld domains, and the
        VRAM budget in the preset header has to be redone with it.
        """
        args = str(_unit_vars()["extra_args"])
        assert "--mmproj" not in args
        assert "--image-max-tokens" not in args


class TestQwen38Registry:
    def test_registry_entry_matches_preset(self) -> None:
        spec = REGISTRY[_ID]
        preset = PresetLoader().load_file(_PRESET_FILE)
        assert spec.port == preset.port
        assert spec.service_id == preset.id
        assert spec.file == "Qwen3.8-27B-UD-IQ3_XXS.gguf"
        assert spec.repo == "unsloth/Qwen3.8-27B-GGUF"
        assert spec.quant == "UD-IQ3_XXS"
        assert spec.architecture == "dense-27B-hybrid-linear+mtp"

    def test_uses_thinking_coding_sampler_for_comparability(self) -> None:
        """Deliberate divergence from the model card's thinking sampler (temp 1.0).

        Every prior Qwen arm was benchmarked with THINKING_CODING; cross-benchmark
        comparability wins over the card default. The preset's server-side flags keep
        the card values — the runner's per-request sampler overrides them anyway.
        """
        spec = REGISTRY[_ID]
        assert spec.sampler is THINKING_CODING
        assert spec.sampler.temperature == 0.6
        assert spec.sampler.top_p == 0.95
        assert spec.sampler.top_k == 20
        assert spec.sampler.min_p == 0.0
        assert spec.sampler.repetition_penalty == 1.0

    def test_defaults_left_alone(self) -> None:
        spec = REGISTRY[_ID]
        assert spec.normalizer is None
        assert spec.max_tokens == 32768

    def test_spec_file_matches_preset_model_path_basename(self) -> None:
        """Catches a GGUF rename drifting the registry and the preset apart."""
        model_path = str(_unit_vars()["model_path"])
        assert model_path.rsplit("/", maxsplit=1)[-1] == REGISTRY[_ID].file
