"""Guard tests for the Qwen4 retune llama.cpp presets S1/S3/S4 (gpumod-bqt2.3, Part B).

Epic gpumod-bqt2 re-benches Qwen4-35B-A3B against qwen38-27b-pi-q4xl-mtp. Each new preset
changes ONE thing from the q545 thinking preset ``qwen4-35b-a3b-iq4xs`` (C1 smoke ladder,
docs/benchmarks/20261205_qwen4_retune_vs_qwen38pi/smoke/ladder.md):

- S1 ``qwen4-35b-a3b-iq4xs-low``: ``--chat-template-kwargs '{"reasoning_effort":"low"}'``.
- S3 ``qwen4-35b-a3b-iq4xs-e8``: ``--ple`` engram Q8_0 (lazy CPU mmap).
- S4 ``qwen4-35b-a3b-iq4nl-e8``: UD-IQ4_NL shard 1 + ``--ple`` engram Q8_0, ctx 147456.

The numbers in ``ARMS`` are the adopted rows of ``smoke/probes.jsonl`` (2026-12-06), and
``test_arms_match_adopted_probe_rows`` re-reads that file so the table cannot drift.
"""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from gpumod.benchmarks.coding.sampler_config import get_config
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.preflight.vram_check import VRAMCheck
from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader
from tests.unit.egpu_vram_budget import IDLE_FREE_MB_CURRENT_DRIVER, prod_preflight_required_mb

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS_ROOT = _REPO_ROOT / "presets"
_LLM_DIR = _PRESETS_ROOT / "llm"
_PROBES = _REPO_ROOT / "docs/benchmarks/20261205_qwen4_retune_vs_qwen38pi/smoke/probes.jsonl"

# gpumod-jvzz: presets pin builds by tag; this TEST host map renders them
# without touching the live ~/.config/gpumod/llamacpp-bins.yaml.
_QWEN4_BUILD_TAG = "muse-1.1.1"
_TAG_MAP_SETTINGS: dict[str, Any] = {
    "llamacpp_bin_map": {
        "muse-1.1.1": "/opt/test-builds/muse-1.1.1/llama-server",
        "muse-1.1.1-native": "/opt/test-builds/muse-1.1.1-native/llama-server",
        "v1.1.0": "/opt/test-builds/v1.1.0/llama-server",
        "v1.2.0": "/opt/test-builds/v1.2.0/llama-server",
        "reasoning-5839ba3": "/opt/test-builds/reasoning-5839ba3/llama-server",
        "latest": "/opt/test-builds/latest/llama-server",
    },
    "llamacpp_bin_map_path": "~/.config/gpumod/llamacpp-bins.yaml",
}
_QWEN4_DIR = "$HOME/bin/models/Qwen4-35B-A3B"
_XS_SHARD_1 = f"{_QWEN4_DIR}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
_NL_SHARD_1 = f"{_QWEN4_DIR}/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf"
_ENGRAM_Q8 = f"{_QWEN4_DIR}/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
_BASE = "qwen4-35b-a3b-iq4xs"  # the q545 thinking preset every arm derives from

_FULL_OFFLOAD = 999
_CTX_FLOOR = 131072  # E2
_MIN_FREE_MB = 1024  # RAMCheck's fixed floor
# Lowest idle MemAvailable measured before any ladder probe on the blank host (ladder.md).
_IDLE_MEMAVAIL_MIN_MB = 20978
# llama-server's host prompt cache cap (--cache-ram default); rung (d) found it, not
# engram paging, behind most of the long-prompt MemAvailable drop.
_PROMPT_CACHE_CAP_MB = 8192

_ENGRAM_ON_CPU = ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
_THINKING_RECIPE = {"--temp": "1.0", "--top-p": "0.95", "--top-k": "20", "--min-p": "0.0"}


@dataclass(frozen=True)
class Arm:
    port: int
    model_path: str
    ple: str | None
    effort: str | None  # reasoning_effort kwarg; None = template default (high)
    ctx: int
    peak_mb: int  # vram_peak_mb of the adopted probe row
    free_mb: int  # vram_free_mb of the adopted probe row
    kv_per_1k: int  # (KV + indexer KV) / ctx * 1024, rounded
    ramcheck_mb: int  # gpumod-8dk2 corrected RAMCheck size (shard 1 + mapped engram)
    peak_delta_mb: int  # MemAvailable before start - minimum seen (adopted row)
    rss_8k_mib: int  # server VmRSS after the 8K smoke (adopted row)
    factor: float  # unit_vars.mmap_overhead_factor
    label: str  # adopted probe row label


ARMS: dict[str, Arm] = {
    # effort_low_212992: KV 2210 + indexer 552.5 MiB at 212992.
    "qwen4-35b-a3b-iq4xs-low": Arm(
        7131, _XS_SHARD_1, None, "low", 212992, 22930, 1152, 13,
        30552, 21505 - 12807, 1482, 0.6, "effort_low_212992",
    ),
    # xs_q8_lazy_212992: same KV; the engram table costs no VRAM.
    "qwen4-35b-a3b-iq4xs-e8": Arm(
        7132, _XS_SHARD_1, _ENGRAM_Q8, None, 212992, 22928, 1154, 13,
        40318, 22110 - 16606, 1474, 0.3, "xs_q8_lazy_212992",
    ),
    # nl_q8_lazy_147456_needles: KV 1530 + indexer 382.5 MiB at 147456.
    "qwen4-35b-a3b-iq4nl-e8": Arm(
        7133, _NL_SHARD_1, _ENGRAM_Q8, None, 147456, 22906, 1176, 13,
        41334, 22574 - 17348, 1337, 0.3, "nl_q8_lazy_147456_needles",
    ),
}  # fmt: skip
_IDS = sorted(ARMS)


def _file(preset_id: str) -> Path:
    return _LLM_DIR / f"{preset_id}.yaml"


def _raw(preset_id: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(_file(preset_id).read_text())
    return data


def _raw_tokens(preset_id: str) -> list[str]:
    return shlex.split(_raw(preset_id)["unit_vars"]["extra_args"])


def _flag(tokens: list[str], flag: str) -> str | None:
    if flag not in tokens:
        return None
    return tokens[tokens.index(flag) + 1]


def _without(tokens: list[str], *flags: str) -> list[str]:
    """``tokens`` minus each ``flag`` and the value that follows it."""
    out: list[str] = []
    skip = False
    for tok in tokens:
        if skip:
            skip = False
            continue
        if tok in flags:
            skip = True
            continue
        out.append(tok)
    return out


def _service(preset_id: str) -> Any:
    loader = PresetLoader()
    return loader.to_service(loader.load_file(_file(preset_id)))


def _render(preset_id: str) -> str:
    service = _service(preset_id)
    return TemplateEngine().render_service_unit(
        service, _TAG_MAP_SETTINGS, unit_vars=service.extra_config.get("unit_vars")
    )


def _adopted_rows() -> dict[str, dict[str, Any]]:
    rows = [json.loads(line) for line in _PROBES.read_text().splitlines() if line.strip()]
    adopted = [r for r in rows if r.get("adopted") is True]
    ids = [r["arm_id"] for r in adopted]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, f"more than one adopted probe row for {dupes} (verdict.py refuses this)"
    return {r["arm_id"]: r for r in adopted}


@pytest.mark.parametrize("preset_id", _IDS)
class TestRetuneCommonBlock:
    def test_preset_loads_via_loader(self, preset_id: str) -> None:
        preset = PresetLoader().load_file(_file(preset_id))
        assert preset.id == preset_id
        assert preset.port == ARMS[preset_id].port
        assert preset.driver == "llamacpp"
        assert preset.preflight_required is True

    def test_load_directory_does_not_silently_skip(self, preset_id: str) -> None:
        presets = PresetLoader().load_directory(_PRESETS_ROOT)
        assert preset_id in [p.id for p in presets]

    def test_driver_flags_under_unit_vars(self, preset_id: str) -> None:
        raw = _raw(preset_id)
        uv = raw["unit_vars"]
        for key in (
            "model_path",
            "context_size",
            "n_gpu_layers",
            "llamacpp_bin_tag",
            "extra_args",
        ):
            assert key in uv, key
        assert uv["jinja"] is True
        assert raw["model_path"] == uv["model_path"] == ARMS[preset_id].model_path

    def test_llamacpp_bin_tag_pinned_to_qwen4_build(self, preset_id: str) -> None:
        assert _raw(preset_id)["unit_vars"]["llamacpp_bin_tag"] == _QWEN4_BUILD_TAG

    def test_explicit_full_offload(self, preset_id: str) -> None:
        assert _raw(preset_id)["unit_vars"]["n_gpu_layers"] == _FULL_OFFLOAD
        assert f"--n-gpu-layers {_FULL_OFFLOAD}" in _render(preset_id)

    def test_adopted_ctx_kv_parallel_1(self, preset_id: str) -> None:
        arm = ARMS[preset_id]
        raw = _raw(preset_id)
        assert raw["context_size"] == raw["unit_vars"]["context_size"] == arm.ctx
        tokens = _raw_tokens(preset_id)
        assert _flag(tokens, "--cache-type-k") == "q8_0"
        assert _flag(tokens, "--cache-type-v") == "q8_0"
        assert _flag(tokens, "--parallel") == "1"
        assert f"--ctx-size {arm.ctx}" in _render(preset_id)

    def test_ctx_at_least_floor(self, preset_id: str) -> None:
        assert _raw(preset_id)["context_size"] >= _CTX_FLOOR

    def test_kv_cache_per_1k_matches_measured(self, preset_id: str) -> None:
        assert _raw(preset_id)["kv_cache_per_1k"] == ARMS[preset_id].kv_per_1k

    def test_port_unique_across_presets(self, preset_id: str) -> None:
        port = ARMS[preset_id].port
        others = (
            p for p in _PRESETS_ROOT.rglob("*.yaml") if p.resolve() != _file(preset_id).resolve()
        )
        taken = {yaml.safe_load(p.read_text()).get("port") for p in others}
        assert port not in taken

    def test_alias_matches_id(self, preset_id: str) -> None:
        assert _flag(_raw_tokens(preset_id), "--alias") == preset_id

    def test_raw_yaml_has_no_home_path(self, preset_id: str) -> None:
        text = _file(preset_id).read_text()
        assert "/home/" not in text
        home = os.path.expanduser("~")
        if home not in ("", "/", "~"):
            assert home not in text
        for path in re.findall(r"\S*/bin/\S*", text):
            assert path.lstrip("'\"").startswith("$HOME/"), path

    def test_no_placeholder_vram_values(self, preset_id: str) -> None:
        text = _file(preset_id).read_text()
        assert not re.search(r"#\s*estimate|\bTODO\b|\bTBD\b", text, re.IGNORECASE)
        assert re.search(r"^vram_mb: \d+\s+# measured \d{4}-\d{2}-\d{2}", text, re.MULTILINE)
        assert re.search(r"^kv_cache_per_1k: \d+\s+# measured", text, re.MULTILINE)

    def test_vram_mb_matches_measured_peak(self, preset_id: str) -> None:
        peak = ARMS[preset_id].peak_mb
        assert peak + 300 <= _raw(preset_id)["vram_mb"] <= peak + 400

    def test_vram_fits_with_margin_and_mtp_overhead(self, preset_id: str) -> None:
        service = _service(preset_id)
        overhead = VRAMCheck()._compute_mtp_overhead(service)
        assert overhead == 0
        # Real prod preflight on the current driver (tests/unit/egpu_vram_budget.py).
        assert prod_preflight_required_mb(service) <= IDLE_FREE_MB_CURRENT_DRIVER

    def test_registry_entry_matches_preset(self, preset_id: str) -> None:
        spec = REGISTRY[preset_id]
        preset = PresetLoader().load_file(_file(preset_id))
        assert spec.id == spec.service_id == preset.id
        assert spec.port == preset.port
        assert spec.file == Path(ARMS[preset_id].model_path).name
        assert spec.sampler == get_config("qwen4_thinking")

    def test_no_pinned_default_and_localhost(self, preset_id: str) -> None:
        uv = _raw(preset_id)["unit_vars"]
        assert "no_pinned" not in uv
        assert "host" not in uv
        rendered = _render(preset_id)
        assert "--host 127.0.0.1" in rendered
        assert 'Environment="GGML_CUDA_NO_PINNED=1"' in rendered

    def test_engram_on_cpu_lazy_mmap(self, preset_id: str) -> None:
        tokens = _raw_tokens(preset_id)
        start = tokens.index("--load-mode")
        assert tokens[start : start + len(_ENGRAM_ON_CPU)] == _ENGRAM_ON_CPU

    def test_thinking_recipe_flags(self, preset_id: str) -> None:
        tokens = _raw_tokens(preset_id)
        for flag, value in _THINKING_RECIPE.items():
            assert _flag(tokens, flag) == value, flag
        assert "--reasoning" not in tokens
        assert "--presence-penalty" not in tokens

    def test_no_mtp_unless_adopted(self, preset_id: str) -> None:
        # Every adopted ladder row ran nmax 0; MTP is a finalist-only option (C5).
        assert _adopted_rows()[preset_id]["nmax"] == 0
        tokens = _raw_tokens(preset_id)
        for flag in ("--spec-type", "--spec-draft-n-max", "-md", "--model-draft", "-ctkd"):
            assert flag not in tokens, flag
        assert "mtp_vram_included" not in _raw(preset_id)["unit_vars"]

    def test_no_flash_attn_flag(self, preset_id: str) -> None:
        assert "flash_attn" not in _raw(preset_id)["unit_vars"]
        assert "--flash-attn" not in _render(preset_id)

    def test_arms_match_adopted_probe_rows(self, preset_id: str) -> None:
        arm = ARMS[preset_id]
        row = _adopted_rows()[preset_id]
        assert row["label"] == arm.label
        assert row["status"] == "ok"
        assert row["engine"] == "llamacpp"
        assert row["lazy"] == "on"
        assert (row["ctx"], row["vram_peak_mb"], row["vram_free_mb"]) == (
            arm.ctx,
            arm.peak_mb,
            arm.free_mb,
        )
        assert row["memavail_before_mb"] - row["memavail_min_mb"] == arm.peak_delta_mb
        assert row["rss_8k_mib"] == arm.rss_8k_mib
        assert (row["effort"] or None) == arm.effort
        assert row["ple"] == (arm.ple.replace("$HOME", "~") if arm.ple else None)
        found = sorted(n["depth"] for n in row["needles"] if n["found"] and n["ctx"] == arm.ctx)
        assert found == [0.1, 0.5, 0.9]

    def test_mmap_factor_covers_measured_engram_drop(self, preset_id: str) -> None:
        arm = ARMS[preset_id]
        assert _raw(preset_id)["unit_vars"]["mmap_overhead_factor"] == arm.factor
        required = arm.factor * arm.ramcheck_mb + _MIN_FREE_MB
        # Pushback 5: covers the measured peak drop ...
        assert required >= arm.peak_delta_mb + _MIN_FREE_MB
        # ... and the worst case rung (d) names: a full prompt cache + the 8K working set.
        assert required >= _PROMPT_CACHE_CAP_MB + arm.rss_8k_mib + _MIN_FREE_MB
        # ... while RAMCheck still lets the arm start on the blank eGPU host.
        assert required < _IDLE_MEMAVAIL_MIN_MB

    def test_ramcheck_size_is_the_ple_aware_size(self, preset_id: str) -> None:
        # The ARMS sizes are gpumod-8dk2's corrected sizes; recompute from the files
        # when they are present on this machine.
        from gpumod.preflight.ram_check import RAMCheck

        _, size = RAMCheck()._get_model_file_size_mb(_service(preset_id))
        if size is None:
            pytest.skip("model files not present on this machine")
        assert size == ARMS[preset_id].ramcheck_mb


class TestRetuneArmSpecific:
    def test_effort_low_only_on_s1(self) -> None:
        for preset_id, arm in ARMS.items():
            kwargs = _flag(_raw_tokens(preset_id), "--chat-template-kwargs")
            if arm.effort is None:
                assert kwargs is None, preset_id
            else:
                assert json.loads(kwargs or "{}") == {"reasoning_effort": arm.effort}

    def test_reasoning_effort_off_pairs_with_enable_thinking_false(self) -> None:
        # Ladder (a): reasoning_effort "off" alone makes the Qwen4 template refuse to
        # load ("Conflicting thinking settings"); the server never starts.
        for path in _LLM_DIR.glob("qwen4-35b-a3b-*.yaml"):
            tokens = shlex.split(yaml.safe_load(path.read_text())["unit_vars"]["extra_args"])
            kwargs = json.loads(_flag(tokens, "--chat-template-kwargs") or "{}")
            if kwargs.get("reasoning_effort") == "off":
                assert kwargs.get("enable_thinking") is False, path.name

    def test_ple_path_points_at_engram_dir_and_is_home_relative(self) -> None:
        for preset_id, arm in ARMS.items():
            ple = _flag(_raw_tokens(preset_id), "--ple")
            assert ple == arm.ple, preset_id
            if ple is not None:
                assert ple.startswith(f"{_QWEN4_DIR}/engram/")

    def test_each_arm_changes_one_thing_from_the_q545_preset(self) -> None:
        base = _without(_raw_tokens(_BASE), "--alias")
        for preset_id in ARMS:
            tokens = _without(_raw_tokens(preset_id), "--alias", "--chat-template-kwargs", "--ple")
            assert tokens == base, preset_id
        base_uv = _raw(_BASE)["unit_vars"]
        skip = {"extra_args", "model_path", "context_size", "mmap_overhead_factor"}
        for preset_id in ARMS:
            uv = _raw(preset_id)["unit_vars"]
            assert {k: v for k, v in uv.items() if k not in skip} == {
                k: v for k, v in base_uv.items() if k not in skip
            }, preset_id
