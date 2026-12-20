"""Guard tests for the 3 Qwen4 bench-arm presets + registry entries (gpumod-q545.3).

Epic gpumod-q545 benches Qwen4-35B-A3B UD-IQ4_XS (thinking and non-thinking) against a
twin of the hs69 pick qwen38-27b-pi-q4xl-mtp. All three arms run on the side-by-side
llama.cpp v1.1.1 build (the first release with Qwen4 support, ggml-org/llama.cpp#33626).
The pi twin is the pi preset with only the binary, port and alias changed, so a build
difference cannot pass for a model difference (the q545.2 smoke measured none: 62.2 vs 62.1 t/s).

The Qwen4 values come from the q545.2 smoke ladder
(docs/benchmarks/20261204_qwen4_35b_a3b_vs_qwen38pi/smoke/qwen4_ladder.md):
the Unsloth recipe (engram shard 2 mmapped lazily on the CPU) at 212992 ctx with q8_0 K/V and
--parallel 1, and NO MTP. With MTP the GPU never kept 1000 MiB free at >= 163840 context, and at
131072 MTP lost more prefill than it gained in decode.

PresetConfig is extra="forbid" and llamacpp.service.j2 reads driver flags only from
unit_vars, so a misplaced field passes yaml.safe_load yet is skipped by
PresetLoader.load_directory. PresetLoader expands $HOME in every unit_vars string, so the
privacy check scans the RAW YAML text.
"""

from __future__ import annotations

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
from tests.unit.bench_port_allowance import assert_no_unallowed_port_collisions
from tests.unit.egpu_vram_budget import IDLE_FREE_MB_CURRENT_DRIVER, prod_preflight_required_mb

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS_ROOT = _REPO_ROOT / "presets"
_LLM_DIR = _PRESETS_ROOT / "llm"

# gpumod-jvzz: presets pin builds by tag; this TEST host map renders them
# without touching the live ~/.config/gpumod/llamacpp-bins.yaml.
_QWEN4_BUILD_TAG = "muse-1.1.1"
_HS69_BUILD_TAG = "v1.1.0"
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
_MODELS = "$HOME/bin/models"
_QWEN4_SHARD_1 = f"{_MODELS}/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
_PI = "qwen38-27b-pi-q4xl-mtp"
_PI_TWIN = "qwen38-27b-pi-q4xl-mtp-nb"
_Q4_THINK = "qwen4-35b-a3b-iq4xs"
_Q4_NOTHINK = "qwen4-35b-a3b-iq4xs-nothink"
_QWEN4_IDS = (_Q4_THINK, _Q4_NOTHINK)

# Explicit full offload (> any arm's layer count); "-1" is AUTO (--fit) in v1.1.x.
_FULL_OFFLOAD = 999

# Unsloth Qwen4 recipe (https://unsloth.ai/docs/models/qwen4).
_ENGRAM_ON_CPU = ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"]
_THINKING_RECIPE = {"--temp": "1.0", "--top-p": "0.95", "--top-k": "20", "--min-p": "0.0"}
_NOTHINK_RECIPE = {
    "--reasoning": "off",
    "--temp": "0.7",
    "--top-p": "0.8",
    "--top-k": "20",
    "--min-p": "0.0",
    "--presence-penalty": "1.5",
}


@dataclass(frozen=True)
class Arm:
    port: int
    model_path: str
    sampler: str  # get_config() key
    ctx: int
    kv: str  # --cache-type-k and --cache-type-v
    peak_mb: int  # measured peak at the adopted config (smoke/probes.jsonl, 2026-12-04)
    kv_per_1k: int  # MiB per 1K tokens: target KV (+ indexer / drafter KV), rounded


ARMS: dict[str, Arm] = {
    # pi_twin_v111: KV 2880 + MTP KV 340 MiB at 163840.
    _PI_TWIN: Arm(
        7128, f"{_MODELS}/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf", "non_thinking",
        163840, "q4_0", 23024, 20,
    ),
    # ctx_212992_n0 / adopt_nothink: KV 2210 + indexer KV 552.5 MiB at 212992.
    _Q4_THINK: Arm(7126, _QWEN4_SHARD_1, "qwen4_thinking", 212992, "q8_0", 22928, 13),
    _Q4_NOTHINK: Arm(7127, _QWEN4_SHARD_1, "non_thinking", 212992, "q8_0", 22928, 13),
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
    """Value following ``flag`` in a token list (None when absent)."""
    if flag not in tokens:
        return None
    return tokens[tokens.index(flag) + 1]


def _service(preset_id: str) -> Any:
    loader = PresetLoader()
    return loader.to_service(loader.load_file(_file(preset_id)))


def _render(preset_id: str) -> str:
    service = _service(preset_id)
    return TemplateEngine().render_service_unit(
        service, _TAG_MAP_SETTINGS, unit_vars=service.extra_config.get("unit_vars")
    )


@pytest.mark.parametrize("preset_id", _IDS)
class TestQwen4BenchArmCommonBlock:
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
            assert key in uv, f"{key} must live under unit_vars (template reads it there)"
        assert uv["jinja"] is True
        assert raw["model_path"] == uv["model_path"] == ARMS[preset_id].model_path

    def test_llamacpp_bin_tag_pinned_to_qwen4_build(self, preset_id: str) -> None:
        assert _raw(preset_id)["unit_vars"]["llamacpp_bin_tag"] == _QWEN4_BUILD_TAG

    def test_explicit_full_offload(self, preset_id: str) -> None:
        assert _raw(preset_id)["unit_vars"]["n_gpu_layers"] == _FULL_OFFLOAD
        assert f"--n-gpu-layers {_FULL_OFFLOAD}" in _render(preset_id)
        tokens = _raw_tokens(preset_id)
        if {"-md", "--model-draft", "--spec-draft-model"} & set(tokens):
            assert _flag(tokens, "--n-gpu-layers-draft") == str(_FULL_OFFLOAD)

    def test_adopted_ctx_kv_parallel_1(self, preset_id: str) -> None:
        arm = ARMS[preset_id]
        raw = _raw(preset_id)
        assert raw["context_size"] == raw["unit_vars"]["context_size"] == arm.ctx
        tokens = _raw_tokens(preset_id)
        assert _flag(tokens, "--cache-type-k") == arm.kv
        assert _flag(tokens, "--cache-type-v") == arm.kv
        assert _flag(tokens, "--parallel") == "1"
        assert f"--ctx-size {arm.ctx}" in _render(preset_id)

    def test_kv_cache_per_1k_matches_measured(self, preset_id: str) -> None:
        assert _raw(preset_id)["kv_cache_per_1k"] == ARMS[preset_id].kv_per_1k

    def test_port_unique_across_presets(self, preset_id: str) -> None:
        """Unique across presets/ EXCEPT the declared bench shared-twin ports
        (tests/unit/bench_port_allowance.py, gpumod-jbi3 operator ruling)."""
        port = ARMS[preset_id].port
        others = (
            p for p in _PRESETS_ROOT.rglob("*.yaml") if p.resolve() != _file(preset_id).resolve()
        )
        taken: dict[str, int] = {}
        for p in others:
            doc = yaml.safe_load(p.read_text())
            if isinstance(doc, dict) and isinstance(doc.get("port"), int):
                taken[p.stem] = doc["port"]
        assert_no_unallowed_port_collisions(port, preset_id, taken)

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
        assert overhead == 0  # pi twin: -md declares the drafter; Qwen4: no MTP at all
        # Real prod preflight on the current driver (tests/unit/egpu_vram_budget.py).
        assert prod_preflight_required_mb(service) <= IDLE_FREE_MB_CURRENT_DRIVER

    def test_registry_entry_matches_preset(self, preset_id: str) -> None:
        spec = REGISTRY[preset_id]
        preset = PresetLoader().load_file(_file(preset_id))
        assert spec.id == spec.service_id == preset.id
        assert spec.port == preset.port
        assert spec.file == Path(ARMS[preset_id].model_path).name
        assert spec.sampler == get_config(ARMS[preset_id].sampler)

    def test_no_pinned_default_and_localhost(self, preset_id: str) -> None:
        uv = _raw(preset_id)["unit_vars"]
        assert "no_pinned" not in uv
        assert "host" not in uv
        rendered = _render(preset_id)
        assert "--host 127.0.0.1" in rendered
        assert 'Environment="GGML_CUDA_NO_PINNED=1"' in rendered


def test_allowance_does_not_mask_real_collision() -> None:
    """gpumod-jbi3 G2: the declared shared-twin allowance must not hide a real
    collision. A NON-declared sharer on a listed port, an undeclared owner on a
    listed port, and ANY collision on a port with no declared twins all fail.
    """
    with pytest.raises(AssertionError, match="undeclared-intruder"):
        assert_no_unallowed_port_collisions(
            7128, "qwen38-27b-pi-q4xl-mtp-nb", {"undeclared-intruder": 7128}
        )
    with pytest.raises(AssertionError, match="undeclared-owner"):
        assert_no_unallowed_port_collisions(
            7127, "undeclared-owner", {"qwen4-35b-a3b-iq4xs-nothink": 7127}
        )
    with pytest.raises(AssertionError, match="NONE"):
        assert_no_unallowed_port_collisions(9999, "a-preset", {"other-preset": 9999})


@pytest.mark.parametrize("preset_id", _QWEN4_IDS)
class TestQwen4Arms:
    def test_qwen4_engram_on_cpu_lazy_mmap(self, preset_id: str) -> None:
        tokens = _raw_tokens(preset_id)
        start = tokens.index("--load-mode")
        assert tokens[start : start + len(_ENGRAM_ON_CPU)] == _ENGRAM_ON_CPU

    def test_qwen4_no_mtp(self, preset_id: str) -> None:
        # q545.2 ladder: MTP never kept 1000 MiB free at >= 163840 context and lost on
        # time to answer at 131072. No drafter, no spec type, no MTP opt-in key.
        tokens = _raw_tokens(preset_id)
        for flag in ("--spec-type", "--spec-draft-n-max", "-md", "--model-draft", "-ctkd"):
            assert flag not in tokens, flag
        assert "mtp_vram_included" not in _raw(preset_id)["unit_vars"]

    def test_qwen4_flash_attn_left_to_llama_cpp(self, preset_id: str) -> None:
        # The recipe sets no FA flag; the ladder ran with FA auto (q8_0 V loaded fine).
        assert "flash_attn" not in _raw(preset_id)["unit_vars"]
        assert "--flash-attn" not in _render(preset_id)

    def test_qwen4_no_mmproj(self, preset_id: str) -> None:
        assert "--mmproj" not in _raw_tokens(preset_id)

    def test_qwen4_model_path_is_shard_1(self, preset_id: str) -> None:
        # llama.cpp loads shard 2 (the engram) from the same directory by name.
        assert _raw(preset_id)["unit_vars"]["model_path"].endswith("-00001-of-00002.gguf")


class TestQwen4ArmSpecificFlags:
    def test_qwen4_thinking_recipe_flags(self) -> None:
        tokens = _raw_tokens(_Q4_THINK)
        for flag, value in _THINKING_RECIPE.items():
            assert _flag(tokens, flag) == value, flag
        assert "--reasoning" not in tokens
        assert "--presence-penalty" not in tokens

    def test_qwen4_nothink_recipe_flags(self) -> None:
        tokens = _raw_tokens(_Q4_NOTHINK)
        for flag, value in _NOTHINK_RECIPE.items():
            assert _flag(tokens, flag) == value, flag

    def test_qwen4_arms_differ_only_in_sampler_and_alias(self) -> None:
        def strip(preset_id: str) -> list[str]:
            tokens = _raw_tokens(preset_id)
            drop = {"--alias", "--reasoning", *_NOTHINK_RECIPE}
            out: list[str] = []
            skip = False
            for tok in tokens:
                if skip:
                    skip = False
                    continue
                if tok in drop:
                    skip = True
                    continue
                out.append(tok)
            return out

        assert strip(_Q4_THINK) == strip(_Q4_NOTHINK)
        think, nothink = _raw(_Q4_THINK), _raw(_Q4_NOTHINK)
        for key in ("vram_mb", "context_size", "kv_cache_per_1k", "model_path"):
            assert think[key] == nothink[key], key

    def test_pi_twin_matches_pi_except_bin_port_alias(self) -> None:
        pi, twin = _raw(_PI), _raw(_PI_TWIN)
        for key in ("vram_mb", "context_size", "kv_cache_per_1k", "model_id", "model_path"):
            assert pi[key] == twin[key], key
        # gpumod-no7z.2: pi is a loopback member behind llama-swap (LAN :7140), so it
        # no longer sets host (gpumod-lnel's 0.0.0.0 bind is gone), like the bench twin.
        skip = ("llamacpp_bin_tag", "extra_args")
        pi_uv = {k: v for k, v in pi["unit_vars"].items() if k not in skip}
        twin_uv = {k: v for k, v in twin["unit_vars"].items() if k not in skip}
        assert pi_uv == twin_uv
        assert "host" not in pi["unit_vars"]
        pi_tokens = _raw_tokens(_PI)
        twin_tokens = _raw_tokens(_PI_TWIN)
        pi_tokens[pi_tokens.index("--alias") + 1] = _PI_TWIN
        assert pi_tokens == twin_tokens

    def test_pi_original_preset_untouched(self) -> None:
        raw = _raw(_PI)
        assert raw["port"] == 7121
        assert raw["unit_vars"]["llamacpp_bin_tag"] == _HS69_BUILD_TAG
        assert _flag(_raw_tokens(_PI), "--alias") == _PI
