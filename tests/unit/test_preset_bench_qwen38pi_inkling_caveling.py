"""Guard tests for the 5 bench-arm presets + registry entries (gpumod-hs69.7).

Epic gpumod-hs69 benches Qwen3.8-27B + pi LoRA, Inkling-2-Mini (UD-Q4_K_XL and the
ggml-org NVFP4 quant control) and Caveling-2-Mini against a 98304-ctx bench twin of
the incumbent qwen36-27b-mtp-q4. Every arm shares one common block (98304 ctx, q8_0
KV, --parallel 1, flash-attn on, pinned memory, localhost, llama.cpp v1.1.0) so the
comparison is apples-to-apples; these tests pin that block plus each arm's own flags.
gpumod-hs69.8 added the measured vram_mb / kv_cache_per_1k values, -ub 128 for the
Inkling family (its pp compute buffer scales with ctx x ubatch) and per-arm dspark n-max.
gpumod-hs69.30 moved the arms that passed the 256K probe's decision rule onto their
largest passing ctx with q4_0 K/V: Inkling Q4_K_XL at 262144 (-ub 32), and the Qwen arms,
which do not fit 262144, at 196608 / 163840 with q8_0 drafter KV (-ctkd/-ctvd).
Caveling fits 262144 but lost 17% decode, and the NVFP4 control was only screened at one
needle depth, so both keep the hs69.8 block (98304, q8_0 K/V, -ub 128).

PresetConfig is extra="forbid" and llamacpp.service.j2 reads driver flags only from
unit_vars, so a misplaced field passes yaml.safe_load yet is skipped by
PresetLoader.load_directory. PresetLoader also expands $HOME in every unit_vars
string, so the privacy check must scan the RAW YAML text.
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
from tests.unit.egpu_vram_budget import (
    IDLE_FREE_MB_CURRENT_DRIVER,
    PROD_VRAM_MARGIN_MB,
    prod_preflight_required_mb,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRESETS_ROOT = _REPO_ROOT / "presets"
_LLM_DIR = _PRESETS_ROOT / "llm"

# gpumod-jvzz: presets pin builds by tag; the TEST host map renders them.
_LLAMACPP_BIN_TAG = "v1.1.0"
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


@dataclass(frozen=True)
class Adopted:
    """gpumod-hs69.30 adopted rung (smoke/hs69_9b_256k.md)."""

    ctx: int
    kv: str  # --cache-type-k and --cache-type-v
    kvd: str | None  # -ctkd/-ctvd; None = llama.cpp default (f16)
    ub: str | None  # -ub; None = llama.cpp default (512)


_HS69_8_INKLING = Adopted(98304, "q8_0", None, "128")  # kept: hs69.30 rule not met
_ADOPTED = {
    "qwen36-27b-mtp-q4-b96k": Adopted(196608, "q4_0", "q8_0", None),
    "qwen38-27b-pi-q4xl-mtp": Adopted(163840, "q4_0", "q8_0", None),
    "inkling2-mini-q4xl-dspark": Adopted(262144, "q4_0", None, "32"),
    "caveling2-mini-nvfp4-dspark": _HS69_8_INKLING,
    "inkling2-mini-nvfp4-dspark": _HS69_8_INKLING,
}
# MiB per 1K tokens from the load logs: target KV + drafter KV, rounded.
_KV_PER_1K = {
    "qwen36-27b-mtp-q4-b96k": 20,  # hs69.30: (3456 + 408) / 196.608
    "qwen38-27b-pi-q4xl-mtp": 20,  # hs69.30: (2880 + 340) / 163.84
    "inkling2-mini-q4xl-dspark": 13,  # hs69.30: (2304 + 1024 f16 drafter) / 262.144
    "caveling2-mini-nvfp4-dspark": 21,  # hs69.8, q8_0 at 98304
    "inkling2-mini-nvfp4-dspark": 21,  # hs69.8, q8_0 at 98304
}
# Explicit full offload (> any arm's layer count); "-1" is AUTO in v1.1.0.
_FULL_OFFLOAD = 999
# gpumod-uege: arms whose vram_mb + prod margin exceeds the idle free on the current
# driver (23500 + 256 = 23756 > 23649). Pinned as a known failure, not fixed; the pin
# trips if the preset is fixed without updating this set.
_OVER_BUDGET_CURRENT_DRIVER = frozenset({"qwen36-27b-mtp-q4-b96k"})

_INKLING_RECIPE = {"--temp": "1.0", "--top-p": "1.0", "--top-k": "0", "--min-p": "0.0"}


@dataclass(frozen=True)
class Arm:
    port: int
    model_path: str
    sampler: str  # get_config() key; pi arm reuses NON_THINKING (thinking off)


ARMS: dict[str, Arm] = {
    "qwen36-27b-mtp-q4-b96k": Arm(
        7125, f"{_MODELS}/Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf", "thinking_coding"
    ),
    "qwen38-27b-pi-q4xl-mtp": Arm(
        7121, f"{_MODELS}/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf", "non_thinking"
    ),
    "inkling2-mini-q4xl-dspark": Arm(
        7122,
        f"{_MODELS}/Inkling-2-Mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "inkling_coding",
    ),
    "caveling2-mini-nvfp4-dspark": Arm(
        7123, f"{_MODELS}/Caveling-2-Mini/Caveling-2-Mini-NVFP4.gguf", "inkling_coding"
    ),
    "inkling2-mini-nvfp4-dspark": Arm(
        7124, f"{_MODELS}/Inkling-2-Mini-NVFP4/Inkling-2-Mini-NVFP4.gguf", "inkling_coding"
    ),
}
_IDS = sorted(ARMS)
# gpumod-lnel bound pi on 0.0.0.0; gpumod-no7z.2 moved it back to loopback behind
# llama-swap (LAN :7140), so no arm binds the LAN any more.
_LAN_BOUND: frozenset[str] = frozenset()
# Peak VRAM at the adopted config on the eGPU host (smoke/probes.jsonl, 2026-12-03):
# hs69.30 max over the screen and full probes; hs69.8 for the arms that kept 98304.
_MEASURED_PEAK_MB = {
    "qwen36-27b-mtp-q4-b96k": 23102,
    # gpumod-ubji: re-measured 2026-12-12 on driver 580.196.07 through the pi unit
    # (44.6K-token prompt + 1024 generated); 23022 on 2026-12-03 (previous driver).
    "qwen38-27b-pi-q4xl-mtp": 22966,
    "inkling2-mini-q4xl-dspark": 22600,
    "inkling2-mini-nvfp4-dspark": 22396,
    "caveling2-mini-nvfp4-dspark": 22876,
}
# dspark n-max A/B {0, 2, 5}: n2 fastest for both Inkling arms, n5 for Caveling.
_DSPARK_N_MAX = {
    "inkling2-mini-q4xl-dspark": "2",
    "inkling2-mini-nvfp4-dspark": "2",
    "caveling2-mini-nvfp4-dspark": "5",
}
_DSPARK_DRAFTERS = {
    "inkling2-mini-q4xl-dspark": (
        f"{_MODELS}/Inkling-2-Mini/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"
    ),
    "inkling2-mini-nvfp4-dspark": (
        f"{_MODELS}/Inkling-2-Mini/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"
    ),
    # Q8_0 for parity with the Inkling control drafter (same dflash layout).
    "caveling2-mini-nvfp4-dspark": f"{_MODELS}/Caveling-2-Mini/dspark-Caveling-2-Mini-Q8_0.gguf",
}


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


def _render(preset_id: str) -> str:
    loader = PresetLoader()
    service = loader.to_service(loader.load_file(_file(preset_id)))
    return TemplateEngine().render_service_unit(
        service, _TAG_MAP_SETTINGS, unit_vars=service.extra_config.get("unit_vars")
    )


@pytest.mark.parametrize("preset_id", _IDS)
class TestBenchArmPresetCommonBlock:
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
            "jinja",
            "flash_attn",
        ):
            assert key in uv, f"{key} must live under unit_vars (template reads it there)"
        assert uv["n_gpu_layers"] == _FULL_OFFLOAD
        assert uv["jinja"] is True
        assert raw["model_path"] == uv["model_path"] == ARMS[preset_id].model_path

    def test_flash_attn_on_for_quantized_v_cache(self, preset_id: str) -> None:
        # A quantized V cache needs FA; an omitted key renders no flag (llama.cpp auto).
        assert _raw(preset_id)["unit_vars"]["flash_attn"] is True
        assert _flag(_raw_tokens(preset_id), "--cache-type-v") == _ADOPTED[preset_id].kv
        assert "--flash-attn on" in _render(preset_id)

    def test_rendered_single_model_mode(self, preset_id: str) -> None:
        # gpumod-i0og review: llamacpp.service.j2 branches on models_dir —
        # defined renders --models-dir and NO --model, which would break these
        # single-model dspark arms (extra_args still carries --model-draft).
        rendered = _render(preset_id)
        assert "--model " in rendered
        assert "--models-dir" not in rendered

    def test_adopted_ctx_kv_parallel_1(self, preset_id: str) -> None:
        adopted = _ADOPTED[preset_id]
        raw = _raw(preset_id)
        assert raw["context_size"] == adopted.ctx
        assert raw["unit_vars"]["context_size"] == adopted.ctx
        tokens = _raw_tokens(preset_id)
        assert _flag(tokens, "--cache-type-k") == adopted.kv
        assert _flag(tokens, "--cache-type-v") == adopted.kv
        assert _flag(tokens, "--parallel") == "1"
        assert f"--ctx-size {adopted.ctx}" in _render(preset_id)

    def test_drafter_kv_type(self, preset_id: str) -> None:
        # hs69.30: the drafter/MTP KV is f16 unless -ctkd/-ctvd is set; q8_0 there is
        # what lets the Qwen arms reach their adopted ctx.
        tokens = _raw_tokens(preset_id)
        assert _flag(tokens, "-ctkd") == _ADOPTED[preset_id].kvd
        assert _flag(tokens, "-ctvd") == _ADOPTED[preset_id].kvd

    def test_ubatch(self, preset_id: str) -> None:
        # inkling2_loop's pp compute buffer is ~ctx x ubatch: 2429 MiB at 98304 / ub 128
        # (hs69.8); 3195 MiB at 262144 / ub 64 OOMs, ub 32 -> 1598 MiB (hs69.30).
        # Qwen arms keep the default ub.
        assert _flag(_raw_tokens(preset_id), "-ub") == _ADOPTED[preset_id].ub

    def test_kv_cache_per_1k_matches_measured(self, preset_id: str) -> None:
        assert _raw(preset_id)["kv_cache_per_1k"] == _KV_PER_1K[preset_id]

    def test_llamacpp_bin_tag_pinned_to_v1_1_0(self, preset_id: str) -> None:
        assert _raw(preset_id)["unit_vars"]["llamacpp_bin_tag"] == _LLAMACPP_BIN_TAG

    def test_no_pinned_default_and_localhost(self, preset_id: str) -> None:
        # hs69.7 review: rung (iii) of hs69.2 measured pinned memory at -0.6%
        # decode (noise), so the anti-freeze template default stays on.
        uv = _raw(preset_id)["unit_vars"]
        assert "no_pinned" not in uv
        rendered = _render(preset_id)
        if preset_id in _LAN_BOUND:
            # gpumod-lnel: the code-mode service binds 0.0.0.0 so k3s pods reach it
            # (k3s-setup-92b6 fallback chain); loopback clients are unaffected.
            assert uv["host"] == "0.0.0.0"  # noqa: S104 - asserting a preset value
            assert "--host 0.0.0.0" in rendered
        else:
            assert "host" not in uv
            assert "--host 127.0.0.1" in rendered
        assert 'Environment="GGML_CUDA_NO_PINNED=1"' in rendered

    def test_explicit_full_offload(self, preset_id: str) -> None:
        # v1.1.0: -1 means AUTO (--fit on by default) and may silently offload
        # to CPU, so every arm sets an explicit layer count for target + drafter.
        rendered = _render(preset_id)
        assert f"--n-gpu-layers {_FULL_OFFLOAD}" in rendered
        tokens = _raw_tokens(preset_id)
        assert "-ngld" not in tokens
        if {"-md", "--model-draft", "--spec-draft-model"} & set(tokens):
            assert _flag(tokens, "--n-gpu-layers-draft") == str(_FULL_OFFLOAD)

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
        # Every model/binary path is $HOME-relative.
        for path in re.findall(r"\S*/bin/\S*", text):
            assert path.lstrip("'\"").startswith("$HOME/"), path

    def test_no_placeholder_vram_values(self, preset_id: str) -> None:
        # gpumod-hs69.8 replaced the hs69.7 estimates with values measured on the eGPU
        # host. Any estimate / TODO / TBD marker left in an arm preset fails here.
        text = _file(preset_id).read_text()
        assert not re.search(r"#\s*estimate|\bTODO\b|\bTBD\b", text, re.IGNORECASE)
        assert re.search(r"^vram_mb: \d+\s+# measured \d{4}-\d{2}-\d{2}", text, re.MULTILINE)
        assert re.search(r"^kv_cache_per_1k: \d+\s+# measured", text, re.MULTILINE)

    def test_vram_mb_matches_measured_peak(self, preset_id: str) -> None:
        # vram_mb = measured peak at the adopted config (probes.jsonl) + ~300, rounded up.
        peak = _MEASURED_PEAK_MB[preset_id]
        assert peak + 300 <= _raw(preset_id)["vram_mb"] <= peak + 400

    def test_vram_fits_current_driver_prod_margin(self, preset_id: str) -> None:
        loader = PresetLoader()
        service = loader.to_service(loader.load_file(_file(preset_id)))
        overhead = VRAMCheck()._compute_mtp_overhead(service)
        assert overhead == 0  # MTP checkpoint, -md, or a non-MTP spec type
        required = prod_preflight_required_mb(service)
        if preset_id in _OVER_BUDGET_CURRENT_DRIVER:
            assert required > IDLE_FREE_MB_CURRENT_DRIVER  # known failure, see the pin
        else:
            assert required <= IDLE_FREE_MB_CURRENT_DRIVER

    def test_registry_entry_matches_preset(self, preset_id: str) -> None:
        spec = REGISTRY[preset_id]
        preset = PresetLoader().load_file(_file(preset_id))
        assert spec.id == spec.service_id == preset.id
        assert spec.port == preset.port
        assert spec.file == Path(ARMS[preset_id].model_path).name
        assert spec.sampler == get_config(ARMS[preset_id].sampler)


class TestBenchArmSpecificFlags:
    def test_qwen36_bench_twin_mtp_thinking_on(self) -> None:
        tokens = _raw_tokens("qwen36-27b-mtp-q4-b96k")
        assert _flag(tokens, "--spec-type") == "draft-mtp"
        assert _flag(tokens, "--spec-draft-n-max") == "2"
        assert _flag(tokens, "--chat-template-kwargs") == '{"enable_thinking":true}'

    def test_qwen36_prod_preset_untouched(self) -> None:
        raw = yaml.safe_load((_LLM_DIR / "qwen36-27b-mtp-q4.yaml").read_text())
        assert raw["port"] == 7102
        assert raw["context_size"] == 40960
        assert "llamacpp_bin" not in raw["unit_vars"]
        assert "--cache-type-k" not in raw["unit_vars"]["extra_args"]

    def test_qwen38_pi_lora_mtp_thinking_off(self) -> None:
        tokens = _raw_tokens("qwen38-27b-pi-q4xl-mtp")
        assert _flag(tokens, "--lora") == f"{_MODELS}/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf"
        assert _flag(tokens, "-md") == f"{_MODELS}/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf"
        assert _flag(tokens, "--n-gpu-layers-draft") == str(_FULL_OFFLOAD)
        assert _flag(tokens, "--spec-type") == "draft-mtp"
        assert _flag(tokens, "--spec-draft-n-max") == "2"
        assert _flag(tokens, "--chat-template-kwargs") == '{"enable_thinking":false}'

    @pytest.mark.parametrize("preset_id", sorted(_DSPARK_DRAFTERS))
    def test_inkling_family_official_recipe_and_dspark(self, preset_id: str) -> None:
        tokens = _raw_tokens(preset_id)
        for flag, value in _INKLING_RECIPE.items():
            assert _flag(tokens, flag) == value, flag
        assert _flag(tokens, "--model-draft") == _DSPARK_DRAFTERS[preset_id]
        assert _flag(tokens, "--spec-type") == "draft-dspark"
        assert _flag(tokens, "--spec-draft-n-max") == _DSPARK_N_MAX[preset_id]
        assert _flag(tokens, "--n-gpu-layers-draft") == str(_FULL_OFFLOAD)


def test_pi_passes_prod_preflight_on_current_driver() -> None:
    # gpumod-ubji, window D of gpumod-no7z.2: 23400 + 256 = 23656 > 23649, every
    # llama-swap pi request got a 500 from the refused ExecStartPre preflight. The
    # driver facts (23649 idle free on 580.196.07, prod margin 256) live in
    # tests/unit/egpu_vram_budget.py.
    vram_mb = _raw("qwen38-27b-pi-q4xl-mtp")["vram_mb"]
    assert vram_mb + PROD_VRAM_MARGIN_MB <= IDLE_FREE_MB_CURRENT_DRIVER
