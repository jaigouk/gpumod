"""Guard tests for the gpumod-ru5q pi options bench presets + registry entries.

Three presets, sibling of the 95i6 GSQ screen, all vs the incumbent pi stack
(qwen38-27b-pi-q4xl-mtp-nb, unchanged). Every arm differs from the -nb twin in
exactly ONE thing:

- ``qwen38-27b-pi-q4xl-mtp-sampler08`` (S1): the adapter card's training sampling.
  The preset is flag-identical to -nb; the recipe lives client-side in
  ``sampler_config.PI_TRAINING`` (registry entry), sent per request by the runner.
- ``qwen38-27b-pi-q4xl-mtp-xhigh`` (S2, pre-registered KNOWLEDGE arm): ONE kwarg
  change — ``--chat-template-kwargs '{"reasoning_effort":"xhigh"}'``.
- ``qwen38-27b-pi-q4xl-mtp-q5xl`` (S3): base = unsloth UD-Q5_K_XL. DEVIATION
  (smoke/ladder.md): MTP n2 does not fit on this base (512 MiB short at 131072,
  also at ub 256), so the arm runs MTP-less at the climb-adopted ctx 147456
  (163840 left only 660 MiB free, below the 1000 MiB floor).
- S4 ``qwen38-27b-pi-q4xl-mtp-q6xl`` is registry-only: the smoke rejected it at
  131072 with and without MTP (weights alone 23.56 GiB), pre-registered as
  optional, so NO preset file exists.

The numbers in ``ARMS`` are the adopted rows of ``smoke/probes.jsonl`` (2026-12-08,
ladder.md); ``test_arms_match_adopted_probe_rows`` re-reads that file so the table
cannot drift. Production presets are byte-untouched (asserted at the bottom).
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

from gpumod.benchmarks.coding.sampler_config import PI_TRAINING, get_config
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
_PROBES = _REPO_ROOT / "docs/benchmarks/20261208_pi_options_screen/smoke/probes.jsonl"

# gpumod-jvzz: presets pin builds by tag; this TEST host map renders them
# without touching the live ~/.config/gpumod/llamacpp-bins.yaml.
_V111_BUILD_TAG = "muse-1.1.1"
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
_MODELS = "$HOME/bin/models/Qwen3.8-27B"
_PI = "qwen38-27b-pi-q4xl-mtp"
_PI_TWIN = "qwen38-27b-pi-q4xl-mtp-nb"
_S1 = "qwen38-27b-pi-q4xl-mtp-sampler08"
_S2 = "qwen38-27b-pi-q4xl-mtp-xhigh"
_S3 = "qwen38-27b-pi-q4xl-mtp-q5xl"
_S4 = "qwen38-27b-pi-q4xl-mtp-q6xl"
_IDS = (_S1, _S2, _S3)

_FULL_OFFLOAD = 999
_CTX_FLOOR = 131072  # E2

_OFF_KW = '{"enable_thinking":false}'
_XHIGH_KW = '{"reasoning_effort":"xhigh"}'


@dataclass(frozen=True)
class Arm:
    port: int
    model_path: str
    sampler: str  # get_config() key
    ctx: int
    kv: str  # --cache-type-k and --cache-type-v
    peak_mb: int  # measured peak at the adopted config (smoke/probes.jsonl, 2026-12-08)
    kv_per_1k: int  # MiB per 1K tokens (incl. drafter KV where present)
    mtp: bool


ARMS: dict[str, Arm] = {
    # adopt_sampler08_163840 / adopt_xhigh_163840: identical block to rung 0.
    _S1: Arm(7137, f"{_MODELS}/Qwen3.8-27B-UD-Q4_K_XL.gguf", "pi_training",
             163840, "q4_0", 22674, 20, True),
    _S2: Arm(7138, f"{_MODELS}/Qwen3.8-27B-UD-Q4_K_XL.gguf", "non_thinking",
             163840, "q4_0", 22674, 20, True),
    # adopt_q5xl_147456: MTP rejected (512 MiB short), no drafter, no draft KV flags.
    _S3: Arm(7139, f"{_MODELS}/Qwen3.8-27B-UD-Q5_K_XL.gguf", "non_thinking",
             147456, "q4_0", 23054, 18, False),
}  # fmt: skip
# Peaks re-measured on the current driver (gpumod-uege). Arm.peak_mb stays the
# 2026-12-08 probe-row peak (test_arms_match_adopted_probe_rows pins it to
# probes.jsonl); an entry here overrides it for the vram_mb pin only.
_PEAK_CURRENT_DRIVER_MB: dict[str, int] = {
    _S3: 23044,  # 2026-12-12 window, driver 580.196.07, ~141K-token prompt (gpumod-uege W1)
}


def _file(preset_id: str) -> Path:
    return _LLM_DIR / f"{preset_id}.yaml"


def _raw(preset_id: str) -> dict[str, Any]:
    return yaml.safe_load(_file(preset_id).read_text())


def _raw_tokens(preset_id: str) -> list[str]:
    return shlex.split(_raw(preset_id)["unit_vars"]["extra_args"])


def _flag(tokens: list[str], flag: str) -> str | None:
    if flag not in tokens:
        return None
    return tokens[tokens.index(flag) + 1]


def _render(preset_id: str) -> str:
    preset = PresetLoader().load_file(_file(preset_id))
    service = PresetLoader().to_service(preset)
    return TemplateEngine().render_service_unit(
        service, _TAG_MAP_SETTINGS, unit_vars=service.extra_config.get("unit_vars")
    )


@pytest.mark.parametrize("preset_id", _IDS)
class TestPiOptionsCommonBlock:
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

    def test_llamacpp_bin_tag_pinned_to_v111_build(self, preset_id: str) -> None:
        assert _raw(preset_id)["unit_vars"]["llamacpp_bin_tag"] == _V111_BUILD_TAG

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
        assert arm.ctx >= _CTX_FLOOR
        tokens = _raw_tokens(preset_id)
        assert _flag(tokens, "--cache-type-k") == arm.kv
        assert _flag(tokens, "--cache-type-v") == arm.kv
        assert _flag(tokens, "--parallel") == "1"
        assert f"--ctx-size {arm.ctx}" in _render(preset_id)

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
        peak = _PEAK_CURRENT_DRIVER_MB.get(preset_id, ARMS[preset_id].peak_mb)
        assert peak + 300 <= _raw(preset_id)["vram_mb"] <= peak + 400

    def test_vram_fits_current_driver_prod_margin(self, preset_id: str) -> None:
        # gpumod-uege: model REAL preflight (vram_mb + MTP overhead + prod margin 256)
        # against the idle free on the current driver, not the code-default margin
        # against the previous driver's 24080.
        service = PresetLoader().to_service(PresetLoader().load_file(_file(preset_id)))
        # -md declares the drafter on S1/S2 (no separate charge); S3 has no MTP at all.
        assert VRAMCheck()._compute_mtp_overhead(service) == 0
        required = prod_preflight_required_mb(service)
        assert required == service.vram_mb + PROD_VRAM_MARGIN_MB
        assert required <= IDLE_FREE_MB_CURRENT_DRIVER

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


class TestPiOptionsArmSpecific:
    def test_s1_sampler_is_pi_training_thinking_off(self) -> None:
        assert REGISTRY[_S1].sampler is PI_TRAINING
        assert PI_TRAINING.to_dict() == {
            "temperature": 0.8,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        }
        assert _flag(_raw_tokens(_S1), "--chat-template-kwargs") == _OFF_KW

    def test_s2_xhigh_kwarg_is_the_only_server_change(self) -> None:
        assert _flag(_raw_tokens(_S2), "--chat-template-kwargs") == _XHIGH_KW
        assert _OFF_KW not in _raw_tokens(_S2)
        # The runner still sends the pi sampler (groom-locked); the registry pin.
        assert REGISTRY[_S2].sampler == get_config("non_thinking")

    def test_s3_runs_mtp_less_at_147456(self) -> None:
        tokens = _raw_tokens(_S3)
        for flag in (
            "--spec-type",
            "--spec-draft-n-max",
            "-md",
            "--n-gpu-layers-draft",
            "-ctkd",
            "-ctvd",
        ):
            assert flag not in tokens, flag
        assert _flag(_raw_tokens(_S3), "--chat-template-kwargs") == _OFF_KW

    def test_s4_is_registry_only_no_preset(self) -> None:
        # Pre-registered optional arm; the smoke rejected it at 131072 (weights 23.56
        # GiB), so no preset file — the entry stays for a future host.
        assert not _file(_S4).exists()
        assert _S4 in REGISTRY
        spec = REGISTRY[_S4]
        assert spec.file == "Qwen3.8-27B-UD-Q6_K_XL.gguf"
        assert spec.port == 7140
        assert spec.sampler == get_config("non_thinking")

    def test_arms_match_adopted_probe_rows(self) -> None:
        rows = [json.loads(line) for line in _PROBES.read_text().splitlines() if line.strip()]
        for preset_id in _IDS:
            adopted = [
                r for r in rows if r.get("arm_id") == preset_id and r.get("adopted") is True
            ]
            assert len(adopted) == 1, preset_id
            row = adopted[0]
            arm = ARMS[preset_id]
            assert row["status"] == "ok"
            assert row["ctx"] == arm.ctx
            assert row["vram_peak_mb"] == arm.peak_mb
            assert row["vram_free_mb"] >= 1000
            assert row["needles"] is not None
            assert all(n["found"] for n in row["needles"])

    def test_arms_differ_from_twin_only_as_declared(self) -> None:
        """The one-change-per-arm claim, checked against the -nb twin's tokens."""

        def strip(tokens: list[str], *, mtp: bool) -> list[str]:
            """Drop --alias (value differs by design) and, for mtp=False, the MTP block."""
            drop = {"--alias"}
            if not mtp:
                drop |= {
                    "-md",
                    "--n-gpu-layers-draft",
                    "--spec-type",
                    "--spec-draft-n-max",
                    "-ctkd",
                    "-ctvd",
                }
            out: list[str] = []
            skip = False
            for tok in tokens:
                if skip:
                    skip = False
                    continue
                if tok in drop:
                    skip = True  # every dropped flag takes exactly one value with it
                    continue
                out.append(tok)
            return out

        twin_tokens = _raw_tokens(_PI_TWIN)
        for preset_id in _IDS:
            mine = strip(_raw_tokens(preset_id), mtp=ARMS[preset_id].mtp)
            ref = strip(twin_tokens, mtp=ARMS[preset_id].mtp)
            if preset_id == _S2:  # the ONLY S2 change: the kwarg value
                assert ref.count(_OFF_KW) == 1
                assert mine.count(_XHIGH_KW) == 1
                ref[ref.index(_OFF_KW)] = _XHIGH_KW
            assert mine == ref, preset_id

    def test_production_presets_untouched(self) -> None:
        pi, twin = _raw(_PI), _raw(_PI_TWIN)
        assert pi["port"] == 7121
        assert twin["port"] == 7128
        assert _flag(_raw_tokens(_PI_TWIN), "--alias") == _PI_TWIN
        assert _flag(_raw_tokens(_PI_TWIN), "--chat-template-kwargs") == _OFF_KW
