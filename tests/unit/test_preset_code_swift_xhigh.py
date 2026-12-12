"""Guard tests for the code-mode Swift xhigh preset (gpumod-oic2).

Operator decision 2026-12-12, after the gpumod-v1rx report: code mode serves the Swift
Qwen4-35B-A3B GSQ-RCO IQ3_XXS model at reasoning effort xhigh with 262144 context.
The preset is the measured S-x bench arm (``swift-qwen4-35b-gsq-iq3xxs-xhigh``) with only
its identity and endpoint changed: id, name, alias, and its own port. gpumod-no7z.2
(2026-12-12): it sits behind llama-swap, which owns LAN :7140 and routes by model name,
so the preset binds loopback :7145 (above the bench arms 7141-7144).
:7121 stays the pi preset's port (pinned unique by the pi bench tests), so the pi
preset remains a one-line rollback; clients (pi agent provider, the shell pi() helper)
move to :7140.
Every measured value (ctx, K/V, MTP n1, --ple, sampler) stays the bench arm's.
gpumod-7ggy.2 (2026-12-12, after the gpumod-r1av report): two slots on one unified KV
pool (``--parallel 2 -kvu``) and vram_mb raised to cover the measured -kvu peak.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import yaml

from gpumod.templates.engine import TemplateEngine
from gpumod.templates.presets import PresetLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LLM_DIR = _REPO_ROOT / "presets" / "llm"
_CODE_ID = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"
_BENCH_ID = "swift-qwen4-35b-gsq-iq3xxs-xhigh"
_PI_ID = "qwen38-27b-pi-q4xl-mtp"
_CODE_CTX = 262144
_CODE_PORT = 7145  # gpumod-no7z.2: loopback member behind llama-swap on LAN :7140
_LLAMA_SWAP_LISTEN_PORT = 7140
_R1AV_KVU_PEAK_MIB = 20942


def _raw(preset_id: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((_LLM_DIR / f"{preset_id}.yaml").read_text())
    return data


def _tokens(preset_id: str) -> list[str]:
    return shlex.split(_raw(preset_id)["unit_vars"]["extra_args"])


def _flag(tokens: list[str], flag: str) -> str | None:
    return tokens[tokens.index(flag) + 1] if flag in tokens else None


def _without_alias(tokens: list[str]) -> list[str]:
    i = tokens.index("--alias")
    return tokens[:i] + tokens[i + 2 :]


def _as_one_slot(tokens: list[str]) -> list[str]:
    """The prod tokens with the gpumod-7ggy.2 slot change undone (1 slot, no -kvu)."""
    out = [t for t in tokens if t != "-kvu"]
    out[out.index("--parallel") + 1] = "1"
    return out


class TestCodeSwiftXhighPreset:
    def test_preset_file_exists_and_loads(self) -> None:
        loader = PresetLoader()
        preset = loader.load_file(_LLM_DIR / f"{_CODE_ID}.yaml")
        assert preset.id == _CODE_ID

    def test_own_port_not_the_pi_port(self) -> None:
        mine, pi = _raw(_CODE_ID), _raw(_PI_ID)
        assert mine["port"] == _CODE_PORT != pi["port"]

    def test_port_unique_across_presets(self) -> None:
        others = (p for p in _LLM_DIR.parent.rglob("*.yaml") if p.stem != _CODE_ID)
        assert _CODE_PORT not in {yaml.safe_load(p.read_text()).get("port") for p in others}

    def test_binds_loopback_behind_llama_swap(self) -> None:
        # gpumod-no7z.2: only llama-swap listens on the LAN; the llamacpp template's
        # default host is 127.0.0.1, so neither member sets one.
        assert "host" not in _raw(_CODE_ID)["unit_vars"]
        assert "host" not in _raw(_PI_ID)["unit_vars"]

    def test_member_port_is_not_the_llama_swap_port(self) -> None:
        assert _LLAMA_SWAP_LISTEN_PORT not in {_raw(_CODE_ID)["port"], _raw(_PI_ID)["port"]}

    def test_holds_256k_context(self) -> None:
        mine = _raw(_CODE_ID)
        assert mine["context_size"] == mine["unit_vars"]["context_size"] == _CODE_CTX

    def test_effort_is_xhigh(self) -> None:
        kwargs = _flag(_tokens(_CODE_ID), "--chat-template-kwargs")
        assert json.loads(kwargs or "{}") == {"reasoning_effort": "xhigh"}

    def test_alias_matches_id(self) -> None:
        assert _flag(_tokens(_CODE_ID), "--alias") == _CODE_ID

    def test_serves_two_slots_on_unified_kv_pool(self) -> None:
        # gpumod-7ggy.2: r1av arm b. Two slots share one 262144-token KV pool.
        tokens = _tokens(_CODE_ID)
        assert _flag(tokens, "--parallel") == "2"
        assert tokens.count("-kvu") == 1
        assert "--kv-unified-per-slot" not in tokens

    def test_differs_from_bench_arm_only_in_identity_endpoint_slots_and_vram(self) -> None:
        mine, bench = _raw(_CODE_ID), _raw(_BENCH_ID)
        differ = {k for k in mine.keys() | bench.keys() if mine.get(k) != bench.get(k)}
        assert differ <= {"id", "name", "port", "vram_mb", "unit_vars"}
        assert _as_one_slot(_without_alias(_tokens(_CODE_ID))) == _without_alias(
            _tokens(_BENCH_ID)
        )
        skip = {"extra_args", "host", "slot_watchdog"}  # slot_watchdog: gpumod-4vcz
        assert {k: v for k, v in mine["unit_vars"].items() if k not in skip} == {
            k: v for k, v in bench["unit_vars"].items() if k not in skip
        }

    def test_vram_mb_covers_r1av_kvu_peak(self) -> None:
        # r1av arm b (-kvu) peaked at 20942 MiB; 20750 would under-budget the mode.
        assert _raw(_CODE_ID)["vram_mb"] >= _R1AV_KVU_PEAK_MIB

    def test_rendered_unit_port_ctx_mtp_and_no_pinned(self) -> None:
        loader = PresetLoader()
        service = loader.to_service(loader.load_file(_LLM_DIR / f"{_CODE_ID}.yaml"))
        unit = TemplateEngine().render_service_unit(
            service, {}, unit_vars=service.extra_config.get("unit_vars")
        )
        assert f"--port {_CODE_PORT}" in unit
        assert "--host 127.0.0.1" in unit
        assert f"--ctx-size {_CODE_CTX}" in unit
        assert "--spec-type draft-mtp --spec-draft-n-max 1" in unit
        assert "GGML_CUDA_NO_PINNED=1" in unit

    def test_raw_yaml_has_no_home_path(self) -> None:
        assert "/home/" not in (_LLM_DIR / f"{_CODE_ID}.yaml").read_text()
