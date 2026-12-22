"""Guard tests for the SmolSwarm-9B 4-slot swarm preset (gpumod-38l2.2).

The preset serves the arm measured by the gpumod-38l2.1 fit window on the
16 GB dGPU host: Q8_0 weights, pool 524288 (--parallel 4 -> 131072 per agent,
fixed partition, no -kvu), q4_0 K/V, --ctx-checkpoints 4, thinking off,
text-only. It joins llama-swap as an OPT-IN member (no ``code`` alias —
the alias stays on the incumbent after the KEEP outcome).

Failure classes guarded (same as test_preset_mg15_16gb.py):

1. **Silent skip** — a stray/missing key is logged-and-skipped by
   ``PresetLoader.load_directory``; the tests load it explicitly.
2. **Wrong shape** — context_size is the TOTAL pool (4 x 131072); a drift to
   a per-slot number or a different --parallel silently changes the swarm.
3. **Recipe drift** — the served recipe must stay byte-equal to the measured
   fit line MINUS the 9784-fatal ``--load-mode``/``--lazy-mode`` (erratum,
   gpumod-38l2.1 commit 0f6b2df6); thinking must never be re-enabled.
4. **PII rule** — $HOME paths only.
5. **Port collisions** — 7155 is unique across presets and clear of the
   incumbent stack.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from gpumod.benchmarks.coding.sampler_config import SMOLSWARM_CODING
from gpumod.benchmarks.model_registry import REGISTRY
from gpumod.templates.presets import PresetLoader

_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets" / "llm"
_PRESET_ID = "smolswarm-9b-q8-4x131072-kv4"
_PRESET_FILE = _PRESETS_DIR / f"{_PRESET_ID}.yaml"
_POOL = 524288
_SLOT_CTX = 131072
# Ports held by the incumbent stack on that host: the gemma member (:7107),
# the router (:7140), the k3s gemma arm (:8080), and every loopback preset
# already tracked in the repo (mg15 ladder, bench arms).
_INCUMBENT_PORTS = {8080, 7107, 7140, 7150, 7151, 7152, 7153, 7154}
_MEASURED_DATE = "2026-12-21"


def _data() -> dict:
    return yaml.safe_load(_PRESET_FILE.read_text())


def test_preset_loads_without_silent_skip() -> None:
    """The preset must parse under extra=forbid — a skip here is silent death."""
    loaded = PresetLoader(_PRESETS_DIR).load_directory(_PRESETS_DIR)
    assert _PRESET_ID in {p.id for p in loaded}


def test_shape_swarm_geometry() -> None:
    """context_size is the TOTAL pool; 4 slots over it, no -kvu."""
    data = _data()
    assert data["context_size"] == _POOL
    assert data["context_size"] == 4 * _SLOT_CTX
    args = data["unit_vars"]["extra_args"]
    assert "--parallel 4" in args
    # A unified pool would give 524288 per slot — the declared arm is the
    # fixed partition (131072 per agent).
    assert "-kvu" not in args
    assert "--kv-unified" not in args


def test_mandatory_flags() -> None:
    """Byte-equal to the measured fit line (minus the 9784-fatal flags)."""
    data = _data()
    args = data["unit_vars"]["extra_args"]
    assert data["unit_vars"].get("n_gpu_layers") == 999, (
        "the fit window proved the auto-fit refuses to shrink only when -ngl "
        "is user-set — keep 999 explicit"
    )
    assert "--no-mmproj" in args, "text-only serving; mmproj omitted (PREREG)"
    assert "--cache-type-k q4_0" in args
    assert "--cache-type-v q4_0" in args
    assert "--ctx-checkpoints 4" in args
    assert "--reasoning off" in args, "thinking MUST stay off (PREREG edge case)"
    assert "--temp 1.0" in args
    assert "--top-p 1.0" in args
    assert "--top-k 40" in args
    assert "--min-p 0.0" in args
    assert f"--alias {_PRESET_ID}" in args
    # 9784 erratum (gpumod-38l2.1): these flags do not exist in build 9784.
    assert "--load-mode" not in args
    assert "--lazy-mode" not in args
    # Thinking must never be re-enabled via the template kwargs.
    assert "enable_thinking" not in args
    assert "reasoning_effort" not in args


def test_measured_vram_and_kv_pins() -> None:
    """vram_mb/kv_cache_per_1k carry the measured values + a dated comment."""
    text = _PRESET_FILE.read_text()
    data = _data()
    # Spike 1 fit window: VRAM peak 15243 MiB. The preflight budget is
    # vram_mb + 512 margin <= free after reclaim (15910 on this card's
    # reported 15913 total) -> the pin must be <= 15398; 15350 leaves the
    # declared budget ~107 above the measured peak (first smoke pinned
    # 15600 and preflight refused: 16112 > 15910).
    assert data["vram_mb"] == 15350
    assert data["vram_mb"] + 512 <= 15910
    # q4_0 K/V on 8 full-attention layers: 4608 MiB per 524288-token pool.
    assert data["kv_cache_per_1k"] == 9
    line = next(ln for ln in text.splitlines() if ln.startswith("vram_mb:"))
    assert _MEASURED_DATE in line, "vram_mb must carry its measurement date"


def test_paths_use_home_variable() -> None:
    text = _PRESET_FILE.read_text()
    assert "$HOME" in text
    assert re.search(r"/home/[A-Za-z]", text) is None, (
        "literal home paths are a PII-gate violation; use $HOME expansion"
    )


def test_ports_unique_and_clear_of_incumbent() -> None:
    data = _data()
    assert data["port"] == 7155
    other = {
        yaml.safe_load(p.read_text())["port"]
        for p in _PRESETS_DIR.glob("*.yaml")
        if p.name != f"{_PRESET_ID}.yaml"
    }
    assert data["port"] not in other, "port collides with an existing preset"
    assert data["port"] not in _INCUMBENT_PORTS


def test_model_file_is_the_pinned_q8_gguf() -> None:
    data = _data()
    assert data["model_id"] == "HuggingFaceSwarms/SmolSwarm-9B-GGUF"
    assert data["model_path"] == "$HOME/bin/models/SmolSwarm-9B/SmolSwarm-9B-Q8_0.gguf"
    assert data["unit_vars"]["llamacpp_bin_tag"] == "reasoning-5839ba3"
    assert data["driver"] == "llamacpp"
    assert data["preflight_required"] is True


def test_registry_arm_matches_the_preset() -> None:
    """The bench registry arm and the preset id are the SAME frozen id."""
    spec = REGISTRY[_PRESET_ID]
    assert spec.id == spec.service_id == _PRESET_ID
    assert spec.port == 7155
    assert spec.sampler is SMOLSWARM_CODING
