"""Guard tests for the gpumod-ako5 fit-ladder presets (Muse-Glimmer-1.5 2-bit
class, 16 GB dGPU desktop host, shape A).

These exist to catch the silent failure classes paid for on earlier presets:

1. **Silent skip.** A stray/missing key raises ValidationError, which
   ``PresetLoader.load_directory`` logs as a warning and skips — preset sync
   then deletes the service with nothing failing loudly
   (``test_load_directory_does_not_silently_skip``).
2. **Wrong shape.** The operator-preferred shape is A: --parallel 2 over
   context_size 524288 (two 262144-token slots). A preset that drifts to a
   different shape silently breaks the fit ladder bookkeeping
   (``test_shape_a_geometry``).
3. **Recipe drift.** --ubatch-size 256 is MANDATORY for this arch (the default
   ubatch OOMs the pp buffer once the multi-GiB KV pool is allocated —
   gpumod-ztvm, measured on the 24 GB host); full offload must never be left
   to the auto fitter (gpumod-cq3p lesson); the Muse recipe is sampler-only
   apart from the pinned flags (``test_mandatory_flags``).
4. **PII rule.** Paths use $HOME, never a literal home path
   (``test_paths_use_home_variable``).
5. **Port collisions** within the ladder and against the incumbent stack
   (``test_ports_unique_and_clear_of_incumbent``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from gpumod.templates.presets import PresetLoader

_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets" / "llm"
_LADDER = {
    "mg15-ig2xxs-16gb": {"port": 7150, "quant": "UD-IQ2_XXS"},
    "mg15-q2xl-16gb": {"port": 7151, "quant": "UD-Q2_K_XL"},
    "mg15-iq3xxs-16gb": {"port": 7152, "quant": "UD-IQ3_XXS"},
}
# Ports held by the incumbent stack on that host: k3s gemma arm (:8080) and the
# loopback bench ports already reserved by earlier presets on the shared repo.
_INCUMBENT_PORTS = {8080, 7120, 7121, 7140, 7145, 7147, 7148, 7149}


def _preset_ids() -> set[str]:
    loaded = PresetLoader(_PRESETS_DIR).load_directory(_PRESETS_DIR)
    return {p.id for p in loaded}


@pytest.mark.parametrize("preset_id", sorted(_LADDER))
def test_load_directory_does_not_silently_skip(preset_id: str) -> None:
    """The preset must parse under extra=forbid — a skip here is silent death."""
    assert preset_id in _preset_ids(), (
        f"{preset_id} failed to load (ValidationErrors are logged-and-skipped "
        "by PresetLoader — fix the YAML, do not widen this test)"
    )


@pytest.mark.parametrize("preset_id", sorted(_LADDER))
def test_shape_a_geometry(preset_id: str) -> None:
    data = yaml.safe_load((_PRESETS_DIR / f"{preset_id}.yaml").read_text())
    assert data["context_size"] == 524288
    args = data["unit_vars"]["extra_args"]
    assert "--parallel 2" in args
    assert "--ubatch-size 256" in args, "default ubatch OOMs the pp buffer (gpumod-ztvm)"
    assert "--no-mmproj" in args, "text-only serving; vision is out of scope (PREREG)"
    assert "--chat-template-kwargs" in args
    assert "reasoning_effort" in args


@pytest.mark.parametrize("preset_id", sorted(_LADDER))
def test_mandatory_flags(preset_id: str) -> None:
    data = yaml.safe_load((_PRESETS_DIR / f"{preset_id}.yaml").read_text())
    args = data["unit_vars"]["extra_args"]
    assert data["unit_vars"].get("n_gpu_layers") == 999, (
        "full offload must never be left to the auto fitter (gpumod-cq3p)"
    )
    assert "--load-mode mmap" in args
    assert "--lazy-mode on" in args
    assert "--cache-type-k q8_0" in args
    assert "--cache-type-v q8_0" in args
    assert "--temp 1.0" in args
    assert "--top-p 0.95" in args
    assert "--top-k 64" in args
    assert "--alias" in args


@pytest.mark.parametrize("preset_id", sorted(_LADDER))
def test_vram_mb_is_marked_projection(preset_id: str) -> None:
    """The declaration MUST say PROJECTION until the fit window measures it."""
    line = next(
        ln
        for ln in (_PRESETS_DIR / f"{preset_id}.yaml").read_text().splitlines()
        if ln.startswith("vram_mb:")
    )
    assert "PROJECTION" in line, f"{preset_id}: vram_mb not marked PROJECTION"


@pytest.mark.parametrize("preset_id", sorted(_LADDER))
def test_paths_use_home_variable(preset_id: str) -> None:
    text = (_PRESETS_DIR / f"{preset_id}.yaml").read_text()
    assert "$HOME" in text
    assert re.search(r"/home/[A-Za-z]", text) is None, (
        "literal home paths are a PII-gate violation; use $HOME expansion"
    )


@pytest.mark.parametrize("preset_id", sorted(_LADDER))
def test_ports_unique_and_clear_of_incumbent(preset_id: str) -> None:
    data = yaml.safe_load((_PRESETS_DIR / f"{preset_id}.yaml").read_text())
    assert data["port"] == _LADDER[preset_id]["port"]
    ports = [_LADDER[k]["port"] for k in _LADDER]
    assert len(set(ports)) == len(ports), "ladder ports collide"
    assert data["port"] not in _INCUMBENT_PORTS


@pytest.mark.parametrize("preset_id", sorted(_LADDER))
def test_model_file_matches_quant(preset_id: str) -> None:
    data = yaml.safe_load((_PRESETS_DIR / f"{preset_id}.yaml").read_text())
    assert _LADDER[preset_id]["quant"] in data["model_path"]
    assert "Muse-Glimmer-1.5-30B" in data["model_path"]
    assert data["kv_cache_per_1k"] == 7
