"""Full-offload pins on the large AUTO-layer llamacpp presets (gpumod-hs69.31).

``n_gpu_layers: -1`` is AUTO on current llama.cpp, and the default ``--fit on``
silently runs layers on the CPU when the footprint nears the card
(gpumod-elq3: 27 vs 71 t/s). These presets were measured on the eGPU host
(RTX 4090, 24564 MiB) as real units, then pinned to ``999`` so an oversized
config fails at load instead of quietly offloading. ``vram_mb`` is the measured
AFTER peak plus 300..400 MiB.
"""

from __future__ import annotations

import shlex
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from gpumod.services.offload_audit import audit_auto_offload
from gpumod.templates.presets import PresetLoader

if TYPE_CHECKING:
    from gpumod.models import PresetConfig

_PRESETS_ROOT = Path(__file__).resolve().parents[2] / "presets"
_CARD_MB = 24564

# nvidia-smi peak memory.used (MiB) with the pin, smoke decode + 8K prefill,
# measured 2026-12-04 on the eGPU host (gpumod-hs69.31).
# gemma4-31b-qat-q4 at ctx 24576 (131072 does not load fully on the GPU).
_MEASURED_PEAK_MB: dict[str, int] = {
    "gemma4-26b-a4b-qat-q4": 19554,
    "gemma4-31b-qat-q4": 22670,
    "laguna-xs-2.1-q4km": 23162,
}

_PINNED = ("gemma4-26b-a4b-qat-q4", "gemma4-31b-qat-q4", "laguna-xs-2.1-q4km")


def _load(preset_id: str) -> PresetConfig:
    return PresetLoader().load_file(_PRESETS_ROOT / "llm" / f"{preset_id}.yaml")


@pytest.mark.parametrize("preset_id", _PINNED)
def test_n_gpu_layers_pinned_to_999(preset_id: str) -> None:
    preset = _load(preset_id)
    assert preset.unit_vars["n_gpu_layers"] == 999


_DRAFTER_FLAGS = frozenset({"--model-draft", "-md", "--spec-type", "-hfd", "--hf-repo-draft"})


def _drafter_layers_ok(extra_args: str) -> bool:
    """True if there is no drafter, or the drafter is pinned with -ngld 999."""
    tokens = shlex.split(extra_args)
    if not _DRAFTER_FLAGS & set(tokens):
        return True
    return any(
        tok in ("-ngld", "--n-gpu-layers-draft") and nxt == "999" for tok, nxt in pairwise(tokens)
    )


@pytest.mark.parametrize(
    ("extra_args", "ok"),
    [
        ("--temp 1.0 --reasoning on", True),
        ("--model-draft d.gguf --spec-type draft-mtp", False),
        ("--model-draft d.gguf -ngld 999", True),
        ("--spec-type draft-mtp --n-gpu-layers-draft 999", True),
        ("--model-draft d.gguf -ngld -1", False),
    ],
)
def test_drafter_check_can_fail(extra_args: str, ok: bool) -> None:
    assert _drafter_layers_ok(extra_args) is ok


@pytest.mark.parametrize("preset_id", _PINNED)
def test_drafter_layers_pinned_too(preset_id: str) -> None:
    extra = str(_load(preset_id).unit_vars.get("extra_args", ""))
    assert _drafter_layers_ok(extra), f"{preset_id} has a drafter without -ngld 999"


@pytest.mark.parametrize("preset_id", _PINNED)
def test_vram_mb_is_measured_peak_plus_300_to_400(preset_id: str) -> None:
    peak = _MEASURED_PEAK_MB[preset_id]
    assert peak + 300 <= _load(preset_id).vram_mb <= peak + 400


def test_doctor_offload_no_longer_flags_pinned() -> None:
    presets = PresetLoader([_PRESETS_ROOT]).discover_presets()
    flagged = {r.preset_id for r in audit_auto_offload(presets, gpu_total_mb=_CARD_MB)}
    assert not flagged & set(_PINNED)


def test_intentional_split_not_pinned() -> None:
    """laguna-s-2.1-q2kxl is a deliberate --fit on CPU/GPU split; 999 would OOM."""
    assert _load("laguna-s-2.1-q2kxl").unit_vars["n_gpu_layers"] == -1
