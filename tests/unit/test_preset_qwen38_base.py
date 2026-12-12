"""Guard tests for the qwen38-27b-q4xl-mtp base preset (gpumod-elq3).

On current llama.cpp builds ``--n-gpu-layers -1`` means AUTO and ``--fit on`` is the
default. With weights + MTP drafter + mmproj + 90000-ctx q8_0 KV, fit moved layers to
the CPU and decode fell from 71.3 to 27.0 t/s (hs69.4 smoke). The fix pins full offload
and lowers the context so the measured peak leaves at least 1 GiB of the 24 GB card free.

Measured on the eGPU host, 2026-12-03 (smoke/rung_base_qwen38_ngl999_c64k.jsonl):
65536 ctx, -ngl 999 -ngld 999, mmproj kept -> 70.9 t/s decode, peak 22846 MiB.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import yaml

from gpumod.templates.presets import PresetLoader
from tests.unit.egpu_vram_budget import IDLE_FREE_MB_CURRENT_DRIVER, PROD_VRAM_MARGIN_MB

_PRESET = Path(__file__).resolve().parents[2] / "presets" / "llm" / "qwen38-27b-q4xl-mtp.yaml"

_CARD_TOTAL_MB = 24564
_MEASURED_PEAK_MB = 22846
_MIN_FREE_MB = 1024
_CTX = 65536
_FULL_OFFLOAD = 999


def _raw() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(_PRESET.read_text())
    return data


def _flag(tokens: list[str], name: str) -> str | None:
    if name in tokens:
        return tokens[tokens.index(name) + 1]
    return None


def test_target_layers_pinned_to_full_offload() -> None:
    # -1 = AUTO -> --fit may silently offload layers to the CPU.
    assert _raw()["unit_vars"]["n_gpu_layers"] == _FULL_OFFLOAD


def test_draft_layers_pinned_to_full_offload() -> None:
    tokens = shlex.split(_raw()["unit_vars"]["extra_args"])
    draft = _flag(tokens, "-ngld") or _flag(tokens, "--n-gpu-layers-draft")
    assert draft == str(_FULL_OFFLOAD)


def test_context_lowered_to_fit_with_headroom() -> None:
    raw = _raw()
    assert raw["context_size"] == _CTX
    assert raw["unit_vars"]["context_size"] == _CTX


def test_vision_kept() -> None:
    assert "--mmproj" in shlex.split(_raw()["unit_vars"]["extra_args"])


def test_vram_mb_covers_measured_peak() -> None:
    assert _raw()["vram_mb"] >= _MEASURED_PEAK_MB


def test_vram_mb_leaves_one_gib_free_and_passes_preflight() -> None:
    vram_mb = _raw()["vram_mb"]
    assert _CARD_TOTAL_MB - vram_mb >= _MIN_FREE_MB
    assert vram_mb + PROD_VRAM_MARGIN_MB <= IDLE_FREE_MB_CURRENT_DRIVER


def test_preset_still_loads_and_renders() -> None:
    loader = PresetLoader()
    preset = loader.load_file(_PRESET)
    service = loader.to_service(preset)
    assert service.id == "qwen38-27b-q4xl-mtp"
    assert service.vram_mb == _raw()["vram_mb"]
