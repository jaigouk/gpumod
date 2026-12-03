"""AUTO-offload risk audit (gpumod-wgb4, option a).

llama.cpp treats ``--n-gpu-layers -1`` as AUTO and ``--fit on`` is the
default, so a preset whose footprint is close to the card size silently
runs layers on the CPU (gpumod-elq3: 27 vs 71 t/s decode). The audit
flags llamacpp presets with AUTO layers whose ``vram_mb`` is within a
margin of the card.
"""

from __future__ import annotations

from typing import Any

import pytest

from gpumod.models import DriverType, PresetConfig
from gpumod.services.offload_audit import (
    DEFAULT_MARGIN_MB,
    OffloadRisk,
    audit_auto_offload,
)

CARD_MB = 24564  # RTX 4090


def _preset(
    preset_id: str = "big",
    *,
    vram_mb: int = 23500,
    driver: DriverType = DriverType.LLAMACPP,
    unit_vars: dict[str, Any] | None = None,
) -> PresetConfig:
    return PresetConfig(
        id=preset_id,
        name=preset_id,
        driver=driver,
        vram_mb=vram_mb,
        unit_vars={"n_gpu_layers": -1} if unit_vars is None else unit_vars,
    )


def test_default_margin_is_one_and_a_half_gib() -> None:
    assert DEFAULT_MARGIN_MB == 1536


def test_flags_auto_preset_within_margin() -> None:
    risks = audit_auto_offload([_preset(vram_mb=23500)], gpu_total_mb=CARD_MB)
    assert risks == [OffloadRisk(preset_id="big", vram_mb=23500, headroom_mb=1064)]


def test_flags_auto_preset_larger_than_card() -> None:
    risks = audit_auto_offload([_preset(vram_mb=25000)], gpu_total_mb=CARD_MB)
    assert [r.headroom_mb for r in risks] == [-436]


def test_ignores_auto_preset_with_enough_headroom() -> None:
    assert audit_auto_offload([_preset(vram_mb=22000)], gpu_total_mb=CARD_MB) == []


def test_boundary_headroom_equal_to_margin_is_not_flagged() -> None:
    preset = _preset(vram_mb=CARD_MB - DEFAULT_MARGIN_MB)
    assert audit_auto_offload([preset], gpu_total_mb=CARD_MB) == []


def test_custom_margin() -> None:
    risks = audit_auto_offload([_preset(vram_mb=22000)], gpu_total_mb=CARD_MB, margin_mb=3000)
    assert [r.preset_id for r in risks] == ["big"]


@pytest.mark.parametrize("value", [999, "999", "all", 40, 0])
def test_ignores_pinned_layer_counts(value: object) -> None:
    preset = _preset(unit_vars={"n_gpu_layers": value})
    assert audit_auto_offload([preset], gpu_total_mb=CARD_MB) == []


@pytest.mark.parametrize("value", [-1, "-1", "auto", " AUTO "])
def test_auto_spellings_are_flagged(value: object) -> None:
    preset = _preset(unit_vars={"n_gpu_layers": value})
    assert len(audit_auto_offload([preset], gpu_total_mb=CARD_MB)) == 1


def test_missing_n_gpu_layers_is_auto() -> None:
    # The llamacpp template renders `default(-1)` when the key is absent.
    preset = _preset(unit_vars={"model_path": "/m"})
    assert len(audit_auto_offload([preset], gpu_total_mb=CARD_MB)) == 1


def test_ignores_non_llamacpp_drivers() -> None:
    preset = _preset(driver=DriverType.VLLM)
    assert audit_auto_offload([preset], gpu_total_mb=CARD_MB) == []


def test_results_sorted_by_tightest_headroom_first() -> None:
    presets = [_preset("a", vram_mb=23100), _preset("b", vram_mb=24000)]
    risks = audit_auto_offload(presets, gpu_total_mb=CARD_MB)
    assert [r.preset_id for r in risks] == ["b", "a"]
