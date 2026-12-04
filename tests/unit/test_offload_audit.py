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
    audit_intentional_splits,
    is_intentional_split,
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


# gpumod-hs69.36: an explicit ``--fit on`` in extra_args is a deliberate
# CPU/GPU split (e.g. a 39.7 GB model on a 24 GB card). Pinning it would OOM,
# so the audit reports it as informational instead of a risk.


def test_explicit_fit_on_is_intentional_split() -> None:
    assert is_intentional_split({"extra_args": "--fit on --parallel 1"}) is True


def test_fit_equals_on_is_intentional_split() -> None:
    assert is_intentional_split({"extra_args": "--parallel 1 --fit=on"}) is True


@pytest.mark.parametrize(
    "extra_args", ["-fit on --parallel 1", "--parallel 1 -fit=on", "--fit on", "--fit=on"]
)
def test_fit_short_and_long_aliases_are_intentional_split(extra_args: str) -> None:
    assert is_intentional_split({"extra_args": extra_args}) is True


def test_fit_on_across_yaml_whitespace_is_intentional_split() -> None:
    assert is_intentional_split({"extra_args": "--parallel 1\n--fit   on\n"}) is True


def test_fit_on_in_list_extra_args() -> None:
    assert is_intentional_split({"extra_args": ["--fit", "on", "--parallel", "1"]}) is True


@pytest.mark.parametrize(
    "unit_vars",
    [
        {"extra_args": "--fit off --parallel 1"},
        {"extra_args": "--parallel 1"},
        {"model_path": "/m"},
        {"extra_args": "--fit"},
    ],
)
def test_fit_off_is_not_split(unit_vars: dict[str, Any]) -> None:
    assert is_intentional_split(unit_vars) is False


@pytest.mark.parametrize(
    "extra_args",
    ["--fit-target 512", "--fit-target on", "-fit-target on", "-fit off", "--alias '--fit on'"],
)
def test_fit_substring_in_other_flag_is_not_split(extra_args: str) -> None:
    assert is_intentional_split({"extra_args": extra_args}) is False


def test_unparseable_extra_args_is_not_split() -> None:
    assert is_intentional_split({"extra_args": "--fit on --alias 'unbalanced"}) is False


def test_audit_skips_intentional_split_even_when_tight() -> None:
    split = _preset(
        "split", vram_mb=23400, unit_vars={"n_gpu_layers": -1, "extra_args": "--fit on"}
    )
    tight = _preset("tight", vram_mb=23500)
    risks = audit_auto_offload([split, tight], gpu_total_mb=CARD_MB)
    assert [r.preset_id for r in risks] == ["tight"]


def test_audit_intentional_splits_lists_ids_sorted() -> None:
    presets = [
        _preset("zeta", unit_vars={"extra_args": "--fit on"}),
        _preset("plain"),
        _preset("alpha", unit_vars={"extra_args": "--fit=on --parallel 1"}),
        _preset("vllm", driver=DriverType.VLLM, unit_vars={"extra_args": "--fit on"}),
    ]
    assert audit_intentional_splits(presets) == ["alpha", "zeta"]
