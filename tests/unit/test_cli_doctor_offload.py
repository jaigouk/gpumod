"""`gpumod doctor offload` CLI (gpumod-wgb4): report-only, exit 0 clean / 1 findings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from gpumod.cli import app
from gpumod.models import DriverType, PresetConfig

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import Result


@pytest.fixture(autouse=True)
def _isolate_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GPUMOD_DATA_DIR", str(tmp_path / "data"))


def _preset(preset_id: str, vram_mb: int, n_gpu_layers: object = -1) -> PresetConfig:
    return PresetConfig(
        id=preset_id,
        name=preset_id,
        driver=DriverType.LLAMACPP,
        vram_mb=vram_mb,
        unit_vars={"n_gpu_layers": n_gpu_layers},
    )


@pytest.fixture
def presets(monkeypatch: pytest.MonkeyPatch):
    def install(items: list[PresetConfig]) -> None:
        monkeypatch.setattr(
            "gpumod.templates.presets.PresetLoader.discover_presets",
            lambda _self: items,
        )

    return install


def _invoke(*args: str) -> Result:
    return CliRunner().invoke(app, ["doctor", "offload", *args])


def test_clean_exits_zero(presets) -> None:
    presets([_preset("small", 8000), _preset("pinned", 23500, n_gpu_layers=999)])
    result = _invoke("--gpu-mb", "24564")
    assert result.exit_code == 0, result.output
    assert "offload OK: no audited AUTO-layer llamacpp preset" in result.output
    assert "24564 MiB" in result.output


def test_finding_exits_one_and_names_preset(presets) -> None:
    presets([_preset("tight", 23500), _preset("small", 8000)])
    result = _invoke("--gpu-mb", "24564")
    assert result.exit_code == 1, result.output
    assert "[auto-offload-risk] tight" in result.output
    assert "vram_mb 23500" in result.output
    assert "headroom 1064 MiB" in result.output
    assert "n_gpu_layers 999" in result.output
    assert "small" not in result.output


def test_margin_option(presets) -> None:
    presets([_preset("mid", 22000)])
    assert _invoke("--gpu-mb", "24564").exit_code == 0
    assert _invoke("--gpu-mb", "24564", "--margin-mb", "3000").exit_code == 1


def test_card_size_from_vram_tracker_when_not_given(
    presets, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpumod.models import GPUInfo

    async def fake_info(_self: object) -> GPUInfo:
        return GPUInfo(name="test-gpu", vram_total_mb=8188)

    monkeypatch.setattr("gpumod.services.vram.VRAMTracker.get_gpu_info", fake_info)
    presets([_preset("tight", 7500)])
    result = _invoke()
    assert result.exit_code == 1, result.output
    assert "8188 MiB" in result.output


def test_card_size_unavailable_exits_one_with_hint(
    presets, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gpumod.services.vram import NvidiaSmiError

    async def boom(_self: object) -> object:
        raise NvidiaSmiError("nvidia-smi not found")

    monkeypatch.setattr("gpumod.services.vram.VRAMTracker.get_gpu_info", boom)
    presets([_preset("tight", 7500)])
    result = _invoke()
    assert result.exit_code == 1
    assert "--gpu-mb" in result.output


def test_intentional_split_is_info_and_exit_zero(presets) -> None:
    # gpumod-hs69.36: an explicit --fit on split is reported, not counted.
    split = PresetConfig(
        id="split",
        name="split",
        driver=DriverType.LLAMACPP,
        vram_mb=23400,
        unit_vars={"n_gpu_layers": -1, "extra_args": "--fit on --parallel 1"},
    )
    presets([split])
    result = _invoke("--gpu-mb", "24564")
    assert result.exit_code == 0, result.output
    assert "[intentional-split] split" in result.output
    assert "[auto-offload-risk]" not in result.output


def test_intentional_split_does_not_hide_real_risk(presets) -> None:
    split = PresetConfig(
        id="split",
        name="split",
        driver=DriverType.LLAMACPP,
        vram_mb=23400,
        unit_vars={"extra_args": "--fit=on"},
    )
    presets([split, _preset("tight", 23500)])
    result = _invoke("--gpu-mb", "24564")
    assert result.exit_code == 1, result.output
    assert "[intentional-split] split" in result.output
    assert "[auto-offload-risk] tight" in result.output
    assert "1 preset(s) at risk" in result.output
