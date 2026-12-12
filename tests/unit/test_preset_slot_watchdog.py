"""Pin which presets opt in to the slot-progress watchdog (gpumod-4vcz Step 7).

Only the code-mode service opts in (``restart``, operator ruling). The measured bench arm
must stay off so a bench window is never restarted by the timer. Any opt-in must be a
single-model llama.cpp preset that exposes ``/slots``.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

from gpumod.services.slot_progress import WatchAction, WatchConfig

_PRESETS = Path(__file__).resolve().parents[2] / "presets"
_CODE_ID = "swift-qwen4-35b-gsq-iq3xxs-xhigh-code"
_BENCH_ID = "swift-qwen4-35b-gsq-iq3xxs-xhigh"
_ALL = sorted(_PRESETS.rglob("*.yaml"))


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
    return data


def _unit_vars(preset_id: str) -> dict[str, Any]:
    uv: dict[str, Any] = _load(_PRESETS / "llm" / f"{preset_id}.yaml").get("unit_vars") or {}
    return uv


def test_code_preset_opts_in_restart() -> None:
    assert WatchConfig.from_unit_vars(_unit_vars(_CODE_ID)).action == WatchAction.RESTART


def test_bench_arm_does_not_opt_in() -> None:
    assert WatchConfig.from_unit_vars(_unit_vars(_BENCH_ID)).action == WatchAction.OFF


@pytest.mark.parametrize("path", _ALL, ids=lambda p: p.stem)
def test_opt_in_values_valid(path: Path) -> None:
    WatchConfig.from_unit_vars(_load(path).get("unit_vars") or {})


@pytest.mark.parametrize("path", _ALL, ids=lambda p: p.stem)
def test_opted_in_presets_are_single_model_llamacpp_with_slots(path: Path) -> None:
    data = _load(path)
    uv = data.get("unit_vars") or {}
    if WatchConfig.from_unit_vars(uv).action == WatchAction.OFF:
        return
    assert data.get("driver") == "llamacpp"
    assert "models_dir" not in uv
    assert "--no-slots" not in shlex.split(uv.get("extra_args") or "")
