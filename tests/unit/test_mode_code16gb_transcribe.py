"""Tests for the extended code-16gb mode bundle (gpumod-njtb).

modes/code-16gb.yaml goes from ONE service (the 2-slot gemma multi2 preset)
to TWO: the single-slot member gemma4-12b-qat-mtp-q4 (gpumod-njtb downshift —
multi2 stays reserved for modes/hermes-vibe-2x) plus the new ASR sidecar
transcribe-cohere-2.0. Mode-switch ordering starts gemma first
(discrete-first, then id: services/manager.py:504-509).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODE_FILE = _REPO_ROOT / "modes" / "code-16gb.yaml"


def _load_mode() -> dict[str, Any]:
    data: Any = yaml.safe_load(_MODE_FILE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_code16gb_lists_single_slot_member_and_asr() -> None:
    """Both services in the bundle; multi2 is gone from THIS mode."""
    mode = _load_mode()
    services = set(mode["services"])
    assert services == {"gemma4-12b-qat-mtp-q4", "transcribe-cohere-2.0"}, services
    assert "gemma4-12b-qat-mtp-q4-multi2" not in services


def test_code16gb_description_no_longer_claims_two_slots() -> None:
    mode = _load_mode()
    description = mode["description"]
    assert "--parallel 2" not in description
    assert "two concurrent coding slots" not in description


def test_code16gb_description_names_both_services() -> None:
    mode = _load_mode()
    description = mode["description"]
    assert "gemma4-12b-qat-mtp-q4" in description
    assert "transcribe-cohere-2.0" in description


def test_code16gb_still_points_at_the_swap_router() -> None:
    """The llama-swap :7140 / "code" / k3s-rollback contract is unchanged."""
    mode = _load_mode()
    assert "7140" in mode["description"]
    assert "code" in mode["description"]
