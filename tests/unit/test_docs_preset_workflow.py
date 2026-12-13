"""Doc-assertion tests for the canonical preset how-to (gpumod-jjbu).

Ties the numbers in ``docs/internal/presets-workflow.md`` to the shared eGPU
VRAM-budget helper, so the next driver change (an edit to
``tests/unit/egpu_vram_budget.py``) turns this file red until the doc follows.
Also guards against the stale sizing text coming back and checks that the
published entry points hand off to the how-to.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.egpu_vram_budget import IDLE_FREE_MB_CURRENT_DRIVER, PROD_VRAM_MARGIN_MB

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW = _REPO_ROOT / "docs" / "internal" / "presets-workflow.md"
_WORKFLOW_URL = "https://github.com/jaigouk/gpumod/blob/main/docs/internal/presets-workflow.md"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _joined(path: Path) -> str:
    """The file with line breaks joined, so a wrapped sentence still matches."""
    return " ".join(_text(path).splitlines())


def test_workflow_states_idle_free_from_helper() -> None:
    assert str(IDLE_FREE_MB_CURRENT_DRIVER) in _text(_WORKFLOW)


def test_workflow_states_prod_margin_from_helper() -> None:
    text = _joined(_WORKFLOW)
    margin = str(PROD_VRAM_MARGIN_MB)
    start = 0
    while (idx := text.find("GPUMOD_VRAM_SAFETY_MARGIN_MB", start)) != -1:
        window = text[idx : idx + len("GPUMOD_VRAM_SAFETY_MARGIN_MB") + 200]
        if margin in window:
            return
        start = idx + 1
    pytest.fail(f"no GPUMOD_VRAM_SAFETY_MARGIN_MB within 200 chars of {margin}")


def test_workflow_names_peak_sizing_rule() -> None:
    assert "ceil10(peak + 300)" in _text(_WORKFLOW)


def test_workflow_names_fit_helper() -> None:
    text = _text(_WORKFLOW)
    assert "tests/unit/egpu_vram_budget.py" in text
    assert "prod_preflight_required_mb" in text
    assert "IDLE_FREE_MB_CURRENT_DRIVER" in text


@pytest.mark.parametrize(
    "stale",
    [
        "GGUF file size \u00d7 1.1",  # the old "x 1.1" formula (multiplication sign)
        "Available VRAM - 1GB buffer",
        "Then increase gradually",
        "n_gpu_layers: 30",
        "gpumod gpu_status",
        "gpumod list_gguf_files",
        "gpumod-89z",
        "~24000 MB",
    ],
)
def test_workflow_has_no_stale_sizing_text(stale: str) -> None:
    assert stale not in _text(_WORKFLOW)


@pytest.mark.parametrize(
    "entry_point",
    [
        "docs/getting-started/first-service.md",
        "docs/getting-started/pick-a-mode.md",
        "docs/user-guide/mcp-workflows.md",
        "docs/getting-started/cli.md",
    ],
)
def test_entry_points_link_workflow(entry_point: str) -> None:
    # The how-to is published on the docs site (gpumod-pamy), so entry points
    # may hand off with a relative link instead of the absolute GitHub URL.
    text = _text(_REPO_ROOT / entry_point)
    assert _WORKFLOW_URL in text or "internal/presets-workflow.md" in text


def test_cli_preflight_example_uses_current_driver() -> None:
    text = _text(_REPO_ROOT / "docs" / "getting-started" / "cli.md")
    assert "24080" not in text
    assert str(IDLE_FREE_MB_CURRENT_DRIVER) in text
    assert f"+{PROD_VRAM_MARGIN_MB} MB margin" in text
