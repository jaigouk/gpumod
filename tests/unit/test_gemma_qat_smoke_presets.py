"""Guard tests for the Gemma 4 QAT smoke-target presets (gpumod-k0fx).

These two presets are the ones exercised by the sequential smoke run on this host after
gpumod-4cyf.1 root-caused the ``<unused49>xN`` degenerate output: on llama.cpp
build 5839ba3 the deprecated ``--chat-template-kwargs '{"enable_thinking":true}'``
silently no-ops, so the ``<|think|>`` token is never injected and the model
degenerates. The fix is ``--reasoning on``.

Scope is deliberately the *enumerated* two files (not a ``gemma4-*qat*`` glob):
the 12B/E2B QAT presets legitimately still use flat ``$HOME/bin/`` paths and are
out of this ticket's scope, so a glob would never go green.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from gpumod.preflight.vram_check import DEFAULT_SAFETY_MARGIN_MB

# presets/ lives at the repo root, two levels above tests/unit/.
_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets" / "llm"

# The two presets the sequential smoke run on this host drives.
SMOKE_PRESETS = ["gemma4-26b-a4b-qat-q4.yaml", "gemma4-31b-qat-q4.yaml"]

# RTX 4090 physical VRAM (nvidia-smi: 24564 MiB total). A static ceiling: if the
# declared budget + MTP overhead + margin cannot fit the *physical* card it can
# never fit *free* VRAM. The real fit gate is `gpumod preflight all` on an idle
# card (which reads runtime free VRAM); this is only a regression guard against
# an over-declared vram_mb (the 23000 value made 23000+1500+512=25012 > total).
RTX_4090_TOTAL_MB = 24564


def _load(name: str) -> dict:
    return yaml.safe_load((_PRESETS_DIR / name).read_text())


@pytest.mark.parametrize("name", SMOKE_PRESETS)
def test_no_stale_flat_gemma_path(name: str) -> None:
    """No smoke preset may reference the deleted flat $HOME/bin/gemma-4-* files."""
    text = (_PRESETS_DIR / name).read_text()
    assert "$HOME/bin/gemma-4-" not in text, (
        f"{name} still references a stale flat $HOME/bin/gemma-4-* path; "
        "the models now live under $HOME/bin/models/<name>/"
    )


@pytest.mark.parametrize("name", SMOKE_PRESETS)
def test_uses_reasoning_not_deprecated_kwargs(name: str) -> None:
    """The proven recipe uses --reasoning on, not the no-op --chat-template-kwargs."""
    extra = _load(name)["unit_vars"].get("extra_args", "")
    assert "--chat-template-kwargs" not in extra, (
        f"{name} still uses the deprecated --chat-template-kwargs flag, which "
        "silently no-ops on build 5839ba3 (gpumod-4cyf.1) and yields <unused49>xN"
    )
    assert "--reasoning" in extra, f"{name} is missing the --reasoning flag"


def test_31b_vram_budget_fits_card() -> None:
    """31B vram_mb + safety margin must fit the physical card.

    gpumod-hs69.31: the 31B runs at 24K context with full offload (n_gpu_layers
    999, measured peak 22670 MiB); the 1wre 128K / 22.8 GB figure was a partial
    CPU offload. The card leaves NO room to re-add MTP at this footprint, so this
    guards only ``vram_mb + margin <= total``; the old MTP-headroom requirement is
    gone (gpumod-gaf2 must re-add MTP at lower context).
    """
    vram_mb = _load("gemma4-31b-qat-q4.yaml")["vram_mb"]
    required = vram_mb + DEFAULT_SAFETY_MARGIN_MB
    assert required <= RTX_4090_TOTAL_MB, (
        f"31B vram_mb={vram_mb} + {DEFAULT_SAFETY_MARGIN_MB} margin = "
        f"{required} MB exceeds the {RTX_4090_TOTAL_MB} MB physical card; "
        f"preflight can never pass"
    )
