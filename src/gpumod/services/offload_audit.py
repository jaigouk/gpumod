"""AUTO-offload risk audit for llama.cpp presets (gpumod-wgb4).

On current llama.cpp builds ``--n-gpu-layers -1`` means AUTO and ``--fit on``
is the default: when weights + KV + extras exceed free VRAM minus the fit
margin, llama-server silently runs layers on the CPU instead of failing
(gpumod-elq3: 27 vs 71 t/s decode). The llamacpp unit template renders
``unit_vars.n_gpu_layers | default(-1)``, so a missing key is AUTO too.

This audit is a static heuristic on the declared ``vram_mb``: it flags
AUTO presets whose footprint is within ``margin_mb`` of the card. A preset
whose ``vram_mb`` was measured while AUTO was already offloading can be
under-counted and slip through; the real fix is to measure and pin
``n_gpu_layers: 999``. Report only: nothing is modified.

An explicit ``--fit on`` in ``unit_vars.extra_args`` marks a deliberate
CPU/GPU split (gpumod-hs69.36, e.g. a model larger than the card): such
presets are not audited as risks, since pinning them would OOM, and are
listed separately by :func:`audit_intentional_splits`.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from gpumod.models import DriverType

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gpumod.models import PresetConfig

# ~1.5 GB: llama.cpp's 1024 MiB fit margin plus room for the compute
# buffers and drafter/mmproj extras that presets tend to under-count.
DEFAULT_MARGIN_MB = 1536

_AUTO_SPELLINGS = frozenset({"-1", "auto"})
# llama-server spells the flag --fit or -fit (Open/Closed: add aliases here).
_FIT_FLAGS = frozenset({"--fit", "-fit"})
_FIT_ON = "on"


@dataclass(frozen=True)
class OffloadRisk:
    """A llamacpp preset with AUTO layers and too little VRAM headroom."""

    preset_id: str
    vram_mb: int
    headroom_mb: int


def is_auto_layers(unit_vars: dict[str, object]) -> bool:
    """Return True if the rendered ``--n-gpu-layers`` is AUTO (-1 / auto / absent)."""
    value = unit_vars.get("n_gpu_layers")
    if value is None:
        return True
    return str(value).strip().lower() in _AUTO_SPELLINGS


def _tokenize(extra_args: object) -> list[str] | None:
    """Tokens of ``extra_args`` (shell-split str or list); None when unparseable."""
    if isinstance(extra_args, list):
        return [str(token) for token in extra_args]
    if not isinstance(extra_args, str):
        return None
    try:
        return shlex.split(extra_args)
    except ValueError:
        return None


def is_intentional_split(unit_vars: dict[str, object]) -> bool:
    """Return True if ``extra_args`` explicitly passes ``--fit on`` / ``-fit on``.

    Both ``flag on`` and ``flag=on`` spellings are accepted.

    Token-based, so ``--fit-target`` and text inside another flag's quoted
    value do not match. Unparseable ``extra_args`` counts as not a split.
    """
    tokens = _tokenize(unit_vars.get("extra_args"))
    if tokens is None:
        return False
    for i, token in enumerate(tokens):
        flag, sep, value = token.partition("=")
        if flag not in _FIT_FLAGS:
            continue
        if sep and value == _FIT_ON:
            return True
        if not sep and tokens[i + 1 : i + 2] == [_FIT_ON]:
            return True
    return False


def audit_intentional_splits(presets: Iterable[PresetConfig]) -> list[str]:
    """Return the ids of llamacpp presets that are explicit ``--fit on`` splits, sorted.

    Lists every explicit ``--fit on`` preset regardless of ``n_gpu_layers``.
    """
    return sorted(
        p.id
        for p in presets
        if p.driver == DriverType.LLAMACPP and is_intentional_split(p.unit_vars)
    )


def audit_auto_offload(
    presets: Iterable[PresetConfig],
    *,
    gpu_total_mb: int,
    margin_mb: int = DEFAULT_MARGIN_MB,
) -> list[OffloadRisk]:
    """Flag llamacpp presets with AUTO layers whose headroom is below ``margin_mb``.

    Intentional ``--fit on`` splits are skipped (see :func:`is_intentional_split`).
    Results are sorted tightest headroom first.
    """
    risks = [
        OffloadRisk(p.id, p.vram_mb, gpu_total_mb - p.vram_mb)
        for p in presets
        if p.driver == DriverType.LLAMACPP
        and is_auto_layers(p.unit_vars)
        and not is_intentional_split(p.unit_vars)
        and gpu_total_mb - p.vram_mb < margin_mb
    ]
    return sorted(risks, key=lambda r: (r.headroom_mb, r.preset_id))
