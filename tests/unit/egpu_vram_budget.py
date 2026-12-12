"""Test helper: the eGPU host's VRAM budget on the current driver (gpumod-uege).

One source for the driver facts the bench-preset fit tests compare against, so a
driver change is a one-line edit here instead of a stale per-file constant (the
old 24080 MiB idle-free value outlived its driver in several test files).

- ``IDLE_FREE_MB_CURRENT_DRIVER``: free VRAM on the idle 24 GB card under driver
  580.196.07, which reserves 902 MiB (gpumod-ubji, measured 2026-12-12).
- ``PROD_VRAM_MARGIN_MB``: the production preflight margin
  (``GPUMOD_VRAM_SAFETY_MARGIN_MB`` in the user manager environment), not the
  code default ``DEFAULT_SAFETY_MARGIN_MB``.

Not collected by pytest (no ``test_`` prefix).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpumod.preflight.vram_check import VRAMCheck

if TYPE_CHECKING:
    from gpumod.models import Service

IDLE_FREE_MB_CURRENT_DRIVER = 23649
PROD_VRAM_MARGIN_MB = 256


def prod_preflight_required_mb(service: Service) -> int:
    """VRAM the real prod preflight requires free: vram_mb + MTP overhead + margin."""
    return service.vram_mb + VRAMCheck()._compute_mtp_overhead(service) + PROD_VRAM_MARGIN_MB
