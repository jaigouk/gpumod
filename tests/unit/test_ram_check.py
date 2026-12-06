"""Tests for RAM preflight check (gpumod-bfx).

Tests cover:
- RAMCheck preflight validation
- Passing when RAM is sufficient
- Warning when RAM is low
- Failing when RAM is critical
- Configurable thresholds
- Graceful handling of unreadable/malformed /proc/meminfo
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest
import yaml

from gpumod.preflight.ram_check import (
    DEFAULT_MIN_FREE_MB,
    DEFAULT_MMAP_OVERHEAD_FACTOR,
    RAMCheck,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_meminfo(path: Path, mem_available_mb: int, mem_total_mb: int = 32768) -> None:
    """Write a synthetic /proc/meminfo file for testing."""
    path.write_text(
        f"MemTotal:       {mem_total_mb * 1024} kB\n"
        f"MemFree:        {mem_available_mb * 512} kB\n"
        f"MemAvailable:   {mem_available_mb * 1024} kB\n"
        f"SwapFree:       8388608 kB\n"
    )


def _make_mock_service(model_path: str | None = None):
    """Create a minimal mock service for RAM check.

    When ``model_path`` is provided, populate ``extra_config['unit_vars']``
    so the model-file-size aware check (gpumod-lgt) can see it.
    """
    from unittest.mock import MagicMock

    service = MagicMock()
    service.id = "test-svc"
    service.vram_mb = 8000
    if model_path is not None:
        service.extra_config = {"unit_vars": {"model_path": model_path}}
    else:
        service.extra_config = {"unit_vars": {}}
    return service


def _make_gguf(path: Path, size_mb: int) -> Path:
    """Create a fake GGUF file of the given size (in MB) for size-aware tests."""
    path.write_bytes(b"")
    # Use truncate to create a sparse file of the requested size without
    # actually allocating the bytes — perfect for st_size testing.
    with path.open("r+b") as f:
        f.truncate(size_mb * 1024 * 1024)
    return path


# ---------------------------------------------------------------------------
# RAMCheck Tests
# ---------------------------------------------------------------------------


class TestRAMCheck:
    """Tests for RAMCheck preflight validation."""

    def test_name_property(self, tmp_path: Path) -> None:
        """Check has correct name."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=8192)
        check = RAMCheck(meminfo_path=meminfo)
        assert check.name == "ram"

    @pytest.mark.asyncio
    async def test_passes_when_ram_sufficient(self, tmp_path: Path) -> None:
        """Check passes when MemAvailable is well above thresholds."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=8192)

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.passed is True
        assert result.severity == "info"

    @pytest.mark.asyncio
    async def test_warns_when_ram_low(self, tmp_path: Path) -> None:
        """Check warns when MemAvailable is below warn threshold but above min."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=3000)  # Below 4096, above 2048

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.passed is True
        assert result.severity == "warning"
        assert "3000" in result.message or "ram" in result.message.lower()

    @pytest.mark.asyncio
    async def test_fails_when_ram_critical(self, tmp_path: Path) -> None:
        """Check fails when MemAvailable is below min threshold."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=512)  # Below 1024

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.passed is False
        assert result.severity == "error"

    @pytest.mark.asyncio
    async def test_error_includes_remediation(self, tmp_path: Path) -> None:
        """Error result includes actionable remediation text."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=512)

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.passed is False
        assert result.remediation is not None
        # Should mention available memory and suggest action
        assert "512" in result.remediation or "available" in result.remediation.lower()

    @pytest.mark.asyncio
    async def test_custom_thresholds(self, tmp_path: Path) -> None:
        """Custom min and warn thresholds are respected."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1500)

        # With default thresholds (min=2048), 1500 MB would be error
        # With custom thresholds (min=1024), 1500 MB should be warning (< warn=2048)
        check = RAMCheck(
            min_free_mb=1024,
            warn_free_mb=2048,
            meminfo_path=meminfo,
        )
        result = await check.check(_make_mock_service())

        assert result.passed is True
        assert result.severity == "warning"

    @pytest.mark.asyncio
    async def test_handles_unreadable_procmeminfo(self, tmp_path: Path) -> None:
        """Gracefully handles nonexistent /proc/meminfo path."""
        meminfo = tmp_path / "nonexistent_meminfo"
        # Don't create the file

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        # Should warn, not error — don't block service on unreadable meminfo
        assert result.passed is True
        assert result.severity == "warning"

    @pytest.mark.asyncio
    async def test_handles_malformed_procmeminfo(self, tmp_path: Path) -> None:
        """Gracefully handles garbage content in meminfo."""
        meminfo = tmp_path / "meminfo"
        meminfo.write_text("this is not valid meminfo content\nfoo bar baz\n")

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        # Should warn — MemAvailable not found
        assert result.passed is True
        assert result.severity == "warning"

    @pytest.mark.asyncio
    async def test_passes_at_exact_warn_threshold(self, tmp_path: Path) -> None:
        """Exactly at warn threshold should be info (pass), not warning."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=4096)  # Exactly at warn threshold

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.passed is True
        assert result.severity == "info"

    @pytest.mark.asyncio
    async def test_fails_at_exact_min_threshold(self, tmp_path: Path) -> None:
        """Exactly at min threshold should be warning, not error."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1024)  # Exactly at min threshold

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        # 1024 is NOT less than 1024, so should pass as warning (< 4096)
        assert result.passed is True
        assert result.severity == "warning"

    @pytest.mark.asyncio
    async def test_error_message_includes_threshold(self, tmp_path: Path) -> None:
        """Error message includes the minimum threshold value."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=500)

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.passed is False
        assert "500" in result.message
        assert "1024" in result.message  # Default min threshold

    @pytest.mark.asyncio
    async def test_warning_message_includes_available_ram(self, tmp_path: Path) -> None:
        """Warning message includes the MemAvailable value."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=2000)

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.passed is True
        assert result.severity == "warning"
        assert "2000" in result.message

    @pytest.mark.asyncio
    async def test_remediation_includes_total_ram(self, tmp_path: Path) -> None:
        """Error remediation includes MemTotal for context."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=500, mem_total_mb=32768)

        check = RAMCheck(meminfo_path=meminfo)
        result = await check.check(_make_mock_service())

        assert result.remediation is not None
        assert "32768" in result.remediation  # MemTotal
        assert "500" in result.remediation  # MemAvailable


# ---------------------------------------------------------------------------
# gpumod-lgt: model file size aware checks
# ---------------------------------------------------------------------------


class TestRAMCheckModelFileSize:
    """RAMCheck should refuse to start a service when MemAvailable cannot
    accommodate the mmap of the service's model file plus a baseline cushion.

    Triggered the 2026-05-24 OOM hard reboot: an 18 GB GGUF loaded via
    llama.cpp mmap consumed page cache faster than MemAvailable predicted,
    and the existing threshold-only check passed (MemAvailable > 4 GB warn).
    """

    @pytest.mark.asyncio
    async def test_fails_when_model_file_exceeds_available_ram(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=10000)  # plenty by threshold
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)  # 18 GB

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.1)
        result = await check.check(_make_mock_service(model_path=str(gguf)))

        # 18000 * 1.1 = 19800 MB required, only 10000 MB available
        assert result.passed is False
        assert result.severity == "error"
        # Message should reference the file size and the gap
        assert "18000" in result.message or "19" in result.message
        assert result.remediation is not None
        assert "model" in result.remediation.lower()

    @pytest.mark.asyncio
    async def test_passes_when_model_fits_with_overhead(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=25000)  # 25 GB
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)  # 18 GB

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.1)
        result = await check.check(_make_mock_service(model_path=str(gguf)))

        # 18000 * 1.1 = 19800 + min_free 1024 = 20824 MB. 25000 > 20824 ✓
        assert result.passed is True
        assert result.severity == "info"

    @pytest.mark.asyncio
    async def test_falls_back_when_no_model_path(self, tmp_path: Path) -> None:
        """Services without a model_path use the threshold-only check."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=8000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.1)
        # No model_path → check falls back to threshold semantics
        result = await check.check(_make_mock_service())

        assert result.passed is True
        assert result.severity == "info"

    @pytest.mark.asyncio
    async def test_handles_nonexistent_model_file_gracefully(self, tmp_path: Path) -> None:
        """If model_path is configured but the file doesn't exist, the check
        falls back to threshold-only (don't pre-fail when the downloader
        hasn't run yet)."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=8000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.1)
        result = await check.check(
            _make_mock_service(model_path=str(tmp_path / "nonexistent.gguf"))
        )

        # File doesn't exist → can't size-check → fall back to threshold,
        # which passes at 8000 MB.
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_mmap_overhead_factor_configurable(self, tmp_path: Path) -> None:
        """Higher factor refuses tighter scenarios that the default would
        allow — operators on fragmentation-prone hosts can dial it up."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=20000)  # 20 GB
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)

        # Default factor 1.1 → 18000 * 1.1 = 19800 + 1024 = 20824 → fails by 824
        default = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.1)
        result_default = await default.check(_make_mock_service(model_path=str(gguf)))
        # Aggressive factor 1.5 → 18000 * 1.5 = 27000 + 1024 → fails harder
        aggressive = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.5)
        result_aggressive = await aggressive.check(_make_mock_service(model_path=str(gguf)))

        # Both fail at 20 GB available
        assert result_default.passed is False
        assert result_aggressive.passed is False
        # Aggressive should report the higher overhead factor
        assert "1.5" in result_aggressive.message
        assert "1.1" in result_default.message

    @pytest.mark.asyncio
    async def test_failure_message_includes_file_size_and_deficit(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=5000)
        gguf = _make_gguf(tmp_path / "qwen.gguf", size_mb=18000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.1)
        result = await check.check(_make_mock_service(model_path=str(gguf)))

        assert result.passed is False
        # Remediation must surface enough numbers for the operator to act
        assert result.remediation is not None
        text = result.remediation
        assert "5000" in text  # available
        assert "18000" in text or "18 GB" in text  # file size
        assert "qwen.gguf" in text or "model" in text.lower()


# ---------------------------------------------------------------------------
# gpumod-ki89: default constants guard + factor=1.0 behavior
# ---------------------------------------------------------------------------


class TestRAMCheckDefaultConstants:
    """Guard tests for the default constants after gpumod-ki89 recalibration.

    GGML_CUDA_NO_PINNED=1 (gpumod-56md) eliminated the cudaHostAlloc freeze
    class, making factor=1.0 safe. These tests catch accidental drift.
    """

    def test_default_overhead_factor_is_0_9(self) -> None:
        assert DEFAULT_MMAP_OVERHEAD_FACTOR == 0.9

    def test_default_min_free_mb_is_1024(self) -> None:
        assert DEFAULT_MIN_FREE_MB == 1024

    @pytest.mark.asyncio
    async def test_default_factor_passes_at_threshold(self, tmp_path: Path) -> None:
        """With factor=0.9, MemAvailable = int(model_size*0.9) + 1024 should pass."""
        meminfo = tmp_path / "meminfo"
        # 17365 * 0.9 = 15628.5 → int() = 15628, + 1024 = 16652
        _write_meminfo(meminfo, mem_available_mb=16653)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=17365)

        check = RAMCheck(meminfo_path=meminfo)  # uses defaults
        result = await check.check(_make_mock_service(model_path=str(gguf)))

        assert result.passed is True

    @pytest.mark.asyncio
    async def test_default_factor_fails_below_threshold(self, tmp_path: Path) -> None:
        """With factor=0.9, MemAvailable below threshold should fail."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=16651)  # 1 MB below threshold
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=17365)

        check = RAMCheck(meminfo_path=meminfo)  # uses defaults
        result = await check.check(_make_mock_service(model_path=str(gguf)))

        assert result.passed is False
        assert result.severity == "error"


# ---------------------------------------------------------------------------
# gpumod-s9lm: iGPU/Vulkan backend dispatch (overhead_factor=1.0)
# ---------------------------------------------------------------------------


class TestRAMCheckIgpuVulkanBackend:
    """gpumod-s9lm: For services with unit_vars.backend == 'vulkan', RAMCheck
    must use overhead_factor=1.0 (iGPU: weights + GTT both in DDR5) instead
    of the CUDA default 0.9 (weights leave host RAM for dGPU VRAM).

    Spike gpumod-vkig measured 3 iGPU sidecars = ~3.25 GiB on Vulkan0;
    gpumod-vkcc measured all 4 = 3.06 GiB peak / MemAvail floor 19.9 GiB.
    """

    @pytest.mark.asyncio
    async def test_vulkan_backend_uses_factor_1_0(self, tmp_path: Path) -> None:
        """iGPU/Vulkan service: required RAM = file_size * 1.0 + min_free."""
        meminfo = tmp_path / "meminfo"
        # Tight margin: 18000 * 1.0 + 1024 = 19024 MB required.
        # iGPU: 19025 available -> pass; 19023 -> fail.
        _write_meminfo(meminfo, mem_available_mb=19025)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=0.9)
        svc = _make_mock_service(model_path=str(gguf))
        svc.extra_config["unit_vars"]["backend"] = "vulkan"
        result = await check.check(svc)
        assert result.passed is True
        assert "1.0" in result.message or result.severity == "info"

    @pytest.mark.asyncio
    async def test_vulkan_backend_fails_below_full_resident_threshold(
        self, tmp_path: Path
    ) -> None:
        """iGPU service with MemAvailable just below file_size + min_free fails."""
        meminfo = tmp_path / "meminfo"
        # 18000 * 1.0 + 1024 = 19024 MB required; 19023 available -> fail.
        _write_meminfo(meminfo, mem_available_mb=19023)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=0.9)
        svc = _make_mock_service(model_path=str(gguf))
        svc.extra_config["unit_vars"]["backend"] = "vulkan"
        result = await check.check(svc)
        assert result.passed is False
        assert result.severity == "error"
        assert "1.0" in result.message  # error reports the resolved factor, not the CUDA default

    @pytest.mark.asyncio
    async def test_cuda_backend_unchanged_when_vulkan_absent(self, tmp_path: Path) -> None:
        """Default (no backend key) still uses the constructor's mmap_overhead_factor (0.9)."""
        meminfo = tmp_path / "meminfo"
        # 18000 * 0.9 = 16200 + 1024 = 17224 MB required.
        # 17225 available -> pass (would fail at 1.0 = 19024 MB required).
        _write_meminfo(meminfo, mem_available_mb=17225)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=0.9)
        svc = _make_mock_service(model_path=str(gguf))
        # No unit_vars.backend key — defaults to CUDA path.
        result = await check.check(svc)
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_vulkan_dispatch_handles_missing_unit_vars(self, tmp_path: Path) -> None:
        """Service without unit_vars at all treats as CUDA (falls through)."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=25000)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=0.9)
        svc = _make_mock_service(model_path=str(gguf))
        # Simulate a service whose extra_config lacks unit_vars entirely.
        svc.extra_config = {}
        result = await check.check(svc)
        # Should pass with CUDA 0.9 factor (25000 > 18000*0.9+1024=17224).
        assert result.passed is True


# ---------------------------------------------------------------------------
# gpumod-3kf7: per-service unit_vars.mmap_overhead_factor override
# ---------------------------------------------------------------------------


class TestRAMCheckMmapFactorOverride:
    """gpumod-3kf7: unit_vars.mmap_overhead_factor overrides the CUDA default
    (0.9) and the Vulkan dispatch (1.0). For CPU/GPU-split MoE models (llama.cpp
    --fit) the permanent mmap'd expert split is demand-paged, not resident —
    the 0.9 default can exceed total RAM and block a provably-safe start.
    """

    @pytest.mark.asyncio
    async def test_override_factor_lowers_requirement(self, tmp_path: Path) -> None:
        """37846 MB file at 0.6 needs 23731 MB — passes at 24000 available
        (default 0.9 would require 35085 MB and fail)."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=24000)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=37846)

        check = RAMCheck(meminfo_path=meminfo)
        svc = _make_mock_service(model_path=str(gguf))
        svc.extra_config["unit_vars"]["mmap_overhead_factor"] = 0.6
        result = await check.check(svc)
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_override_still_fails_when_ram_genuinely_low(self, tmp_path: Path) -> None:
        """The override keeps the gate meaningful: below the adjusted need, fail."""
        meminfo = tmp_path / "meminfo"
        # 37846 * 0.6 + 1024 = 23731 MB required; 23730 available -> fail.
        _write_meminfo(meminfo, mem_available_mb=23730)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=37846)

        check = RAMCheck(meminfo_path=meminfo)
        svc = _make_mock_service(model_path=str(gguf))
        svc.extra_config["unit_vars"]["mmap_overhead_factor"] = 0.6
        result = await check.check(svc)
        assert result.passed is False
        assert result.severity == "error"
        assert "0.6" in result.message

    @pytest.mark.asyncio
    async def test_invalid_override_falls_back_to_default(self, tmp_path: Path) -> None:
        """Non-numeric / out-of-range overrides are ignored (no bypass via typo)."""
        meminfo = tmp_path / "meminfo"
        # 18000 * 0.9 + 1024 = 17224 MB required; 17225 available -> passes ONLY
        # if the bad override is ignored and 0.9 applies (1.0 would need 19024).
        _write_meminfo(meminfo, mem_available_mb=17225)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)

        for bad in ("0.1", -0.5, 2.0, True):
            check = RAMCheck(meminfo_path=meminfo)
            svc = _make_mock_service(model_path=str(gguf))
            svc.extra_config["unit_vars"]["mmap_overhead_factor"] = bad
            result = await check.check(svc)
            assert result.passed is True


# ---------------------------------------------------------------------------
# gpumod-paso: audio sidecar CPU-RSS floor (unit_vars.host_ram_mb)
# ---------------------------------------------------------------------------


class TestRAMCheckAudioSidecarRss:
    """gpumod-paso: audio sidecars with `unit_vars.host_ram_mb` declare an
    additive CPU-RSS floor that RAMCheck adds to the required RAM. For
    CPU-only audio services (Kokoro, Piper) with no model file, this is the
    ONLY substantive check beyond the bare min_free threshold.
    """

    @pytest.mark.asyncio
    async def test_cpu_audio_with_host_ram_passes_when_room(self, tmp_path: Path) -> None:
        """CPU audio (no model file) + host_ram_mb=547, MemAvailable=2500,
        min_free=1024 — passes (547 + 1024 = 1571 < 2500)."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=2500)
        check = RAMCheck(meminfo_path=meminfo)
        svc = _make_mock_service()  # no model_path
        svc.extra_config["unit_vars"]["host_ram_mb"] = 547
        result = await check.check(svc)
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_cpu_audio_with_host_ram_fails_below_floor(self, tmp_path: Path) -> None:
        """CPU audio + host_ram_mb=547, MemAvailable=1500, min_free=1024.
        Required = 547 + 1024 = 1571; 1500 < 1571 → fail."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1500)
        check = RAMCheck(meminfo_path=meminfo)
        svc = _make_mock_service()
        svc.extra_config["unit_vars"]["host_ram_mb"] = 547
        result = await check.check(svc)
        assert result.passed is False
        assert result.severity == "error"
        assert "547" in result.message  # error surfaces the host_rss term

    @pytest.mark.asyncio
    async def test_igpu_service_adds_model_plus_host_rss(self, tmp_path: Path) -> None:
        """whisper-vulkan: model 600 MB * 1.0 (vulkan) + host_ram_mb=220 +
        min_free 1024 = 1824. MemAvailable 1823 → fail."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1823)
        gguf = _make_gguf(tmp_path / "whisper.gguf", size_mb=600)
        # CUDA default; s9lm dispatch overrides via unit_vars
        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=0.9)
        svc = _make_mock_service(model_path=str(gguf))
        svc.extra_config["unit_vars"]["backend"] = "vulkan"
        svc.extra_config["unit_vars"]["host_ram_mb"] = 220
        result = await check.check(svc)
        assert result.passed is False
        # Error should mention BOTH the model and the host_rss term
        assert "600" in result.message  # model size
        assert "1.0" in result.message  # resolved factor (vulkan)
        assert "220" in result.message  # host_rss term

    @pytest.mark.asyncio
    async def test_host_ram_mb_missing_falls_through_silently(self, tmp_path: Path) -> None:
        """If host_ram_mb is not set, behaves exactly as before (s9lm path)."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=25000)
        gguf = _make_gguf(tmp_path / "model.gguf", size_mb=18000)
        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=0.9)
        svc = _make_mock_service(model_path=str(gguf))
        svc.extra_config["unit_vars"]["backend"] = "vulkan"
        # No host_ram_mb key — falls through to s9lm-only behavior
        result = await check.check(svc)
        # 18000 * 1.0 + 0 + 1024 = 19024; 25000 > 19024 ✓
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_host_ram_mb_non_int_falls_through_silently(self, tmp_path: Path) -> None:
        """If host_ram_mb is a non-int (string '547'), the accessor returns 0
        and the check falls through — no false-refuse on malformed presets.
        """
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=25000)
        check = RAMCheck(meminfo_path=meminfo)
        svc = _make_mock_service()
        svc.extra_config["unit_vars"]["host_ram_mb"] = "547"  # type: ignore[arg-type]
        result = await check.check(svc)
        assert result.passed is True  # host_ram_mb refused to coerce; falls through


# ---------------------------------------------------------------------------
# gpumod-ixs1: split GGUFs are sized as the sum of all present shards
# ---------------------------------------------------------------------------


class TestRAMCheckSplitGguf:
    """RAMCheck sums ``st_size`` over every present shard of a split GGUF;
    sizing shard 1 alone under-counts the page-cache load."""

    @pytest.mark.asyncio
    async def test_split_gguf_sums_all_shards(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=2000)
        shard1 = _make_gguf(tmp_path / "m-00001-of-00002.gguf", size_mb=1000)
        _make_gguf(tmp_path / "m-00002-of-00002.gguf", size_mb=500)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.0)
        result = await check.check(_make_mock_service(model_path=str(shard1)))

        # 1500 * 1.0 + 1024 = 2524 required > 2000 available
        assert result.passed is False
        assert "model 1500 MB" in result.message

    @pytest.mark.asyncio
    async def test_split_gguf_missing_later_shard_sums_present(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=2000)
        shard1 = _make_gguf(tmp_path / "m-00001-of-00002.gguf", size_mb=1000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.0)
        result = await check.check(_make_mock_service(model_path=str(shard1)))

        # 1000 * 1.0 + 1024 = 2024 required > 2000 available
        assert result.passed is False
        assert "model 1000 MB" in result.message

    @pytest.mark.asyncio
    async def test_split_gguf_fails_when_sum_exceeds_available(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        # Each shard alone fits (3000 + 1024 = 4024 <= 6000), the sum does not
        # (6000 + 1024 = 7024 > 6000).
        _write_meminfo(meminfo, mem_available_mb=6000)
        shard1 = _make_gguf(tmp_path / "m-00001-of-00002.gguf", size_mb=3000)
        _make_gguf(tmp_path / "m-00002-of-00002.gguf", size_mb=3000)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.0)
        result = await check.check(_make_mock_service(model_path=str(shard1)))

        assert result.passed is False
        assert result.severity == "error"


# ---------------------------------------------------------------------------
# gpumod-8dk2: llama.cpp --ple engram file
# ---------------------------------------------------------------------------


def _make_ple_gguf(path: Path, size_mb: int) -> Path:
    """A sparse file whose GGUF v3 header holds one ``per_layer_token_embd.weight``
    tensor (PLE-only, as llama.cpp's probe defines it), padded to ``size_mb``."""
    name = b"per_layer_token_embd.weight"
    header = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 0)
        + struct.pack("<Q", len(name))
        + name
        + struct.pack("<IQQIQ", 2, 4, 8, 8, 0)
    )
    path.write_bytes(header)
    with path.open("r+b") as f:
        f.truncate(size_mb * 1024 * 1024)
    return path


class TestRAMCheckPleShard:
    """RAMCheck sizes what llama.cpp maps: shard 1 + the ``--ple`` file, with the
    backbone's own PLE shard 2 skipped (gpumod-8dk2)."""

    @staticmethod
    def _svc(model_path: Path, extra_args: str) -> Any:
        svc = _make_mock_service(model_path=str(model_path))
        svc.extra_config["unit_vars"]["extra_args"] = extra_args
        return svc

    @pytest.mark.asyncio
    async def test_ple_file_replaces_skipped_shard2_in_sum(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1000)
        shard1 = _make_gguf(tmp_path / "m-00001-of-00002.gguf", size_mb=2000)
        _make_ple_gguf(tmp_path / "m-00002-of-00002.gguf", size_mb=1100)
        ple = _make_ple_gguf(tmp_path / "engram-Q8_0.gguf_file", size_mb=2100)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.0)
        result = await check.check(self._svc(shard1, f"--ple {ple} -ot per_layer_token_embd=CPU"))

        assert result.passed is False
        assert "model 4100 MB" in result.message

    @pytest.mark.asyncio
    async def test_no_ple_flag_keeps_sum_of_all_shards(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1000)
        shard1 = _make_gguf(tmp_path / "m-00001-of-00002.gguf", size_mb=2000)
        _make_ple_gguf(tmp_path / "m-00002-of-00002.gguf", size_mb=1100)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.0)
        result = await check.check(
            self._svc(shard1, "--lazy-mode on -ot per_layer_token_embd=CPU")
        )

        assert result.passed is False
        assert "model 3100 MB" in result.message

    @pytest.mark.asyncio
    async def test_ple_with_factor_override_uses_corrected_denominator(
        self, tmp_path: Path
    ) -> None:
        meminfo = tmp_path / "meminfo"
        # (2000 + 2100) * 0.6 + 1024 = 3484 required. 3483 fails; the old
        # denominator (2000 + 1100) * 0.6 + 1024 = 2884 would have passed.
        _write_meminfo(meminfo, mem_available_mb=3483)
        shard1 = _make_gguf(tmp_path / "m-00001-of-00002.gguf", size_mb=2000)
        _make_ple_gguf(tmp_path / "m-00002-of-00002.gguf", size_mb=1100)
        ple = _make_ple_gguf(tmp_path / "engram-Q8_0.gguf_file", size_mb=2100)
        svc = self._svc(shard1, f"--ple={ple}")
        svc.extra_config["unit_vars"]["mmap_overhead_factor"] = 0.6

        result = await RAMCheck(meminfo_path=meminfo).check(svc)

        assert result.passed is False
        assert "3484 MB required" in result.message
        assert "model 4100 MB * 0.6" in result.message

    @pytest.mark.asyncio
    async def test_unbalanced_quote_in_extra_args_does_not_raise(self, tmp_path: Path) -> None:
        """Unparseable extra_args keep today's sizing (no --ple seen), never raise."""
        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1000)
        shard1 = _make_gguf(tmp_path / "m-00001-of-00002.gguf", size_mb=2000)
        _make_gguf(tmp_path / "m-00002-of-00002.gguf", size_mb=1100)

        check = RAMCheck(meminfo_path=meminfo, mmap_overhead_factor=1.0)
        result = await check.check(self._svc(shard1, "--alias 'unterminated"))

        assert result.passed is False
        assert "model 3100 MB" in result.message


def _load_preset_unit_vars(preset_id: str) -> dict[str, Any]:
    preset_file = Path(__file__).resolve().parents[2] / f"presets/llm/{preset_id}.yaml"
    unit_vars: dict[str, Any] = yaml.safe_load(preset_file.read_text())["unit_vars"]
    return unit_vars


class TestRAMCheckQwen4PresetUnchanged:
    """The shipped qwen4-35b-a3b-iq4xs preset passes no ``--ple``, so its RAMCheck
    still sums both split shards with factor 0.6 (gpumod-8dk2 regression)."""

    @pytest.mark.asyncio
    async def test_iq4xs_preset_unit_vars_still_sum_both_shards(self, tmp_path: Path) -> None:
        unit_vars = _load_preset_unit_vars("qwen4-35b-a3b-iq4xs")
        assert "--ple" not in unit_vars["extra_args"]
        assert "--shard" not in unit_vars["extra_args"]

        meminfo = tmp_path / "meminfo"
        _write_meminfo(meminfo, mem_available_mb=1000)
        name = Path(unit_vars["model_path"]).name
        shard1 = _make_gguf(tmp_path / name, size_mb=2000)
        _make_ple_gguf(tmp_path / name.replace("00001-of", "00002-of"), size_mb=1100)
        svc = _make_mock_service(model_path=str(shard1))
        svc.extra_config["unit_vars"].update(
            {k: v for k, v in unit_vars.items() if k != "model_path"}
        )

        result = await RAMCheck(meminfo_path=meminfo).check(svc)

        # (2000 + 1100) * 0.6 = 1860 + 1024 floor
        assert "2884 MB required" in result.message
        assert "model 3100 MB * 0.6" in result.message
