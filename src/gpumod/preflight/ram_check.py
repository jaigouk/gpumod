"""RAM preflight check for gpumod services (gpumod-bfx, extended gpumod-lgt).

Validates that sufficient system RAM is available before starting a service.
Prevents OOM from mmap page-cache pressure during GGUF model loading.

gpumod-lgt: extended to model-file-size aware checking. Reading an 18 GB
GGUF via llama-server mmap loads its pages into the host page cache; if
MemAvailable cannot accommodate (file_size * overhead_factor + min_free),
starting the service risks OOM.

gpumod-ki89: overhead factor relaxed from 1.1 to 0.9. The 1.1x headroom
guarded against cudaHostAlloc contiguous-page hangs; gpumod-56md made
GGML_CUDA_NO_PINNED=1 the default for all llamacpp services, eliminating
that freeze class entirely. Factor < 1.0 is valid because mmap'd pages
are demand-paged and reclaimable during GPU transfer — the full model
file does not need to reside in RAM simultaneously.
See llamacpp.service.j2 line 13.

Reads MemAvailable from /proc/meminfo directly (no dependency on
SystemInfoCollector) with injectable path for testability.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gpumod.preflight.base import CheckResult
from gpumod.preflight.gguf_shards import effective_model_files, extra_shard_paths

if TYPE_CHECKING:
    from gpumod.models import Service

logger = logging.getLogger(__name__)

DEFAULT_MIN_FREE_MB = 1024
DEFAULT_WARN_FREE_MB = 4096
# SAFETY: factor < 1.1 is only safe because llamacpp.service.j2 sets
# GGML_CUDA_NO_PINNED=1, bypassing cudaHostAlloc (gpumod-56md).
# If that env var is removed, raise this back to >= 1.1.
# See gpumod-56md, gpumod-ki89, gpumod-x7rv.
DEFAULT_MMAP_OVERHEAD_FACTOR = 0.9


class RAMCheck:
    """Preflight check that validates system RAM availability.

    Prevents service start when system RAM is critically low,
    avoiding OOM freezes from mmap, CPU offloading, or KV cache.

    Usage:
        check = RAMCheck()
        result = await check.check(service)
    """

    def __init__(
        self,
        min_free_mb: int = DEFAULT_MIN_FREE_MB,
        warn_free_mb: int = DEFAULT_WARN_FREE_MB,
        meminfo_path: Path = Path("/proc/meminfo"),
        mmap_overhead_factor: float = DEFAULT_MMAP_OVERHEAD_FACTOR,
    ) -> None:
        """Initialize RAMCheck.

        Parameters
        ----------
        min_free_mb:
            Error threshold in MB (default 1024).
        warn_free_mb:
            Warning threshold in MB (default 4096).
        meminfo_path:
            Path to meminfo file (injectable for testing).
        mmap_overhead_factor:
            Multiplier applied to the service's model file size when the
            model_path is known. Required RAM = file_size * factor + min_free.
            Default 0.9 (gpumod-ki89: relaxed from 1.1 because
            GGML_CUDA_NO_PINNED=1 is the default in llamacpp.service.j2 —
            see module docstring).
        """
        self._min_free_mb = min_free_mb
        self._warn_free_mb = warn_free_mb
        self._meminfo_path = meminfo_path
        self._mmap_overhead_factor = mmap_overhead_factor

    @property
    def name(self) -> str:
        """Return check name."""
        return "ram"

    async def check(self, service: Service) -> CheckResult:
        """Check if system RAM is sufficient for service startup.

        gpumod-lgt: when the service has a resolvable ``model_path``, this
        check requires MemAvailable to cover ``file_size * factor + min_free``
        — a much stricter bound than threshold-only. Services without a
        known model file fall back to threshold semantics.

        Parameters
        ----------
        service:
            The service to validate.

        Returns
        -------
        CheckResult:
            Pass/warn/error based on available RAM.
        """
        mem_available_mb, mem_total_mb = self._read_meminfo()

        # Could not read meminfo — warn but don't block
        if mem_available_mb is None:
            return CheckResult(
                passed=True,
                severity="warning",
                message="RAM check skipped: unable to read /proc/meminfo",
            )

        # gpumod-lgt: prefer model-file-size aware check when the file
        # exists. Falls through to threshold check on missing path / file.
        model_path, model_size_mb = self._get_model_file_size_mb(service)
        # gpumod-paso: model_file_size RAM (s9lm Vulcan-aware) + audio-sidecar RSS
        # floor (CPU-only audio services have no model file but DO have RSS — the
        # kokoro-onnx + onnxruntime + espeakng_loader stack is ~547 MB by itself).
        factor = self._resolve_overhead_factor(service)
        model_required_mb = int(model_size_mb * factor) if model_size_mb is not None else 0
        host_rss_mb = self._extract_unit_var_int(service, "host_ram_mb", default=0)
        required_mb = model_required_mb + host_rss_mb
        required_with_floor = required_mb + self._min_free_mb
        # gpumod-paso: the new condition lets host_ram_mb alone trigger the
        # explicit error message (without it, CPU audio services would fall
        # through to threshold-only check).
        if (
            model_size_mb is not None or host_rss_mb > 0
        ) and mem_available_mb < required_with_floor:
            deficit = required_with_floor - mem_available_mb
            model_name = Path(model_path).name if model_path else "model file"
            return CheckResult(
                passed=False,
                severity="error",
                message=(
                    f"System RAM insufficient: {mem_available_mb} MB available, "
                    f"{required_with_floor} MB required "
                    f"(model {model_size_mb} MB * {factor}"
                    + (f" + host_rss {host_rss_mb} MB" if host_rss_mb else "")
                    + f" + {self._min_free_mb} MB floor) — short by {deficit} MB"
                ),
                remediation=(
                    f"Model file: {model_name} ({model_size_mb} MB)\n"
                    f"  MemAvailable: {mem_available_mb} MB "
                    f"(of {mem_total_mb} MB total)\n"
                    f"  Required: {required_with_floor} MB "
                    f"(mmap overhead factor {factor})\n"
                    f"  Deficit: {deficit} MB\n"
                    f"\n"
                    f"Suggestions:\n"
                    f"  1. Stop other gpumod services to free RAM "
                    f"(see `gpumod service list`)\n"
                    f"  2. Close memory-hungry desktop apps "
                    f"(browser, IDE, code-server)\n"
                    f"  3. Use a smaller model quantization\n"
                    f"  4. See "
                    f"docs/research/20260525_oom_protection_findings/FINDINGS.md "
                    f"for the broader pinned-memory freeze class"
                ),
            )

        # Critical: below minimum threshold
        if mem_available_mb < self._min_free_mb:
            return CheckResult(
                passed=False,
                severity="error",
                message=(
                    f"System RAM critically low: {mem_available_mb} MB available "
                    f"(minimum: {self._min_free_mb} MB)"
                ),
                remediation=(
                    f"MemAvailable: {mem_available_mb} MB "
                    f"(of {mem_total_mb} MB total). "
                    f"Close other applications, reduce model size, "
                    f"or add swap space."
                ),
            )

        # Warning: below warn threshold but above minimum
        if mem_available_mb < self._warn_free_mb:
            return CheckResult(
                passed=True,
                severity="warning",
                message=(
                    f"System RAM low: {mem_available_mb} MB available "
                    f"(warning threshold: {self._warn_free_mb} MB)"
                ),
            )

        # OK
        return CheckResult(
            passed=True,
            severity="info",
            message=f"RAM OK: {mem_available_mb} MB available",
        )

    def _get_model_file_size_mb(self, service: Service) -> tuple[str | None, int | None]:
        """Resolve ``service.extra_config['unit_vars']['model_path']`` and
        return (resolved_path, file_size_mb).

        Returns ``(None, None)`` when the model_path is unset, unresolvable,
        or the file does not yet exist (e.g. before download).

        gpumod-ixs1: for a split GGUF (``-NNNNN-of-MMMMM.gguf``) the size is
        the sum over every shard present on disk; missing shards are skipped
        here and reported by ModelFileCheck.

        gpumod-8dk2: the sum is over the files llama.cpp actually maps
        (``effective_model_files``): with a PLE-only ``--ple`` file in
        ``unit_vars.extra_args``, shard 1 + the ``--ple`` file, and the
        backbone's own PLE shard 2 is skipped.
        """
        try:
            unit_vars: Any = service.extra_config.get("unit_vars", {})
        except AttributeError:
            return None, None
        if not isinstance(unit_vars, dict):
            return None, None
        raw_path = unit_vars.get("model_path")
        if not raw_path:
            return None, None
        try:
            resolved = os.path.expandvars(os.path.expanduser(str(raw_path)))
            Path(resolved).stat()
        except (OSError, ValueError):
            return None, None
        raw_extra = unit_vars.get("extra_args")
        extra = extra_shard_paths(raw_extra if isinstance(raw_extra, str) else None)
        mapped, _skipped = effective_model_files(Path(resolved), extra)
        size_bytes = 0
        for path in mapped:
            try:
                size_bytes += path.stat().st_size
            except OSError:
                continue
        size_mb = size_bytes // (1024 * 1024)
        return resolved, size_mb

    def _resolve_overhead_factor(self, service: Service) -> float:
        """Return the mmap overhead factor appropriate to the service backend.

        CUDA-backed services (default): weights leave host RAM for dGPU VRAM,
        so factor < 1.0 is valid (demand-paged, reclaimable during transfer).
        iGPU/Vulkan-backed services: GTT is carved from the same DDR5 the page
        cache uses, so the full model file is resident — use 1.0.

        Dispatch key: ``unit_vars.backend == 'vulkan'`` (same key the
        llamacpp.service.j2 + whisper.service.j2 Vulkan branches use; see
        gpumod-u4u0).

        gpumod-s9lm: introduced to fix the under-counting documented in the
        vkig + vkcc FINDINGS.

        gpumod-3kf7: a per-service ``unit_vars.mmap_overhead_factor`` override
        wins over both dispatches. For CPU/GPU-split MoE models (llama.cpp
        --fit / n-cpu-moe) the host side is a PERMANENT mmap'd expert split,
        not transient transfer staging — demand-paged and reclaimable, so the
        0.9 default (sized for full-file residency) can exceed the machine's
        TOTAL RAM and block a start that is provably safe. The preset declares
        a measured factor; invalid values (non-numeric, out of [0, 1.1]) are
        ignored, falling through to the dispatch below.
        """
        try:
            unit_vars: Any = service.extra_config.get("unit_vars", {})
        except AttributeError:
            return self._mmap_overhead_factor
        if isinstance(unit_vars, dict):
            override = unit_vars.get("mmap_overhead_factor")
            if (
                isinstance(override, (int, float))
                and not isinstance(override, bool)
                and 0.0 <= override <= 1.1
            ):
                return float(override)
            if unit_vars.get("backend") == "vulkan":
                return 1.0
        return self._mmap_overhead_factor

    def _extract_unit_var_int(self, service: Service, key: str, default: int = 0) -> int:
        """Read an integer from ``service.extra_config["unit_vars"][key]``.

        Returns ``default`` when the key is missing, the value is not an int
        (PresetLoader won't coerce; operators may type it as a YAML string), or
        ``extra_config`` is not a dict. Survives malformed service mocks.
        """
        try:
            unit_vars: Any = service.extra_config.get("unit_vars", {})
        except AttributeError:
            return default
        if not isinstance(unit_vars, dict):
            return default
        raw = unit_vars.get(key, default)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return default

    def _read_meminfo(self) -> tuple[int | None, int | None]:
        """Read MemAvailable and MemTotal from /proc/meminfo.

        Returns
        -------
        tuple[int | None, int | None]:
            (mem_available_mb, mem_total_mb) or (None, None) on failure.
        """
        if not self._meminfo_path.exists():
            logger.warning("meminfo not found at %s", self._meminfo_path)
            return None, None

        values: dict[str, int] = {}
        try:
            with self._meminfo_path.open() as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        key = parts[0].rstrip(":")
                        try:
                            values[key] = int(parts[1])
                        except ValueError:
                            continue
        except OSError as exc:
            logger.warning("Failed to read meminfo: %s", exc)
            return None, None

        mem_available_kb = values.get("MemAvailable")
        if mem_available_kb is None:
            logger.warning("MemAvailable not found in %s", self._meminfo_path)
            return None, None

        mem_total_kb = values.get("MemTotal", 0)
        return mem_available_kb // 1024, mem_total_kb // 1024
