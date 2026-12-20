"""Binary preflight check for gpumod services (gpumod-jvzz — the SIGILL killer).

Validates BEFORE ExecStart that the llama-server binary a unit will exec:

- resolves to a path (mirroring the llamacpp.service.j2 resolution order:
  absolute ``unit_vars.llamacpp_bin`` escape hatch -> per-host
  ``unit_vars.llamacpp_bin_tag`` build-tag map -> ``GPUMOD_LLAMACPP[_VULKAN]_BIN``
  -> PATH),
- exists and is executable,
- actually runs: ``<bin> --version`` exits 0 (CPU-only probe, no GPU work),
- when the preset pins an expected build (optional
  ``unit_vars.llamacpp_build``), the --version output must contain it.

This catches a missing path, a non-executable file, and a wrong-arch /
SIGILL-class binary at preflight instead of an "Illegal instruction" crash
loop at start (gpumod-ako5: 9/9 benchmark arms died before this existed).
SRP: executability/build only — path resolution lives in config/template,
model-file presence lives in ModelFileCheck.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

from gpumod.config import resolve_llamacpp_bin
from gpumod.preflight.base import CheckResult
from gpumod.services.unit_ownership import user_unit_dir

if TYPE_CHECKING:
    from pathlib import Path

    from gpumod.models import Service

logger = logging.getLogger(__name__)

VERSION_PROBE_TIMEOUT_S = 30.0


def _execstart_binary_from_unit(unit_path: Path) -> str | None:
    """First token of the installed unit's ExecStart, if ABSOLUTE (gpumod-lhnu).

    Start-time resolution (``resolve_llamacpp_bin``) runs in the systemd user
    manager's environment, whose PATH can differ from the render-time shell
    PATH that baked the absolute binary into ``ExecStart``. When preset/env/PATH
    resolution fails, the installed unit's own ExecStart is the exact binary
    the unit will exec — recover it and validate THAT instead of failing.
    Returns None when the unit file is missing, unreadable, has no ExecStart,
    or its first token is not an absolute path (bare names stay unresolved:
    a relative ExecStart is unusable for a validation probe).
    """
    try:
        text = unit_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        # Exact match: ExecStartPre=/... lines must not match this prefix.
        if not stripped.startswith("ExecStart="):
            continue
        value = stripped[len("ExecStart=") :].strip()
        token = value.split()[0] if value else ""
        return token if token.startswith("/") else None
    return None


async def probe_llama_server_version(
    bin_path: str, timeout_s: float = VERSION_PROBE_TIMEOUT_S
) -> tuple[int, str]:
    """Run ``<bin_path> --version`` and return ``(exit_code, combined_output)``.

    CPU-only probe shared by BinaryCheck callers (gpumod-jvzz REFACTOR).
    A missing file, a non-executable file, an exec-format error, a signal
    death (e.g. SIGILL -> negative returncode) and a timeout all surface as
    a nonzero code with a diagnostic line, never an exception.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            bin_path,
            "--version",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except (FileNotFoundError, PermissionError, OSError) as exc:
        return 127, f"cannot exec {bin_path}: {exc}"
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        proc.kill()
        return 124, f"{bin_path} --version timed out after {timeout_s:.0f}s"
    output = stdout.decode("utf-8", errors="replace") if stdout else ""
    return proc.returncode if proc.returncode is not None else -1, output


class BinaryCheck:
    """Preflight check validating the service's llama binary.

    Usage:
        check = BinaryCheck()
        result = await check.check(service)
    """

    def __init__(self, bin_map: dict[str, str] | None = None) -> None:
        """Initialize BinaryCheck.

        Parameters
        ----------
        bin_map:
            Injectable build-tag map (tag -> absolute path) for tests;
            ``None`` loads the live per-host map from config.
        """
        self._bin_map = bin_map

    @property
    def name(self) -> str:
        """Return the name of this check."""
        return "binary"

    async def check(self, service: Service) -> CheckResult:  # noqa: PLR0911 — per-failure returns
        """Run the binary check on the given service."""
        unit_vars: dict[str, Any] = {}
        extra = getattr(service, "extra_config", None)
        if isinstance(extra, dict):
            raw = extra.get("unit_vars")
            if isinstance(raw, dict):
                unit_vars = raw

        if str(getattr(service, "driver", "")) != "llamacpp":
            return CheckResult(
                passed=True,
                severity="info",
                message=f"binary check not applicable to driver {service.driver!r}",
            )

        resolved = resolve_llamacpp_bin(unit_vars, bin_map=self._bin_map)
        bin_path = resolved.path
        from_execstart = False
        if resolved.error is not None:
            # gpumod-lhnu: the ExecStartPre preflight runs in the systemd user
            # manager's environment, whose PATH differs from the render-time
            # shell PATH that already baked an absolute binary into the
            # installed unit's ExecStart. Before declaring unresolvable,
            # recover that render-time path and validate the exact binary the
            # unit will exec.
            unit_file = user_unit_dir() / (
                getattr(service, "unit_name", None) or f"{service.id}.service"
            )
            fallback = await asyncio.to_thread(_execstart_binary_from_unit, unit_file)
            if fallback is None:
                return CheckResult(
                    passed=False,
                    severity="error",
                    message=resolved.error,
                    remediation=(
                        "Fix the preset's unit_vars.llamacpp_bin_tag / llamacpp_bin, or the"
                        " host map ~/.config/gpumod/llamacpp-bins.yaml"
                        " (GPUMOD_LLAMACPP_BIN_MAP_PATH)."
                    ),
                )
            bin_path = fallback
            from_execstart = True

        assert bin_path is not None  # LlamaBinResolution: error set above when None
        # ASYNC240: probe the filesystem off the event loop (blocking os.path).
        bin_exists = await asyncio.to_thread(os.path.exists, bin_path)
        bin_executable = await asyncio.to_thread(os.access, bin_path, os.X_OK)
        if not bin_exists:
            msg = f"llama binary not found: {bin_path}"
            return CheckResult(
                passed=False,
                severity="error",
                message=msg,
                remediation="Build/install the binary or fix the host map path.",
            )
        if not bin_executable:
            msg = f"llama binary is not executable: {bin_path}"
            return CheckResult(
                passed=False,
                severity="error",
                message=msg,
                remediation=f"chmod +x {bin_path} or fix the host map path.",
            )

        code, output = await probe_llama_server_version(bin_path)
        first_line = output.splitlines()[0] if output.strip() else "<no output>"
        if code != 0:
            msg = (
                f"llama binary is not runnable: {bin_path} --version exited {code}"
                f" (SIGILL-class check): {first_line}"
            )
            return CheckResult(
                passed=False,
                severity="error",
                message=msg,
                remediation=(
                    "The binary is wrong-arch/corrupt for this host. Point the preset"
                    " at a natively rebuilt build via the host map"
                    " (~/.config/gpumod/llamacpp-bins.yaml)."
                ),
            )

        expected_build = unit_vars.get("llamacpp_build")
        if expected_build is not None and str(expected_build) not in output:
            msg = (
                f"llama binary build mismatch: {bin_path} --version output does not"
                f" contain the pinned build {expected_build!r}. --version said:"
                f" {first_line}"
            )
            return CheckResult(
                passed=False,
                severity="error",
                message=msg,
                remediation=(
                    "Fix the preset's unit_vars.llamacpp_build or point it at the"
                    " build that carries it (host map ~/.config/gpumod/llamacpp-bins.yaml)."
                ),
            )

        source = (
            " (recovered from the installed unit's ExecStart render-time path)"
            if from_execstart
            else ""
        )
        return CheckResult(
            passed=True,
            severity="info",
            message=f"llama binary ok: {bin_path} ({first_line}){source}",
        )
