"""LifecycleManager — handles service start/stop with dependency ordering and health waiting."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gpumod.models import ServiceState, SleepMode
from gpumod.services.systemd import SystemdError, get_unit_state, journal_logs, reset_failed

if TYPE_CHECKING:
    from gpumod.db import Database
    from gpumod.models import Service
    from gpumod.services.base import ServiceDriver
    from gpumod.services.registry import ServiceRegistry
    from gpumod.services.unit_installer import UnitFileInstaller
    from gpumod.services.vram import VRAMTracker

# States that indicate the process has exited and won't recover.
_DEAD_STATES: frozenset[str] = frozenset({"failed", "inactive", "dead"})

# Unit states in which systemd still owns a (possibly restarting) process.
# A unit in auto-restart is "activating", which drivers report as STOPPED.
_LIVE_STATES: frozenset[str] = frozenset(
    {"active", "activating", "deactivating", "reloading", "refreshing"}
)

# Known fatal journal patterns → (category, suggestion).
_FATAL_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"cudaMalloc failed: out of memory", re.IGNORECASE),
        "cuda_oom",
        "Try a smaller model, reduce context size, or free VRAM with 'gpumod mode blank'",
    ),
    (
        re.compile(r"CUDA error: out of memory", re.IGNORECASE),
        "cuda_oom",
        "Try a smaller model, reduce context size, or free VRAM with 'gpumod mode blank'",
    ),
    (
        re.compile(r"torch\.(?:cuda\.)?OutOfMemoryError", re.IGNORECASE),
        "cuda_oom",
        "Try a smaller model, reduce context size, or free VRAM with 'gpumod mode blank'",
    ),
    (
        re.compile(r"failed to load model", re.IGNORECASE),
        "model_load_failed",
        "Check the model path and ensure the file exists and is not corrupted",
    ),
    (
        re.compile(r"No such file or directory.*\.(gguf|safetensors)", re.IGNORECASE),
        "model_not_found",
        "Model file is missing — download it or fix the path in the preset",
    ),
]


def classify_journal_error(lines: list[str]) -> dict[str, Any] | None:
    """Scan journal lines for known fatal error patterns.

    Returns
    -------
    dict or None
        If a known pattern is found: ``{"category", "matched_line", "suggestion"}``.
        None if no pattern matches.
    """
    for line in lines:
        for pattern, category, suggestion in _FATAL_PATTERNS:
            if pattern.search(line):
                return {
                    "category": category,
                    "matched_line": line,
                    "suggestion": suggestion,
                }
    return None


logger = logging.getLogger(__name__)


@dataclass
class SleepResult:
    """Result of a sleep operation.

    Attributes
    ----------
    success:
        True if the operation completed (or was idempotent no-op).
    skipped:
        True if the operation was skipped (already sleeping, or not applicable).
    reason:
        Human-readable explanation if operation failed or was skipped.
    latency_ms:
        Time taken in milliseconds, if measured.
    """

    success: bool
    skipped: bool = False
    reason: str | None = None
    latency_ms: float | None = None


@dataclass
class WakeResult:
    """Result of a wake operation.

    Attributes
    ----------
    success:
        True if the operation completed (or was idempotent no-op).
    skipped:
        True if the operation was skipped (already running, or not applicable).
    reason:
        Human-readable explanation if operation failed or was skipped.
    latency_ms:
        Time taken in milliseconds, if measured.
    """

    success: bool
    skipped: bool = False
    reason: str | None = None
    latency_ms: float | None = None


class LifecycleError(Exception):
    """Raised when a lifecycle operation fails.

    Attributes
    ----------
    service_id:
        The ID of the service that caused the error.
    operation:
        The operation that failed (e.g. "start", "stop").
    reason:
        A human-readable description of what went wrong.
    """

    def __init__(self, service_id: str, operation: str, reason: str) -> None:
        self.service_id = service_id
        self.operation = operation
        self.reason = reason
        super().__init__(f"Lifecycle error for {service_id!r} during {operation}: {reason}")


class LifecycleManager:
    """Manages service start/stop with dependency ordering and health waiting.

    Parameters
    ----------
    registry:
        The ServiceRegistry used to look up services and their drivers.
    """

    def __init__(
        self,
        registry: ServiceRegistry,
        *,
        unit_installer: UnitFileInstaller | None = None,
        vram_tracker: VRAMTracker | None = None,
        db: Database | None = None,
    ) -> None:
        self._registry = registry
        self._unit_installer = unit_installer
        self._vram_tracker = vram_tracker
        self._db = db

    def _require_db(self, purpose: str) -> Database:
        """Return the injected Database or raise if None.

        Parameters
        ----------
        purpose:
            A short phrase describing why the Database is needed,
            used in the RuntimeError message.

        Raises
        ------
        RuntimeError
            If no Database was provided at construction time.
        """
        if self._db is None:
            raise RuntimeError(
                f"LifecycleManager requires a Database instance for {purpose}; "
                "pass db= to __init__"
            )
        return self._db

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def _install_units(self, services: list[Service]) -> None:
        """Ensure unit files exist for *services*, then daemon-reload once.

        gpumod-hs69.24: units already written still get reloaded if a later
        ``ensure_unit_file`` raises (e.g. unsafe unit name). A reload failure in
        that cleanup path is logged so it cannot mask the original error.
        """
        if self._unit_installer is None:
            return
        try:
            for svc in services:
                await self._unit_installer.ensure_unit_file(svc)
        except BaseException:
            try:
                await self._unit_installer.daemon_reload_if_needed()
            except Exception:
                logger.exception("daemon-reload after a unit install failure also failed")
            raise
        await self._unit_installer.daemon_reload_if_needed()

    async def start(self, service_id: str, *, no_quiesce: bool = False) -> None:
        """Start a service and all its transitive dependencies in topological order.

        Already-running dependencies are skipped.
        After each service is started, waits for its health check to pass.
        """
        logger.info("Starting service %r (with dependencies)", service_id)
        service = await self._registry.get(service_id)
        start_order = await self._resolve_start_order(service)

        # Auto-install missing unit files before starting
        await self._install_units(start_order)

        for svc in start_order:
            driver = self._registry.get_driver(svc.driver)

            # Skip already-running services
            status = await driver.status(svc)
            if status.state in (ServiceState.RUNNING, ServiceState.SLEEPING):
                logger.info("Service %r already running, skipping", svc.id)
                continue

            # Preflight checks: RAM, VRAM, tokenizer, model file
            from gpumod.preflight import PreflightRunner, run_preflight
            from gpumod.services.running_context import format_running_services

            results, has_errors = await run_preflight(svc)
            if has_errors:
                runner = PreflightRunner.default()
                msg = runner.format_errors(results)
                # gpumod-lgt: append the running-services context so the
                # operator knows what to stop. Best-effort — returns "" on
                # any error and never masks the underlying preflight failure.
                ctx = await format_running_services(self._registry, exclude_id=svc.id)
                if ctx:
                    msg = msg + "\n\n" + ctx
                raise LifecycleError(
                    service_id=svc.id,
                    operation="start",
                    reason=msg,
                )

            # Quiesce gate
            from gpumod.services.heavy import check_quiesce, is_heavy

            if is_heavy(svc) and not no_quiesce:
                from gpumod.config import get_settings

                db = self._require_db("quiesce checks")
                verdict = await check_quiesce(db, get_settings().quiesce_seconds)
                if not verdict.allowed:
                    raise LifecycleError(
                        service_id=svc.id,
                        operation="start",
                        reason=verdict.remediation,
                    )

            # gpumod-l3i4: an explicit start overrides a tripped start limit. Only a
            # failed unit is reset; an activating one (auto-restart) keeps its counter.
            if svc.unit_name is not None and await get_unit_state(svc.unit_name) == "failed":
                logger.info("Resetting failed unit %r before start", svc.unit_name)
                try:
                    await reset_failed(svc.unit_name)
                except SystemdError as exc:
                    # Best effort: if the start limit really is tripped, driver.start
                    # below fails with the actual error.
                    logger.warning("reset-failed of %r failed: %s", svc.unit_name, exc)

            logger.info("Starting service %r", svc.id)
            await driver.start(svc)
            await self._wait_for_healthy(svc, driver)
            logger.info("Service %r started and healthy", svc.id)

            # Router-mode services need an explicit model load after start
            if driver.supports_sleep and svc.sleep_mode == SleepMode.ROUTER:
                logger.info("Loading model for router-mode service %r", svc.id)
                await driver.wake(svc)

    async def stop(self, service_id: str) -> None:
        """Stop a service and all its transitive dependents in reverse dependency order.

        Already-stopped dependents are skipped.
        Dependents are stopped first (deepest first), then the target service.
        """
        logger.info("Stopping service %r (with dependents)", service_id)
        service = await self._registry.get(service_id)
        stop_order = await self._resolve_stop_order(service)

        for svc in stop_order:
            driver = self._registry.get_driver(svc.driver)

            # Skip already-stopped services — unless systemd still holds the
            # unit live (e.g. auto-restart reads as STOPPED to the driver).
            status = await driver.status(svc)
            if status.state in (ServiceState.STOPPED, ServiceState.UNKNOWN) and (
                svc.unit_name is None or await get_unit_state(svc.unit_name) not in _LIVE_STATES
            ):
                logger.info("Service %r already stopped, skipping", svc.id)
                continue

            logger.info("Stopping service %r", svc.id)
            await driver.stop(svc)

            if svc.unit_name is not None:
                state = await get_unit_state(svc.unit_name)
                if state in _LIVE_STATES:
                    raise LifecycleError(
                        service_id=svc.id,
                        operation="stop",
                        reason=f"unit still {state} after stop",
                    )
            logger.info("Service %r stopped", svc.id)

            from gpumod.services.heavy import is_heavy, record_heavy_stop

            if is_heavy(svc):
                db = self._require_db("recording heavy stops")
                await record_heavy_stop(db)

    async def restart(self, service_id: str) -> None:
        """Restart a service by stopping it (and dependents) then starting it (and deps)."""
        logger.info("Restarting service %r", service_id)
        await self.stop(service_id)
        await self.start(service_id)

    async def sleep(self, service_id: str, level: int = 1) -> SleepResult:
        """Put a service to sleep without stopping the process.

        This is an idempotent operation: sleeping an already-sleeping service
        returns success with skipped=True.

        Parameters
        ----------
        service_id:
            The ID of the service to sleep.
        level:
            Sleep level (1 or 2). Level semantics are driver-specific.

        Returns
        -------
        SleepResult:
            Result indicating success, skip, or failure with reason.
        """
        start_time = time.monotonic()

        try:
            service = await self._registry.get(service_id)
        except KeyError:
            return SleepResult(
                success=False,
                reason=f"Service not found: {service_id!r}",
            )

        driver = self._registry.get_driver(service.driver)
        status = await driver.status(service)
        elapsed_ms = (time.monotonic() - start_time) * 1000

        # Check if driver supports sleep
        if not driver.supports_sleep:
            return SleepResult(
                success=False,
                skipped=True,
                reason=f"Driver does not support sleep: {service.driver}",
                latency_ms=elapsed_ms,
            )

        # Idempotent: already sleeping is a success
        if status.state == ServiceState.SLEEPING:
            return SleepResult(
                success=True,
                skipped=True,
                reason="Already sleeping",
                latency_ms=elapsed_ms,
            )

        # Must be running to sleep
        if status.state != ServiceState.RUNNING:
            return SleepResult(
                success=False,
                reason=f"Service is {status.state}, must be RUNNING to sleep",
                latency_ms=elapsed_ms,
            )

        # Perform sleep
        logger.info("Putting service %r to sleep (level=%d)", service_id, level)
        await driver.sleep(service, level)
        elapsed_ms = (time.monotonic() - start_time) * 1000
        logger.info("Service %r is now sleeping", service_id)

        return SleepResult(success=True, latency_ms=elapsed_ms)

    async def wake(self, service_id: str) -> WakeResult:
        """Wake a sleeping service.

        This is an idempotent operation: waking an already-running service
        returns success with skipped=True.

        Parameters
        ----------
        service_id:
            The ID of the service to wake.

        Returns
        -------
        WakeResult:
            Result indicating success, skip, or failure with reason.
        """
        start_time = time.monotonic()

        try:
            service = await self._registry.get(service_id)
        except KeyError:
            return WakeResult(
                success=False,
                reason=f"Service not found: {service_id!r}",
            )

        driver = self._registry.get_driver(service.driver)
        status = await driver.status(service)
        elapsed_ms = (time.monotonic() - start_time) * 1000

        # Check if driver supports sleep/wake
        if not driver.supports_sleep:
            return WakeResult(
                success=False,
                reason=f"Driver does not support sleep/wake: {service.driver}",
                latency_ms=elapsed_ms,
            )

        # Idempotent: already running is a success
        if status.state == ServiceState.RUNNING:
            return WakeResult(
                success=True,
                skipped=True,
                reason="Already running",
                latency_ms=elapsed_ms,
            )

        # Must be sleeping to wake (stopped services can't be woken)
        if status.state != ServiceState.SLEEPING:
            return WakeResult(
                success=False,
                reason=f"Service is {status.state}, must be SLEEPING to wake",
                latency_ms=elapsed_ms,
            )

        # Perform wake
        logger.info("Waking service %r", service_id)
        await driver.wake(service)
        elapsed_ms = (time.monotonic() - start_time) * 1000
        logger.info("Service %r is now awake", service_id)

        return WakeResult(success=True, latency_ms=elapsed_ms)

    # ------------------------------------------------------------------
    # Health waiting
    # ------------------------------------------------------------------

    @staticmethod
    async def _reason_with_journal(reason: str, unit_name: str) -> str:
        """Append journal tail to a failure reason string."""
        tail = await journal_logs(unit_name)
        if tail:
            reason += "\n--- journal tail ---\n" + "\n".join(tail)
        return reason

    async def _wait_for_healthy(
        self,
        service: Service,
        driver: ServiceDriver,
        timeout_s: float | None = None,
        poll_interval: float = 1.0,
    ) -> None:
        """Poll driver.health_check until it returns True or timeout is exceeded.

        If the systemd unit dies during polling, exits immediately instead of
        waiting for the full timeout.  On any failure, captures the last 20
        journal lines and includes them in the :class:`LifecycleError`.

        Parameters
        ----------
        service:
            The service to check health for.
        driver:
            The driver to use for health checking.
        timeout_s:
            Maximum seconds to wait for health. If None, uses the service's
            startup_timeout field (default 120s).
        poll_interval:
            Seconds between health check polls.

        Raises
        ------
        LifecycleError
            If the health check does not pass within the timeout, or if the
            process exits before becoming healthy.
        """
        # Use service's startup_timeout if no explicit timeout provided
        if timeout_s is None:
            timeout_s = float(service.startup_timeout)

        start_time = time.monotonic()
        unit_name = service.unit_name or f"{service.id}.service"

        while True:
            healthy = await driver.health_check(service)
            if healthy:
                return

            # Early exit: if the process is already dead, don't wait
            state = await get_unit_state(unit_name)
            if state in _DEAD_STATES:
                logger.warning(
                    "Service %r died (%s) before becoming healthy",
                    service.id,
                    state,
                )
                reason = await self._reason_with_journal(
                    f"process exited ({state})",
                    unit_name,
                )
                raise LifecycleError(
                    service_id=service.id,
                    operation="start",
                    reason=reason,
                )

            elapsed = time.monotonic() - start_time
            if elapsed + poll_interval > timeout_s:
                logger.warning(
                    "Health check timed out for service %r after %.1fs",
                    service.id,
                    timeout_s,
                )
                reason = await self._reason_with_journal(
                    f"health check timed out after {timeout_s}s",
                    unit_name,
                )
                raise LifecycleError(
                    service_id=service.id,
                    operation="start",
                    reason=reason,
                )

            await asyncio.sleep(poll_interval)

    # ------------------------------------------------------------------
    # Dependency resolution
    # ------------------------------------------------------------------

    async def _resolve_start_order(self, service: Service) -> list[Service]:
        """Resolve transitive dependencies and return them in topological start order.

        The returned list starts with the deepest dependency and ends with
        the target service itself.
        """
        visited: set[str] = set()
        order: list[Service] = []

        async def _visit(svc: Service) -> None:
            if svc.id in visited:
                return
            visited.add(svc.id)

            for dep_id in svc.depends_on:
                dep = await self._registry.get(dep_id)
                await _visit(dep)

            order.append(svc)

        await _visit(service)
        return order

    async def _resolve_stop_order(self, service: Service) -> list[Service]:
        """Resolve transitive dependents and return them in stop order.

        The returned list starts with the deepest dependents (leaf nodes)
        and ends with the target service itself.
        """
        visited: set[str] = set()
        order: list[Service] = []

        async def _visit(svc: Service) -> None:
            if svc.id in visited:
                return
            visited.add(svc.id)

            dependents = await self._registry.get_dependents(svc.id)
            for dep in dependents:
                await _visit(dep)

            order.append(svc)

        await _visit(service)
        return order
