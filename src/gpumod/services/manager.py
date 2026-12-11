"""ServiceManager — top-level orchestrator composing all service-layer components.

Coordinates mode switching, status reporting, and delegates individual
service start/stop to the :class:`LifecycleManager`.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING

from gpumod.models import (
    ModeResult,
    ServiceInfo,
    ServiceState,
    ServiceStatus,
    SleepMode,
    SystemStatus,
)
from gpumod.services.health import HealthMonitor
from gpumod.services.lifecycle import LifecycleError
from gpumod.services.ram import (
    InsufficientRAMError,
    RAMTracker,
    check_ram_safeguard,
    required_ram_mb,
)
from gpumod.services.vram import NvidiaSmiError

if TYPE_CHECKING:
    from gpumod.db import Database
    from gpumod.models import Service
    from gpumod.services.lifecycle import LifecycleManager
    from gpumod.services.registry import ServiceRegistry
    from gpumod.services.sleep import SleepController
    from gpumod.services.vram import VRAMTracker

logger = logging.getLogger(__name__)

# RAM safeguard tunables now live in gpumod.services.ram (single source of
# truth shared between the Python API path and the `gpumod preflight ram`
# CLI subcommand). Imported via check_ram_safeguard / required_ram_mb above.
DEFAULT_SETTLE_SECONDS = 15.0  # pause between outgoing-stop and incoming-start
SETTLE_ENV_VAR = "GPUMOD_SETTLE_SECONDS"


class ServiceManager:
    """Top-level orchestrator for GPU service management.

    Composes :class:`Database`, :class:`ServiceRegistry`,
    :class:`LifecycleManager`, :class:`VRAMTracker`, and
    :class:`SleepController` to provide high-level operations such as
    mode switching and system status queries.

    Parameters
    ----------
    db:
        The Database instance for configuration and state persistence.
    registry:
        The ServiceRegistry for discovering services and their drivers.
    lifecycle:
        The LifecycleManager for starting/stopping services.
    vram:
        The VRAMTracker for GPU memory queries and estimation.
    sleep:
        The SleepController for sleep/wake operations.
    health:
        Optional HealthMonitor for continuous health checking.
        If None, a default instance is created.
    vram_safety_margin_mb:
        Free-VRAM margin the mode-switch wait requires above the largest
        incoming service. None reads ``vram_safety_margin_mb`` from settings,
        the same value preflight's VRAMCheck uses (gpumod-k3mu).
    """

    def __init__(  # noqa: PLR0913 - collaborators are injected (DI), margin is keyword-only
        self,
        db: Database,
        registry: ServiceRegistry,
        lifecycle: LifecycleManager,
        vram: VRAMTracker,
        sleep: SleepController,
        health: HealthMonitor | None = None,
        ram: RAMTracker | None = None,
        *,
        vram_safety_margin_mb: int | None = None,
    ) -> None:
        self._db = db
        self._registry = registry
        self._lifecycle = lifecycle
        self._vram = vram
        self._sleep = sleep
        self._ram = ram or RAMTracker()
        # gpumod-k3mu: one margin for preflight and the mode-switch VRAM wait.
        if vram_safety_margin_mb is None:
            from gpumod.config import get_settings

            vram_safety_margin_mb = get_settings().vram_safety_margin_mb
        self._vram_safety_margin_mb = vram_safety_margin_mb
        self._health = health or HealthMonitor(
            registry=registry,
            on_state_change=self._on_health_change,
        )
        self._mode_switch_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # RAM safeguard helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _required_ram_mb(incoming_vram_mb: int) -> int:
        """Estimate RAM needed to safely start services with given VRAM.

        Thin delegate to :func:`gpumod.services.ram.required_ram_mb` —
        retained as a static method on ServiceManager for back-compat with
        callers and tests that already reference it.
        """
        return required_ram_mb(incoming_vram_mb)

    @staticmethod
    def _settle_seconds() -> float:
        """Read settle period from env, falling back to default."""
        raw = os.environ.get(SETTLE_ENV_VAR)
        if raw is None or raw == "":
            return DEFAULT_SETTLE_SECONDS
        try:
            return max(0.0, float(raw))
        except ValueError:
            logger.warning(
                "Invalid %s=%r, using default %.1fs",
                SETTLE_ENV_VAR,
                raw,
                DEFAULT_SETTLE_SECONDS,
            )
            return DEFAULT_SETTLE_SECONDS

    async def _check_ram_safeguard(self, incoming_vram_mb: int) -> str | None:
        """Return None if safe to start, else an error message.

        Thin delegate to :func:`gpumod.services.ram.check_ram_safeguard`
        — kept as an instance method so existing call sites
        (``switch_mode``, ``start_service``) and their tests continue to
        work unchanged.
        """
        return await check_ram_safeguard(incoming_vram_mb, self._ram)

    async def _on_health_change(self, service_id: str, healthy: bool) -> None:
        """React to health state changes reported by HealthMonitor."""
        if healthy:
            logger.info("Service %r recovered", service_id)
        else:
            logger.warning("Service %r is unhealthy", service_id)

    # ------------------------------------------------------------------
    # Mode switching
    # ------------------------------------------------------------------

    async def switch_mode(self, target_mode_id: str) -> ModeResult:  # noqa: C901, PLR0912, PLR0915
        """Switch to the target mode, managing service lifecycle and VRAM.

        Concurrent calls are serialized via an asyncio.Lock to prevent
        race conditions between overlapping mode switches.

        Steps:
        1. Validate target mode exists.
        2. Get current and target service sets.
        3. Compute diff (to_stop, to_start).
        4. VRAM pre-flight check.
        5. Stop services not in target mode.
        6. Start services not in current mode.
        7. Update current mode in DB.

        Parameters
        ----------
        target_mode_id:
            The ID of the mode to switch to.

        Returns
        -------
        ModeResult
            The result of the switch operation.
        """
        async with self._mode_switch_lock:
            logger.info("Switching to mode %r", target_mode_id)

            # 1. Validate target mode exists
            target_mode = await self._db.get_mode(target_mode_id)
            if target_mode is None:
                logger.warning("Mode not found: %r", target_mode_id)
                return ModeResult(
                    success=False,
                    mode_id=target_mode_id,
                    errors=[f"Mode not found: {target_mode_id}"],
                )

            # 2. Get current and target service sets
            current_mode_id = await self._db.get_current_mode()

            current_service_ids: set[str] = set()
            if current_mode_id is not None:
                current_services = await self._db.get_mode_services(current_mode_id)
                current_service_ids = {s.id for s in current_services}

            target_services = await self._db.get_mode_services(target_mode_id)
            target_service_ids = {s.id for s in target_services}

            # 3. Compute diff (include orphan services from prior modes)
            # Get ALL services currently running or sleeping on the system
            running_or_sleeping = await self._registry.list_running()
            running_or_sleeping_ids = {s.id for s in running_or_sleeping}

            # Partition by state so 'to_start' can still include sleeping services
            # (they get routed to wake() in _handle_incoming_services).
            sleeping_ids: set[str] = set()
            for svc in running_or_sleeping:
                driver = self._registry.get_driver(svc.driver)
                status = await driver.status(svc)
                if status.state == ServiceState.SLEEPING:
                    sleeping_ids.add(svc.id)
            actively_running_ids = running_or_sleeping_ids - sleeping_ids

            logger.debug(
                "Mode switch state: current_mode=%r, target_mode=%r, "
                "current_mode_services=%s, target_services=%s, "
                "running_or_sleeping=%s, sleeping=%s",
                current_mode_id,
                target_mode_id,
                sorted(current_service_ids),
                sorted(target_service_ids),
                sorted(running_or_sleeping_ids),
                sorted(sleeping_ids),
            )

            # to_stop: services that should not be in the target mode.
            # Includes both actively running and sleeping orphans (gpumod-77o).
            to_stop = (current_service_ids | running_or_sleeping_ids) - target_service_ids

            # to_start: target services that are not actively running.
            # Sleeping target services ARE in to_start so they reach the
            # SLEEPING-branch in _handle_incoming_services and get woken.
            to_start = target_service_ids - actively_running_ids

            # Log orphan detection
            orphan_services = running_or_sleeping_ids - current_service_ids - target_service_ids
            if orphan_services:
                logger.info(
                    "Detected orphan services from prior modes: %s",
                    sorted(orphan_services),
                )

            # 4. VRAM pre-flight check
            # gpumod-aj38: only discrete-GPU services count against the GPU's
            # VRAM budget; iGPU/Vulkan sidecars use GTT (system RAM) instead.
            gpu_info = await self._vram.get_gpu_info()
            total_target_vram = 0
            for svc in target_services:
                if not svc.uses_discrete_gpu:
                    continue
                total_target_vram += await self._vram.estimate_service_vram(svc)

            if total_target_vram > gpu_info.vram_total_mb:
                logger.warning(
                    "VRAM exceeded for mode %r: requires %dMB, available %dMB",
                    target_mode_id,
                    total_target_vram,
                    gpu_info.vram_total_mb,
                )
                return ModeResult(
                    success=False,
                    mode_id=target_mode_id,
                    errors=[
                        f"VRAM exceeded: target mode requires {total_target_vram}MB "
                        f"but GPU only has {gpu_info.vram_total_mb}MB"
                    ],
                )

            # 5. Handle outgoing services (free VRAM first)
            slept_ids, stopped_ids = await self._handle_outgoing_services(to_stop)

            # 5.5 Wait for VRAM to be released before starting incoming services
            if to_start:
                # Find the largest VRAM requirement among incoming services
                max_incoming_vram = 0
                total_incoming_vram = 0
                for svc_id in to_start:
                    svc = await self._registry.get(svc_id)
                    # gpumod-bf7g: only discrete-GPU services wait on discrete
                    # VRAM (iGPU sidecars use GTT, as in step 4 / gpumod-aj38);
                    # all of them still count toward the RAM safeguard below.
                    if svc.uses_discrete_gpu:
                        max_incoming_vram = max(max_incoming_vram, svc.vram_mb)
                    total_incoming_vram += svc.vram_mb

                if max_incoming_vram > 0:
                    logger.info(
                        "Waiting for VRAM release before starting services (need %d MB)",
                        max_incoming_vram,
                    )
                    vram_released = await self._vram.wait_for_vram_release(
                        required_mb=max_incoming_vram,
                        timeout_s=120.0,
                        poll_interval_s=0.5,
                        safety_margin_mb=self._vram_safety_margin_mb,
                    )
                    if not vram_released:
                        logger.error(
                            "VRAM not released within timeout. "
                            "Previous service may still hold GPU memory."
                        )
                        return ModeResult(
                            success=False,
                            mode_id=target_mode_id,
                            errors=[
                                "VRAM not released within timeout. "
                                "Previous service may still hold GPU memory."
                            ],
                        )

                # 5.6 Settle period: give the kernel time to consolidate freed
                # pages between teardown and CUDA pinned allocations. Skip if
                # nothing was actually stopped/slept.
                if slept_ids or stopped_ids:
                    settle = self._settle_seconds()
                    if settle > 0:
                        logger.info(
                            "Settle period: waiting %.1fs for kernel to consolidate freed pages",
                            settle,
                        )
                        await asyncio.sleep(settle)

                # 5.7 RAM safeguard — pre-flight check for the CUDA pinned-memory
                # contiguous-allocation freeze pattern.
                error_msg = await self._check_ram_safeguard(total_incoming_vram)
                if error_msg:
                    logger.error("Mode switch blocked by RAM safeguard: %s", error_msg)
                    return ModeResult(
                        success=False,
                        mode_id=target_mode_id,
                        errors=[error_msg],
                    )

            # 5.8 Quiesce wait (gpumod-6d97): a switch issued right after another
            # one waits out the seconds left instead of failing lifecycle.start's
            # guard. The guard itself stays; inside one switch the settle period
            # above already covers it, so this only fires back-to-back.
            await self._wait_out_quiesce(to_start)

            # 6. Handle incoming services (with rollback on failure)
            woken_ids: list[str] = []
            started_ids: list[str] = []

            try:
                await self._handle_incoming_services(to_start, woken_ids, started_ids)
            except LifecycleError as exc:
                logger.error(
                    "Incoming service failed during mode switch to %r: %s",
                    target_mode_id,
                    exc,
                )
                errors: list[str] = [f"[original] {exc}"]

                # Rollback: stop partially-started incoming services (reverse order)
                for svc_id in reversed(started_ids + woken_ids):
                    try:
                        await self._lifecycle.stop(svc_id)
                    except LifecycleError as rollback_exc:
                        logger.error(
                            "Rollback: failed to stop partially-started %r: %s",
                            svc_id,
                            rollback_exc,
                        )
                        errors.append(f"[rollback stop {svc_id}] {rollback_exc}")

                # Rollback: restart outgoing services (reverse order)
                for svc_id in reversed(stopped_ids + slept_ids):
                    logger.warning("Rollback: restarting outgoing service %r", svc_id)
                    try:
                        await self._lifecycle.start(svc_id)
                        logger.warning(
                            "Rollback: successfully restarted outgoing service %r", svc_id
                        )
                    except LifecycleError as rollback_exc:
                        logger.error(
                            "Rollback: failed to restart outgoing %r: %s",
                            svc_id,
                            rollback_exc,
                        )
                        errors.append(f"[rollback start {svc_id}] {rollback_exc}")

                return ModeResult(
                    success=False,
                    mode_id=target_mode_id,
                    errors=errors,
                )

            # 7. Update current mode in DB
            await self._db.set_current_mode(target_mode_id)

            logger.info(
                "Mode switch to %r complete: started=%s, woken=%s, slept=%s, stopped=%s",
                target_mode_id,
                started_ids,
                woken_ids,
                slept_ids,
                stopped_ids,
            )

            return ModeResult(
                success=True,
                mode_id=target_mode_id,
                started=started_ids + woken_ids,  # All services now running
                stopped=stopped_ids + slept_ids,  # All services no longer running
            )

    async def _handle_outgoing_services(
        self, service_ids: set[str]
    ) -> tuple[list[str], list[str]]:
        """Handle services leaving the current mode.

        Sleep-capable services are slept; non-sleep services are stopped.

        Returns
        -------
        tuple[list[str], list[str]]
            (slept_ids, stopped_ids)
        """
        slept_ids: list[str] = []
        stopped_ids: list[str] = []

        for service_id in sorted(service_ids):
            service = await self._registry.get(service_id)
            driver = self._registry.get_driver(service.driver)
            status = await driver.status(service)

            is_sleep_capable = driver.supports_sleep and service.sleep_mode != SleepMode.NONE

            if is_sleep_capable and status.state == ServiceState.RUNNING:
                logger.info("Sleeping service %r (not in target mode)", service_id)
                await self._lifecycle.sleep(service_id)
                slept_ids.append(service_id)
            elif status.state == ServiceState.SLEEPING:
                # Orphan sleeping service - must be stopped to free VRAM
                logger.info(
                    "Stopping sleeping service %r (orphan, not in target mode)", service_id
                )
                await self._lifecycle.stop(service_id)
                stopped_ids.append(service_id)
            elif status.state in (ServiceState.RUNNING, ServiceState.UNKNOWN):
                logger.info("Stopping service %r (not in target mode)", service_id)
                await self._lifecycle.stop(service_id)
                stopped_ids.append(service_id)
            # STOPPED services don't need any action

        return slept_ids, stopped_ids

    async def _wait_out_quiesce(self, service_ids: set[str]) -> None:
        """Sleep through the rest of the quiesce period before a heavy start.

        Bounded by the configured ``quiesce_seconds`` (at most 300 s by config
        validation) plus a 0.5 s pad so lifecycle.start's own check then passes.
        No-op when nothing heavy is about to start or the period has elapsed.
        """
        if not service_ids:
            return
        from gpumod.config import get_settings
        from gpumod.services.heavy import check_quiesce, is_heavy

        services = [await self._registry.get(service_id) for service_id in service_ids]
        if not any(is_heavy(svc) for svc in services):
            return
        quiesce_seconds = get_settings().quiesce_seconds
        verdict = await check_quiesce(self._db, quiesce_seconds)
        if verdict.allowed:
            return
        wait_s = min(verdict.remaining_seconds, quiesce_seconds) + 0.5
        logger.info(
            "Quiesce period: waiting %.1fs after the last heavy stop before starting services",
            wait_s,
        )
        await asyncio.sleep(wait_s)

    async def _handle_incoming_services(
        self,
        service_ids: set[str],
        woken_ids: list[str],
        started_ids: list[str],
    ) -> None:
        """Handle services entering the target mode.

        Sleeping services are woken; stopped services are started.
        Lists are populated in-place so partial progress is visible
        when :class:`LifecycleError` is raised mid-iteration.

        Parameters
        ----------
        service_ids:
            IDs of services to bring up.
        woken_ids:
            Mutable list populated with IDs of services successfully woken.
        started_ids:
            Mutable list populated with IDs of services successfully started.
        """
        # gpumod-bf7g: discrete-GPU services start first. A Vulkan sidecar
        # touches the discrete card on start (~7 MiB each, measured), which can
        # tip a near-full LLM's preflight; id order breaks ties.
        services = [await self._registry.get(service_id) for service_id in service_ids]
        services.sort(key=lambda svc: (not svc.uses_discrete_gpu, svc.id))
        for service in services:
            service_id = service.id
            driver = self._registry.get_driver(service.driver)
            status = await driver.status(service)

            if status.state == ServiceState.SLEEPING:
                logger.info("Waking service %r (required by target mode)", service_id)
                await self._lifecycle.wake(service_id)
                woken_ids.append(service_id)
            else:
                logger.info("Starting service %r (required by target mode)", service_id)
                await self._lifecycle.start(service_id)
                started_ids.append(service_id)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    async def get_status(self) -> SystemStatus:
        """Return full system status including GPU, VRAM, and all services.

        GPU information is fetched gracefully — if nvidia-smi fails,
        ``gpu`` and ``vram`` will be ``None``.

        Returns
        -------
        SystemStatus
            The current system status.
        """
        logger.info("Gathering system status")
        current_mode = await self._db.get_current_mode()

        # Gather service statuses concurrently
        all_services = await self._registry.list_all()

        async def _get_service_info(svc: Service) -> ServiceInfo:
            driver = self._registry.get_driver(svc.driver)
            try:
                status = await driver.status(svc)
            except Exception:
                logger.exception("Failed to get status for %s", svc.id)
                status = ServiceStatus(state=ServiceState.UNKNOWN)
            return ServiceInfo(service=svc, status=status)

        service_infos = list(
            await asyncio.gather(*[_get_service_info(svc) for svc in all_services])
        )

        # GPU info (graceful on failure)
        gpu_info = None
        vram_usage = None
        try:
            gpu_info = await self._vram.get_gpu_info()
            vram_usage = await self._vram.get_usage()
        except NvidiaSmiError:
            logger.warning("nvidia-smi unavailable; GPU info will be omitted")

        return SystemStatus(
            gpu=gpu_info,
            vram=vram_usage,
            current_mode=current_mode,
            services=service_infos,
        )

    # ------------------------------------------------------------------
    # Convenience delegates
    # ------------------------------------------------------------------

    async def start_service(self, service_id: str) -> None:
        """Start a service via the lifecycle manager.

        Pre-flight RAM safeguard runs before any allocation to avoid the
        CUDA pinned-memory contiguous-allocation freeze pattern.

        Parameters
        ----------
        service_id:
            The ID of the service to start.

        Raises
        ------
        InsufficientRAMError
            If MemAvailable is below the hard floor or the headroom
            estimate for this service.
        """
        service = await self._registry.get(service_id)
        error_msg = await self._check_ram_safeguard(service.vram_mb)
        if error_msg:
            usage = await self._ram.get_usage()
            required = self._required_ram_mb(service.vram_mb)
            logger.error("start_service %r blocked: %s", service_id, error_msg)
            raise InsufficientRAMError(
                required_mb=required,
                available_mb=usage.available_mb,
                message=error_msg,
            )

        logger.info("Starting service %r", service_id)
        await self._lifecycle.start(service_id)

    async def stop_service(self, service_id: str) -> None:
        """Stop a service via the lifecycle manager.

        Parameters
        ----------
        service_id:
            The ID of the service to stop.
        """
        logger.info("Stopping service %r", service_id)
        await self._lifecycle.stop(service_id)
