"""Slot-progress watchdog tick: probe, decide, record evidence, act (gpumod-4vcz).

One tick (run every 30 s by ``gpumod-slot-watchdog.timer``) walks every
opted-in llama.cpp service: if its unit is active it probes ``/slots``, folds
the result into the persisted per-service state with the pure
:class:`~gpumod.services.slot_progress.WedgeDetector`, and on a wedge writes
one evidence record (``wedges.jsonl``) and, for ``restart``, runs
``systemctl --user try-restart`` after a fresh active check.

I/O lives behind small Protocols (``SlotWatchTarget``, ``UnitControl``,
``KernelLogSource``) and an injected clock, so tests run on fakes.

Known limitation (operator ruling R0, Decision 3b): a wedge means *no*
processing slot advanced. One slot stuck while another keeps progressing is
not detected; the watchdog catches a frozen server, not a stuck request.

Layering note: ``KernelLogSource``/``scan_kernel_log``/``KernelLogError`` come
from :mod:`gpumod.services.kernel_log`; the CLI injects the concrete
``JournalctlKernelLog`` (gpumod-ht3l).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from gpumod.models import DriverType
from gpumod.services import systemd
from gpumod.services.kernel_log import KernelLogError, scan_kernel_log
from gpumod.services.slot_progress import (
    NOT_READY_MARGIN_SECONDS,
    ActionPolicy,
    Decision,
    PlannedAction,
    ProbeOutcome,
    ServiceWatchState,
    SlotProbeResult,
    SlotSnapshot,
    WatchAction,
    WatchConfig,
    WatchConfigError,
    WedgeDetector,
    WedgedSlot,
    WedgeKind,
    remember_cooldown_episode,
    remember_episode,
)
from gpumod.services.unit_installer import atomic_write_text
from gpumod.validation import validate_service_id

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from gpumod.models import Service
    from gpumod.services.kernel_log import KernelLogSource

logger = logging.getLogger(__name__)

WEDGES_FILE = "wedges.jsonl"
ActionResult = Literal["ok", "failed", "skipped_inactive"]
_REPORT_ONCE_OUTCOMES = (
    ProbeOutcome.UNSUPPORTED,
    ProbeOutcome.NEEDS_MODEL,
    ProbeOutcome.MALFORMED,
)


class SlotWatchTarget(Protocol):
    """What the watchdog needs from a driver (``LlamaCppDriver`` satisfies it)."""

    async def probe_slots(
        self, service: Service, *, model: str | None = None
    ) -> SlotProbeResult: ...

    async def health_check(self, service: Service) -> bool: ...


class UnitControl(Protocol):
    """The two systemd operations the watchdog performs.

    ``is_active`` may raise :class:`TimeoutError` when the unit manager does
    not answer in time; :meth:`SlotWatchdog.tick` records that service as an
    ``error`` and continues with the next one.
    """

    async def is_active(self, unit: str) -> bool: ...

    async def try_restart(self, unit: str) -> None: ...


class SystemdUnitControl:
    """:class:`UnitControl` over :mod:`gpumod.services.systemd` (``--user`` units)."""

    def __init__(self, restart_timeout_s: float = 90.0, is_active_timeout_s: float = 10.0) -> None:
        self._restart_timeout_s = restart_timeout_s
        self._is_active_timeout_s = is_active_timeout_s

    async def is_active(self, unit: str) -> bool:
        """``systemctl --user is-active``, bounded; raises TimeoutError on expiry."""
        return await asyncio.wait_for(systemd.is_active(unit), timeout=self._is_active_timeout_s)

    async def try_restart(self, unit: str) -> None:
        await systemd.try_restart(unit, timeout_s=self._restart_timeout_s)


# ---------------------------------------------------------------------------
# Evidence records
# ---------------------------------------------------------------------------


class XidEvidence(BaseModel):
    """Kernel Xid lines since the wedged task began; ``None`` (never 0) if unreadable."""

    since: datetime
    xid_events: int | None
    error: str | None = None


class SnapshotEvidence(BaseModel):
    """The last good /slots snapshot (whitelisted fields only) and its age."""

    slots: tuple[SlotSnapshot, ...] = ()
    taken_at: datetime | None = None
    snapshot_age_seconds: float | None = None


class WedgeRecord(BaseModel):
    """One ``wedges.jsonl`` line per wedge episode."""

    record_type: Literal["wedge"] = "wedge"
    record_id: str
    recorded_at: datetime
    service_id: str
    unit_name: str
    port: int | None
    kind: WedgeKind
    planned_action: PlannedAction
    wedged_slots: tuple[WedgedSlot, ...]
    snapshot: SnapshotEvidence
    unresponsive_seconds: float | None = None
    not_ready_seconds: float | None = None
    health_ok: bool | None
    #: Processing slots in the last good snapshot: a restart kills all of them.
    in_flight_requests: int
    xid: XidEvidence
    config: WatchConfig


class ActionOutcome(BaseModel):
    """Result of the restart that followed a :class:`WedgeRecord` (same ``record_id``)."""

    record_type: Literal["action_outcome"] = "action_outcome"
    record_id: str
    finished_at: datetime
    result: ActionResult
    detail: str | None = None


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class WatchStateStore:
    """Per-service state (``<id>.state.json``, atomic) and the evidence log."""

    def __init__(self, state_dir: Path) -> None:
        self._dir = state_dir

    @property
    def state_dir(self) -> Path:
        return self._dir

    @property
    def wedges_path(self) -> Path:
        return self._dir / WEDGES_FILE

    def _state_path(self, service_id: str) -> Path:
        return self._dir / f"{validate_service_id(service_id)}.state.json"

    def load(self, service_id: str) -> ServiceWatchState:
        """Return the saved state; missing -> fresh, corrupt -> fresh + WARNING."""
        path = self._state_path(service_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ServiceWatchState(service_id=service_id)
        except OSError as exc:
            logger.warning("slot watchdog: cannot read %s (%s); starting fresh", path, exc)
            return ServiceWatchState(service_id=service_id)
        try:
            state = ServiceWatchState.model_validate_json(text)
        except ValueError as exc:
            logger.warning("slot watchdog: corrupt state file %s (%s); starting fresh", path, exc)
            return ServiceWatchState(service_id=service_id)
        if state.service_id != service_id:
            logger.warning("slot watchdog: corrupt state file %s (wrong service id)", path)
            return ServiceWatchState(service_id=service_id)
        return state

    def save(self, state: ServiceWatchState) -> None:
        path = self._state_path(state.service_id)
        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        atomic_write_text(path, state.model_dump_json() + "\n")

    def append(self, line: WedgeRecord | ActionOutcome) -> None:
        self._dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.wedges_path.open("a", encoding="utf-8") as fh:
            fh.write(line.model_dump_json() + "\n")


# ---------------------------------------------------------------------------
# Tick
# ---------------------------------------------------------------------------


class WatchOverrides(BaseModel):
    """Drill overrides from the CLI.

    ``service_ids`` restricts the tick to those services and watches them even
    when not opted in (action defaults to ``alert`` then).
    """

    model_config = ConfigDict(frozen=True)

    service_ids: tuple[str, ...] = ()
    action: WatchAction | None = None
    stall_seconds: float | None = None


Verdict = Literal["healthy", "idle", "skipped", "wedged", "config_error", "error"]


class TickResult(BaseModel):
    """What one tick did for one service."""

    service_id: str
    outcome: ProbeOutcome | None
    verdict: Verdict
    action: PlannedAction = PlannedAction.NONE
    action_result: ActionResult | None = None
    detail: str | None = None


def _utc_now() -> datetime:
    return datetime.now(UTC)


def tick_exit_code(results: Sequence[TickResult]) -> int:
    """1 if any service had a config error, raised, or failed a restart, else 0."""
    failed = any(
        r.verdict in ("config_error", "error") or r.action_result == "failed" for r in results
    )
    return 1 if failed else 0


def _unit_vars(service: Service) -> Mapping[str, object]:
    raw = service.extra_config.get("unit_vars")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        msg = "extra_config.unit_vars is not a mapping"
        raise WatchConfigError(msg)
    return raw


def _unwatchable_reason(service: Service, unit_vars: Mapping[str, object]) -> str | None:
    """Why an opted-in service cannot be watched (router mode, --no-slots, ...)."""
    if service.driver is not DriverType.LLAMACPP:
        return f"driver {service.driver.value} has no /slots"
    if unit_vars.get("models_dir") is not None:
        return "router mode (models_dir) needs ?model=; not supported yet"
    if "--no-slots" in str(unit_vars.get("extra_args", "")).split():
        return "--no-slots disables /slots"
    if service.unit_name is None:
        return "no systemd unit"
    return None


class SlotWatchdog:
    """One tick over all opted-in llama.cpp services."""

    def __init__(
        self,
        *,
        store: WatchStateStore,
        units: UnitControl,
        kernel_log: KernelLogSource,
        policy: ActionPolicy | None = None,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._store = store
        self._units = units
        self._kernel_log = kernel_log
        self._policy = policy or ActionPolicy()
        self._clock = clock

    async def tick(
        self,
        services: Sequence[tuple[Service, SlotWatchTarget]],
        overrides: WatchOverrides | None = None,
    ) -> list[TickResult]:
        """Run one tick; services that are not watched produce no result."""
        ov = overrides or WatchOverrides()
        results: list[TickResult] = []
        for service, target in services:
            if ov.service_ids and service.id not in ov.service_ids:
                continue
            try:
                result = await self._tick_service(service, target, ov)
            except Exception as exc:  # one service must not abort the tick
                logger.exception("slot watchdog: %s: tick raised", service.id)
                result = TickResult(
                    service_id=service.id,
                    outcome=None,
                    verdict="error",
                    detail=f"{type(exc).__name__}: {exc}",
                )
            if result is not None:
                results.append(result)
        return results

    # ------------------------------------------------------------------

    def _resolve_config(self, service: Service, ov: WatchOverrides) -> WatchConfig | None:
        """Effective config, ``None`` if not watched; raises WatchConfigError."""
        cfg = WatchConfig.from_unit_vars(_unit_vars(service))
        explicit = service.id in ov.service_ids
        if cfg.action is WatchAction.OFF and not explicit:
            return None
        validate_service_id(service.id)  # watched: the id becomes a state file name
        action = ov.action or (
            cfg.action if cfg.action is not WatchAction.OFF else WatchAction.ALERT
        )
        stall = ov.stall_seconds if ov.stall_seconds is not None else cfg.stall_seconds
        return WatchConfig(
            action=action,
            stall_seconds=stall,
            min_stalled_polls=cfg.min_stalled_polls,
            # A 5xx (load/warmup) streak past the start budget is a hang (gpumod-xljs).
            not_ready_seconds=float(service.startup_timeout) + NOT_READY_MARGIN_SECONDS,
        )

    def _gate(
        self, service: Service, ov: WatchOverrides
    ) -> tuple[WatchConfig, str] | TickResult | None:
        """Config + unit to watch, a skip/config-error result, or ``None`` (not watched)."""
        try:
            cfg = self._resolve_config(service, ov)
        except (WatchConfigError, ValueError) as exc:
            logger.error("slot watchdog: %s: config error: %s", service.id, exc)
            return TickResult(
                service_id=service.id, outcome=None, verdict="config_error", detail=str(exc)
            )
        if cfg is None:
            return None
        reason = _unwatchable_reason(service, _unit_vars(service))
        if reason is not None or service.unit_name is None:
            logger.debug("slot watchdog: %s: skipped: %s", service.id, reason)
            return TickResult(
                service_id=service.id, outcome=None, verdict="skipped", detail=reason
            )
        return cfg, service.unit_name

    def _reset_inactive(self, service: Service) -> TickResult:
        """The unit is not active: drop progress history, keep cooldown/episodes."""
        previous = self._store.load(service.id)
        self._store.save(
            ServiceWatchState(
                service_id=service.id,
                last_action_at=previous.last_action_at,
                reported_episodes=previous.reported_episodes,
                cooldown_episodes=previous.cooldown_episodes,
                restart_generation=previous.restart_generation,
            )
        )
        return TickResult(
            service_id=service.id, outcome=None, verdict="skipped", detail="unit not active"
        )

    async def _tick_service(
        self, service: Service, target: SlotWatchTarget, ov: WatchOverrides
    ) -> TickResult | None:
        gate = self._gate(service, ov)
        if not isinstance(gate, tuple):
            return gate
        cfg, unit = gate
        if not await self._units.is_active(unit):
            return self._reset_inactive(service)

        probe = await target.probe_slots(service)
        now = self._clock()
        before = self._store.load(service.id)
        state, decision = WedgeDetector(cfg).observe(before, probe, now)
        if decision.kind is not None:
            return await self._handle_wedge(
                service, unit, target, cfg, state, decision, probe, now
            )
        self._store.save(state)
        return _quiet_result(service.id, before, state, decision, probe)

    async def _handle_wedge(  # noqa: PLR0913
        self,
        service: Service,
        unit: str,
        target: SlotWatchTarget,
        cfg: WatchConfig,
        state: ServiceWatchState,
        decision: Decision,
        probe: SlotProbeResult,
        now: datetime,
    ) -> TickResult:
        assert decision.kind is not None
        assert decision.episode is not None
        act = self._policy.choose(cfg, decision, state, now)
        if act is PlannedAction.NONE:
            self._store.save(state)
            return TickResult(
                service_id=service.id,
                outcome=probe.outcome,
                verdict="wedged",
                action=act,
                detail="episode already reported",
            )

        record = await self._evidence(service, unit, target, cfg, state, decision, act, now)
        self._store.append(record)
        logger.warning(
            "slot watchdog: %s wedged (%s): %d slot(s) frozen, health_ok=%s, xid_events=%s; "
            "action=%s (a restart kills all %d in-flight request(s)); record %s",
            service.id,
            decision.kind.value,
            len(decision.wedged),
            record.health_ok,
            record.xid.xid_events,
            act.value,
            record.in_flight_requests,
            record.record_id,
        )
        if act is PlannedAction.ALERT_COOLDOWN:
            state = remember_cooldown_episode(state, decision.episode)
        else:
            state = remember_episode(state, decision.episode)

        if act is not PlannedAction.RESTART:
            self._store.save(state)
            return TickResult(
                service_id=service.id, outcome=probe.outcome, verdict="wedged", action=act
            )

        # Persist the episode and cooldown before acting: a tick killed by
        # TimeoutStartSec mid-restart must not restart again on the next tick.
        state = state.model_copy(
            update={
                "tracks": {},
                "unresponsive_since": None,
                "unresponsive_polls": 0,
                "not_ready_since": None,
                "not_ready_polls": 0,
                "last_ok_at": None,
                "last_ok_snapshot": (),
                "last_action_at": now,
                "restart_generation": state.restart_generation + 1,
                "cooldown_episodes": (),
            }
        )
        self._store.save(state)
        outcome = await self._restart(unit, record.record_id)
        self._store.append(outcome)
        if outcome.result == "failed":
            logger.error("slot watchdog: %s: try-restart failed: %s", service.id, outcome.detail)
        return TickResult(
            service_id=service.id,
            outcome=probe.outcome,
            verdict="wedged",
            action=act,
            action_result=outcome.result,
            detail=outcome.detail,
        )

    async def _evidence(  # noqa: PLR0913
        self,
        service: Service,
        unit: str,
        target: SlotWatchTarget,
        cfg: WatchConfig,
        state: ServiceWatchState,
        decision: Decision,
        act: PlannedAction,
        now: datetime,
    ) -> WedgeRecord:
        assert decision.kind is not None
        try:
            health_ok: bool | None = await target.health_check(service)
        except Exception:  # evidence gathering must never abort the action
            logger.exception("slot watchdog: %s: health_check raised", service.id)
            health_ok = None
        since = _xid_since(state, decision, now)
        xid = await self._read_xid(since)
        snapshot = SnapshotEvidence(
            slots=state.last_ok_snapshot,
            taken_at=state.last_ok_at,
            snapshot_age_seconds=(
                max(0.0, (now - state.last_ok_at).total_seconds())
                if state.last_ok_at is not None
                else None
            ),
        )
        return WedgeRecord(
            record_id=uuid.uuid4().hex,
            recorded_at=now,
            service_id=service.id,
            unit_name=unit,
            port=service.port,
            kind=decision.kind,
            planned_action=act,
            wedged_slots=decision.wedged,
            snapshot=snapshot,
            unresponsive_seconds=decision.unresponsive_seconds,
            not_ready_seconds=decision.not_ready_seconds,
            health_ok=health_ok,
            in_flight_requests=sum(1 for s in state.last_ok_snapshot if s.is_processing),
            xid=xid,
            config=cfg,
        )

    async def _read_xid(self, since: datetime) -> XidEvidence:
        try:
            text = await asyncio.to_thread(self._kernel_log.since, since.isoformat())
        except (KernelLogError, OSError) as exc:
            return XidEvidence(since=since, xid_events=None, error=str(exc) or type(exc).__name__)
        return XidEvidence(since=since, xid_events=scan_kernel_log(text).xid_events)

    async def _restart(self, unit: str, record_id: str) -> ActionOutcome:
        if not await self._units.is_active(unit):
            return ActionOutcome(
                record_id=record_id,
                finished_at=self._clock(),
                result="skipped_inactive",
                detail="unit no longer active (mode switch?)",
            )
        try:
            await self._units.try_restart(unit)
        except (systemd.SystemdError, TimeoutError, ValueError) as exc:
            return ActionOutcome(
                record_id=record_id,
                finished_at=self._clock(),
                result="failed",
                detail=str(exc) or type(exc).__name__,
            )
        return ActionOutcome(record_id=record_id, finished_at=self._clock(), result="ok")


def _xid_since(state: ServiceWatchState, decision: Decision, now: datetime) -> datetime:
    """Start of the evidence window: the oldest wedged task's window start.

    For ``unresponsive`` the last good probe also bounds it (the fault happened
    after the server last answered). For ``not_ready_timeout`` there are no
    slots, so the start of the 5xx streak bounds it.
    """
    candidates = [w.window_start for w in decision.wedged]
    if decision.kind is WedgeKind.UNRESPONSIVE:
        fallback = state.last_ok_at or state.unresponsive_since
        if fallback is not None:
            candidates.append(fallback)
    if decision.kind is WedgeKind.NOT_READY_TIMEOUT and state.not_ready_since is not None:
        candidates.append(state.not_ready_since)
    return min(candidates, default=now)


def _quiet_result(
    service_id: str,
    before: ServiceWatchState,
    state: ServiceWatchState,
    decision: Decision,
    probe: SlotProbeResult,
) -> TickResult:
    """Result for a tick without a wedge: skipped, healthy (busy) or idle."""
    if decision.skipped_reason is not None:
        if probe.outcome in _REPORT_ONCE_OUTCOMES and not before.unsupported_reported:
            logger.warning(
                "slot watchdog: %s: /slots %s (HTTP %s); not watched while this lasts",
                service_id,
                probe.outcome.value,
                probe.http_status,
            )
        return TickResult(
            service_id=service_id,
            outcome=probe.outcome,
            verdict="skipped",
            detail=decision.skipped_reason,
        )
    if probe.outcome is ProbeOutcome.UNRESPONSIVE:
        return TickResult(
            service_id=service_id,
            outcome=probe.outcome,
            verdict="healthy",
            detail=f"/slots unresponsive ({state.unresponsive_polls} poll(s))",
        )
    busy = any(s.is_processing for s in probe.slots)
    return TickResult(
        service_id=service_id, outcome=probe.outcome, verdict="healthy" if busy else "idle"
    )
