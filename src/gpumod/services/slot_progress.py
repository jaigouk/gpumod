"""Pure slot-progress wedge detection for llama.cpp services (gpumod-4vcz).

A llama-server can freeze mid-decode (a GPU fault blocks its main loop) while
``/health`` keeps answering 200, because ``/health`` is served by the HTTP
handler and ``/slots`` goes through the main loop. This module decides, from
successive ``/slots`` probes, whether the server stopped making progress.

Everything here is pure: no HTTP, no systemd, no file I/O. The caller injects
``now`` so tests (and clock jumps) are deterministic.

Rules (see the ticket for the full rationale):

- progress of a slot = ``n_prompt_tokens_processed + n_decoded``, so a long
  prefill advances every batch and never looks stalled;
- a wedge needs **both** ``stall_seconds`` of no progress **and**
  ``min_stalled_polls`` polls, so a clock jump alone cannot trigger;
- **Decision 3b:** if any processing slot advanced in a poll, every track's
  stall is reset. ``stalled`` therefore means *no* processing slot advanced:
  the whole server froze. Known limitation: one slot stuck while another slot
  keeps progressing is NOT detected (accepted, operator ruling R0).
"""

from __future__ import annotations

from datetime import datetime  # noqa: TC003 - pydantic resolves field types at runtime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping

#: Floor for ``slot_watchdog_stall_seconds`` (above the slowest per-batch prefill step).
MIN_STALL_SECONDS = 60.0
DEFAULT_STALL_SECONDS = 120.0
DEFAULT_MIN_STALLED_POLLS = 3
#: Added to a service's ``startup_timeout`` before a 5xx streak on /slots is flagged
#: ``not_ready_timeout`` (gpumod-xljs). Generous on purpose: a slow cold load must
#: never be restarted mid-load.
NOT_READY_MARGIN_SECONDS = 300.0
#: How many reported episode keys are remembered (once-per-episode reporting).
_MAX_REPORTED_EPISODES = 32


class ProbeOutcome(StrEnum):
    """What one GET /slots returned."""

    OK = "ok"
    UNRESPONSIVE = "unresponsive"  # timed out: main loop likely blocked
    DOWN = "down"  # refused / reset / no port
    NOT_READY = "not_ready"  # 503 (loading) or other 5xx
    UNSUPPORTED = "unsupported"  # 501 (--no-slots) or 404
    NEEDS_MODEL = "needs_model"  # 400 (router mode without ?model=)
    MALFORMED = "malformed"  # 200 but the payload did not parse


class SlotSnapshot(BaseModel):
    """Whitelisted view of one /slots entry; prompt/generated text is never kept."""

    model_config = ConfigDict(frozen=True)

    id: int
    id_task: int | None = None
    is_processing: bool
    n_ctx: int | None = None
    n_decoded: int = 0
    n_prompt_tokens: int | None = None
    n_prompt_tokens_processed: int | None = None

    @property
    def progress(self) -> int:
        """Monotonic per-task progress counter (prefill batches + decoded tokens)."""
        return self.n_decoded + (self.n_prompt_tokens_processed or 0)

    @property
    def prefill_visible(self) -> bool:
        """True when the build reports ``n_prompt_tokens_processed``."""
        return self.n_prompt_tokens_processed is not None


class SlotPayloadError(ValueError):
    """The /slots payload does not have the expected shape."""


def _int_field(raw: Mapping[str, Any], key: str, *, required: bool = False) -> int | None:
    value = raw.get(key)
    if value is None:
        if required:
            msg = f"slot entry is missing {key!r}"
            raise SlotPayloadError(msg)
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    msg = f"slot field {key!r} is not an integer: {value!r}"
    raise SlotPayloadError(msg)


def _n_decoded(raw: Mapping[str, Any]) -> int:
    """``next_token`` is a one-element list at v1.1.1, an object in the README."""
    next_token = raw.get("next_token")
    if isinstance(next_token, list):
        next_token = next_token[0] if next_token else None
    if next_token is None:
        return 0
    if not isinstance(next_token, dict):
        msg = f"slot field 'next_token' has an unexpected shape: {type(next_token).__name__}"
        raise SlotPayloadError(msg)
    return _int_field(next_token, "n_decoded") or 0


def _parse_slot(raw: object) -> SlotSnapshot:
    if not isinstance(raw, dict):
        msg = f"slot entry is not an object: {type(raw).__name__}"
        raise SlotPayloadError(msg)
    slot_id = _int_field(raw, "id", required=True)
    is_processing = raw.get("is_processing")
    if not isinstance(is_processing, bool):
        msg = f"slot field 'is_processing' is not a boolean: {is_processing!r}"
        raise SlotPayloadError(msg)
    assert slot_id is not None  # required=True
    return SlotSnapshot(
        id=slot_id,
        id_task=_int_field(raw, "id_task"),
        is_processing=is_processing,
        n_ctx=_int_field(raw, "n_ctx"),
        n_decoded=_n_decoded(raw),
        n_prompt_tokens=_int_field(raw, "n_prompt_tokens"),
        n_prompt_tokens_processed=_int_field(raw, "n_prompt_tokens_processed"),
    )


def parse_slots(payload: object) -> tuple[SlotSnapshot, ...]:
    """Parse a GET /slots JSON body into whitelisted snapshots.

    Raises
    ------
    SlotPayloadError
        The payload is not a list of slot objects with integer ``id`` and
        boolean ``is_processing``.
    """
    if not isinstance(payload, list):
        msg = f"/slots payload is not a list: {type(payload).__name__}"
        raise SlotPayloadError(msg)
    return tuple(_parse_slot(raw) for raw in payload)


class SlotProbeResult(BaseModel):
    """Outcome of one /slots probe."""

    model_config = ConfigDict(frozen=True)

    outcome: ProbeOutcome
    slots: tuple[SlotSnapshot, ...] = ()
    http_status: int | None = None
    detail: str | None = None
    model: str | None = None


class WatchAction(StrEnum):
    """Per-preset ``unit_vars.slot_watchdog`` value."""

    OFF = "off"
    ALERT = "alert"
    RESTART = "restart"


class WatchConfigError(ValueError):
    """``unit_vars.slot_watchdog*`` holds an invalid value."""


class WatchConfig(BaseModel):
    """Effective watchdog configuration for one service."""

    model_config = ConfigDict(frozen=True)

    action: WatchAction
    stall_seconds: float = DEFAULT_STALL_SECONDS
    min_stalled_polls: int = DEFAULT_MIN_STALLED_POLLS
    #: A not-ready (5xx) streak this long is flagged; ``None`` never flags it.
    not_ready_seconds: float | None = None

    @classmethod
    def from_unit_vars(cls, unit_vars: Mapping[str, Any]) -> WatchConfig:
        """Read ``slot_watchdog`` and ``slot_watchdog_stall_seconds``.

        Absent, ``"off"`` or ``False`` (YAML 1.1 parses a bare ``off`` as
        false) means not watched. Anything else but ``alert``/``restart`` is
        a :class:`WatchConfigError`.
        """
        raw = unit_vars.get("slot_watchdog")
        if raw is None or raw is False:
            action = WatchAction.OFF
        elif isinstance(raw, str) and raw in {a.value for a in WatchAction}:
            action = WatchAction(raw)
        else:
            msg = f"unit_vars.slot_watchdog must be one of off|alert|restart, got {raw!r}"
            raise WatchConfigError(msg)

        stall = unit_vars.get("slot_watchdog_stall_seconds", DEFAULT_STALL_SECONDS)
        if isinstance(stall, bool) or not isinstance(stall, int | float):
            msg = f"unit_vars.slot_watchdog_stall_seconds must be a number, got {stall!r}"
            raise WatchConfigError(msg)
        if stall < MIN_STALL_SECONDS:
            msg = (
                f"unit_vars.slot_watchdog_stall_seconds must be >= {MIN_STALL_SECONDS:g}, "
                f"got {stall!r}"
            )
            raise WatchConfigError(msg)
        return cls(action=action, stall_seconds=float(stall))


class SlotTrack(BaseModel):
    """Progress history of one processing slot's current task."""

    slot_id: int
    id_task: int | None
    progress: int
    window_start: datetime
    first_seen_at: datetime
    last_progress_at: datetime
    stalled_polls: int = 0


class ServiceWatchState(BaseModel):
    """Per-service detector state persisted between ticks."""

    service_id: str
    model: str | None = None
    tracks: dict[int, SlotTrack] = Field(default_factory=dict)
    last_observed_at: datetime | None = None
    last_ok_at: datetime | None = None
    last_ok_snapshot: tuple[SlotSnapshot, ...] = ()
    unresponsive_since: datetime | None = None
    unresponsive_polls: int = 0
    #: Start and length of the current /slots 5xx (load/warmup) streak (gpumod-xljs).
    not_ready_since: datetime | None = None
    not_ready_polls: int = 0
    last_action_at: datetime | None = None
    #: Episodes already acted on (alert or restart), keyed by :func:`episode_key`.
    reported_episodes: tuple[str, ...] = ()
    #: Episodes alerted during a restart cooldown: still eligible for a restart once the
    #: cooldown ends (gpumod-w71w), but alerted only once.
    cooldown_episodes: tuple[str, ...] = ()
    #: Bumped on every watchdog restart. llama.cpp task ids restart at 0 per process, so
    #: episode keys are scoped to a generation to avoid collisions across restarts.
    restart_generation: int = 0
    unsupported_reported: bool = False


class WedgeKind(StrEnum):
    STALLED = "stalled"
    UNRESPONSIVE = "unresponsive"
    NOT_READY_TIMEOUT = "not_ready_timeout"


class WedgedSlot(BaseModel):
    """Evidence for one frozen processing slot."""

    model_config = ConfigDict(frozen=True)

    slot: SlotSnapshot
    window_start: datetime
    first_seen_at: datetime
    last_progress_at: datetime
    stalled_seconds: float
    stalled_polls: int


class Decision(BaseModel):
    """What the detector concluded from one probe."""

    model_config = ConfigDict(frozen=True)

    kind: WedgeKind | None = None
    wedged: tuple[WedgedSlot, ...] = ()
    unresponsive_seconds: float | None = None
    not_ready_seconds: float | None = None
    skipped_reason: str | None = None
    episode: str | None = None


def _elapsed(since: datetime, now: datetime) -> float:
    """Seconds from *since* to *now*, clamped at 0 (backward clock jumps)."""
    return max(0.0, (now - since).total_seconds())


class WedgeDetector:
    """Turns successive probe results into wedge decisions (pure)."""

    def __init__(self, config: WatchConfig) -> None:
        self._config = config

    def observe(
        self,
        state: ServiceWatchState,
        result: SlotProbeResult,
        now: datetime,
    ) -> tuple[ServiceWatchState, Decision]:
        """Fold one probe *result* at *now* into *state*; return the new state and verdict."""
        st = state.model_copy(deep=True)
        prev_observed = st.last_observed_at
        if prev_observed is not None and _elapsed(prev_observed, now) > self._config.stall_seconds:
            # Reboot, stopped timer, suspend: the history is not comparable.
            _reset_progress(st)
            prev_observed = None
        st.last_observed_at = now

        outcome = result.outcome
        if outcome is ProbeOutcome.NOT_READY:
            since, polls = st.not_ready_since, st.not_ready_polls
            _reset_progress(st)
            st.not_ready_since = since or now
            st.not_ready_polls = polls + 1
            return st, self._observe_not_ready(st, now)
        if outcome is ProbeOutcome.DOWN:
            _reset_progress(st)
            return st, Decision(skipped_reason=outcome.value)
        if outcome in (ProbeOutcome.UNSUPPORTED, ProbeOutcome.NEEDS_MODEL, ProbeOutcome.MALFORMED):
            _reset_progress(st)
            st.unsupported_reported = True
            return st, Decision(skipped_reason=outcome.value)
        if outcome is ProbeOutcome.UNRESPONSIVE:
            return st, self._observe_unresponsive(st, now)
        return st, self._observe_ok(st, result.slots, prev_observed, now)

    # ------------------------------------------------------------------

    def _observe_not_ready(self, st: ServiceWatchState, now: datetime) -> Decision:
        """Flag a 5xx streak once it outlasts ``not_ready_seconds`` (gpumod-xljs)."""
        assert st.not_ready_since is not None
        threshold = self._config.not_ready_seconds
        seconds = _elapsed(st.not_ready_since, now)
        if (
            threshold is None
            or seconds < threshold
            or st.not_ready_polls < self._config.min_stalled_polls
        ):
            return Decision(skipped_reason=ProbeOutcome.NOT_READY.value)
        return Decision(
            kind=WedgeKind.NOT_READY_TIMEOUT,
            not_ready_seconds=seconds,
            episode="n:" + st.not_ready_since.isoformat(),
        )

    def _observe_unresponsive(self, st: ServiceWatchState, now: datetime) -> Decision:
        st.not_ready_since = None
        st.not_ready_polls = 0
        if st.unresponsive_since is None:
            st.unresponsive_since = now
        st.unresponsive_polls += 1
        seconds = _elapsed(st.unresponsive_since, now)
        if seconds < self._config.stall_seconds or (
            st.unresponsive_polls < self._config.min_stalled_polls
        ):
            return Decision()
        # Tracks are kept as evidence of what was in flight when /slots hung.
        by_id = {s.id: s for s in st.last_ok_snapshot}
        wedged = tuple(
            _wedged_slot(track, by_id[slot_id], now)
            for slot_id, track in sorted(st.tracks.items())
            if slot_id in by_id
        )
        return Decision(
            kind=WedgeKind.UNRESPONSIVE,
            wedged=wedged,
            unresponsive_seconds=seconds,
            episode="u:" + st.unresponsive_since.isoformat(),
        )

    def _observe_ok(
        self,
        st: ServiceWatchState,
        slots: tuple[SlotSnapshot, ...],
        prev_observed: datetime | None,
        now: datetime,
    ) -> Decision:
        st.unresponsive_since = None
        st.unresponsive_polls = 0
        st.not_ready_since = None
        st.not_ready_polls = 0
        st.unsupported_reported = False
        st.last_ok_at = now
        st.last_ok_snapshot = slots

        tracks: dict[int, SlotTrack] = {}
        any_advanced = False
        for slot in slots:
            if not slot.is_processing:
                continue  # idle: its track (if any) is dropped
            prev = st.tracks.get(slot.id)
            if prev is None or prev.id_task != slot.id_task or slot.progress < prev.progress:
                tracks[slot.id] = SlotTrack(
                    slot_id=slot.id,
                    id_task=slot.id_task,
                    progress=slot.progress,
                    window_start=prev_observed or now,
                    first_seen_at=now,
                    last_progress_at=now,
                )
            elif slot.progress > prev.progress:
                any_advanced = True
                tracks[slot.id] = prev.model_copy(
                    update={"progress": slot.progress, "last_progress_at": now, "stalled_polls": 0}
                )
            elif not slot.prefill_visible and slot.n_decoded == 0:
                # Build without the prompt counter: not armed before the first token.
                tracks[slot.id] = prev.model_copy(
                    update={"last_progress_at": now, "stalled_polls": 0}
                )
            else:
                tracks[slot.id] = prev.model_copy(update={"stalled_polls": prev.stalled_polls + 1})

        if any_advanced:
            # Decision 3b: one advancing slot proves the main loop is alive;
            # a frozen sibling is starvation (fixed-order batching), not a wedge.
            for slot_id, track in tracks.items():
                tracks[slot_id] = track.model_copy(
                    update={"stalled_polls": 0, "last_progress_at": now}
                )
        st.tracks = tracks

        by_id = {s.id: s for s in slots}
        wedged = tuple(
            _wedged_slot(track, by_id[slot_id], now)
            for slot_id, track in sorted(tracks.items())
            if track.stalled_polls >= self._config.min_stalled_polls
            and _elapsed(track.last_progress_at, now) >= self._config.stall_seconds
        )
        if not wedged:
            return Decision()
        episode = "s:" + ",".join(f"{w.slot.id}:{w.slot.id_task}" for w in wedged)
        return Decision(kind=WedgeKind.STALLED, wedged=wedged, episode=episode)


def _reset_progress(st: ServiceWatchState) -> None:
    st.tracks = {}
    st.unresponsive_since = None
    st.unresponsive_polls = 0
    st.not_ready_since = None
    st.not_ready_polls = 0
    # A stale last-OK would widen the Xid window and misdate the snapshot (gpumod-w71w).
    st.last_ok_at = None
    st.last_ok_snapshot = ()


def _wedged_slot(track: SlotTrack, slot: SlotSnapshot, now: datetime) -> WedgedSlot:
    return WedgedSlot(
        slot=slot,
        window_start=track.window_start,
        first_seen_at=track.first_seen_at,
        last_progress_at=track.last_progress_at,
        stalled_seconds=_elapsed(track.last_progress_at, now),
        stalled_polls=track.stalled_polls,
    )


class PlannedAction(StrEnum):
    NONE = "none"
    ALERT = "alert"
    RESTART = "restart"
    ALERT_COOLDOWN = "alert_cooldown"


class ActionPolicy:
    """Chooses what to do about a wedge: alert, restart, or cooldown-downgraded alert."""

    def __init__(self, cooldown_seconds: float = 900.0) -> None:
        self._cooldown_seconds = cooldown_seconds

    def choose(
        self,
        config: WatchConfig,
        decision: Decision,
        state: ServiceWatchState,
        now: datetime,
    ) -> PlannedAction:
        """Return the action for *decision*; each episode is acted on once.

        A cooldown defers a restart, it does not cancel it: an episode alerted during
        the cooldown is restarted once the cooldown has passed (gpumod-w71w).
        """
        if decision.kind is None or config.action is WatchAction.OFF:
            return PlannedAction.NONE
        key = episode_key(state, decision.episode) if decision.episode is not None else None
        if key is not None and key in state.reported_episodes:
            return PlannedAction.NONE
        if config.action is WatchAction.ALERT:
            return PlannedAction.ALERT
        if (
            state.last_action_at is not None
            and _elapsed(state.last_action_at, now) < self._cooldown_seconds
        ):
            if key is not None and key in state.cooldown_episodes:
                return PlannedAction.NONE
            return PlannedAction.ALERT_COOLDOWN
        return PlannedAction.RESTART


def episode_key(state: ServiceWatchState, episode: str) -> str:
    """*episode* scoped to the current restart generation."""
    return f"g{state.restart_generation}/{episode}"


def remember_episode(state: ServiceWatchState, episode: str) -> ServiceWatchState:
    """Return *state* with *episode* recorded as reported (bounded history)."""
    episodes = (*state.reported_episodes, episode_key(state, episode))[-_MAX_REPORTED_EPISODES:]
    return state.model_copy(update={"reported_episodes": episodes})


def remember_cooldown_episode(state: ServiceWatchState, episode: str) -> ServiceWatchState:
    """Return *state* with *episode* recorded as alerted during the cooldown."""
    key = episode_key(state, episode)
    episodes = (*state.cooldown_episodes, key)[-_MAX_REPORTED_EPISODES:]
    return state.model_copy(update={"cooldown_episodes": episodes})
