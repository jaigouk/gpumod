"""Tests for the pure slot-progress detector (gpumod-4vcz, Lane A).

The detector, policy and payload parser are pure: no HTTP, no systemd, no
files. Every test injects ``now`` explicitly.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gpumod.services.slot_progress import (
    ActionPolicy,
    PlannedAction,
    ProbeOutcome,
    ServiceWatchState,
    SlotPayloadError,
    SlotProbeResult,
    SlotSnapshot,
    WatchAction,
    WatchConfig,
    WatchConfigError,
    WedgeDetector,
    WedgeKind,
    parse_slots,
    remember_cooldown_episode,
    remember_episode,
)

T0 = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
POLL = 30.0


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def _raw_slot(
    slot_id: int = 0,
    *,
    processing: bool = True,
    id_task: int = 7,
    n_decoded: int = 0,
    prompt: int | None = 1000,
    processed: int | None = 1000,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "id": slot_id,
        "n_ctx": 262144,
        "speculative": False,
        "is_processing": processing,
    }
    if processing:
        raw["id_task"] = id_task
        raw["next_token"] = [{"has_next_token": True, "n_remain": -1, "n_decoded": n_decoded}]
        if prompt is not None:
            raw["n_prompt_tokens"] = prompt
        if processed is not None:
            raw["n_prompt_tokens_processed"] = processed
    return raw


def _snap(
    slot_id: int = 0,
    *,
    processing: bool = True,
    id_task: int | None = 7,
    n_decoded: int = 0,
    processed: int | None = 1000,
    prompt: int | None = 1000,
) -> SlotSnapshot:
    return SlotSnapshot(
        id=slot_id,
        id_task=id_task if processing else None,
        is_processing=processing,
        n_ctx=262144,
        n_decoded=n_decoded if processing else 0,
        n_prompt_tokens=prompt if processing else None,
        n_prompt_tokens_processed=processed if processing else None,
    )


def _ok(*slots: SlotSnapshot) -> SlotProbeResult:
    return SlotProbeResult(outcome=ProbeOutcome.OK, slots=tuple(slots), http_status=200)


def _outcome(outcome: ProbeOutcome) -> SlotProbeResult:
    return SlotProbeResult(outcome=outcome)


def _cfg(action: WatchAction = WatchAction.RESTART) -> WatchConfig:
    return WatchConfig(action=action, stall_seconds=120.0, min_stalled_polls=3)


def _run(
    polls: list[tuple[float, SlotProbeResult]],
    *,
    state: ServiceWatchState | None = None,
    config: WatchConfig | None = None,
) -> tuple[ServiceWatchState, list[Any]]:
    detector = WedgeDetector(config or _cfg())
    st = state or ServiceWatchState(service_id="svc")
    decisions = []
    for seconds, result in polls:
        st, decision = detector.observe(st, result, _at(seconds))
        decisions.append(decision)
    return st, decisions


# ---------------------------------------------------------------------------
# parse_slots
# ---------------------------------------------------------------------------


class TestParseSlots:
    def test_parses_v111_next_token_array(self) -> None:
        slots = parse_slots([_raw_slot(0, n_decoded=86, prompt=4000, processed=4000)])

        assert len(slots) == 1
        s = slots[0]
        assert s.id == 0
        assert s.id_task == 7
        assert s.is_processing is True
        assert s.n_ctx == 262144
        assert s.n_decoded == 86
        assert s.n_prompt_tokens == 4000
        assert s.n_prompt_tokens_processed == 4000
        assert s.progress == 4086
        assert s.prefill_visible is True

    def test_parses_two_slot_payload(self) -> None:
        slots = parse_slots(
            [_raw_slot(0, n_decoded=5), _raw_slot(1, processing=False)],
        )

        assert [s.id for s in slots] == [0, 1]
        assert slots[1].is_processing is False
        assert slots[1].n_decoded == 0

    def test_parses_readme_next_token_object(self) -> None:
        raw = _raw_slot(0)
        raw["next_token"] = {"has_next_token": True, "n_remain": -1, "n_decoded": 12}

        slots = parse_slots([raw])

        assert slots[0].n_decoded == 12

    def test_missing_prompt_processed_is_none(self) -> None:
        slots = parse_slots([_raw_slot(0, n_decoded=3, prompt=None, processed=None)])

        assert slots[0].n_prompt_tokens_processed is None
        assert slots[0].prefill_visible is False
        assert slots[0].progress == 3

    def test_drops_prompt_and_generated_text(self) -> None:
        raw = _raw_slot(0, n_decoded=2)
        raw["prompt"] = "SECRET PROMPT TEXT"
        raw["generated"] = "SECRET OUTPUT"
        raw["params"] = {"temperature": 0.7}

        slots = parse_slots([raw])
        dumped = slots[0].model_dump_json()

        assert "SECRET" not in dumped
        assert "params" not in dumped
        assert set(slots[0].model_dump()) == {
            "id",
            "id_task",
            "is_processing",
            "n_ctx",
            "n_decoded",
            "n_prompt_tokens",
            "n_prompt_tokens_processed",
        }

    @pytest.mark.parametrize(
        "payload",
        [
            {"slots": []},
            "nope",
            None,
            ["not-a-dict"],
            [{"is_processing": True}],  # no id
            [{"id": 0}],  # no is_processing
            [{"id": "zero", "is_processing": False}],
            [{"id": 0, "is_processing": True, "next_token": [{"n_decoded": "x"}]}],
            [{"id": 0, "is_processing": "yes"}],
        ],
    )
    def test_malformed_payload_raises(self, payload: object) -> None:
        with pytest.raises(SlotPayloadError):
            parse_slots(payload)


# ---------------------------------------------------------------------------
# WatchConfig
# ---------------------------------------------------------------------------


class TestWatchConfig:
    def test_absent_is_off(self) -> None:
        assert WatchConfig.from_unit_vars({}).action is WatchAction.OFF
        assert WatchConfig.from_unit_vars({"slot_watchdog": "off"}).action is WatchAction.OFF

    def test_alert_and_restart_parse(self) -> None:
        alert = WatchConfig.from_unit_vars({"slot_watchdog": "alert"})
        restart = WatchConfig.from_unit_vars(
            {"slot_watchdog": "restart", "slot_watchdog_stall_seconds": 180}
        )

        assert alert.action is WatchAction.ALERT
        assert alert.stall_seconds == 120.0
        assert alert.min_stalled_polls == 3
        assert restart.action is WatchAction.RESTART
        assert restart.stall_seconds == 180.0

    @pytest.mark.parametrize("value", [True, "true", "restrat", "RESTART ", 1, ["alert"]])
    def test_invalid_value_raises_config_error(self, value: object) -> None:
        with pytest.raises(WatchConfigError):
            WatchConfig.from_unit_vars({"slot_watchdog": value})

    @pytest.mark.parametrize("value", [59, 0, -5, "120", True])
    def test_stall_seconds_below_floor_raises(self, value: object) -> None:
        with pytest.raises(WatchConfigError):
            WatchConfig.from_unit_vars(
                {"slot_watchdog": "alert", "slot_watchdog_stall_seconds": value}
            )


# ---------------------------------------------------------------------------
# Detector: stalled
# ---------------------------------------------------------------------------


class TestDetectorStall:
    def test_progressing_decode_is_healthy(self) -> None:
        polls = [(i * POLL, _ok(_snap(n_decoded=10 * i))) for i in range(12)]

        _, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)

    def test_frozen_decode_flags_after_stall_seconds_and_min_polls(self) -> None:
        frozen = _ok(_snap(n_decoded=86))
        # t=0 first seen; t=30,60,90 -> polls 1..3 but only 90 s; t=120 -> 120 s.
        polls = [(i * POLL, frozen) for i in range(5)]

        _, decisions = _run(polls)

        assert [d.kind for d in decisions[:4]] == [None] * 4
        last = decisions[4]
        assert last.kind is WedgeKind.STALLED
        assert len(last.wedged) == 1
        assert last.wedged[0].slot.id == 0
        assert last.wedged[0].stalled_seconds == pytest.approx(120.0)
        assert last.wedged[0].stalled_polls == 4
        assert last.episode == "s:0:7"

    def test_frozen_below_min_polls_not_flagged(self) -> None:
        frozen = _ok(_snap(n_decoded=86))
        # Big gaps (but below the stale threshold): 3 polls span 200 s.
        polls = [(0.0, frozen), (100.0, frozen), (200.0, frozen)]

        _, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)

    def test_clock_jump_alone_does_not_flag(self) -> None:
        frozen = _ok(_snap(n_decoded=86))
        # A single forward jump of 110 s (below stale) plus one more poll.
        polls = [(0.0, frozen), (110.0, frozen), (140.0, frozen)]

        _, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)

    def test_backward_clock_jump_clamped(self) -> None:
        frozen = _ok(_snap(n_decoded=86))
        polls = [(0.0, frozen), (30.0, frozen), (-600.0, frozen), (-570.0, frozen)]

        state, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        # Elapsed is clamped at 0: the backward jump is not a stale state.
        assert 0 in state.tracks

    def test_long_prefill_with_advancing_prompt_counter_not_flagged(self) -> None:
        # 262144-token prefill at ~1800 t/s: the prompt counter advances each poll.
        polls = [
            (i * POLL, _ok(_snap(prompt=262144, processed=min(262144, 2048 * 26 * i))))
            for i in range(8)
        ]

        _, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)

    def test_prefill_invisible_build_not_armed_before_first_token(self) -> None:
        frozen = _ok(_snap(n_decoded=0, prompt=None, processed=None))
        polls = [(i * POLL, frozen) for i in range(10)]

        state, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        assert state.tracks[0].stalled_polls == 0

    def test_frozen_prefill_flagged_when_prompt_counter_visible(self) -> None:
        frozen = _ok(_snap(n_decoded=0, prompt=262144, processed=40960))
        polls = [(i * POLL, frozen) for i in range(5)]

        _, decisions = _run(polls)

        assert decisions[-1].kind is WedgeKind.STALLED

    def test_new_id_task_resets_track(self) -> None:
        polls = [(i * POLL, _ok(_snap(n_decoded=50))) for i in range(4)]
        polls.append((4 * POLL, _ok(_snap(id_task=8, n_decoded=50))))

        state, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        assert state.tracks[0].id_task == 8
        assert state.tracks[0].stalled_polls == 0
        assert state.tracks[0].first_seen_at == _at(4 * POLL)
        # A new track's window starts at the previous observation.
        assert state.tracks[0].window_start == _at(3 * POLL)

    def test_progress_decrease_resets_track(self) -> None:
        polls = [(i * POLL, _ok(_snap(n_decoded=500))) for i in range(4)]
        polls.append((4 * POLL, _ok(_snap(n_decoded=1, processed=10))))

        state, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        assert state.tracks[0].stalled_polls == 0
        assert state.tracks[0].progress == 11

    def test_idle_slot_dropped(self) -> None:
        polls = [(0.0, _ok(_snap(n_decoded=5))), (POLL, _ok(_snap(processing=False)))]

        state, _ = _run(polls)

        assert state.tracks == {}

    def test_starved_slot_beside_progressing_slot_not_flagged(self) -> None:
        # Decision 3b: slot 1 sits at progress 0 for 180 s while slot 0's long
        # prefill advances (fixed-order prompt batching starves slot 1).
        polls = [
            (
                i * POLL,
                _ok(
                    _snap(0, id_task=7, n_decoded=0, prompt=262144, processed=2048 * 26 * (i + 1)),
                    _snap(1, id_task=9, n_decoded=0, prompt=8000, processed=0),
                ),
            )
            for i in range(7)
        ]

        state, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        assert state.tracks[1].stalled_polls == 0

    def test_two_slots_both_frozen_flagged_listing_both(self) -> None:
        frozen = _ok(_snap(0, id_task=7, n_decoded=86), _snap(1, id_task=9, n_decoded=12))
        polls = [(i * POLL, frozen) for i in range(5)]

        _, decisions = _run(polls)

        last = decisions[-1]
        assert last.kind is WedgeKind.STALLED
        assert [w.slot.id for w in last.wedged] == [0, 1]
        assert last.episode == "s:0:7,1:9"

    def test_idle_purged_slot_new_task_starts_new_track(self) -> None:
        # Slot 1 was idle (its cache purged for slot 0); its next turn arrives
        # under a new id_task and re-prefills from 0: a new track, not a stall.
        polls = [
            (0.0, _ok(_snap(0, id_task=7, n_decoded=10), _snap(1, id_task=3, n_decoded=900))),
            (POLL, _ok(_snap(0, id_task=7, n_decoded=40), _snap(1, processing=False))),
            (2 * POLL, _ok(_snap(0, id_task=7, n_decoded=70), _snap(1, id_task=11, processed=0))),
        ]

        state, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        assert state.tracks[1].id_task == 11
        assert state.tracks[1].first_seen_at == _at(2 * POLL)
        assert state.tracks[1].stalled_polls == 0

    def test_vanished_slot_id_dropped(self) -> None:
        polls = [
            (0.0, _ok(_snap(0, n_decoded=1), _snap(1, id_task=9, n_decoded=1))),
            (POLL, _ok(_snap(0, n_decoded=2))),
        ]

        state, _ = _run(polls)

        assert set(state.tracks) == {0}

    def test_stale_state_discarded(self) -> None:
        frozen = _ok(_snap(n_decoded=86))
        state, _ = _run([(i * POLL, frozen) for i in range(4)])
        assert state.tracks[0].stalled_polls == 3

        # Timer stopped / suspend: the next observation is 10 min later.
        state, decisions = _run([(4 * POLL + 600, frozen)], state=state)

        assert decisions[0].kind is None
        assert state.tracks[0].stalled_polls == 0
        assert state.tracks[0].first_seen_at == _at(4 * POLL + 600)


# ---------------------------------------------------------------------------
# Detector: unresponsive
# ---------------------------------------------------------------------------


class TestDetectorUnresponsive:
    def test_timeout_streak_flags_unresponsive(self) -> None:
        timeout = _outcome(ProbeOutcome.UNRESPONSIVE)
        polls = [(i * POLL, timeout) for i in range(5)]

        state, decisions = _run(polls)

        assert [d.kind for d in decisions[:4]] == [None] * 4
        last = decisions[4]
        assert last.kind is WedgeKind.UNRESPONSIVE
        assert last.unresponsive_seconds == pytest.approx(120.0)
        assert last.episode == "u:" + T0.isoformat()
        assert state.unresponsive_polls == 5

    def test_single_timeout_not_flagged(self) -> None:
        _, decisions = _run([(0.0, _outcome(ProbeOutcome.UNRESPONSIVE))])

        assert decisions[0].kind is None

    def test_ok_probe_clears_unresponsive(self) -> None:
        timeout = _outcome(ProbeOutcome.UNRESPONSIVE)
        polls = [(0.0, timeout), (POLL, timeout), (2 * POLL, _ok(_snap(processing=False)))]

        state, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        assert state.unresponsive_since is None
        assert state.unresponsive_polls == 0
        assert state.last_ok_at == _at(2 * POLL)

    @pytest.mark.parametrize("outcome", [ProbeOutcome.DOWN, ProbeOutcome.NOT_READY])
    def test_down_and_not_ready_reset_state(self, outcome: ProbeOutcome) -> None:
        frozen = _ok(_snap(n_decoded=86))
        timeout = _outcome(ProbeOutcome.UNRESPONSIVE)
        state, _ = _run([(0.0, frozen), (POLL, frozen), (2 * POLL, timeout)])
        state = state.model_copy(update={"last_action_at": T0})

        state, decisions = _run([(3 * POLL, _outcome(outcome))], state=state)

        assert decisions[0].kind is None
        assert decisions[0].skipped_reason == outcome.value
        assert state.tracks == {}
        assert state.unresponsive_since is None
        assert state.unresponsive_polls == 0
        assert state.last_action_at == T0

    @pytest.mark.parametrize(
        "outcome",
        [ProbeOutcome.UNSUPPORTED, ProbeOutcome.NEEDS_MODEL, ProbeOutcome.MALFORMED],
    )
    def test_unsupported_and_needs_model_skipped_with_reason(self, outcome: ProbeOutcome) -> None:
        skipped = _outcome(outcome)
        state, decisions = _run(
            [(0.0, _ok(_snap(n_decoded=1))), (POLL, skipped), (2 * POLL, skipped)]
        )

        assert decisions[1].kind is None
        assert decisions[1].skipped_reason == outcome.value
        assert state.tracks == {}
        assert state.unsupported_reported is True


def _not_ready_cfg() -> WatchConfig:
    return WatchConfig(
        action=WatchAction.RESTART,
        stall_seconds=120.0,
        min_stalled_polls=3,
        not_ready_seconds=600.0,
    )


class TestDetectorNotReady:
    """gpumod-xljs: a server stuck answering /slots with 5xx (load/warmup hang)."""

    def test_not_ready_past_threshold_flags_not_ready_timeout(self) -> None:
        not_ready = _outcome(ProbeOutcome.NOT_READY)
        polls = [(i * POLL, not_ready) for i in range(21)]  # 0 .. 600 s

        _, decisions = _run(polls, config=_not_ready_cfg())

        last = decisions[-1]
        assert last.kind is WedgeKind.NOT_READY_TIMEOUT
        assert last.not_ready_seconds is not None
        assert last.not_ready_seconds >= 600.0
        assert last.episode is not None
        assert last.episode.startswith("n:")
        for d in decisions[:-1]:
            assert d.kind is None
            assert d.skipped_reason == "not_ready"

    def test_not_ready_below_threshold_not_flagged(self) -> None:
        not_ready = _outcome(ProbeOutcome.NOT_READY)
        polls = [(i * POLL, not_ready) for i in range(20)]  # 0 .. 570 s

        _, decisions = _run(polls, config=_not_ready_cfg())

        assert all(d.kind is None for d in decisions)

    def test_not_ready_clock_jump_alone_does_not_flag(self) -> None:
        not_ready = _outcome(ProbeOutcome.NOT_READY)
        polls = [(0.0, not_ready), (POLL, not_ready), (2 * POLL, not_ready), (1000.0, not_ready)]

        state, decisions = _run(polls, config=_not_ready_cfg())

        assert all(d.kind is None for d in decisions)
        assert state.not_ready_since == _at(1000.0)
        assert state.not_ready_polls == 1

    def test_not_ready_never_flagged_without_threshold(self) -> None:
        not_ready = _outcome(ProbeOutcome.NOT_READY)
        polls = [(i * POLL, not_ready) for i in range(121)]  # 1 h

        _, decisions = _run(polls)

        assert all(d.kind is None for d in decisions)
        assert all(d.skipped_reason == "not_ready" for d in decisions)

    @pytest.mark.parametrize(
        "outcome",
        [
            _ok(_snap(processing=False)),
            _outcome(ProbeOutcome.DOWN),
            _outcome(ProbeOutcome.UNRESPONSIVE),
        ],
        ids=["ok", "down", "unresponsive"],
    )
    def test_other_outcome_clears_not_ready_streak(self, outcome: SlotProbeResult) -> None:
        not_ready = _outcome(ProbeOutcome.NOT_READY)
        state, _ = _run(
            [(0.0, not_ready), (POLL, not_ready), (2 * POLL, not_ready)],
            config=_not_ready_cfg(),
        )
        assert state.not_ready_since == T0

        state, _ = _run([(3 * POLL, outcome)], state=state, config=_not_ready_cfg())

        assert state.not_ready_since is None
        assert state.not_ready_polls == 0


# ---------------------------------------------------------------------------
# ActionPolicy
# ---------------------------------------------------------------------------


def _wedge(config: WatchConfig) -> tuple[ServiceWatchState, Any]:
    frozen = _ok(_snap(n_decoded=86))
    state, decisions = _run([(i * POLL, frozen) for i in range(5)], config=config)
    assert decisions[-1].kind is WedgeKind.STALLED
    return state, decisions[-1]


class TestActionPolicy:
    def test_alert_mode_never_restarts(self) -> None:
        cfg = _cfg(WatchAction.ALERT)
        state, decision = _wedge(cfg)

        assert ActionPolicy().choose(cfg, decision, state, _at(120)) is PlannedAction.ALERT

    def test_restart_mode_restarts(self) -> None:
        cfg = _cfg(WatchAction.RESTART)
        state, decision = _wedge(cfg)
        policy = ActionPolicy()

        assert policy.choose(cfg, decision, state, _at(120)) is PlannedAction.RESTART
        healthy = _run([(0.0, _ok(_snap(n_decoded=1)))])[1][0]
        assert policy.choose(cfg, healthy, state, _at(120)) is PlannedAction.NONE

    def test_cooldown_downgrades_to_alert(self) -> None:
        cfg = _cfg(WatchAction.RESTART)
        state, decision = _wedge(cfg)
        policy = ActionPolicy(cooldown_seconds=900.0)

        recent = state.model_copy(update={"last_action_at": _at(120 - 899)})
        old = state.model_copy(update={"last_action_at": _at(120 - 901)})

        assert policy.choose(cfg, decision, recent, _at(120)) is PlannedAction.ALERT_COOLDOWN
        assert policy.choose(cfg, decision, old, _at(120)) is PlannedAction.RESTART

    def test_episode_reported_once(self) -> None:
        cfg = _cfg(WatchAction.ALERT)
        state, decision = _wedge(cfg)
        assert decision.episode is not None
        reported = remember_episode(state, decision.episode)

        assert ActionPolicy().choose(cfg, decision, reported, _at(120)) is PlannedAction.NONE

    def test_cooldown_episode_alerted_once_then_restarted_after_cooldown(self) -> None:
        # gpumod-w71w: a cooldown defers the restart, it must not cancel it.
        cfg = _cfg(WatchAction.RESTART)
        state, decision = _wedge(cfg)
        assert decision.episode is not None
        policy = ActionPolicy(cooldown_seconds=900.0)
        cooling = state.model_copy(update={"last_action_at": _at(0)})
        assert policy.choose(cfg, decision, cooling, _at(120)) is PlannedAction.ALERT_COOLDOWN

        alerted = remember_cooldown_episode(cooling, decision.episode)
        assert policy.choose(cfg, decision, alerted, _at(150)) is PlannedAction.NONE
        assert policy.choose(cfg, decision, alerted, _at(901)) is PlannedAction.RESTART

    def test_episode_from_previous_restart_generation_is_new(self) -> None:
        # llama.cpp task ids restart at 0 per process: same slot:id_task, new episode.
        cfg = _cfg(WatchAction.RESTART)
        state, decision = _wedge(cfg)
        assert decision.episode is not None
        reported = remember_episode(state, decision.episode)
        next_gen = reported.model_copy(update={"restart_generation": 1})

        assert ActionPolicy().choose(cfg, decision, next_gen, _at(120)) is PlannedAction.RESTART
