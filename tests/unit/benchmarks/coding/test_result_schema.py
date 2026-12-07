"""Tests for the shared coding-level result schema (gpumod-hs69.3).

``serialize_level`` is the single source of truth for a level's JSON shape,
used by both ``result_<model>.json`` and the per-iteration ``summary.json``
written by ``scripts/run_qwen36_benchmark.py``.
"""

from __future__ import annotations

from typing import Any

from gpumod.benchmarks.coding.result_schema import (
    LEGACY_LEVEL_KEYS,
    PERF_LEVEL_KEYS,
    TIMING_LEVEL_KEYS,
    LevelArtifact,
    serialize_level,
)

_VALIDATION: dict[str, Any] = {
    "passed": True,
    "pass_rate": 1.0,
    "tests_passed": 4,
    "tests_total": 4,
    "error": None,
}


def _artifact(**overrides: Any) -> LevelArtifact:
    fields: dict[str, Any] = {
        "level": 3,
        "name": "Rate Limiter",
        "points_possible": 20,
        "prompt": "write it",
        "response": "```python\npass\n```",
        "validation": _VALIDATION,
        "points_earned": 20,
        "duration_seconds": 12.5,
        "timestamp": "2026-12-03T00:00:00+00:00",
    }
    fields.update(overrides)
    return LevelArtifact(**fields)


def test_serialize_level_includes_token_timing_fields() -> None:
    lv = _artifact(
        prompt_tokens=120,
        cached_tokens=30,
        generated_tokens=900,
        prompt_ms=80.5,
        generation_ms=9000.0,
        draft_n=600,
        draft_n_accepted=480,
        reasoning_tokens=700,
    )

    out = serialize_level(lv)

    assert out["prompt_tokens"] == 120
    assert out["cached_tokens"] == 30
    assert out["generated_tokens"] == 900
    assert out["prompt_ms"] == 80.5
    assert out["generation_ms"] == 9000.0
    assert out["draft_n"] == 600
    assert out["draft_n_accepted"] == 480
    assert out["reasoning_tokens"] == 700


def test_serialize_level_legacy_keys_unchanged() -> None:
    lv = _artifact()

    out = serialize_level(lv)

    # The 7 keys the 20260720-era result JSONs carry; consumers such as
    # scripts/run_benchmarks.py:load_coding read these.
    assert LEGACY_LEVEL_KEYS == (
        "level",
        "name",
        "points_possible",
        "points_earned",
        "validation",
        "duration_seconds",
        "timestamp",
    )
    assert {k: out[k] for k in LEGACY_LEVEL_KEYS} == {
        "level": 3,
        "name": "Rate Limiter",
        "points_possible": 20,
        "points_earned": 20,
        "validation": _VALIDATION,
        "duration_seconds": 12.5,
        "timestamp": "2026-12-03T00:00:00+00:00",
    }
    # Additive only: nothing beyond legacy + perf keys, and the bulky
    # prompt/response text stays out of the JSON (it lives in L*_response.txt).
    assert set(out) == set(LEGACY_LEVEL_KEYS) | set(PERF_LEVEL_KEYS)
    assert "prompt" not in out
    assert "response" not in out


def test_new_fields_null_when_timing_absent() -> None:
    out = serialize_level(_artifact())

    assert PERF_LEVEL_KEYS == (
        "prompt_tokens",
        "cached_tokens",
        "generated_tokens",
        "prompt_ms",
        "generation_ms",
        "draft_n",
        "draft_n_accepted",
        "reasoning_tokens",
    )
    for key in PERF_LEVEL_KEYS:
        assert key in out
        assert out[key] is None


def test_perf_keys_are_timing_keys_plus_reasoning_tokens() -> None:
    # Single source of truth: the runner copies TIMING_LEVEL_KEYS from the
    # client's last_timing; reasoning_tokens is resolved separately.
    assert (*TIMING_LEVEL_KEYS, "reasoning_tokens") == PERF_LEVEL_KEYS


def test_serialize_level_omits_grade_when_none() -> None:
    from gpumod.benchmarks.coding.result_schema import LevelArtifact, serialize_level

    lv = LevelArtifact(
        level=1,
        name="n",
        points_possible=25,
        prompt="p",
        response="r",
        validation={"passed": True},
        points_earned=25,
        duration_seconds=1.0,
        timestamp="t",
    )
    assert "grade" not in serialize_level(lv)


def test_serialize_level_includes_grade() -> None:
    from gpumod.benchmarks.coding.result_schema import LevelArtifact, serialize_level

    lv = LevelArtifact(
        level=1,
        name="n",
        points_possible=25,
        prompt="p",
        response="r",
        validation={"passed": True},
        points_earned=25,
        duration_seconds=1.0,
        timestamp="t",
        grade={
            "grader_version": "fence-v1",
            "rule": "first_python",
            "fence_index": 0,
            "fence_count": 1,
        },
    )
    data = serialize_level(lv)
    assert data["grade"] == lv.grade
    assert data["grade"]["grader_version"] == "fence-v1"
