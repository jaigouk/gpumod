"""Shared per-level result schema for the coding benchmark (gpumod-hs69.3).

``LevelArtifact`` is the in-memory record of one level attempt, and
``serialize_level`` is the single source of truth for its JSON shape. Both
``result_<model>.json`` and the per-iteration ``summary.json`` written by
``scripts/run_qwen36_benchmark.py`` go through ``serialize_level`` so the two
can no longer drift apart.

Schema evolution is additive only: the seven ``LEGACY_LEVEL_KEYS`` are what
pre-hs69 result JSONs (e.g. the 20260720 runs) carry and what
``scripts/run_benchmarks.py:load_coding`` reads. ``PERF_LEVEL_KEYS`` are the
token/timing fields; each is ``None`` when the server did not report it or
when the level's request errored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

LEGACY_LEVEL_KEYS: tuple[str, ...] = (
    "level",
    "name",
    "points_possible",
    "points_earned",
    "validation",
    "duration_seconds",
    "timestamp",
)

# Fields copied verbatim from ``LlamaCppClient.last_timing``.
TIMING_LEVEL_KEYS: tuple[str, ...] = (
    "prompt_tokens",
    "cached_tokens",
    "generated_tokens",
    "prompt_ms",
    "generation_ms",
    "draft_n",
    "draft_n_accepted",
)

PERF_LEVEL_KEYS: tuple[str, ...] = (*TIMING_LEVEL_KEYS, "reasoning_tokens")


@dataclass
class LevelArtifact:
    """One level attempt: prompt/response text, validation and perf counters.

    Perf fields (llama-server ``timings`` naming in parentheses):

    - ``prompt_tokens``: prompt tokens actually evaluated (``prompt_n``;
      excludes prompt-cache hits).
    - ``cached_tokens``: prompt tokens served from the cache (``cache_n``).
    - vLLM (usage only): ``prompt_tokens = usage.prompt_tokens - cached_tokens``,
      ``cached_tokens = usage.prompt_tokens_details.cached_tokens``.
    - ``generated_tokens``: completion tokens incl. reasoning (``predicted_n``).
    - ``prompt_ms`` / ``generation_ms``: prefill / decode wall time.
    - ``draft_n`` / ``draft_n_accepted``: speculative-decoding counters;
      ``None`` for runs without a drafter.
    - ``reasoning_tokens``: chain-of-thought token count. Exact when the
      server reports ``usage.completion_tokens_details.reasoning_tokens``
      (vLLM); on llama-server it is APPROXIMATE, obtained by re-tokenizing
      the returned ``reasoning_content`` text via ``/tokenize`` (template
      and special tokens may differ from what was actually generated).

    ``code`` is the exact string the validator scored (gpumod-hs69.33). The
    runner writes it to ``L<n>_code.py``; it is not part of the level JSON.
    """

    level: int
    name: str
    points_possible: int
    prompt: str
    response: str
    validation: dict[str, Any]
    points_earned: int
    duration_seconds: float
    timestamp: str
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    generated_tokens: int | None = None
    prompt_ms: float | None = None
    generation_ms: float | None = None
    draft_n: int | None = None
    draft_n_accepted: int | None = None
    reasoning_tokens: int | None = None
    code: str = ""
    # gpumod-n40t.3: grade provenance (grader_version, rule, fence_index,
    # fence_count). Written only when the runner graded via grading.py; old
    # readers (LEGACY_LEVEL_KEYS) never see it.
    grade: dict[str, Any] | None = None


def serialize_level(lv: LevelArtifact) -> dict[str, Any]:
    """Return the JSON-ready dict for one level.

    Prompt and response text are deliberately excluded; the runner writes
    them to ``L<n>_response.txt`` / ``L<n>_code.py`` instead.
    """
    data = {key: getattr(lv, key) for key in (*LEGACY_LEVEL_KEYS, *PERF_LEVEL_KEYS)}
    if lv.grade is not None:
        data["grade"] = lv.grade
    return data
