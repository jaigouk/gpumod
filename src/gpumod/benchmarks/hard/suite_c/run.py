"""Run one suite C item against an LLM client (gpumod-zuxw.6, E3b).

The three sub-questions share the haystack prefix and are asked sequentially
with prompt caching on. Each answer's last ``ANSWER: <integer>`` line is
extracted (``int-answer-v1``; reasoning content is never scored) and scored
per sub-question, so an item scores 0, 1/3, 2/3 or 1.

Failure classes (E1 contract):

* model failure (timeout, no extractable integer): that sub-question scores 0,
  ``error`` is set, correct siblings still count, and the record is written;
* infrastructure failure (``ConnectionError``, :class:`ItemDriftError`,
  ``OracleError``): raised, so no record is written and the key shows as
  missing.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Mapping, Sequence  # noqa: TC003 (get_type_hints resolves run_item)
from dataclasses import dataclass
from typing import Any, Final

from gpumod.benchmarks.coding.runner import LLMClient  # noqa: TC001 (get_type_hints, see above)
from gpumod.benchmarks.hard.results import HardItemResult
from gpumod.benchmarks.hard.suite_c.generator import (
    Chain,
    SuiteCError,
    build_prompt,
    generate_haystack,
    haystack_sha256,
)
from gpumod.benchmarks.hard.suite_c.oracle import verify_haystack
from gpumod.benchmarks.hard.suite_c.sizing import SuiteCItem, tier_tokens
from gpumod.benchmarks.normalizers import TextAnswerNormalizer

SUITE_ID: Final = "C"
EXTRACT_VERSION: Final = "int-answer-v1"  # goes into HardSuiteSpec.grader_version
DEFAULT_MAX_TOKENS: Final = 8192
# Per-sub-question wall-clock cap. The client must be built with a transport
# timeout at least this long (LlamaCppClient defaults to 120 s, too short for
# a 200K prefill plus 8192 decode tokens).
DEFAULT_TIMEOUT_S: Final = 900.0
SUB_QUESTIONS: Final = 3

_ANSWER_LINE: Final = re.compile(r"ANSWER:\s*\**\s*`?\s*(-?\d[\d,_]*)")
_BARE_INT: Final = re.compile(r"-?\d[\d,_]*")
_TIMEOUT: Final = "timeout"
_NO_ANSWER: Final = "no ANSWER line"


class ItemDriftError(SuiteCError):
    """The regenerated haystack does not match the frozen item's ``prompt_sha256``."""


def _to_int(digits: str) -> int:
    return int(digits.replace(",", "").replace("_", ""))


def extract_int(content: str) -> int | None:
    """Extract the scored integer from a reply (``int-answer-v1``).

    Closed ``<think>`` blocks are stripped first; the last ``ANSWER:`` line
    wins; a reply that is only an integer is accepted; anything else is None.
    """
    text = TextAnswerNormalizer().extract_answer(content, None)
    matches = _ANSWER_LINE.findall(text)
    if matches:
        return _to_int(matches[-1])
    if _BARE_INT.fullmatch(text.strip()):
        return _to_int(text.strip())
    return None


def score_item(answers: Sequence[int | None], expected: Sequence[int]) -> tuple[int, int]:
    """``(passed, total)``: one point per answer equal to its expected value."""
    if len(answers) != len(expected):
        raise ValueError(f"got {len(answers)} answers for {len(expected)} expected values")
    passed = sum(1 for a, e in zip(answers, expected, strict=True) if a is not None and a == e)
    return passed, len(expected)


@dataclass(frozen=True)
class _Outcome:
    """One sub-question's extracted answer, model-failure reason and timing."""

    answer: int | None
    error: str | None
    timing: Mapping[str, Any] | None


async def _ask(
    client: LLMClient, prompt: str, kwargs: Mapping[str, Any], timeout_s: float | None
) -> _Outcome:
    """Ask one sub-question. ConnectionError propagates (infrastructure)."""
    try:
        async with asyncio.timeout(timeout_s):
            content = await client.generate(prompt, **kwargs)
    except TimeoutError:
        return _Outcome(None, _TIMEOUT, None)
    timing = getattr(client, "last_timing", None)
    answer = extract_int(content)
    return _Outcome(answer, None if answer is not None else _NO_ANSWER, timing)


def _timing_int(timing: Mapping[str, Any] | None, field: str) -> int | None:
    value = timing.get(f"{field}_tokens") if timing else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _to_result(
    item: SuiteCItem,
    chains: Sequence[Chain],
    expected: Sequence[int],
    outcomes: Sequence[_Outcome],
    duration_s: float,
    *,
    max_tokens: int,
    timeout_s: float | None,
) -> HardItemResult:
    """The single place mapping a suite C run onto the E1 ``HardItemResult``."""
    passed, total = score_item([o.answer for o in outcomes], expected)
    meta: dict[str, str | int | float | bool | None] = {
        "tier_tokens": tier_tokens(item.tier),
        "n_modules": item.n_modules,
        "generator_version": item.generator_version,
        "extract_version": EXTRACT_VERSION,
        "prompt_sha256": item.prompt_sha256,
        "max_tokens": max_tokens,
        "timeout_s": timeout_s,
    }
    summary: list[str] = []
    for k, (chain, exp, outcome) in enumerate(zip(chains, expected, outcomes, strict=True), 1):
        ans, err, timing = outcome.answer, outcome.error, outcome.timing
        q = f"q{k}_"
        meta[q + "expected"] = exp
        meta[q + "answer"] = ans
        meta[q + "correct"] = ans is not None and ans == exp
        meta[q + "decoy_hit"] = ans is not None and ans in chain.decoy_answers
        meta[q + "hops"] = len(chain.hops)
        meta[q + "depths"] = ",".join(f"{hop.depth:.3f}" for hop in chain.hops)
        meta[q + "decoy_kind"] = chain.decoy_kind
        for field in ("prompt", "cached"):
            meta[f"{q}{field}_tokens"] = _timing_int(timing, field)
        meta[q + "error"] = err
        if err is not None:
            summary.append(f"q{k}: {err}")
    return HardItemResult(
        suite=SUITE_ID,
        key=(str(item.haystack_seed), item.tier),
        score=passed / total,
        passed=passed,
        total=total,
        duration_s=duration_s,
        error="; ".join(summary) if summary else None,
        meta=meta,
    )


async def run_item(
    client: LLMClient,
    item: SuiteCItem,
    *,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    gen_kwargs: Mapping[str, Any] | None = None,
    timeout_s: float | None = DEFAULT_TIMEOUT_S,
) -> HardItemResult:
    """Ask the item's three sub-questions sequentially and score them.

    ``gen_kwargs`` are merged under ``max_tokens`` and prompt caching, which
    always win. ``timeout_s`` caps each sub-question (None: no cap).

    Raises:
        ItemDriftError: the regenerated haystack differs from the frozen item.
        OracleError: the haystack failed execution verification.
        ConnectionError: the server is unreachable (no record).
    """
    h = generate_haystack(item.haystack_seed, item.n_modules)
    actual = haystack_sha256(h)
    if actual != item.prompt_sha256:
        raise ItemDriftError(
            f"seed {item.haystack_seed}, tier {item.tier}: regenerated {actual} "
            f"!= frozen {item.prompt_sha256} (generator {item.generator_version})"
        )
    verified = verify_haystack(h)
    kwargs: dict[str, Any] = dict(gen_kwargs or {})
    kwargs.update(max_tokens=max_tokens, cache_prompt=True)
    start = time.monotonic()
    # Sequential on purpose: question k+1 reuses the prompt cache of question k.
    outcomes = [
        await _ask(client, build_prompt(h, k), kwargs, timeout_s) for k in range(SUB_QUESTIONS)
    ]
    duration_s = time.monotonic() - start
    return _to_result(
        item,
        h.chains,
        verified.answers,
        outcomes,
        duration_s,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
