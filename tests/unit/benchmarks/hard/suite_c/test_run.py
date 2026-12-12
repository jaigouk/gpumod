"""Tests for suite C run_item, integer extraction and scoring (gpumod-zuxw.6, E3b)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from gpumod.benchmarks.hard.results import HardItemResult
from gpumod.benchmarks.hard.suite_c import run as run_mod
from gpumod.benchmarks.hard.suite_c import selftest
from gpumod.benchmarks.hard.suite_c.generator import (
    GENERATOR_VERSION,
    build_prompt,
    generate_haystack,
    haystack_sha256,
    render_haystack,
)
from gpumod.benchmarks.hard.suite_c.run import (
    DEFAULT_MAX_TOKENS,
    EXTRACT_VERSION,
    ItemDriftError,
    extract_int,
    run_item,
    score_item,
)
from gpumod.benchmarks.hard.suite_c.sizing import TIERS, SuiteCItem

_REPO_ROOT = Path(__file__).resolve().parents[5]
_PROBE_DIR = _REPO_ROOT / "docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/smoke"
_PROBE_FILES = (_PROBE_DIR / "needle.py", _PROBE_DIR / "recall.py")
_SUITE_C_DIR = _REPO_ROOT / "src/gpumod/benchmarks/hard/suite_c"

_SEED = 4
_N = 24


def _item(seed: int = _SEED, n: int = _N, tier: str = "64k") -> SuiteCItem:
    h = generate_haystack(seed, n)
    return SuiteCItem(
        haystack_seed=seed,
        tier=tier,
        n_modules=n,
        generator_version=GENERATOR_VERSION,
        prompt_sha256=haystack_sha256(h),
        sized_tokens=len(build_prompt(h, 0)) // 4,
        counter="test",
    )


def _expected(item: SuiteCItem) -> list[int]:
    return [c.expected for c in generate_haystack(item.haystack_seed, item.n_modules).chains]


def _decoys(item: SuiteCItem) -> list[int]:
    return [
        c.decoy_answers[0] for c in generate_haystack(item.haystack_seed, item.n_modules).chains
    ]


class _ScriptedClient:
    """Replies with one scripted item per call; an exception item is raised."""

    def __init__(self, replies: list[str | BaseException], timing: bool = False) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.kwargs: list[dict[str, Any]] = []
        self.timing = timing
        self.last_timing: dict[str, Any] | None = None

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        n = len(self.prompts)
        self.last_timing = (
            {"prompt_tokens": 1000 * n, "cached_tokens": 10 * n} if self.timing else None
        )
        reply = self.replies[n - 1]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _answers(values: list[int]) -> list[str | BaseException]:
    return [f"Reasoning...\nANSWER: {v}" for v in values]


# --- extraction ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("so it is\nANSWER: 42", 42),
        ("ANSWER: -17", -17),
        ("**ANSWER:** 42", 42),
        ("ANSWER: `42`", 42),
        ("ANSWER: 1,234", 1234),
        ("ANSWER: 1_000", 1000),
        ("ANSWER: 1\nwait, no\nANSWER: 2", 2),
        ("<think>ANSWER: 5</think>", None),
        ("<think>ANSWER: 5</think>\nANSWER: 6", 6),
    ],
)
def test_extract_int_reads_last_answer_line(content: str, expected: int | None) -> None:
    assert extract_int(content) == expected


@pytest.mark.parametrize(("content", "expected"), [("42", 42), ("  -3\n", -3), ("1,024", 1024)])
def test_extract_int_bare_integer_fallback(content: str, expected: int) -> None:
    assert extract_int(content) == expected


@pytest.mark.parametrize("content", ["", "the answer is forty-two", "42 or 43", "ANSWER: none"])
def test_extract_int_returns_none_without_answer(content: str) -> None:
    assert extract_int(content) is None


def test_extract_version_is_pinned() -> None:
    assert EXTRACT_VERSION == "int-answer-v1"


# --- scoring ---------------------------------------------------------------------


@pytest.mark.parametrize("n_correct", [0, 1, 2, 3])
def test_score_item_partial_credit(n_correct: int) -> None:
    expected = [10, 20, 30]
    answers: list[int | None] = [v if i < n_correct else None for i, v in enumerate(expected)]
    assert score_item(answers, expected) == (n_correct, 3)


def test_score_item_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="3"):
        score_item([1, 2], [1, 2, 3])


# --- run_item ----------------------------------------------------------------------


async def test_run_item_oracle_client_scores_one() -> None:
    item = _item()
    result = await run_item(_ScriptedClient(_answers(_expected(item))), item)
    assert (result.passed, result.total, result.score, result.error) == (3, 3, 1.0, None)
    assert all(result.meta[f"q{k}_correct"] is True for k in (1, 2, 3))


async def test_run_item_decoy_client_scores_zero_and_flags_decoy_hit() -> None:
    item = _item()
    result = await run_item(_ScriptedClient(_answers(_decoys(item))), item)
    assert (result.passed, result.score, result.error) == (0, 0.0, None)
    for k in (1, 2, 3):
        assert result.meta[f"q{k}_decoy_hit"] is True
        assert result.meta[f"q{k}_correct"] is False


@pytest.mark.parametrize(("n_correct", "score"), [(1, 1 / 3), (2, 2 / 3)])
async def test_run_item_mixed_client_scores_one_third_and_two_thirds(
    n_correct: int, score: float
) -> None:
    item = _item()
    values = [
        e if i < n_correct else d
        for i, (e, d) in enumerate(zip(_expected(item), _decoys(item), strict=True))
    ]
    result = await run_item(_ScriptedClient(_answers(values)), item)
    assert result.passed == n_correct
    assert result.score == pytest.approx(score)


async def test_run_item_sends_cache_prompt_and_max_tokens_and_merges_gen_kwargs() -> None:
    item = _item()
    client = _ScriptedClient(_answers(_expected(item)) * 2)
    await run_item(client, item)
    for kw in client.kwargs:
        assert kw == {"max_tokens": DEFAULT_MAX_TOKENS, "cache_prompt": True}
    assert DEFAULT_MAX_TOKENS == 8192
    client2 = _ScriptedClient(_answers(_expected(item)))
    await run_item(client2, item, max_tokens=99, gen_kwargs={"temperature": 0.6, "max_tokens": 5})
    for kw in client2.kwargs:
        assert kw == {"temperature": 0.6, "max_tokens": 99, "cache_prompt": True}


async def test_run_item_prompts_share_haystack_prefix_in_order() -> None:
    item = _item()
    client = _ScriptedClient(_answers(_expected(item)))
    await run_item(client, item)
    h = generate_haystack(item.haystack_seed, item.n_modules)
    prefix = render_haystack(h)
    assert client.prompts == [build_prompt(h, k) for k in range(3)]
    assert all(p.startswith(prefix) for p in client.prompts)
    assert [f"Question {k} of 3" in p for k, p in enumerate(client.prompts, 1)] == [True] * 3


async def test_run_item_returns_hard_item_result_keyed_by_seed_and_tier() -> None:
    item = _item(seed=9, tier="128k")
    result = await run_item(_ScriptedClient(_answers(_expected(item))), item)
    assert isinstance(result, HardItemResult)
    assert result.suite == "C"
    assert result.key == ("9", "128k")
    assert result.total == 3
    assert result.score == result.passed / result.total
    assert result.duration_s is not None
    assert result.duration_s >= 0
    for value in result.meta.values():
        assert value is None or isinstance(value, (str, int, float, bool))
    meta = result.meta
    assert meta["tier_tokens"] == TIERS["128k"]
    assert meta["n_modules"] == item.n_modules
    assert meta["generator_version"] == GENERATOR_VERSION
    assert meta["extract_version"] == EXTRACT_VERSION
    assert meta["prompt_sha256"] == item.prompt_sha256
    h = generate_haystack(item.haystack_seed, item.n_modules)
    for k, chain in enumerate(h.chains, 1):
        assert meta[f"q{k}_expected"] == chain.expected
        assert meta[f"q{k}_answer"] == chain.expected
        assert meta[f"q{k}_hops"] == len(chain.hops)
        assert meta[f"q{k}_decoy_kind"] == chain.decoy_kind
        assert meta[f"q{k}_depths"] == ",".join(f"{hop.depth:.3f}" for hop in chain.hops)
        assert meta[f"q{k}_error"] is None


async def test_run_item_timeout_is_model_failure_with_error_set() -> None:
    item = _item()
    exp = _expected(item)
    replies: list[str | BaseException] = [
        f"ANSWER: {exp[0]}",
        TimeoutError("slow"),
        f"ANSWER: {exp[2]}",
    ]
    client = _ScriptedClient(replies, timing=True)
    result = await run_item(client, item)
    assert (result.passed, result.total) == (2, 3)
    assert result.error == "q2: timeout"
    assert result.meta["q2_error"] == "timeout"
    assert result.meta["q2_answer"] is None
    assert result.meta["q2_prompt_tokens"] is None
    assert len(client.prompts) == 3


async def test_run_item_wall_clock_timeout_parameter_is_model_failure() -> None:
    item = _item()

    class _Hangs:
        calls = 0

        async def generate(self, prompt: str, **kwargs: Any) -> str:
            self.calls += 1
            if self.calls == 1:
                import asyncio

                await asyncio.sleep(10)
            return "ANSWER: 0"

    result = await run_item(_Hangs(), item, timeout_s=0.01)
    assert result.meta["q1_error"] == "timeout"
    assert result.meta["timeout_s"] == 0.01
    assert result.error is not None
    assert result.error.startswith("q1: timeout")


async def test_run_item_no_answer_line_sets_error_and_counts_zero_for_that_question() -> None:
    item = _item()
    exp = _expected(item)
    replies: list[str | BaseException] = [f"ANSWER: {exp[0]}", f"ANSWER: {exp[1]}", "dunno"]
    result = await run_item(_ScriptedClient(replies), item)
    assert (result.passed, result.score) == (2, pytest.approx(2 / 3))
    assert result.error == "q3: no ANSWER line"
    assert result.meta["q3_correct"] is False
    assert result.meta["q3_decoy_hit"] is False


async def test_run_item_connection_error_propagates_without_record() -> None:
    item = _item()
    replies: list[str | BaseException] = ["ANSWER: 1", ConnectionError("down"), "ANSWER: 3"]
    with pytest.raises(ConnectionError):
        await run_item(_ScriptedClient(replies), item)


async def test_run_item_refuses_item_drift() -> None:
    item = _item().model_copy(update={"prompt_sha256": "sha256:stale"})
    client = _ScriptedClient([])
    with pytest.raises(ItemDriftError, match="sha256:stale"):
        await run_item(client, item)
    assert client.prompts == []


async def test_run_item_records_prompt_and_cached_tokens_from_last_timing() -> None:
    item = _item()
    result = await run_item(_ScriptedClient(_answers(_expected(item)), timing=True), item)
    for k in (1, 2, 3):
        assert result.meta[f"q{k}_prompt_tokens"] == 1000 * k
        assert result.meta[f"q{k}_cached_tokens"] == 10 * k
    plain = await run_item(_ScriptedClient(_answers(_expected(item))), item)
    assert plain.meta["q1_prompt_tokens"] is None
    assert plain.meta["q1_cached_tokens"] is None


def test_run_item_signature_is_client_item_returning_hard_item_result() -> None:
    import inspect
    import typing

    assert inspect.iscoroutinefunction(run_mod.run_item)
    assert list(inspect.signature(run_mod.run_item).parameters)[:2] == ["client", "item"]
    assert typing.get_type_hints(run_mod.run_item)["return"] is HardItemResult


# --- no probe reuse ------------------------------------------------------------------


def _str_constants(tree: ast.AST) -> set[str]:
    # ast.Constant covers plain strings and the literal pieces of f-strings.
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def test_suite_c_sources_share_no_string_literal_with_needle_or_recall() -> None:
    probe = {
        s
        for path in _PROBE_FILES
        for s in _str_constants(ast.parse(path.read_text(encoding="utf-8")))
        if len(s) >= 12
    }
    assert len(probe) > 10, "probe files must be readable"
    sources = sorted(_SUITE_C_DIR.glob("*.py"))
    assert {p.name for p in sources} >= {"run.py", "sizing.py", "selftest.py"}
    for path in sources:
        shared = probe & _str_constants(ast.parse(path.read_text(encoding="utf-8")))
        assert not shared, f"{path.name} reuses probe literals: {sorted(shared)}"


# --- selftest --------------------------------------------------------------------------


def test_selftest_main_passes_offline_for_64k(capsys: pytest.CaptureFixture[str]) -> None:
    assert selftest.main(["--tiers", "64k", "--seeds", "0"]) == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith("selftest ok")


def test_selftest_main_rejects_unknown_tier(capsys: pytest.CaptureFixture[str]) -> None:
    assert selftest.main(["--tiers", "32k", "--seeds", "0"]) == 1
    assert "32k" in capsys.readouterr().out
