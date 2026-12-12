"""Tiny in-test suite A family and fakes (gpumod-qui4 tests only)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from gpumod.benchmarks.hard.suite_a.family import (
    SUITE_A_VERSION,
    AnswerFormat,
    SuiteAItem,
    declared_test_names,
    format_instruction,
)
from gpumod.benchmarks.hard.suite_a.sandbox import SandboxResult

if TYPE_CHECKING:
    import random
    from collections.abc import Mapping, Sequence

_TESTS = """from solution import shift


def test_zero():
    assert shift(0) == {k}


def test_one():
    assert shift(1) == {k} + 1


def test_neg():
    assert shift(-1) == {k} - 1


def test_big():
    assert shift(100) == {k} + 100


def test_type():
    assert isinstance(shift(2), int)


def test_twice():
    assert shift(shift(0)) == 2 * {k}
"""


@dataclass
class FakeFamily:
    """Single-file toy family: ``shift(x) == x + k`` with a seeded ``k``."""

    family_id: str = "H5"
    answer_format: AnswerFormat = "single"
    broken_reference: bool = False
    extra_test: bool = False
    test_count: int = 6
    mismatch_names: bool = False
    constant_k: bool = False

    def make_item(self, variant: int, rng: random.Random, *, seed: int) -> SuiteAItem:
        k = 7 if self.constant_k else rng.randint(1, 10_000)
        tests = _TESTS.format(k=k)
        bodies = tests.split("\n\n\n")
        tests = "\n\n\n".join(bodies[: 1 + self.test_count]) + "\n"
        for i in range(self.test_count - 6):
            tests += f"\n\ndef test_extra_{i}():\n    assert shift(0) == {k}\n"
        names = declared_test_names(tests)
        if self.mismatch_names:
            names = (*names[:-1], "test_not_there")
        prompt = (
            f"Write `shift(x)` returning x + {k}.\n\nExample:\n\n    shift(1) == {k + 1}\n\n"
            + format_instruction("single", ("solution.py",))
        )
        return SuiteAItem(
            family_id=self.family_id,
            variant=variant,
            seed=seed,
            suite_version=SUITE_A_VERSION,
            answer_format="single",
            prompt=prompt,
            test_code=tests,
            test_names=names,
            allowed_paths=("solution.py",),
            params={"k": k},
        )

    def reference_solution(self, item: SuiteAItem) -> dict[str, str]:
        k = int(item.params["k"])
        if self.broken_reference and item.variant == 1:
            k += 1
        return {"solution.py": f"def shift(x):\n    return x + {k}\n"}

    def stub_solution(self, item: SuiteAItem) -> dict[str, str]:
        return {"solution.py": "def shift(x):\n    raise NotImplementedError\n"}


@dataclass
class FakeSandbox:
    """``HiddenTestRunner`` fake: passes the first ``n_pass`` declared names."""

    n_pass: int | None = None  # None -> all pass
    error: str | None = None
    calls: list[dict[str, str]] = field(default_factory=list)
    thread_ids: list[int] = field(default_factory=list)

    def run(
        self, files: Mapping[str, str], test_code: str, test_names: Sequence[str]
    ) -> SandboxResult:
        self.calls.append(dict(files))
        self.thread_ids.append(threading.get_ident())
        names = tuple(test_names)
        n = len(names) if self.n_pass is None else self.n_pass
        return SandboxResult(
            passed=names[:n],
            failed=names[n:],
            tests_total=len(names),
            error=self.error,
            duration_s=0.01,
            per_test_timeout=True,
        )


@dataclass
class FakeClient:
    """``LLMClient`` fake with the LlamaCppClient side-channel attributes."""

    content: str = ""
    reasoning: str = ""
    raises: BaseException | None = None
    timing: dict[str, Any] | None = None
    prompts: list[str] = field(default_factory=list)
    kwargs: list[dict[str, Any]] = field(default_factory=list)
    last_reasoning_content: str = ""
    last_timing: dict[str, Any] | None = None

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        if self.raises is not None:
            raise self.raises
        self.last_reasoning_content = self.reasoning
        self.last_timing = self.timing
        return self.content
