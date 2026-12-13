"""Suite B task model, family interface and seeded task generation (gpumod-evnw).

A task is a small synthetic repository plus an issue. Every family is written
from scratch as a seeded generator (FINDINGS Q2: nothing derived from trace
content). A family draws all randomness from the ``random.Random`` it is
handed (:func:`variant_rng`), so a task set is a pure function of
``(SUITE_B_VERSION, family_id, variant, seed)``.

Hidden tests are plain top-level ``def test_*`` functions, so the declared
names are the exact score denominator (same rule as suite A).
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gpumod.benchmarks.hard.suite_a.family import declared_test_names

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

SUITE_B_VERSION = 1  # bump when variants rotate
# Provisional: n comes from the pilot (n_paired_ni) at the GO re-groom.
DEFAULT_VARIANTS = 20
MIN_TESTS = 6
MAX_TESTS = 12
MIN_FILES = 2  # files a reference patch changes (FINDINGS Q2: 2-4)
MAX_FILES = 4

ParamValue = str | bool | int | float

__all__ = [
    "DEFAULT_VARIANTS",
    "MAX_FILES",
    "MAX_TESTS",
    "MIN_FILES",
    "MIN_TESTS",
    "SUITE_B_VERSION",
    "BTaskFamily",
    "ParamValue",
    "SuiteBTask",
    "apply_patch",
    "build_family_tasks",
    "build_registry",
    "declared_test_names",
    "new_task",
    "task_id_for",
    "task_sha256",
    "variant_rng",
]


def task_id_for(family_id: str, variant: int) -> str:
    """The ONLY place a suite B paired key element is built: ``B<n>-v<NNN>``."""
    return f"{family_id}-v{variant:03d}"


class SuiteBTask(BaseModel):
    """One seeded repository + issue, with the hidden tests that score it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    family_id: str = Field(pattern=r"^B[1-9]$")
    variant: int = Field(ge=0)
    seed: int
    suite_version: int
    task_id: str
    repo_files: dict[str, str]  # path -> source, the starting workspace
    issue: str  # spec plus one usage example; never hidden test names
    hidden_tests: str  # pytest module copied in only after the agent loop
    test_names: tuple[str, ...]  # declared denominator
    allowed_paths: tuple[str, ...]  # sorted; the files the reference patch may change
    params: dict[str, ParamValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> SuiteBTask:
        if self.task_id != task_id_for(self.family_id, self.variant):
            raise ValueError(
                f"task_id {self.task_id!r} != {task_id_for(self.family_id, self.variant)!r}"
            )
        if list(self.allowed_paths) != sorted(set(self.allowed_paths)):
            raise ValueError(f"allowed_paths must be sorted and unique: {self.allowed_paths}")
        return self


def new_task(  # noqa: PLR0913 - identity is positional, the content keyword-only
    family_id: str,
    variant: int,
    seed: int,
    *,
    repo_files: Mapping[str, str],
    issue: str,
    hidden_tests: str,
    allowed_paths: Iterable[str],
    params: Mapping[str, ParamValue],
) -> SuiteBTask:
    """Build a task, deriving ``task_id``, ``suite_version`` and ``test_names``."""
    return SuiteBTask(
        family_id=family_id,
        variant=variant,
        seed=seed,
        suite_version=SUITE_B_VERSION,
        task_id=task_id_for(family_id, variant),
        repo_files=dict(repo_files),
        issue=issue,
        hidden_tests=hidden_tests,
        test_names=declared_test_names(hidden_tests),
        allowed_paths=tuple(sorted(set(allowed_paths))),
        params=dict(params),
    )


class BTaskFamily(Protocol):
    """What the registry, ``run_item`` and ``selftest`` need from a family."""

    @property
    def family_id(self) -> str: ...

    def make_task(self, variant: int, rng: random.Random, *, seed: int) -> SuiteBTask: ...

    def reference_patch(self, task: SuiteBTask) -> dict[str, str]: ...  # path -> new source

    def noop_patch(self, task: SuiteBTask) -> dict[str, str]: ...


def variant_rng(family_id: str, variant: int, seed: int) -> random.Random:
    """The only randomness source a family may use for one variant."""
    key = f"B{SUITE_B_VERSION}|{family_id}|{variant}|{seed}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))  # noqa: S311


def _canonical(data: Mapping[str, object]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def task_sha256(task: SuiteBTask) -> str:
    """Content hash of one task (``sha256:<hex>``)."""
    return (
        "sha256:" + hashlib.sha256(_canonical(task.model_dump(mode="json")).encode()).hexdigest()
    )


def apply_patch(repo_files: Mapping[str, str], patch: Mapping[str, str]) -> dict[str, str]:
    """``repo_files`` overlaid with ``patch`` (whole-file replacements)."""
    return {**repo_files, **patch}


def _validate(family: BTaskFamily, task: SuiteBTask, variant: int, seed: int) -> None:
    fid = family.family_id
    where = f"{fid} v{variant}"
    if (task.family_id, task.variant, task.seed) != (fid, variant, seed):
        raise ValueError(f"{where}: task identity mismatch")
    if task.suite_version != SUITE_B_VERSION:
        raise ValueError(f"{where}: suite_version {task.suite_version}")
    declared = declared_test_names(task.hidden_tests)
    if task.test_names != declared:
        raise ValueError(f"{where}: test_names {task.test_names} != declared {declared}")
    if not MIN_TESTS <= len(declared) <= MAX_TESTS:
        raise ValueError(f"{where}: {len(declared)} hidden tests, need {MIN_TESTS}..{MAX_TESTS}")
    leaked = [n for n in declared if n in task.issue]
    if leaked:
        raise ValueError(f"{where}: issue leaks hidden test names {leaked}")
    patch = family.reference_patch(task)
    if not MIN_FILES <= len(patch) <= MAX_FILES:
        raise ValueError(f"{where}: reference changes {len(patch)} files, need 2..4")
    outside = sorted(set(patch) - set(task.allowed_paths))
    if outside:
        raise ValueError(f"{where}: reference changes paths outside allowed_paths: {outside}")


def build_family_tasks(
    family: BTaskFamily, *, seed: int, count: int = DEFAULT_VARIANTS
) -> tuple[SuiteBTask, ...]:
    """Generate and validate ``count`` variants of ``family`` for ``seed``."""
    tasks: list[SuiteBTask] = []
    seen: dict[str, int] = {}
    for variant in range(count):
        task = family.make_task(variant, variant_rng(family.family_id, variant, seed), seed=seed)
        _validate(family, task, variant, seed)
        content = _canonical(task.model_dump(mode="json", exclude={"variant", "task_id"}))
        if content in seen:
            raise ValueError(f"{family.family_id}: variants {seen[content]} and {variant} collide")
        seen[content] = variant
        tasks.append(task)
    return tuple(tasks)


def build_registry(families: Iterable[BTaskFamily]) -> dict[str, BTaskFamily]:
    """``family_id -> family``; duplicate ids raise ``ValueError``."""
    registry: dict[str, BTaskFamily] = {}
    for family in families:
        if family.family_id in registry:
            raise ValueError(f"duplicate suite B family id {family.family_id!r}")
        registry[family.family_id] = family
    return registry
