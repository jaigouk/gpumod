"""Suite B task model, validation and registry (gpumod-evnw)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from gpumod.benchmarks.hard.suite_b.task import (
    SuiteBTask,
    apply_patch,
    build_family_tasks,
    build_registry,
    task_id_for,
    task_sha256,
    variant_rng,
)
from tests.unit.benchmarks.hard.suite_b.fakes import FIXED, tiny_task

if TYPE_CHECKING:
    import random


@dataclass
class _Toy:
    family_id: str = "B9"
    leak: bool = False
    files: int = 2

    def make_task(self, variant: int, rng: random.Random, *, seed: int) -> SuiteBTask:
        base = tiny_task()
        issue = base.issue + f" (variant {variant}, k={rng.randint(0, 10**9)})"
        if self.leak:
            issue += " see test_small"
        return base.model_copy(
            update={
                "variant": variant,
                "seed": seed,
                "task_id": task_id_for(self.family_id, variant),
                "issue": issue,
                "allowed_paths": ("calc/__init__.py", "calc/ops.py"),
            }
        )

    def reference_patch(self, task: SuiteBTask) -> dict[str, str]:
        patch = {"calc/ops.py": FIXED, "calc/__init__.py": "from .ops import add\n"}
        return dict(list(patch.items())[: self.files])

    def noop_patch(self, task: SuiteBTask) -> dict[str, str]:
        return {}


def test_task_id_format() -> None:
    assert task_id_for("B2", 7) == "B2-v007"


def test_variant_rng_is_deterministic() -> None:
    a = variant_rng("B1", 3, 0).random()
    assert a == variant_rng("B1", 3, 0).random()
    assert a != variant_rng("B1", 4, 0).random()


def test_build_family_tasks_validates_and_is_unique() -> None:
    tasks = build_family_tasks(_Toy(), seed=0, count=3)
    assert [t.task_id for t in tasks] == ["B9-v000", "B9-v001", "B9-v002"]
    assert len({task_sha256(t) for t in tasks}) == 3


def test_build_refuses_leaked_test_names() -> None:
    with pytest.raises(ValueError, match="leaks"):
        build_family_tasks(_Toy(leak=True), seed=0, count=1)


def test_build_refuses_reference_outside_two_to_four_files() -> None:
    with pytest.raises(ValueError, match="files"):
        build_family_tasks(_Toy(files=1), seed=0, count=1)


def test_task_rejects_unsorted_allowed_paths_and_bad_task_id() -> None:
    with pytest.raises(ValidationError):
        tiny_task().model_validate({**tiny_task().model_dump(), "allowed_paths": ("b.py", "a.py")})
    with pytest.raises(ValidationError):
        tiny_task().model_validate({**tiny_task().model_dump(), "task_id": "B9-v001"})


def test_apply_patch_overlays_files() -> None:
    assert apply_patch({"a": "1", "b": "2"}, {"b": "3", "c": "4"}) == {
        "a": "1",
        "b": "3",
        "c": "4",
    }


def test_registry_refuses_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        build_registry([_Toy(), _Toy()])
