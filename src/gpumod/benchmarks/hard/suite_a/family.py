"""Suite A item model, family interface and seeded item generation (gpumod-qui4, Design 1).

A family (H1-H5) is one module implementing :class:`TaskFamily`; it draws all
randomness from the ``random.Random`` it is handed (:func:`variant_rng`), so an
item set is a pure function of ``(SUITE_A_VERSION, family_id, variant, seed)``
and is identical across processes and ``PYTHONHASHSEED`` values.

Hidden tests are plain top-level ``def test_*`` functions (no parametrize, no
classes), so the declared names are the exact score denominator.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

SUITE_A_VERSION = 1  # bump when variants rotate (FINDINGS Q1)
DEFAULT_VARIANTS = 24  # 20-30 per family (FINDINGS Q1)
MIN_TESTS = 6
MAX_TESTS = 12
SINGLE_FILE = "solution.py"

AnswerFormat = Literal["single", "multifile"]
# float is allowed so families can carry e.g. a timeout knob (H1).
ParamValue = str | bool | int | float


class SuiteAItem(BaseModel):
    """One seeded task variant: prompt, hidden tests and what is needed to re-render it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    family_id: str = Field(pattern=r"^H[1-5]$")
    variant: int = Field(ge=0)
    seed: int
    suite_version: int
    answer_format: AnswerFormat
    prompt: str
    test_code: str  # hidden pytest module, plain top-level test functions
    test_names: tuple[str, ...]  # declared denominator
    base_files: dict[str, str] = Field(default_factory=dict)  # multifile: package in the prompt
    allowed_paths: tuple[str, ...]  # sorted; single -> ("solution.py",)
    params: dict[str, ParamValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent(self) -> SuiteAItem:
        if self.answer_format == "single" and self.allowed_paths != (SINGLE_FILE,):
            raise ValueError(f"single-file items allow only {SINGLE_FILE!r}: {self.allowed_paths}")
        if list(self.allowed_paths) != sorted(set(self.allowed_paths)):
            raise ValueError(f"allowed_paths must be sorted and unique: {self.allowed_paths}")
        return self


class TaskFamily(Protocol):
    """What the registry, ``run_item`` and ``selftest`` need from a family."""

    @property
    def family_id(self) -> str: ...

    @property
    def answer_format(self) -> AnswerFormat: ...

    def make_item(self, variant: int, rng: random.Random, *, seed: int) -> SuiteAItem: ...

    def reference_solution(self, item: SuiteAItem) -> dict[str, str]: ...  # path -> source

    def stub_solution(self, item: SuiteAItem) -> dict[str, str]: ...


def variant_rng(family_id: str, variant: int, seed: int) -> random.Random:
    """The only randomness source a family may use for one variant."""
    key = f"{SUITE_A_VERSION}|{family_id}|{variant}|{seed}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))  # noqa: S311


def _canonical(data: Mapping[str, object]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def item_sha256(item: SuiteAItem) -> str:
    """Content hash of one item (``sha256:<hex>``)."""
    digest = hashlib.sha256(_canonical(item.model_dump(mode="json")).encode()).hexdigest()
    return "sha256:" + digest


def declared_test_names(test_code: str) -> tuple[str, ...]:
    """Top-level ``def test_*`` names of a hidden test module, in source order."""
    tree = ast.parse(test_code)
    return tuple(
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    )


def render_files(answer_format: AnswerFormat, files: Mapping[str, str]) -> str:
    """Canonical answer text for ``files`` in ``answer_format``.

    single: one ```python fence holding ``solution.py``. multifile: per path
    (sorted), one path line then one ```python fence. Families also use this
    to show a base package inline in the prompt.
    """

    def fence(source: str) -> str:
        return "```python\n" + source.rstrip() + "\n```\n"

    if answer_format == "single":
        return fence(files[SINGLE_FILE])
    return "\n".join(f"{path}\n{fence(files[path])}" for path in sorted(files))


def format_instruction(answer_format: AnswerFormat, allowed_paths: Sequence[str]) -> str:
    """The answer-format instruction every suite A prompt ends with."""
    if answer_format == "single":
        return (
            "Answer format: reply with exactly one ```python code block containing the "
            "complete `solution.py` module. Do not include tests."
        )
    paths = ", ".join(f"`{p}`" for p in allowed_paths)
    return (
        "Answer format: for every file you change, write one line holding only its "
        "relative path, followed by one ```python code block with the complete new "
        "content of that file. Files you do not return keep their current content. "
        f"Allowed paths: {paths}. Do not return test files."
    )


def _validate(family: TaskFamily, item: SuiteAItem, variant: int, seed: int) -> None:
    fid = family.family_id
    if (item.family_id, item.variant, item.seed) != (fid, variant, seed):
        raise ValueError(f"{fid} v{variant}: item identity mismatch")
    if item.suite_version != SUITE_A_VERSION:
        raise ValueError(f"{fid} v{variant}: suite_version {item.suite_version}")
    if item.answer_format != family.answer_format:
        raise ValueError(f"{fid} v{variant}: answer_format {item.answer_format!r}")
    declared = declared_test_names(item.test_code)
    if item.test_names != declared:
        raise ValueError(f"{fid} v{variant}: test_names {item.test_names} != declared {declared}")
    if not MIN_TESTS <= len(declared) <= MAX_TESTS:
        raise ValueError(f"{fid} v{variant}: {len(declared)} hidden tests, need 6..12")
    leaked = [n for n in declared if n in item.prompt]
    if leaked:
        raise ValueError(f"{fid} v{variant}: prompt leaks hidden test names {leaked}")


def build_family_items(
    family: TaskFamily, *, seed: int, count: int = DEFAULT_VARIANTS
) -> tuple[SuiteAItem, ...]:
    """Generate and validate ``count`` variants of ``family`` for ``seed``."""
    items: list[SuiteAItem] = []
    seen: dict[str, int] = {}
    for variant in range(count):
        item = family.make_item(variant, variant_rng(family.family_id, variant, seed), seed=seed)
        _validate(family, item, variant, seed)
        content = _canonical(item.model_dump(mode="json", exclude={"variant"}))
        if content in seen:
            raise ValueError(f"{family.family_id}: variants {seen[content]} and {variant} collide")
        seen[content] = variant
        items.append(item)
    return tuple(items)


def build_registry(families: Iterable[TaskFamily]) -> dict[str, TaskFamily]:
    """``family_id -> family``; duplicate ids raise ``ValueError``."""
    registry: dict[str, TaskFamily] = {}
    for family in families:
        if family.family_id in registry:
            raise ValueError(f"duplicate suite A family id {family.family_id!r}")
        registry[family.family_id] = family
    return registry


def resolve_family(family_id: str, families: Mapping[str, TaskFamily] | None) -> TaskFamily:
    """Look ``family_id`` up in ``families`` (default: the package registry)."""
    if families is None:
        from gpumod.benchmarks.hard.suite_a import FAMILIES  # avoid an import cycle

        families = FAMILIES
    try:
        return families[family_id]
    except KeyError:
        raise ValueError(f"unknown suite A family {family_id!r}") from None


def build_items(
    family_id: str,
    *,
    seed: int,
    count: int = DEFAULT_VARIANTS,
    families: Mapping[str, TaskFamily] | None = None,
) -> tuple[SuiteAItem, ...]:
    """Generate the default item set of a registered family."""
    return build_family_items(resolve_family(family_id, families), seed=seed, count=count)
