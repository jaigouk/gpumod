"""Suite A: designed task families with seeded variants and hidden tests (gpumod-qui4).

``FAMILIES`` is built from an explicit tuple of family instances; a new family
is one new module plus one import and one tuple entry here (duplicate ids raise
at import).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_a.family import (
    SUITE_A_VERSION,
    SuiteAItem,
    TaskFamily,
    build_items,
    build_registry,
    item_sha256,
)
from gpumod.benchmarks.hard.suite_a.h1_async import H1Async
from gpumod.benchmarks.hard.suite_a.h2_parsing import H2Parsing
from gpumod.benchmarks.hard.suite_a.h3_concurrency import H3Concurrency
from gpumod.benchmarks.hard.suite_a.h4_spec_edges import H4SpecEdges
from gpumod.benchmarks.hard.suite_a.h5_refactor import H5Refactor
from gpumod.benchmarks.hard.suite_a.run import (
    SUITE_A_GRADER_VERSION,
    grade_response,
    paired_key_for,
    run_item,
    selftest,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

FAMILIES: Mapping[str, TaskFamily] = build_registry(
    (H1Async(), H2Parsing(), H3Concurrency(), H4SpecEdges(), H5Refactor())
)

__all__ = [
    "FAMILIES",
    "SUITE_A_GRADER_VERSION",
    "SUITE_A_VERSION",
    "SuiteAItem",
    "TaskFamily",
    "build_items",
    "grade_response",
    "item_sha256",
    "paired_key_for",
    "run_item",
    "selftest",
]
