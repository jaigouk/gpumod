"""Suite B: synthetic multi-file agent tasks in a network-less sandbox (gpumod-evnw).

Each item is a small repository written from scratch plus an issue; an agent
loop drives the model through ``bash``/``read``/``edit``/``write`` inside
bwrap, and the item score is the fraction of hidden tests passing on the
final workspace. ``FAMILIES`` is built from an explicit tuple; a new family is
one new module plus one entry here (duplicate ids raise at import).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gpumod.benchmarks.hard.suite_b.agent import (
    GRADER_VERSION,
    ChatTurn,
    LlamaServerToolClient,
    ToolCall,
    ToolChatClient,
    run_item,
)
from gpumod.benchmarks.hard.suite_b.b1_cross_module import B1CrossModule
from gpumod.benchmarks.hard.suite_b.b2_feature_flag import B2FeatureFlag
from gpumod.benchmarks.hard.suite_b.b3_visible_failure import B3VisibleFailure
from gpumod.benchmarks.hard.suite_b.b4_api_migration import B4ApiMigration
from gpumod.benchmarks.hard.suite_b.sandbox import BwrapSandbox, SandboxUnavailable
from gpumod.benchmarks.hard.suite_b.task import (
    SUITE_B_VERSION,
    BTaskFamily,
    SuiteBTask,
    build_family_tasks,
    build_registry,
    task_sha256,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

FAMILIES: Mapping[str, BTaskFamily] = build_registry(
    (B1CrossModule(), B2FeatureFlag(), B3VisibleFailure(), B4ApiMigration())
)

__all__ = [
    "FAMILIES",
    "GRADER_VERSION",
    "SUITE_B_VERSION",
    "BTaskFamily",
    "BwrapSandbox",
    "ChatTurn",
    "LlamaServerToolClient",
    "SandboxUnavailable",
    "SuiteBTask",
    "ToolCall",
    "ToolChatClient",
    "build_family_tasks",
    "run_item",
    "task_sha256",
]
