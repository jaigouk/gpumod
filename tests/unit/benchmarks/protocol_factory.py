"""Test helper: build a valid :class:`BenchProtocol` for tests (gpumod-n40t.1).

``make_protocol(**overrides)`` returns a valid two-arm *final* protocol (one
llamacpp arm, one strata arm, both under the default vram-floor safety policy);
``write_protocol(path, **overrides)`` writes it as YAML. Flat overrides:
``arms`` replaces the arm list (incumbent follows the first arm), and any other
keyword replaces the same-named top-level field — ``stage``, ``name``,
``agentworld``, ``coding``, ``decision`` (pass ``None`` to drop them for a
secondary stage), ... ``coding_iterations`` and ``aw_sample_per_domain`` are
shorthand that patch the default sub-schemas.

``grader_version`` always comes from ``grading.GRADER_VERSION`` — no test or
committed fixture in this ticket hard-codes a grader version.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from pathlib import Path

from gpumod.benchmarks.coding.grading import GRADER_VERSION
from gpumod.benchmarks.protocol import (
    AgentWorldProtocol,
    ArmProtocol,
    BenchProtocol,
    CodingProtocol,
    DecisionSpec,
)

_LLMACPP_ARM = ArmProtocol(id="qwen36-27b", engine="llamacpp", sampler="thinking_coding")
_STRATA_ARM = ArmProtocol(id="qwen4-35b-a3b-strata-bal", engine="strata", sampler="qwen4_thinking")


def make_protocol(**overrides: Any) -> BenchProtocol:
    """A valid two-arm final protocol with the given flat overrides."""
    arms = overrides.pop("arms", None)
    kwargs: dict[str, Any] = {
        "schema_version": 1,
        "name": "factory-final",
        "stage": "final",
        "incumbent": (arms or (_LLMACPP_ARM, _STRATA_ARM))[0].id,
        "arms": arms or (_LLMACPP_ARM, _STRATA_ARM),
        "coding": CodingProtocol(iterations=15, max_tokens=32768),
        "agentworld": AgentWorldProtocol(),
        "decision": DecisionSpec(rule="quality-first-v1"),
        "grader_version": GRADER_VERSION,
    }
    if "coding_iterations" in overrides:
        kwargs["coding"] = kwargs["coding"].model_copy(
            update={"iterations": overrides.pop("coding_iterations")}
        )
    if "aw_sample_per_domain" in overrides:
        kwargs["agentworld"] = kwargs["agentworld"].model_copy(
            update={"sample_per_domain": overrides.pop("aw_sample_per_domain")}
        )
    kwargs.update(overrides)
    return BenchProtocol.model_validate(kwargs)


def write_protocol(path: Path, **overrides: Any) -> Path:
    """Write the factory protocol as YAML at ``path``; returns the path."""
    path.write_text(yaml.safe_dump(make_protocol(**overrides).model_dump(mode="json")))
    return path
