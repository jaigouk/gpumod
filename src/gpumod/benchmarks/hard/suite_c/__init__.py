"""Suite C: seeded code-graph haystack with execution-verified answers (gpumod-1p96).

:mod:`.generator` builds a deterministic synthetic Python package with three
planted 2-3 hop chains and a same-name decoy per chain, and renders it as
prompt text. :mod:`.oracle` obtains the ground truth by importing the
generated package in a subprocess and refuses any haystack whose executed
answer disagrees with the generator model or equals a decoy answer.
"""

from __future__ import annotations

from gpumod.benchmarks.hard.suite_c.generator import (
    DEPTH_BANDS,
    GENERATOR_VERSION,
    MIN_MODULES,
    Chain,
    DecoyKind,
    GenerationError,
    Haystack,
    Hop,
    HopRole,
    ModuleSource,
    SuiteCError,
    TransformKind,
    apply_transform,
    build_prompt,
    generate_haystack,
    haystack_sha256,
    question_text,
    render_haystack,
)
from gpumod.benchmarks.hard.suite_c.oracle import (
    ORACLE_TIMEOUT_S,
    OracleError,
    VerifiedHaystack,
    execute_chains,
    verify_haystack,
)

__all__ = [
    "DEPTH_BANDS",
    "GENERATOR_VERSION",
    "MIN_MODULES",
    "ORACLE_TIMEOUT_S",
    "Chain",
    "DecoyKind",
    "GenerationError",
    "Haystack",
    "Hop",
    "HopRole",
    "ModuleSource",
    "OracleError",
    "SuiteCError",
    "TransformKind",
    "VerifiedHaystack",
    "apply_transform",
    "build_prompt",
    "execute_chains",
    "generate_haystack",
    "haystack_sha256",
    "question_text",
    "render_haystack",
    "verify_haystack",
]
