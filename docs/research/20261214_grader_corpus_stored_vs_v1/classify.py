"""Classify the grader-corpus rows whose stored grade differs from the fence-v1 regrade.

gpumod-6csp. Run from the repo root::

    uv run python docs/research/20261214_grader_corpus_stored_vs_v1/classify.py

Prints one JSON line per differing artifact, in corpus (artifact) order::

    {"artifact", "bench", "stored", "v1", "v2", "class", "basis"}

Static and deterministic: it reads the corpus, the stored result JSONs, the
artifacts and git commit dates, and never executes model code. The run-time
extraction is rebuilt from the artifact with the rule that was live when the
bench ran (see ``_runtime_code``); FINDINGS.md records the re-validation that
confirmed this reconstruction reproduces every stored ``tests_passed/total``.

Classes, first match wins:

- ``other``: a stored L5 pass graded by the pre-gpumod-pdtn 2-test L5, regraded
  against today's 5-test composition L5 (a different task, not a grader change).
- ``nondeterminism``: the fence-v1 code carries an annotation that raises at
  definition time on Python <= 3.13 and is deferred on 3.14 (PEP 649), so the
  same code passes or fails depending on the validator's interpreter.
- ``grader-fix``: the run-time extraction differs from the fence-v1 extraction
  (normaliser gpumod-hs69.33, longest-parsing fence gpumod-a7v7, dedent
  gpumod-9ial).
- ``timeout`` / ``partial-credit``: by the stored validation (none occur).
- ``other``: anything left (none occur).
"""

from __future__ import annotations

import ast
import builtins
import json
import subprocess
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

from gpumod.benchmarks.coding.code_extraction import split_artifact_response
from gpumod.benchmarks.coding.grader_corpus import (
    MANIFEST_DEFAULT,
    _ctx_of,
    _stored_passed,
    git_env,
    repo_root,
)
from gpumod.benchmarks.coding.grading import RULES, normalizer_for, required_names
from gpumod.benchmarks.coding.levels import get_level
from gpumod.benchmarks.normalizers import _strip_think_blocks

# Grader / test changes between the old benches and fence-v1 (git short shas).
FIX_9IAL = "9a26722"  # extract_code: unwrap artifact wrapper + dedent fences
FIX_PDTN = "370bb1e"  # L5 rewritten: 2-test "multi-file" -> 5-test composition
FIX_HS6933 = "5f66d17"  # normaliser: unfenced Python content beats reasoning+content
FIX_A7V7 = "3a3f774"  # extraction: longest ast-parsing python fence


def _commit_time(root: Path, sha: str) -> datetime:
    out = subprocess.run(
        ["git", "show", "-s", "--format=%cI", sha],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        env=git_env(),
    )
    return datetime.fromisoformat(out.stdout.strip())


def _result(root: Path, bench: str, model_id: str) -> dict[str, Any]:
    path = root / "docs" / "benchmarks" / bench / f"result_{model_id}.json"
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _bench_start(result: dict[str, Any]) -> datetime:
    """Earliest level timestamp of the arm's run (when its grader was live)."""
    stamps = [
        lv["timestamp"]
        for it in result.get("iterations", [])
        for lv in it.get("levels", [])
        if lv.get("timestamp")
    ]
    return datetime.fromisoformat(min(stamps))


def _stored_validation(result: dict[str, Any], iteration: int, level: int) -> dict[str, Any]:
    for it in result.get("iterations", []):
        if it.get("iteration") != iteration:
            continue
        for lv in it.get("levels", []):
            if lv.get("level") == level:
                validation: dict[str, Any] = lv.get("validation", {})
                return validation
    return {}


def _pre_hs6933_source(content: str, reasoning: str) -> str:
    """The coding normaliser before gpumod-hs69.33: content only when it is fenced."""
    content_final = _strip_think_blocks(content)
    if "```" in content_final:
        return content_final
    if reasoning:
        return reasoning + "\n\n" + content_final
    return content_final


def _first_fence(source: str, *, dedent: bool) -> str:
    """The first-fence extractor; ``dedent`` is the gpumod-9ial change."""
    if not source:
        return ""

    def _norm(code: str) -> str:
        return textwrap.dedent(code).strip() if dedent else code.strip()

    if "```python" in source:
        return _norm(source.split("```python")[1].split("```")[0])
    if "```" in source:
        block = source.split("```")[1]
        lines = (textwrap.dedent(block) if dedent else block).strip().split("\n")
        if lines and not lines[0].startswith(("def ", "class ", "import ", "from ")):
            lines = lines[1:]
        return "\n".join(lines).strip()
    return source.strip()


def _runtime_code(source: str, start: datetime, t_9ial: datetime) -> str:
    """The code the run-time grader extracted (first fence, dedent after 9ial)."""
    return _first_fence(source, dedent=start >= t_9ial)


def _annotation_nodes(tree: ast.Module) -> list[ast.expr]:
    """Annotations evaluated at definition time before Python 3.14."""
    nodes: list[ast.expr] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
            nodes.extend(a.annotation for a in every if a is not None and a.annotation)
            if node.returns is not None:
                nodes.append(node.returns)
    bodies = [tree.body] + [n.body for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    nodes.extend(s.annotation for body in bodies for s in body if isinstance(s, ast.AnnAssign))
    return nodes


def _bound_names(tree: ast.Module) -> set[str]:
    bound = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".")[0])
    return bound


def annotation_hazard(code: str) -> str | None:
    """Why ``code`` would raise at def time on Python <= 3.13, or ``None``.

    Two shapes, both deferred (so harmless) under Python 3.14's lazy
    annotations: an annotation naming an unbound name, and ``Callable[[X]]``
    (a bare list slice, which ``typing`` rejects).
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    has_future = any(
        isinstance(s, ast.ImportFrom)
        and s.module == "__future__"
        and any(a.name == "annotations" for a in s.names)
        for s in tree.body
    )
    if has_future:
        return None
    bound = _bound_names(tree)
    for ann in _annotation_nodes(tree):
        for node in ast.walk(ann):
            if (
                isinstance(node, ast.Subscript)
                and ast.unparse(node.value).endswith("Callable")
                and isinstance(node.slice, ast.List)
            ):
                return f"annotation {ast.unparse(node)} (typing rejects a bare list)"
            if isinstance(node, ast.Name) and node.id not in bound:
                return f"annotation names unbound {node.id!r}"
    return None


def _test_count(test_code: str) -> int:
    tree = ast.parse(test_code)
    return sum(
        1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    )


def _fix_label(rt_source: str, v1_source: str, v1_rule: str) -> str:
    if rt_source != v1_source:
        return f"gpumod-hs69.33 normaliser ({FIX_HS6933}): unfenced Python content now graded"
    if v1_rule == "longest_parsing":
        return f"gpumod-a7v7 longest parsing fence ({FIX_A7V7}) replaced first-fence-wins"
    return f"gpumod-9ial dedent ({FIX_9IAL})"


def classify_row(
    root: Path, row: dict[str, Any], stored: bool, times: dict[str, datetime]
) -> tuple[str, str]:
    """Return ``(class, basis)`` for one differing corpus row."""
    ctx = _ctx_of(row["artifact"])
    assert ctx is not None
    result = _result(root, ctx.bench, ctx.model_id)
    start = _bench_start(result)
    val = _stored_validation(result, ctx.iteration, ctx.level)
    kn = f"{val.get('tests_passed')}/{val.get('tests_total')}"
    level = get_level(ctx.level)
    reasoning, content = split_artifact_response((root / row["artifact"]).read_text())
    v1_source = normalizer_for(ctx.model_id).extract_answer(content, reasoning or None)
    v1 = RULES["fence-v1"](v1_source, required_names(level.test_code))
    rt_source = _pre_hs6933_source(content, reasoning)
    rt_code = _runtime_code(rt_source, start, times[FIX_9IAL])
    v1_passed = row["previous"]["passed"]
    where = f"v1 {v1.rule}@{v1.fence_index} of {v1.fence_count} fences"

    n_now = _test_count(level.test_code)
    if (
        stored
        and not v1_passed
        and ctx.level == 5
        and start < times[FIX_PDTN]
        and val.get("tests_total") != n_now
    ):
        return (
            "other",
            f"stored {kn} on the pre-gpumod-pdtn L5 ({FIX_PDTN}); today's L5 is a "
            f"different {n_now}-test composition task; {where}",
        )
    hazard = annotation_hazard(v1.code)
    if hazard is not None:
        return (
            "nondeterminism",
            f"stored {kn}; {where}; {hazard}: raises at def time on Python <=3.13, "
            "deferred on 3.14 (PEP 649)",
        )
    if rt_code != v1.code:
        return "grader-fix", f"stored {kn}; {_fix_label(rt_source, v1_source, v1.rule)}; {where}"
    error = str(val.get("error") or "")
    if "Timeout" in error:
        return "timeout", f"stored {kn}; {error}"
    total = val.get("tests_total") or 0
    if 0 < (val.get("tests_passed") or 0) < total:
        return "partial-credit", f"stored {kn}; same code as run time"
    return "other", f"stored {kn}; same extracted code as run time; {where}"


def main() -> int:
    root = repo_root()
    times = {sha: _commit_time(root, sha) for sha in (FIX_9IAL, FIX_PDTN)}
    lines = (root / MANIFEST_DEFAULT).read_text().splitlines()
    rows = sorted(
        (json.loads(line) for line in lines if line.strip()), key=lambda r: r["artifact"]
    )
    for row in rows:
        ctx = _ctx_of(row["artifact"])
        if ctx is None:
            continue
        stored = _stored_passed(root, ctx)
        if stored is None or stored == row["previous"]["passed"]:
            continue
        klass, basis = classify_row(root, row, stored, times)
        out = {
            "artifact": row["artifact"],
            "bench": ctx.bench,
            "stored": stored,
            "v1": row["previous"]["passed"],
            "v2": row["expected_passed"],
            "class": klass,
            "basis": basis,
        }
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
