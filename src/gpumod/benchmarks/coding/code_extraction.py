"""Code extraction from model responses (gpumod-9ial).

Two fixes vs the script-embedded predecessor in scripts/run_qwen36_benchmark.py:

1. Unwrap the legacy artifact wrapper. When the benchmark runner stores level
   artifacts, it wraps reasoning + content as
       <reasoning_content>{thinking-trace}</reasoning_content>\\n\\n<content>{final}</content>
   so post-hoc debugging can see both fields. But re-extraction from this
   wrapper picks up the FIRST fence — which is in reasoning (a draft) instead
   of in content (the polished final code that was actually validated). The
   extractor now unwraps and uses the <content> portion. Validation path is
   unaffected because it passes the raw response/extract_source (not wrapped).

2. Dedent the extracted code block. Gemma 4 (and other chat-template-driven
   models) frequently emit ```python fences inside numbered list items at
   column 4+. Without dedent, the extracted code has every line indented at
   column 4 and top-level imports/classes raise IndentationError.

Pure function, no I/O. Safe to use everywhere the script previously called
`_extract_code`.
"""

from __future__ import annotations

import ast
import builtins
import textwrap
import warnings
from dataclasses import dataclass
from typing import Literal

_REASONING_OPEN = "<reasoning_content>"
_CONTENT_OPEN = "<content>"
_CONTENT_CLOSE = "</content>"


def _unwrap_artifact_response(response: str) -> str:
    """If response is the legacy <reasoning_content>...<content> wrapper,
    return just the <content> portion. Otherwise return response unchanged.
    """
    if not response.startswith(_REASONING_OPEN):
        return response
    idx = response.find(_CONTENT_OPEN)
    if idx < 0:
        return response
    inner = response[idx + len(_CONTENT_OPEN) :]
    close = inner.rfind(_CONTENT_CLOSE)
    if close >= 0:
        inner = inner[:close]
    return inner


_REASONING_CLOSE_SEP = "\n</reasoning_content>\n\n<content>\n"


def split_artifact_response(text: str) -> tuple[str, str]:
    """Invert the runner's artifact wrapper into ``(reasoning, content)``.

    The coding runner stores a level response as::

        <reasoning_content>\n{reasoning}\n</reasoning_content>\n\n<content>\n{content}\n</content>

    when the model produced reasoning, else the raw content. Returns
    ``("", text)`` for an unwrapped response. A missing ``</content>`` close
    (truncated file) keeps everything after ``<content>\n`` as the content
    (gpumod-hs69.34).
    """
    head = _REASONING_OPEN + "\n"
    if not text.startswith(head):
        return "", text
    sep = text.find(_REASONING_CLOSE_SEP, len(head))
    if sep < 0:
        return "", text
    reasoning = text[len(head) : sep]
    content = text[sep + len(_REASONING_CLOSE_SEP) :].removesuffix("\n" + _CONTENT_CLOSE)
    return reasoning, content


def _parses(code: str) -> bool:
    """Return whether ``code`` is ``ast.parse``-able, never raising.

    Parser-limit errors on pathological model output (``RecursionError``,
    ``MemoryError`` from the parser stack) count as "does not parse", and
    ``SyntaxWarning`` (e.g. invalid escapes) is silenced so grading does not
    write to stderr (gpumod-haez).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return False
    return True


def _longest_parsing_fence(text: str) -> tuple[str, int] | None:
    """Return the longest ``ast.parse``-able ```python block with its fence index.

    Only applies when ``text`` has more than one ```python fence. Each block
    is dedented and stripped before parsing; empty blocks are skipped, and a
    block that hits a parser limit (``RecursionError``/``MemoryError``) counts
    as not parsing (see ``_parses``). Ties keep the earliest block. The index
    is 0-based among the ```python fences. Returns ``None`` for zero or one
    fence, or when no non-empty block parses, so the caller falls back to the
    first-fence rule unchanged (gpumod-a7v7, gpumod-haez).
    """
    parts = text.split("```python")
    if len(parts) <= 2:
        return None
    best: tuple[str, int] | None = None
    for index, part in enumerate(parts[1:]):
        code = textwrap.dedent(part.split("```")[0]).strip()
        if not code or not _parses(code):
            continue
        if best is None or len(code) > len(best[0]):
            best = (code, index)
    return best


@dataclass(frozen=True)
class Extraction:
    """Extraction result with fence provenance (gpumod-n40t.3, rule fence-v1).

    ``rule`` is which fallback tier produced ``code``; ``fence_index`` is the
    0-based index among `````python`` fences (``None`` when the code did not
    come from a python fence); ``fence_count`` is the number of `````python``
    fences seen in the (unwrapped) response.
    """

    code: str
    rule: Literal[
        "longest_parsing",
        "first_python",
        "first_bare",
        "unfenced",
        "empty",
        "final_self_contained",
    ]
    fence_index: int | None
    fence_count: int


def extract_with_provenance(response: str) -> Extraction:
    """The fence-v1 extraction rule, with the fence it graded recorded.

    Byte-identical to ``extract_code`` on the code (the two share one
    implementation); the provenance fields are additive.
    """
    if not response:
        return Extraction(code="", rule="empty", fence_index=None, fence_count=0)

    response = _unwrap_artifact_response(response)
    py_count = response.count("```python")

    longest = _longest_parsing_fence(response)
    if longest is not None:
        code, index = longest
        return Extraction(
            code=code, rule="longest_parsing", fence_index=index, fence_count=py_count
        )

    if py_count >= 1:
        parts = response.split("```python")
        code_part = parts[1].split("```")[0]
        return Extraction(
            code=textwrap.dedent(code_part).strip(),
            rule="first_python",
            fence_index=0,
            fence_count=py_count,
        )

    if "```" in response:
        parts = response.split("```")
        if len(parts) > 1:
            code_part = parts[1]
            # Dedent first while indentation is intact across all lines.
            # `code_part.strip()` before dedent would erase the leading
            # whitespace on line 1 and break dedent's common-prefix search.
            dedented = textwrap.dedent(code_part)
            lines = dedented.strip().split("\n")
            if lines and not lines[0].startswith(("def ", "class ", "import ", "from ")):
                lines = lines[1:]
            return Extraction(
                code="\n".join(lines).strip(),
                rule="first_bare",
                fence_index=None,
                fence_count=py_count,
            )

    return Extraction(
        code=response.strip(), rule="unfenced", fence_index=None, fence_count=py_count
    )


def _v2_fences(text: str) -> list[tuple[int, str]]:
    """The (index, dedented code) pairs of every ```python fence, v1's split."""
    parts = text.split("```python")
    return [
        (index, textwrap.dedent(part.split("```")[0]).strip())
        for index, part in enumerate(parts[1:])
    ]


def _top_level_defines(tree: ast.Module, names: frozenset[str]) -> bool:
    """Whether every name in ``names`` is defined at module top level.

    Top level means function/class defs and simple ``Assign`` targets in the
    module body (the v2 rule's definition, gpumod-n40t.4).
    """
    defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    return names <= defined


def _binding_set(tree: ast.AST) -> set[str]:
    """The prototype's scope-ignoring binding set over the WHOLE tree.

    Union of def/class names, ``Name`` with Store/Del ctx, ``arg`` names,
    import aliases (first dotted component, or the ``asname``),
    ``ExceptHandler.name``, plus ``builtins`` and ``__name__``/``__file__``.
    No scope analysis: a name bound inside any function still counts as
    bound (accepted imprecision — it matches the prototype gpumod-n40t.4's
    flip numbers come from).
    """
    bound: set[str] = set(dir(builtins)) | {"__name__", "__file__"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound


def _self_contained(tree: ast.Module) -> bool:
    """Every ``Name`` Load id in the tree is in the binding set."""
    bound = _binding_set(tree)
    return all(
        node.id in bound
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    )


def extract_v2_with_provenance(response: str, required_names: frozenset[str]) -> Extraction:
    """The fence-v2 rule: the LAST self-contained answer fence.

    With fewer than two ```python fences (after the v1 unwrap/normalise) the
    v1 result is returned unchanged. Otherwise a candidate fence is one that
    is non-empty, ``ast.parse``-s, defines every ``required_names`` name at
    top level, and is self-contained under the scope-ignoring binding set
    (see :func:`_binding_set`). The LAST candidate wins
    (``rule="final_self_contained"``); with no candidate the v1 result is
    returned (its ``rule`` says which v1 branch fired).
    """
    if not response:
        return extract_with_provenance(response)
    unwrapped = _unwrap_artifact_response(response)
    if unwrapped.count("```python") < 2:
        return extract_with_provenance(response)
    candidates: list[tuple[int, str]] = []
    for index, code in _v2_fences(unwrapped):
        if not code or not _parses(code):
            continue
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        if required_names and not _top_level_defines(tree, required_names):
            continue
        if not _self_contained(tree):
            continue
        candidates.append((index, code))
    if not candidates:
        return extract_with_provenance(response)
    index, code = candidates[-1]
    return Extraction(
        code=code,
        rule="final_self_contained",
        fence_index=index,
        fence_count=unwrapped.count("```python"),
    )


def extract_code(response: str) -> str:
    """Extract Python code from a model response.

    Handles three response shapes (in order):

    1. Legacy artifact wrapper ``<reasoning_content>...</reasoning_content>``
       ``<content>...</content>`` — unwrap to ``<content>`` first so re-extraction
       does not pick up a draft from reasoning.
    2. Fenced ``\\`\\`\\`python ... \\`\\`\\``` — with more than one python
       block, the longest block that ``ast.parse``-s (gpumod-a7v7); otherwise
       (one block, or none parses) the first python block.
    3. Bare fenced ``\\`\\`\\` ... \\`\\`\\``` — extract the block; drop a non-Python
       header line if present.
    4. Unfenced — return the stripped response.

    Always applies ``textwrap.dedent`` to the extracted code so fences emitted
    inside indented contexts (e.g. numbered list items in a chat template)
    parse at column 0.

    Byte-identical to ``extract_with_provenance(...).code`` — the two share one
    implementation (gpumod-n40t.3); the provenance function is the real one.
    """
    return extract_with_provenance(response).code
