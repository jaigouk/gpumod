"""The ``multifile-v1`` answer-extraction rule for suite A (gpumod-qui4).

Multi-file families (H3, H5) ask the model to return every changed module as
one path line followed by one code fence. This rule maps that answer to a
``{relative_path: source}`` dict restricted to the item's ``allowed_paths``.

It has its own grader version and is deliberately NOT registered in
``coding.grading.RULES``: the single-file ``fence-*`` rules and their corpus
stay untouched. Apply it to the normalizer output, never to the raw artifact
wrapper (unwrap with ``split_artifact_response`` first).

Rule:

1. Fences are line-based: an opening line matches ``^\\s*```[\\w+-]*\\s*$``,
   the close is the next line matching ``^\\s*```\\s*$``. An unclosed final
   fence runs to the end of the text.
2. Path label, first match wins: (a) the last non-blank line before the
   opening fence (and after the previous fence's close), stripped of markdown
   decoration, that is exactly a relative path ending in ``.py``; (b) else the
   block's first line is a comment ``# <path>`` or ``# file: <path>``.
3. Normalise to posix, strip a leading ``./``; reject absolute paths, ``..``
   components, backslashes and anything outside ``allowed_paths``.
4. The same path twice: the LAST block wins, ``duplicates += 1``.
5. Fences without a path are ignored and counted in ``unlabelled``.
6. Blocks are dedented, trailing whitespace stripped, one final newline. No
   ``ast.parse`` filtering: a broken file only costs the tests importing it.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass

GRADER_VERSION = "multifile-v1"

_OPEN = re.compile(r"^\s*```[\w+-]*\s*$")
_CLOSE = re.compile(r"^\s*```\s*$")
_PATH = re.compile(r"^[^\s`*]+\.py$")
_LABEL = re.compile(r"^(?:file|path)\s*:\s*", re.IGNORECASE)
_COMMENT = re.compile(r"^\s*#\s*(?:file\s*:\s*)?(\S+\.py)\s*$", re.IGNORECASE)
_WRAPPERS = "*_`"


@dataclass(frozen=True)
class MultiFileExtraction:
    """The files a multi-file answer provides, with provenance counters."""

    files: dict[str, str]  # normalised path -> source, allowed paths only
    rejected: tuple[str, ...]  # labelled paths outside allowed_paths / unsafe
    unlabelled: int  # fences with no path
    duplicates: int  # same path seen again (last wins)
    fence_count: int
    grader_version: str = GRADER_VERSION


def _strip_decoration(line: str) -> str:
    """Strip markdown decoration around a candidate path line."""
    s = line.strip()
    while True:
        before = s
        s = s.lstrip("#").strip()
        s = s.removesuffix(":").strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in _WRAPPERS:
            s = s[1:-1].strip()
        s = _LABEL.sub("", s, count=1).strip()
        if s == before:
            return s


def _path_from_line(line: str) -> str | None:
    candidate = _strip_decoration(line)
    return candidate if _PATH.match(candidate) else None


def _path_from_comment(body: list[str]) -> str | None:
    if not body:
        return None
    match = _COMMENT.match(body[0])
    return match.group(1) if match else None


def _normalise(path: str, allowed: frozenset[str]) -> str | None:
    """The safe, allowed form of ``path``, or ``None`` when it must be rejected."""
    if "\\" in path or path.startswith("/"):
        return None
    norm = path.removeprefix("./")
    if ".." in norm.split("/"):
        return None
    return norm if norm in allowed else None


def _clean(body: list[str]) -> str:
    return textwrap.dedent("\n".join(body)).rstrip() + "\n"


def _blocks(text: str) -> list[tuple[str | None, list[str]]]:
    """``(path_line_label, body_lines)`` per fence, in order."""
    lines = text.splitlines()
    blocks: list[tuple[str | None, list[str]]] = []
    pending: str | None = None  # last non-blank line since the previous close
    i = 0
    while i < len(lines):
        line = lines[i]
        if not _OPEN.match(line):
            if line.strip():
                pending = line
            i += 1
            continue
        body: list[str] = []
        i += 1
        while i < len(lines) and not _CLOSE.match(lines[i]):
            body.append(lines[i])
            i += 1
        i += 1  # skip the close (or run past the end)
        blocks.append((_path_from_line(pending) if pending is not None else None, body))
        pending = None
    return blocks


def extract_files(text: str, allowed_paths: frozenset[str]) -> MultiFileExtraction:
    """Apply multifile-v1 to ``text`` (see the module docstring)."""
    files: dict[str, str] = {}
    rejected: list[str] = []
    unlabelled = 0
    duplicates = 0
    blocks = _blocks(text)
    for label, body in blocks:
        path = label if label is not None else _path_from_comment(body)
        if path is None:
            unlabelled += 1
            continue
        norm = _normalise(path, allowed_paths)
        if norm is None:
            rejected.append(path)
            continue
        if norm in files:
            duplicates += 1
            del files[norm]  # last wins; keep insertion order = final position
        files[norm] = _clean(body)
    return MultiFileExtraction(
        files=files,
        rejected=tuple(rejected),
        unlabelled=unlabelled,
        duplicates=duplicates,
        fence_count=len(blocks),
    )
