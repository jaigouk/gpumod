"""The four suite B agent tools, confined to one workspace (gpumod-evnw).

``read``, ``write`` and ``edit`` run in-process; every path is resolved and
refused when it is absolute, contains ``..`` or escapes the workspace through
a symlink. ``write`` and ``edit`` also refuse the protected basenames of
``suite_a.sandbox`` (``conftest.py``, ``test_*.py``, ``*.pth``, ...), which
would change how the hidden tests are collected. ``read`` may open visible
test files. ``bash`` runs inside the network-less sandbox.

Tool errors are returned to the model as text; they never raise out of
:meth:`ToolBox.dispatch`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Final

from gpumod.benchmarks.hard.suite_a.sandbox import check_file_key
from gpumod.benchmarks.hard.suite_b.sandbox import OUTPUT_LIMIT, truncate_output

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gpumod.benchmarks.hard.suite_b.sandbox import BashRunner

BASH_TIMEOUT_S: Final = 30.0
READ_DEFAULT_LIMIT: Final = 2000  # lines
TOOL_NAMES: Final = ("bash", "read", "edit", "write")


def _fn(name: str, description: str, props: Mapping[str, Any], required: list[str]) -> Any:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": dict(props), "required": required},
        },
    }


_STR: Final = {"type": "string"}
TOOL_SCHEMAS: Final[tuple[dict[str, Any], ...]] = (
    _fn(
        "bash",
        "Run a shell command in the repository root (no network, 30 s limit). "
        "Returns combined stdout/stderr and the exit code.",
        {"command": {**_STR, "description": "The command, run with bash -c."}},
        ["command"],
    ),
    _fn(
        "read",
        "Read a text file. Paths are relative to the repository root.",
        {
            "path": _STR,
            "offset": {"type": "integer", "description": "First line to return (1-based)."},
            "limit": {"type": "integer", "description": "Maximum number of lines."},
        },
        ["path"],
    ),
    _fn(
        "edit",
        "Replace one exact occurrence of `old` with `new` in a file. "
        "`old` must match exactly once.",
        {"path": _STR, "old": _STR, "new": _STR},
        ["path", "old", "new"],
    ),
    _fn(
        "write",
        "Create or overwrite a file with the given content. Test files and "
        "conftest.py cannot be written.",
        {"path": _STR, "content": _STR},
        ["path", "content"],
    ),
)

# name -> {argument: (type, required)}
_ARGS: Final[dict[str, dict[str, tuple[type, bool]]]] = {
    "bash": {"command": (str, True)},
    "read": {"path": (str, True), "offset": (int, False), "limit": (int, False)},
    "edit": {"path": (str, True), "old": (str, True), "new": (str, True)},
    "write": {"path": (str, True), "content": (str, True)},
}


class ToolError(Exception):
    """A refused or failed tool call; its message is returned to the model."""


class Workspace:
    """A directory the tools may touch, and the path rules that confine them."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def resolve(self, path: str, *, write: bool = False) -> Path:
        """The absolute in-workspace path for ``path``, or :class:`ToolError`."""
        if not path:
            raise ToolError("empty path")
        if path.startswith("/") or "\\" in path:
            raise ToolError(
                f"absolute path refused: {path!r}; use a path relative to the repository root"
            )
        if ".." in PurePosixPath(path).parts:
            raise ToolError(f"path with '..' refused: {path!r}")
        if write:
            try:
                check_file_key(path)
            except ValueError:
                raise ToolError(f"protected file name refused: {path!r}") from None
        target = (self.root / path).resolve()
        if not target.is_relative_to(self.root):
            raise ToolError(f"path escapes the repository: {path!r}")
        return target


@dataclass(frozen=True)
class ToolResult:
    """What one tool call returns to the model."""

    text: str
    is_error: bool = False
    malformed: bool = False  # unknown tool, unparseable or ill-typed arguments


class ToolBox:
    """``bash``/``read``/``edit``/``write`` over one :class:`Workspace`."""

    def __init__(
        self, workspace: Workspace, runner: BashRunner, *, bash_timeout_s: float = BASH_TIMEOUT_S
    ) -> None:
        self.workspace = workspace
        self.runner = runner
        self.bash_timeout_s = bash_timeout_s

    def bash(self, command: str) -> str:
        result = self.runner.exec_bash(self.workspace.root, command, timeout_s=self.bash_timeout_s)
        text = truncate_output(result.output)
        if result.timed_out:
            return f"{text}\n[command timed out after {self.bash_timeout_s:g} s]"
        return f"{text}\n[exit code: {result.exit_code}]"

    def read(self, path: str, offset: int = 1, limit: int = READ_DEFAULT_LIMIT) -> str:
        target = self.workspace.resolve(path)
        if target.is_dir():
            raise ToolError(f"{path!r} is a directory; use bash `ls` to list it")
        if not target.is_file():
            raise ToolError(f"no such file: {path!r}")
        try:
            lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        except UnicodeDecodeError:
            raise ToolError(f"{path!r} is not a UTF-8 text file") from None
        first = max(offset, 1) - 1
        page = lines[first : first + max(limit, 1)]
        text = "".join(page)
        rest = len(lines) - first - len(page)
        if rest > 0:
            text += f"\n[... {rest} more lines; continue with offset={first + len(page) + 1}]"
        return truncate_output(text, limit=OUTPUT_LIMIT)

    def write(self, path: str, content: str) -> str:
        target = self.workspace.resolve(path, write=True)
        if target.is_dir():
            raise ToolError(f"{path!r} is a directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content.encode())} bytes to {path}"

    def edit(self, path: str, old: str, new: str) -> str:
        target = self.workspace.resolve(path, write=True)
        if not target.is_file():
            raise ToolError(f"no such file: {path!r}")
        if not old:
            raise ToolError("`old` must not be empty")
        text = target.read_text(encoding="utf-8")
        count = text.count(old)
        if count == 0:
            raise ToolError(f"`old` text not found in {path}")
        if count > 1:
            raise ToolError(
                f"`old` text matches {count} times in {path}; add context so it matches once"
            )
        target.write_text(text.replace(old, new, 1), encoding="utf-8")
        return f"edited {path}"

    def dispatch(self, name: str, arguments: str) -> ToolResult:
        """Run one tool call; every failure becomes a :class:`ToolResult`."""
        kwargs = _parse_call(name, arguments)
        if isinstance(kwargs, str):
            return ToolResult(f"error: {kwargs}", is_error=True, malformed=True)
        try:
            text = getattr(self, name)(**kwargs)
        except ToolError as exc:
            return ToolResult(f"error: {exc}", True)
        except OSError as exc:
            return ToolResult(f"error: {exc.__class__.__name__}: {exc.strerror or exc}", True)
        return ToolResult(str(text))


def _parse_call(name: str, arguments: str) -> dict[str, Any] | str:
    """The keyword arguments of one call, or the reason it is malformed."""
    spec = _ARGS.get(name)
    if spec is None:
        return f"unknown tool {name!r}; use one of {TOOL_NAMES}"
    try:
        args = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError as exc:
        return f"arguments are not valid JSON: {exc}"
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    problem = _check_args(spec, args)
    if problem is not None:
        return f"{name}: {problem}"
    return {k: args[k] for k in spec if k in args}


def _check_args(spec: Mapping[str, tuple[type, bool]], args: Mapping[str, Any]) -> str | None:
    for key, (kind, required) in spec.items():
        if key not in args:
            if required:
                return f"missing argument {key!r}"
            continue
        value = args[key]
        if not isinstance(value, kind) or isinstance(value, bool):
            return f"argument {key!r} must be {kind.__name__}"
    return None
