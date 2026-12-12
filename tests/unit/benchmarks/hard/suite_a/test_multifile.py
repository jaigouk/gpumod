"""multifile-v1 answer extraction (gpumod-qui4, Design 3)."""

from __future__ import annotations

from gpumod.benchmarks.coding.grading import RULES
from gpumod.benchmarks.hard.multifile import GRADER_VERSION, extract_files

ALLOWED = frozenset({"pkg/__init__.py", "pkg/core.py", "pkg/util.py"})


def test_extracts_path_line_before_fence() -> None:
    text = "Here is the fix.\n\npkg/core.py\n```python\nX = 1\n```\n"
    ext = extract_files(text, ALLOWED)
    assert ext.files == {"pkg/core.py": "X = 1\n"}
    assert ext.fence_count == 1
    assert ext.unlabelled == 0
    assert ext.rejected == ()


def test_extracts_path_from_first_line_comment() -> None:
    text = "```python\n# pkg/util.py\nY = 2\n```\n\n```python\n# file: pkg/core.py\nX = 1\n```\n"
    ext = extract_files(text, ALLOWED)
    assert ext.files == {
        "pkg/util.py": "# pkg/util.py\nY = 2\n",
        "pkg/core.py": "# file: pkg/core.py\nX = 1\n",
    }


def test_strips_markdown_decoration_from_path_line() -> None:
    text = (
        "### `pkg/core.py`\n```python\nA = 1\n```\n"
        "**File: pkg/util.py**:\n```python\nB = 2\n```\n"
        "Path: ./pkg/__init__.py\n```\nC = 3\n```\n"
    )
    ext = extract_files(text, ALLOWED)
    assert ext.files == {
        "pkg/core.py": "A = 1\n",
        "pkg/util.py": "B = 2\n",
        "pkg/__init__.py": "C = 3\n",
    }


def test_last_block_for_same_path_wins_and_counts_duplicate() -> None:
    text = "pkg/core.py\n```python\nX = 1\n```\npkg/core.py\n```python\nX = 2\n```\n"
    ext = extract_files(text, ALLOWED)
    assert ext.files == {"pkg/core.py": "X = 2\n"}
    assert ext.duplicates == 1


def test_rejects_path_outside_allowed_set() -> None:
    text = "conftest.py\n```python\nimport os\n```\npkg/core.py\n```python\nX = 1\n```\n"
    ext = extract_files(text, ALLOWED)
    assert ext.files == {"pkg/core.py": "X = 1\n"}
    assert ext.rejected == ("conftest.py",)


def test_rejects_absolute_and_parent_traversal_paths() -> None:
    allowed = ALLOWED | {"/pkg/core.py", "../pkg/core.py", "pkg\\core.py"}
    text = (
        "/pkg/core.py\n```python\nA = 1\n```\n"
        "../pkg/core.py\n```python\nB = 2\n```\n"
        "pkg/../pkg/core.py\n```python\nC = 3\n```\n"
    )
    ext = extract_files(text, allowed)
    assert ext.files == {}
    assert ext.rejected == ("/pkg/core.py", "../pkg/core.py", "pkg/../pkg/core.py")


def test_unlabelled_fence_is_ignored_and_counted() -> None:
    text = "Some prose.\n```python\nprint('hi')\n```\npkg/core.py\n```python\nX = 1\n```\n"
    ext = extract_files(text, ALLOWED)
    assert ext.files == {"pkg/core.py": "X = 1\n"}
    assert ext.unlabelled == 1
    assert ext.fence_count == 2


def test_path_line_must_follow_previous_fence_close() -> None:
    # A path line belongs to the next fence only: the second fence has no label.
    text = "pkg/core.py\n```python\nX = 1\n```\n```python\nY = 2\n```\n"
    ext = extract_files(text, ALLOWED)
    assert ext.files == {"pkg/core.py": "X = 1\n"}
    assert ext.unlabelled == 1


def test_unclosed_final_fence_runs_to_end() -> None:
    text = "pkg/core.py\n```python\nX = 1\nY = 2\n"
    ext = extract_files(text, ALLOWED)
    assert ext.files == {"pkg/core.py": "X = 1\nY = 2\n"}
    assert ext.fence_count == 1


def test_dedents_indented_fence() -> None:
    text = (
        "1. pkg/core.py is wrong:\n\n"
        "  pkg/core.py\n  ```python\n  def f():\n      return 1\n  ```\n"
    )
    ext = extract_files(text, ALLOWED)
    assert ext.files == {"pkg/core.py": "def f():\n    return 1\n"}


def test_empty_text_yields_no_files() -> None:
    ext = extract_files("", ALLOWED)
    assert ext.files == {}
    assert ext.fence_count == 0
    assert ext.unlabelled == 0
    assert ext.duplicates == 0
    assert ext.rejected == ()


def test_grader_version_is_multifile_v1_and_not_in_coding_rules() -> None:
    assert GRADER_VERSION == "multifile-v1"
    assert GRADER_VERSION not in RULES
    assert extract_files("", ALLOWED).grader_version == "multifile-v1"
