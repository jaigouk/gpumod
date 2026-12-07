"""Tests for code extraction from model responses (gpumod-9ial).

Two pure-correctness fixes:
  Bug 1 — extractor must unwrap the legacy artifact wrapper
          (<reasoning_content>...</reasoning_content>\\n\\n<content>...</content>)
          so re-extraction for artifact debugging matches what was validated.
  Bug 2 — extractor must dedent code blocks wrapped inside indented contexts
          (Gemma 4 emits ```python inside numbered list items at column 4+).
"""

from __future__ import annotations

from gpumod.benchmarks.coding.code_extraction import (
    extract_code,
    extract_v2_with_provenance,
    extract_with_provenance,
)


class TestExtractCodePlainFences:
    """Existing-behavior regression — must keep passing after the fixes."""

    def test_extracts_python_fenced_block(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "Here is the code:\n```python\nclass Foo:\n    pass\n```\nDone."
        assert extract_code(response) == "class Foo:\n    pass"

    def test_extracts_bare_fence_block_with_python_first_line(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "```\nclass Foo:\n    pass\n```"
        assert extract_code(response) == "class Foo:\n    pass"

    def test_returns_stripped_response_when_no_fence(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "   class Foo:\n    pass   "
        assert extract_code(response) == "class Foo:\n    pass"

    def test_returns_empty_string_for_empty_response(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        assert extract_code("") == ""


class TestExtractCodeDedent:
    """Bug 2: extractor must dedent code wrapped in indented contexts."""

    def test_dedents_python_fence_at_column_4(self) -> None:
        """Gemma 4 emits ```python inside numbered list items at column 4."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = (
            "Here is the plan:\n"
            "1. Write the class:\n"
            "    ```python\n"
            "    class JobQueue:\n"
            "        def __init__(self):\n"
            "            self.jobs = []\n"
            "    ```\n"
        )
        # Without dedent: 'class JobQueue:' at column 4 → IndentationError at top level
        # With dedent: 'class JobQueue:' at column 0 → valid Python
        result = extract_code(response)
        assert result == "class JobQueue:\n    def __init__(self):\n        self.jobs = []"

    def test_dedents_bare_fence_at_column_4(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = (
            "  - step 1:\n"
            "    ```\n"
            "    from collections import deque\n"
            "    class X:\n"
            "        pass\n"
            "    ```\n"
        )
        result = extract_code(response)
        assert result == "from collections import deque\nclass X:\n    pass"

    def test_dedent_is_idempotent_on_correctly_formatted_code(self) -> None:
        """Dedent on already-flush code must not change anything."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "```python\nclass X:\n    def m(self):\n        return 1\n```"
        result = extract_code(response)
        assert result == "class X:\n    def m(self):\n        return 1"


class TestExtractCodeUnwrapsArtifactResponse:
    """Bug 1: extractor must unwrap <reasoning_content>...</content> wrapper.

    The benchmark runner stores level artifacts as
        <reasoning_content>{thinking-trace}</reasoning_content>\\n\\n<content>{final-answer}</content>
    so post-hoc debugging can see both fields. But re-extracting code from
    this wrapper picks up the FIRST fence — which is in reasoning (a draft)
    instead of in content (the polished final code that was actually
    validated). The extractor must unwrap and use the <content> portion.
    """

    def test_unwraps_and_prefers_content_block(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        wrapped = (
            "<reasoning_content>\n"
            "Let me draft this:\n"
            "```python\n"
            "class DraftJobQueue:\n"
            "    pass\n"
            "```\n"
            "Actually, let me reconsider the name.\n"
            "</reasoning_content>\n"
            "\n"
            "<content>\n"
            "```python\n"
            "class FinalJobQueue:\n"
            "    pass\n"
            "```\n"
            "</content>"
        )
        # Without unwrap: extracts DraftJobQueue (first ```python in reasoning)
        # With unwrap: extracts FinalJobQueue (from <content>)
        result = extract_code(wrapped)
        assert result == "class FinalJobQueue:\n    pass"
        assert "Draft" not in result, "must not return reasoning-trace draft"

    def test_unwraps_handles_empty_content_block(self) -> None:
        """When <content> is empty, fall through gracefully (return empty)."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        wrapped = "<reasoning_content>\nThinking...\n</reasoning_content>\n\n<content>\n</content>"
        # No code block in content → extract_code returns empty/whitespace
        result = extract_code(wrapped)
        assert result == ""

    def test_no_unwrap_when_response_is_not_wrapped(self) -> None:
        """Plain responses (validation path) must work unchanged."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "```python\nclass Foo:\n    pass\n```"
        assert extract_code(response) == "class Foo:\n    pass"


class TestSplitArtifactResponse:
    """gpumod-hs69.34: invert the runner's artifact wrapper into (reasoning, content)."""

    def test_split_artifact_response_wrapped(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import split_artifact_response

        reasoning = "think\n```python\ndraft = 0\n```"
        content = "def f():\n    return 1"
        wrapped = (
            f"<reasoning_content>\n{reasoning}\n</reasoning_content>\n\n"
            f"<content>\n{content}\n</content>"
        )
        assert split_artifact_response(wrapped) == (reasoning, content)

    def test_split_artifact_response_unwrapped(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import split_artifact_response

        text = "```python\nx = 1\n```"
        assert split_artifact_response(text) == ("", text)

    def test_split_artifact_response_missing_content_close(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import split_artifact_response

        wrapped = "<reasoning_content>\nr\n</reasoning_content>\n\n<content>\nx = 1"
        assert split_artifact_response(wrapped) == ("r", "x = 1")


class TestExtractCodeLongestParsingFence:
    """gpumod-a7v7: with more than one ```python fence, grade the longest one
    that parses instead of the first (a quoted bug snippet before the fix)."""

    def test_multiple_python_fences_prefers_longest_parsing_block(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = (
            "The bug is here:\n"
            "```python\n"
            "if item.priority > best.priority:\n"
            "    best = item\n"
            "queue.remove(best)\n"
            "```\n"
            "Here is the fixed class:\n"
            "```python\n"
            "class JobQueue:\n"
            "    def __init__(self):\n"
            "        self.jobs = []\n"
            "\n"
            "    def push(self, job):\n"
            "        self.jobs.append(job)\n"
            "```\n"
        )
        assert extract_code(response) == (
            "class JobQueue:\n"
            "    def __init__(self):\n"
            "        self.jobs = []\n"
            "\n"
            "    def push(self, job):\n"
            "        self.jobs.append(job)"
        )

    def test_multiple_fences_none_parse_falls_back_to_first(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "```python\ndef broken(:\n```\ntext\n```python\nclass X(\n    pass\n```\n"
        assert extract_code(response) == "def broken(:"

    def test_multiple_fences_skips_longer_block_that_does_not_parse(self) -> None:
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = (
            "```python\nx = 1\n```\n"
            "```python\ndef long_but_broken(:\n    return 1 + 2 + 3 + 4\n```\n"
            "```python\ny = 22\n```\n"
        )
        assert extract_code(response) == "y = 22"

    def test_single_python_fence_unchanged(self) -> None:
        """One fence: today's first-fence behaviour, even when it does not parse."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "Fix:\n```python\ndef broken(:\n    pass\n```\nDone."
        assert extract_code(response) == "def broken(:\n    pass"

    def test_dedent_applies_to_selected_block(self) -> None:
        """Fences inside a numbered list parse only after dedent."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = (
            "1. The buggy line:\n"
            "    ```python\n"
            "    return self.jobs.pop()\n"
            "    ```\n"
            "2. The fix:\n"
            "    ```python\n"
            "    class JobQueue:\n"
            "        def pop(self):\n"
            "            return self.jobs.pop(0)\n"
            "    ```\n"
        )
        assert extract_code(response) == (
            "class JobQueue:\n    def pop(self):\n        return self.jobs.pop(0)"
        )

    def test_recursion_error_block_is_skipped(self) -> None:
        """gpumod-haez: a parser RecursionError must not crash extraction."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        deep = "x" + ".a" * 200000
        response = f"```python\nx = 1\n```\n```python\n{deep}\n```\n"
        assert extract_code(response) == "x = 1"

    def test_memory_error_block_is_skipped(self) -> None:
        """gpumod-haez: a parser-stack MemoryError must not crash extraction."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        deep = "-" * 200000 + "1"
        response = f"```python\nx = 1\n```\n```python\n{deep}\n```\n"
        assert extract_code(response) == "x = 1"

    def test_syntax_warning_not_emitted(self) -> None:
        """gpumod-haez: invalid escapes in a fence must not warn during grading."""
        import warnings

        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = '```python\ns = "\\d+"\nprint(s)\n```\n```python\nx = 1\n```\n'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = extract_code(response)
        assert result == 's = "\\d+"\nprint(s)'
        assert not [w for w in caught if issubclass(w.category, SyntaxWarning)]

    def test_empty_fence_not_chosen(self) -> None:
        """gpumod-haez: an empty fence parses but must not win over the
        first-fence fallback (keeps the broken block's diagnostic text)."""
        from gpumod.benchmarks.coding.code_extraction import extract_code

        response = "```python\ndef broken(:\n```\ntext\n```python\n\n```\n"
        assert extract_code(response) == "def broken(:"


class TestExtractionProvenance:
    """gpumod-n40t.3: extract_with_provenance records the graded fence."""

    def test_provenance_longest_parsing_index(self) -> None:
        # 3 python fences; the unparsable one is skipped, so the third parses
        # and wins -> index 2.
        short = "x = 1\n"
        long = "def a():\n    return 1\n"
        bad = "def (:(\n"
        response = f"a\n```python\n{short}```\nb\n```python\n{bad}```\nc\n```python\n{long}```\n"
        ex = extract_with_provenance(response)
        assert ex.rule == "longest_parsing"
        assert ex.fence_index == 2
        assert ex.fence_count == 3
        assert ex.code == long.strip()

    def test_provenance_single_fence(self) -> None:
        ex = extract_with_provenance("```python\ndef a():\n    pass\n```\n")
        assert ex.rule == "first_python"
        assert ex.fence_index == 0
        assert ex.fence_count == 1

    def test_provenance_bare_fence(self) -> None:
        ex = extract_with_provenance("```\nimport os\n```\n")
        assert ex.rule == "first_bare"
        assert ex.fence_index is None
        assert ex.fence_count == 0

    def test_provenance_unfenced(self) -> None:
        ex = extract_with_provenance("def a():\n    pass\n")
        assert ex.rule == "unfenced"
        assert ex.fence_index is None
        assert ex.fence_count == 0

    def test_provenance_empty(self) -> None:
        ex = extract_with_provenance("")
        assert ex.rule == "empty"
        assert ex.code == ""
        assert ex.fence_index is None
        assert ex.fence_count == 0

    def test_provenance_wrapped_response_counts_content_fences(self) -> None:
        wrapped = (
            "<reasoning_content>\ndraft ```python\nx = 1\n```\n</reasoning_content>\n\n"
            "<content>\n```python\ndef a():\n    pass\n```\n</content>"
        )
        ex = extract_with_provenance(wrapped)
        # Only the content fence counts after the wrapper is unwrapped.
        assert ex.rule == "first_python"
        assert ex.fence_count == 1
        assert ex.fence_index == 0

    def test_extract_code_equals_provenance_code(self) -> None:
        cases = [
            "",
            "def a():\n    pass\n",
            "```python\ndef a():\n    pass\n```\n",
            "```\nimport os\n```\n",
            "```python\nx = 1\n```\ntext\n```python\ndef a():\n    return 1\n```\n",
            "<reasoning_content>\nr\n</reasoning_content>\n\n"
            "<content>\n```python\ny = 2\n```\n</content>",
            "```python\ndef (:(\n```\n",
            "prose only, no code",
        ]
        for case in cases:
            assert extract_code(case) == extract_with_provenance(case).code, case


class TestRuleV2LastSelfContainedFence:
    """gpumod-n40t.4: the fence-v2 rule (last self-contained answer fence)."""

    def test_extract_code_is_v1_unchanged(self) -> None:
        # extract_code stays the v1 rule: with two fences it grades the LONGEST
        # parsing fence, not the last self-contained one.
        response = (
            "```python\nx = 1\n```\n"
            "```python\nimport threading\n\n\nclass JobQueue:\n"
            "    def __init__(self):\n        self._lock = threading.Lock()\n```\n"
        )
        assert extract_code(response) == (
            "import threading\n\n\nclass JobQueue:\n"
            "    def __init__(self):\n        self._lock = threading.Lock()"
        )
        # while v2, given the same response, picks the same fence here —
        # but only because it is the last self-contained one too.
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        assert ex.rule == "final_self_contained"
        assert ex.fence_index == 1

    def test_v2_prefers_last_self_contained_fence(self) -> None:
        # Draft (longer, parses) first, corrected final answer last.
        response = (
            "```python\nclass JobQueue:\n    def draft(self):\n        return 1\n```\n"
            "```python\nclass JobQueue:\n    def final(self):\n        return 2\n```\n"
        )
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        assert ex.rule == "final_self_contained"
        assert ex.fence_index == 1
        assert ex.code == "class JobQueue:\n    def final(self):\n        return 2"
        assert ex.fence_count == 2

    def test_v2_rejects_partial_alternative_snippet(self) -> None:
        # The S1 screen shape: the last fence is a partial "alternative"
        # snippet without the import the tests' JobQueue needs; self-containment
        # must reject it and keep the earlier complete fence.
        response = (
            "```python\nimport threading\n\n\nclass JobQueue:\n    def __init__(self):\n"
            "        self._lock = threading.Lock()\n```\n"
            "```python\nclass Alternative:\n    def __init__(self):\n        self.q = []\n```\n"
        )
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        assert ex.rule == "final_self_contained"
        assert ex.fence_index == 0
        assert ex.code.startswith("import threading")

    def test_v2_requires_required_names(self) -> None:
        response = "```python\nx = 1\n```\n```python\ny = 2\n```\n"
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        # No candidate defines JobQueue at top level -> the v1 result
        # (longest parsing fence; equal lengths keep the earliest).
        assert ex.rule == "longest_parsing"
        assert ex.code == "x = 1"

    def test_v2_falls_back_to_v1_when_no_candidate(self) -> None:
        # Every fence is non-self-contained (free name in Load position).
        response = (
            "```python\nclass JobQueue:\n    def __init__(self):\n"
            "        self._lock = mystery_lock()\n```\n"
            "```python\nclass JobQueue:\n    def __init__(self):\n"
            "        self._lock = other_lock()\n```\n"
        )
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        assert ex.rule == "longest_parsing"

    def test_v2_single_fence_equals_v1(self) -> None:
        response = "```python\nclass JobQueue:\n    pass\n```\n"
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        v1 = extract_with_provenance(response)
        assert ex == v1
        assert ex.rule == "first_python"

    def test_v2_binding_set_ignores_scope(self) -> None:
        # A name bound only inside some other function still counts as bound
        # (scope-ignoring binding set, per the prototype the numbers come from).
        response = (
            "```python\nclass JobQueue:\n    def __init__(self):\n"
            "        self._lock = unused_lock\n```\n"
            "```python\nclass JobQueue:\n    def __init__(self):\n"
            "        self._lock = shared\n\n\ndef _elsewhere():\n    shared = 1\n```\n"
        )
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        assert ex.rule == "final_self_contained"
        assert ex.fence_index == 1

    def test_v2_provenance_rule_names(self) -> None:
        response = (
            "```python\nclass JobQueue:\n    pass\n```\n"
            "```python\nclass JobQueue:\n    pass\n```\n"
        )
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        assert ex.rule == "final_self_contained"
        assert ex.fence_index == 1
        assert ex.fence_count == 2
        # empty response -> the v1 empty result
        empty = extract_v2_with_provenance("", frozenset({"X"}))
        assert empty.rule == "empty"

    def test_v2_star_import_and_walrus_are_bound(self) -> None:
        response = (
            "```python\nclass JobQueue:\n    pass\n```\n"
            "```python\nfrom threading import *\n\n\nclass JobQueue:\n    def __init__(self):\n"
            "        if (lock := str(1)):\n            self._lock = lock\n```\n"
        )
        ex = extract_v2_with_provenance(response, frozenset({"JobQueue"}))
        assert ex.rule == "final_self_contained"
