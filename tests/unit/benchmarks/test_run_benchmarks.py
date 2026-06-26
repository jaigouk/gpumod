"""Tests for the unified report generator (scripts/run_benchmarks.py).

These lock in the pure report-helpers that were previously changed by
trial-and-error: ``_sampler_name`` (which mislabelled ORNITH_CODING as
THINKING_CODING), ``--caveat`` accumulation (``nargs="*"`` silently dropped all
but the last when repeated), ``_coverage_caveats``, and ``_attach_verdicts``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module() -> Any:
    """Import scripts/run_benchmarks.py as a module (it is a script, not a package)."""
    script_path = _REPO_ROOT / "scripts" / "run_benchmarks.py"
    sys.path.insert(0, str(_REPO_ROOT / "src"))
    spec = importlib.util.spec_from_file_location("_run_benchmarks", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rb = _load_module()


class TestSamplerName:
    def test_gemma_coding(self) -> None:
        assert rb._sampler_name({"temperature": 1.0, "top_k": 64}) == "GEMMA_CODING"

    def test_ornith_coding_has_repetition_penalty(self) -> None:
        # The regression: temp 0.6 / top_k 20 + rep_pen 1.05 is ORNITH_CODING,
        # NOT THINKING_CODING (the bug labelled it THINKING_CODING).
        sampler = {"temperature": 0.6, "top_k": 20, "repetition_penalty": 1.05}
        assert rb._sampler_name(sampler) == "ORNITH_CODING"

    def test_thinking_coding_no_repetition_penalty(self) -> None:
        sampler = {"temperature": 0.6, "top_k": 20, "repetition_penalty": 1.0}
        assert rb._sampler_name(sampler) == "THINKING_CODING"

    def test_thinking_coding_missing_repetition_penalty(self) -> None:
        # Absent rep_pen defaults to 1.0 -> THINKING_CODING (not Ornith).
        assert rb._sampler_name({"temperature": 0.6, "top_k": 20}) == "THINKING_CODING"

    def test_vibethinker_coding(self) -> None:
        assert rb._sampler_name({"temperature": 1.0, "top_k": 20}) == "VIBETHINKER_CODING"

    def test_unknown_falls_back_to_values(self) -> None:
        assert rb._sampler_name({"temperature": 0.5, "top_k": 40}) == "temp=0.5/top_k=40"

    def test_non_dict_is_dash(self) -> None:
        assert rb._sampler_name(None) == "—"


class TestCoverageCaveats:
    def test_flags_dropped_samples(self) -> None:
        results = [{"model_name": "m", "agentworld": {"n_loaded": 14, "n": 12}}]
        out = rb._coverage_caveats(results)
        assert len(out) == 1
        assert "12/14" in out[0]
        assert "**m**" in out[0]

    def test_full_coverage_no_caveat(self) -> None:
        results = [{"model_name": "m", "agentworld": {"n_loaded": 14, "n": 14}}]
        assert rb._coverage_caveats(results) == []

    def test_missing_agentworld_no_caveat(self) -> None:
        assert rb._coverage_caveats([{"model_name": "m"}]) == []


class TestAttachVerdicts:
    def test_attaches_to_matching_model(self) -> None:
        results = [{"model_name": "a"}, {"model_name": "b"}]
        rb._attach_verdicts(results, ["a=good", "b=bad"])
        assert results[0]["verdict"] == "good"
        assert results[1]["verdict"] == "bad"

    def test_strips_whitespace_around_id_and_text(self) -> None:
        results = [{"model_name": "a"}]
        rb._attach_verdicts(results, ["  a = spaced verdict  "])
        assert results[0]["verdict"] == "spaced verdict"

    def test_ignores_items_without_separator(self) -> None:
        results = [{"model_name": "a"}]
        rb._attach_verdicts(results, ["noseparator"])
        assert "verdict" not in results[0]

    def test_none_is_noop(self) -> None:
        results = [{"model_name": "a"}]
        rb._attach_verdicts(results, None)
        assert "verdict" not in results[0]


class TestArgparseAppend:
    """The bug: nargs='*' dropped all but the last when the flag was repeated."""

    def test_caveat_repeated_flags_accumulate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        argv = ["prog", "--output-dir", "/tmp", "--caveat", "A", "--caveat", "B", "--caveat", "C"]
        monkeypatch.setattr(sys, "argv", argv)
        args = rb.parse_args()
        assert args.caveat == ["A", "B", "C"]

    def test_verdict_repeated_flags_accumulate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        argv = ["prog", "--output-dir", "/tmp", "--verdict", "a=x", "--verdict", "b=y"]
        monkeypatch.setattr(sys, "argv", argv)
        args = rb.parse_args()
        assert args.verdict == ["a=x", "b=y"]
