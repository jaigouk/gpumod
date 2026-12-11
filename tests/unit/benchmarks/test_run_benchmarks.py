"""Tests for the unified report generator (scripts/run_benchmarks.py).

These lock in the pure report-helpers that were previously changed by
trial-and-error: ``_sampler_name`` (which mislabelled ORNITH_CODING as
THINKING_CODING), ``--caveat`` accumulation (``nargs="*"`` silently dropped all
but the last when repeated), ``_coverage_caveats``, and ``_attach_verdicts``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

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

    # gpumod-q545.4: QWEN4_THINKING has the same values as VIBETHINKER_CODING, so a
    # value-based label is ambiguous. A registered model id names its sampler by the
    # registry constant (identity), not by matching values.
    _QWEN4_VALUES: ClassVar[dict[str, float]] = {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }

    def test_registry_model_named_by_its_sampler_constant(self) -> None:
        label = rb._sampler_name(self._QWEN4_VALUES, model_id="qwen4-35b-a3b-iq4xs")
        assert label == "QWEN4_THINKING"

    def test_registry_non_thinking_model_named(self) -> None:
        sampler = {"temperature": 0.7, "top_k": 20}
        label = rb._sampler_name(sampler, model_id="qwen38-27b-pi-q4xl-mtp-nb")
        assert label == "NON_THINKING"

    def test_unknown_model_id_falls_back_to_values(self) -> None:
        label = rb._sampler_name(self._QWEN4_VALUES, model_id="not-in-registry")
        assert label == "VIBETHINKER_CODING"

    def test_non_dict_is_dash_even_for_registry_model(self) -> None:
        assert rb._sampler_name(None, model_id="qwen4-35b-a3b-iq4xs") == "—"

    def test_load_coding_meta_uses_registry_sampler_name(self, tmp_path: Path) -> None:
        path = tmp_path / "result_qwen4-35b-a3b-iq4xs.json"
        path.write_text(
            json.dumps(
                {
                    "model": {"id": "qwen4-35b-a3b-iq4xs", "sampler": self._QWEN4_VALUES},
                    "iterations": [],
                    "summary": {},
                }
            )
        )
        _key, _coding, meta, _gguf = rb.load_coding(path)
        assert meta["sampler"] == "QWEN4_THINKING"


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


# --------------------------------------------------------------------------- #
# gpumod-hs69.6: perf-field aggregation in the loaders
# --------------------------------------------------------------------------- #
_LEGACY_DIR = _REPO_ROOT / "docs" / "benchmarks" / "20260720_gemma4_26b_a4b_vs_31b_qat"

_CODING_PERF_KEYS = (
    "prefill_tps",
    "draft_acceptance",
    "median_answer_s",
    "max_ctx_tokens",
    "median_reasoning_tokens",
)
_LEVEL_PERF_FIELDS = (
    "prompt_tokens",
    "cached_tokens",
    "generated_tokens",
    "prompt_ms",
    "generation_ms",
    "draft_n",
    "draft_n_accepted",
    "reasoning_tokens",
)
_AW_PERF_KEYS = ("prefill_tps", "decode_tps", "draft_acceptance", "median_reasoning_tokens")


def _level(level: int, **perf: Any) -> dict[str, Any]:
    return {
        "level": level,
        "name": f"L{level}",
        "points_possible": 10,
        "points_earned": 10,
        "validation": {"passed": True},
        "duration_seconds": 1.0,
        "timestamp": "t",
        **perf,
    }


def _write(path: Path, data: dict[str, Any]) -> Path:
    import json

    path.write_text(json.dumps(data))
    return path


class TestLoadCodingPerf:
    def test_load_coding_aggregates_perf_fields(self, tmp_path: Path) -> None:
        levels = [
            _level(
                1,
                prompt_tokens=100,
                cached_tokens=0,
                generated_tokens=400,
                prompt_ms=50.0,
                generation_ms=1950.0,
                draft_n=100,
                draft_n_accepted=80,
                reasoning_tokens=300,
            ),
            _level(
                2,
                prompt_tokens=300,
                cached_tokens=1000,
                generated_tokens=700,
                prompt_ms=150.0,
                generation_ms=3850.0,
                draft_n=300,
                draft_n_accepted=200,
                reasoning_tokens=500,
            ),
            _level(
                3,
                prompt_tokens=200,
                cached_tokens=None,  # older build without cache_n -> counted as 0
                generated_tokens=100,
                prompt_ms=100.0,
                generation_ms=900.0,
                draft_n=None,
                draft_n_accepted=None,
                reasoning_tokens=None,
            ),
            # Errored level: all perf fields null -> excluded from every aggregate.
            _level(4, **dict.fromkeys(_LEVEL_PERF_FIELDS)),
        ]
        path = _write(
            tmp_path / "result_m.json",
            {"model": {"id": "m"}, "iterations": [{"levels": levels}], "summary": {}},
        )

        _, coding, _, _ = rb.load_coding(path)

        # (100+300+200) / (50+150+100) ms * 1000
        assert coding["prefill_tps"] == 2000.0
        # (80+200) / (100+300)
        assert coding["draft_acceptance"] == 0.7
        # per-level (prompt_ms+generation_ms)/1000 = 2.0, 4.0, 1.0 -> median 2.0
        assert coding["median_answer_s"] == 2.0
        # max(0+100+400, 1000+300+700, 0+200+100)
        assert coding["max_ctx_tokens"] == 2000
        # median(300, 500)
        assert coding["median_reasoning_tokens"] == 400.0

    def test_load_coding_no_drafts_gives_null_acceptance(self, tmp_path: Path) -> None:
        levels = [_level(1, prompt_tokens=10, prompt_ms=5.0, draft_n=None)]
        path = _write(
            tmp_path / "result_m.json",
            {"model": {"id": "m"}, "iterations": [{"levels": levels}], "summary": {}},
        )

        _, coding, _, _ = rb.load_coding(path)

        assert coding["draft_acceptance"] is None

    def test_load_coding_legacy_json_perf_none(self) -> None:
        _, coding, _, _ = rb.load_coding(_LEGACY_DIR / "result_gemma4-26b-a4b-qat-q4.json")

        for key in _CODING_PERF_KEYS:
            assert coding[key] is None, key
        assert coding["iterations"] == 15  # legacy aggregates untouched


class TestLoadAgentworldPerf:
    def test_load_agentworld_aggregates_perf_fields(self, tmp_path: Path) -> None:
        records = [
            {
                "task": "mcp",
                "prompt_per_second": 2000.0,
                "predicted_per_second": 60.0,
                "draft_n": 100,
                "draft_n_accepted": 90,
                "reasoning_tokens": 100,
            },
            {
                "task": "web",
                "prompt_per_second": 1000.0,
                "predicted_per_second": 40.0,
                "draft_n": 100,
                "draft_n_accepted": 50,
                "reasoning_tokens": None,
            },
        ]
        path = _write(
            tmp_path / "result_agentworld_m.json",
            {"model_name": "m", "summary": {}, "records": records},
        )

        _, a, _, _ = rb.load_agentworld(path)

        assert a["prefill_tps"] == 1500.0  # mean of per-request rates
        assert a["decode_tps"] == 50.0
        assert a["draft_acceptance"] == 0.7
        assert a["median_reasoning_tokens"] == 100

    def test_load_agentworld_legacy_json_perf_none(self) -> None:
        _, a, _, _ = rb.load_agentworld(
            _LEGACY_DIR / "result_agentworld_gemma4-26b-a4b-qat-q4.json"
        )

        for key in _AW_PERF_KEYS:
            assert a[key] is None, key


# --------------------------------------------------------------------------- #
# gpumod-hs69.6 review fixes
# --------------------------------------------------------------------------- #
def _coding_result(tmp_path: Path, levels: list[dict[str, Any]]) -> Path:
    return _write(
        tmp_path / "result_m.json",
        {"model": {"id": "m"}, "iterations": [{"levels": levels}], "summary": {}},
    )


class TestCodingPerfReviewFixes:
    def test_usage_only_level_gives_null_median_answer(self, tmp_path: Path) -> None:
        # vLLM / usage-only: _extract_timing writes prompt_ms = generation_ms = 0.0.
        # That is "not measured", not "answered in 0 s".
        levels = [
            _level(1, prompt_tokens=50, generated_tokens=900, prompt_ms=0.0, generation_ms=0.0)
        ]

        _, coding, _, _ = rb.load_coding(_coding_result(tmp_path, levels))

        assert coding["median_answer_s"] is None
        assert coding["prefill_tps"] is None

    def test_usage_only_levels_excluded_from_median_answer(self, tmp_path: Path) -> None:
        levels = [
            _level(1, prompt_ms=0.0, generation_ms=0.0),
            _level(2, prompt_ms=1000.0, generation_ms=3000.0),
        ]

        _, coding, _, _ = rb.load_coding(_coding_result(tmp_path, levels))

        assert coding["median_answer_s"] == 4.0

    def test_drafts_reported_but_zero_drafted_gives_null_acceptance(self, tmp_path: Path) -> None:
        levels = [
            _level(1, draft_n=0, draft_n_accepted=0),
            _level(2, draft_n=0, draft_n_accepted=0),
        ]

        _, coding, _, _ = rb.load_coding(_coding_result(tmp_path, levels))

        assert coding["draft_acceptance"] is None


class TestAgentworldPerfReviewFixes:
    def _aw(self, tmp_path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
        path = _write(
            tmp_path / "result_agentworld_m.json",
            {"model_name": "m", "summary": {}, "records": records},
        )
        return rb.load_agentworld(path)[1]

    def test_throughput_is_token_weighted_from_raw_timings(self, tmp_path: Path) -> None:
        # Mean of rates would give prefill (1000+4000)/2 = 2500 and decode
        # (10+100)/2 = 55. Token-weighted (Σtokens/Σms, as in coding) gives
        # prefill 2100/1500 ms and decode 1010/1100 ms.
        records = [
            {
                "prompt_n": 100,
                "prompt_ms": 100.0,
                "predicted_n": 10,
                "predicted_ms": 1000.0,
                "prompt_per_second": 1000.0,
                "predicted_per_second": 10.0,
            },
            {
                "prompt_n": 2000,
                "prompt_ms": 500.0,
                "predicted_n": 1000,
                "predicted_ms": 10000.0,
                "prompt_per_second": 4000.0,
                "predicted_per_second": 100.0,
            },
        ]

        a = self._aw(tmp_path, records)

        assert a["prefill_tps"] == 2100 / 600.0 * 1000
        assert a["decode_tps"] == 1010 / 11000.0 * 1000

    def test_falls_back_to_mean_of_rates_without_raw_timings(self, tmp_path: Path) -> None:
        # Records written before the raw fields existed.
        records = [
            {"prompt_per_second": 1000.0, "predicted_per_second": 10.0},
            {"prompt_per_second": 4000.0, "predicted_per_second": 100.0},
        ]

        a = self._aw(tmp_path, records)

        assert a["prefill_tps"] == 2500.0
        assert a["decode_tps"] == 55.0

    def test_drafts_reported_but_zero_drafted_gives_null_acceptance(self, tmp_path: Path) -> None:
        a = self._aw(tmp_path, [{"draft_n": 0, "draft_n_accepted": 0}])

        assert a["draft_acceptance"] is None


# ---------------------------------------------------------------------------
# Protocol uniformity + --protocol filter in main() (gpumod-n40t.1)
# ---------------------------------------------------------------------------


def _stamped_coding_result(model_id: str, protocol_hash: str | None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": {"id": model_id, "repo": "r", "architecture": "a", "quant": "q", "file": "f"},
        "iterations": [{"levels": [_level(1)]}],
        "summary": {"stats": {"mean": 1.0}, "tps": {"mean": None}},
    }
    if protocol_hash is not None:
        data["protocol"] = {"hash": protocol_hash}
    return data


def _main_argv(tmp_path: Path, *extra: str) -> tuple[list[str], Path]:
    out = tmp_path / "report"
    argv = [
        "prog",
        "--coding",
        str(tmp_path / "result_m1.json"),
        str(tmp_path / "result_m2.json"),
        "--output-dir",
        str(out),
        "--no-setup",
        *extra,
    ]
    return argv, out


def test_mixed_protocol_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "result_m1.json", _stamped_coding_result("m1", "h1"))
    _write(tmp_path / "result_m2.json", _stamped_coding_result("m2", "h2"))
    argv, out = _main_argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    assert rb.main() == 2
    assert "mixed protocol stamps" in capsys.readouterr().err
    assert not (out / "README.md").exists()


def test_mixed_protocol_override_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "result_m1.json", _stamped_coding_result("m1", "h1"))
    _write(tmp_path / "result_m2.json", _stamped_coding_result("m2", None))
    argv, out = _main_argv(tmp_path, "--allow-mixed-protocol", "operator ruled")
    monkeypatch.setattr(sys, "argv", argv)
    assert rb.main() == 0
    readme = (out / "README.md").read_text()
    assert "Mixed protocol stamps merged by override" in readme
    assert "operator ruled" in readme


def test_protocol_filter_merges_only_deciding_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gpumod.benchmarks.protocol import protocol_hash
    from tests.unit.benchmarks.protocol_factory import make_protocol, write_protocol

    write_protocol(tmp_path / "protocol.yaml")
    target = protocol_hash(make_protocol())
    _write(tmp_path / "result_m1.json", _stamped_coding_result("m1", target))
    _write(tmp_path / "result_m2.json", _stamped_coding_result("m2", "sha256:other"))
    argv, _out = _main_argv(tmp_path, "--protocol", str(tmp_path / "protocol.yaml"))
    monkeypatch.setattr(sys, "argv", argv)
    assert rb.main() == 0
    captured = capsys.readouterr()
    assert "skipped" in captured.out
    assert "result_m2.json" in captured.out
    assert "Models: ['m1']" in captured.out


# gpumod-72a9: the coding prefill metric must measure COLD prefill only.
# Synthetic case where cache-hit samples dominate the token sum: under the old
# all-samples ratio the "warm" arm looks 24% SLOWER on prefill despite doing
# identical cold work; the corrected metric must score them equal.
class _ColdPrefillBase:
    def _levels(self) -> list[dict[str, Any]]:
        # 5 cold samples: 212 tokens each at ~371-380 ms -> ~570 t/s.
        cold = [
            {"prompt_tokens": 212, "cached_tokens": 0, "prompt_ms": ms, "generation_ms": 100.0}
            for ms in (371.0, 372.0, 373.0, 374.0, 375.0)
        ]
        # 7 cache-hit samples: 4 evaluated tokens at ~473 ms lookup overhead.
        warm = [
            {"prompt_tokens": 4, "cached_tokens": 208, "prompt_ms": 473.0, "generation_ms": 100.0}
        ] * 7
        return cold + warm

    def test_cold_only_prefill(self) -> None:
        perf = rb._coding_perf(self._levels())
        assert perf["prefill_tps"] is not None
        # 1060 cold tokens over ~1865 ms = ~568.4 t/s; the 7 warm samples
        # (4 tok / 473 ms = ~8.4 t/s each) must not dilute it.
        assert perf["prefill_tps"] > 500.0

    def test_legacy_build_without_cache_n_keeps_all_samples(self) -> None:
        levels = [
            {
                "prompt_tokens": 212,
                "cached_tokens": None,
                "prompt_ms": 400.0,
                "generation_ms": 100.0,
            },
            {
                "prompt_tokens": 100,
                "cached_tokens": None,
                "prompt_ms": 200.0,
                "generation_ms": 100.0,
            },
        ]
        perf = rb._coding_perf(levels)
        assert perf["prefill_tps"] == 312 / 600 * 1000

    def test_metric_defect_fixed(self) -> None:
        """Under the OLD all-samples metric the warm-heavy run scores ~0.76x the
        cold-heavy run; the corrected metric must not reproduce that artifact."""
        warm_heavy = self._levels()
        cold_heavy = [lv for lv in warm_heavy if (lv.get("cached_tokens") or 0) == 0] + warm_heavy[
            :2
        ]
        old_warm = sum(lv["prompt_tokens"] for lv in warm_heavy) / sum(
            lv["prompt_ms"] for lv in warm_heavy
        )
        old_cold = sum(lv["prompt_tokens"] for lv in cold_heavy) / sum(
            lv["prompt_ms"] for lv in cold_heavy
        )
        assert old_cold / old_warm > 1.5  # old metric invents a gap
        new_warm = rb._coding_perf(warm_heavy)["prefill_tps"]
        new_cold = rb._coding_perf(cold_heavy)["prefill_tps"]
        assert new_warm is not None
        assert new_cold is not None
        assert abs(new_cold / new_warm - 1.0) < 0.05  # corrected metric: no gap


class TestColdPrefill(_ColdPrefillBase):
    pass
