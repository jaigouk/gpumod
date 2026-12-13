"""Tests for the dedicated-report generator (gpumod-n40t.7).

Most tests build a synthetic protocol + decision in-process; the e2e test
exercises the committed fixture tree under ``tests/fixtures/bench_protocol/e2e``
(protocol.yaml, result JSONs, probes, launch checks, triage.json, the pinned
decision.json and an aw_secondary/ appendix dir with a foreign hash).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from gpumod.benchmarks.coding.failure_triage import (
    FailureRow,
    RegradeRun,
    StoredGrade,
    TriageFile,
)
from gpumod.benchmarks.coding.grading import GRADER_VERSION
from gpumod.benchmarks.decision import (
    ArmData,
    ProbeFacts,
    decide_final,
    load_arm_data,
    load_probe_facts,
)
from gpumod.benchmarks.dedicated_report import (
    SECTIONS,
    AppendixRow,
    DirAppendix,
    FileAppendix,
    ReportInputs,
    backed,
    check_readme,
    main,
    prose_numbers,
    render,
    write_readme,
)
from gpumod.benchmarks.engine_argv import LaunchCheckRow as _LaunchCheckRow
from gpumod.benchmarks.protocol import (
    ArmProtocol,
    ModelPin,
    load_protocol,
    protocol_hash,
)
from gpumod.benchmarks.verdict import _Needle
from tests.unit.benchmarks.protocol_factory import make_protocol, write_protocol

INC = "qwen36-27b"
CH = "qwen4-35b-a3b-strata-bal"
E2E = "tests/fixtures/bench_protocol/e2e"


# ---------------------------------------------------------------------------
# Synthetic decision inputs (mirrors test_decision's helpers)
# ---------------------------------------------------------------------------


def _aw_keys() -> list[tuple[str, str, int]]:
    from gpumod.benchmarks.agentworld.dataset import DOMAINS

    return [(DOMAINS[i // 2], f"sample-{i}", 0) for i in range(14)]


def _arm_data(
    arm_id: str,
    *,
    passed: int | None = None,
    coding_mean: float = 100.0,
    tc: float = 6.0,
    ta: float = 30.0,
    aw_base: float = 60.0,
    diffs: list[float] | None = None,
) -> ArmData:
    n_levels = 75
    levels = [True] * n_levels if passed is None else [i < passed for i in range(n_levels)]
    aw = {k: aw_base + (diffs[i] if diffs else 0.0) for i, k in enumerate(_aw_keys())}
    return ArmData(
        id=arm_id,
        levels=levels,
        coding_mean=coding_mean,
        tc=tc,
        ta=ta,
        aw=aw,
        n_truncated=0,
        facts=None,
    )


def _decision(passed_ch: int = 75) -> tuple[Any, Any]:
    p = make_protocol()
    arms = {
        INC: _arm_data(INC),
        CH: _arm_data(
            CH,
            passed=passed_ch,
            coding_mean=99.0 if passed_ch < 75 else 100.0,
            tc=6.4,
            ta=31.0,
            diffs=[3.0 if i % 2 == 0 else -4.0 for i in range(14)],
        ),
    }
    return p, decide_final(p, arms)


def _triage() -> TriageFile:
    row = FailureRow(
        model_id=CH,
        iteration=2,
        level=4,
        category="test_failure",
        reasons=("truncated",),
        regraded_pass=False,
        artefact_candidate=False,
        stored=StoredGrade(passed=False, tests_passed=1, tests_total=2, error=None),
        regrade=(
            RegradeRun(passed=False, tests_passed=1, tests_total=2, error=None),
            RegradeRun(passed=False, tests_passed=1, tests_total=2, error=None),
            RegradeRun(passed=False, tests_passed=1, tests_total=2, error=None),
        ),
        graded_fence=0,
        fence_count=1,
        passing_fences=(),
        generated_tokens=32768,
        truncated=True,
        errored=False,
    )
    return TriageFile(
        grader_version=GRADER_VERSION,
        bench_dir=E2E,
        runs=3,
        max_tokens=32768,
        counts_by_category={
            "errored": 0,
            "no_code": 0,
            "syntax_error": 0,
            "import_error": 0,
            "timeout": 0,
            "test_failure": 1,
        },
        counts_by_reason={
            "errored": 0,
            "flaky": 0,
            "grader_drift": 0,
            "other_fence_passes": 0,
            "truncated": 1,
        },
        artefact_candidates=0,
        failures=(row,),
    )


def _inputs(**kwargs: Any) -> ReportInputs:
    """ReportInputs with synthetic defaults; override any field by name."""
    p, d = _decision(passed_ch=kwargs.pop("passed_ch", 75))
    return ReportInputs(
        protocol=p,
        decision=d,
        triage=kwargs.pop("triage", _triage()),
        probes=kwargs.pop("probes", {}),
        launch_checks=kwargs.pop("launch_checks", ()),
        appendices=kwargs.pop("appendices", {}),
    )


def _facts(arm_id: str, engine: str = "llamacpp", ctx: int = 212992) -> ProbeFacts:
    return ProbeFacts.model_validate(
        {
            "arm_id": arm_id,
            "label": "max-ctx",
            "engine": engine,
            "adopted": True,
            "status": "ok",
            "ctx": ctx,
            "needles": [_Needle(depth=d, found=True) for d in (0.1, 0.5, 0.9)],
            "vram_free_mb": 1154,
        }
    )


def _launch_row(**overrides: Any) -> _LaunchCheckRow:
    fields: dict[str, Any] = {
        "ts": "2026-12-07T00:00:00Z",
        "arm_id": CH,
        "unit": "gpumod-bench-e2e",
        "engine": "strata",
        "pid": 4243,
        "expected": ("--port=7130", "--vram-reserve=1000"),
        "missing": (),
        "ok": True,
    }
    fields.update(overrides)
    return _LaunchCheckRow.model_validate(fields)


# Text helpers ---------------------------------------------------------------


def _gen_body(text: str, name: str) -> str:
    match = re.search(
        rf"<!-- gen:{name}(?: source=\S+)? -->\n(.*?)<!-- /gen:{name} -->", text, re.DOTALL
    )
    assert match is not None, f"gen block {name} not found"
    return match.group(1)


def _set_prose(text: str, name: str, body: str) -> str:
    pattern = rf"(<!-- prose:{name} -->\n).*?(<!-- /prose:{name} -->)"
    out, count = re.subn(pattern, rf"\g<1>{body}\g<2>", text, flags=re.DOTALL)
    assert count == 1, f"prose block {name} not found"
    return out


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def test_sections_in_q545_order() -> None:
    assert [s.gen for s in SECTIONS] == [
        "title",
        None,
        "arms",
        "rule",
        "context",
        "setup",
        "method",
        "results",
        "failures",
        "launch",
        "override",
        "verdict",
    ]
    assert [s.prose for s in SECTIONS] == [
        None,
        "question",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        "caveats",
        "verdict-notes",
    ]


def test_write_new_skeleton_has_all_blocks(tmp_path: Path) -> None:
    rendered = render(_inputs())
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    for name, body in rendered.items():
        assert f"<!-- gen:{name} -->" in text
        assert _gen_body(text, name) == body
    for prose_name in ("question", "caveats", "verdict-notes"):
        assert f"<!-- prose:{prose_name} -->" in text
    assert text.count("write interpretation here") == 3
    # headings follow the q545 order
    headings = re.findall(r"^## (.+)$", text, re.MULTILINE)
    assert headings == [
        "Arms",
        "Decision rule (set before the run)",
        "Context per arm",
        "Setup",
        "Method",
        "Results",
        "Where the levels fail",
        "Launch checks",
        "Caveats",
        "Verdict",
    ]


def test_write_preserves_prose_verbatim(tmp_path: Path) -> None:
    rendered = render(_inputs())
    skeleton = write_readme(tmp_path / "README.md", rendered, existing=None)
    prose_body = (
        "Why KEEP: the challenger missed one level (74 of 75) and the coding CI "
        "does not clear the margin.\n"
    )
    existing = _set_prose(skeleton, "caveats", prose_body)
    out = write_readme(tmp_path / "README.md", render(_inputs()), existing=existing)
    assert f"<!-- prose:caveats -->\n{prose_body}<!-- /prose:caveats -->" in out
    # regeneration is a fixed point
    assert write_readme(tmp_path / "README2.md", render(_inputs()), existing=out) == out


def test_write_replaces_stale_gen_block(tmp_path: Path) -> None:
    old = render(_inputs(passed_ch=75))
    new = render(_inputs(passed_ch=74))
    skeleton = write_readme(tmp_path / "README.md", old, existing=None)
    out = write_readme(tmp_path / "README.md", new, existing=skeleton)
    assert _gen_body(out, "results") == new["results"]
    assert _gen_body(out, "results") != old["results"]
    # prose placeholders survive
    assert "write interpretation here" in out


def test_write_errors_on_unknown_block(tmp_path: Path) -> None:
    rendered = render(_inputs())
    skeleton = write_readme(tmp_path / "README.md", rendered, existing=None)
    with pytest.raises(ValueError, match="unknown prose block"):
        bogus = "<!-- prose:bogus -->\nx\n<!-- /prose:bogus -->\n"
        write_readme(tmp_path / "README.md", rendered, existing=skeleton + bogus)
    with pytest.raises(ValueError, match="unexpected gen block"):
        write_readme(
            tmp_path / "README.md",
            {k: v for k, v in rendered.items() if k != "launch"},
            existing=skeleton,
        )
    with pytest.raises(ValueError, match="outside gen/prose blocks"):
        write_readme(tmp_path / "README.md", rendered, existing="stray hand text\n" + skeleton)


def test_deterministic_render_twice_identical() -> None:
    inputs = _inputs(
        probes={INC: _facts(INC), CH: _facts(CH, engine="strata")},
        launch_checks=(_launch_row(),),
    )
    assert render(inputs) == render(inputs)


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------


def test_check_ok_on_fresh_render(tmp_path: Path) -> None:
    inputs = _inputs(
        probes={INC: _facts(INC), CH: _facts(CH, engine="strata")},
        launch_checks=(_launch_row(),),
    )
    rendered = render(inputs)
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    assert check_readme(text, rendered) == []


def test_check_fails_on_hand_edited_number_in_gen_block(tmp_path: Path) -> None:
    rendered = render(_inputs())
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    tampered = text.replace("6.00", "6.24")
    assert tampered != text
    errors = check_readme(tampered, rendered)
    assert errors
    assert any("stale" in e for e in errors)


def test_check_fails_on_unbacked_decimal_in_prose(tmp_path: Path) -> None:
    rendered = render(_inputs())
    skeleton = write_readme(tmp_path / "README.md", rendered, existing=None)
    existing = _set_prose(skeleton, "caveats", "The spread was 12.3 points.\n")
    text = write_readme(tmp_path / "README.md", rendered, existing=existing)
    errors = check_readme(text, rendered)
    assert any("12.3" in e and "unbacked" in e for e in errors)


def test_check_allows_integers_and_versions_in_prose(tmp_path: Path) -> None:
    rendered = render(_inputs())
    skeleton = write_readme(tmp_path / "README.md", rendered, existing=None)
    body = "Built with llama.cpp v1.1.1; 75 levels; ctx 212992; dated 2026-12-07.\n"
    text = write_readme(
        tmp_path / "README.md", rendered, existing=_set_prose(skeleton, "caveats", body)
    )
    baseline = check_readme(text, rendered)
    assert not [e for e in baseline if "1.1.1" in e or "75" in e or "212992" in e]
    # the scanner itself: versions dropped, decimals and percents kept
    assert prose_numbers("v1.1.1 and 1.2.3.4 and hs69.30") == set()
    assert prose_numbers("212992 tokens, 2026-12-07") == set()
    assert prose_numbers("0.36 points, 88.8%, 5%") == {"0.36", "88.8%", "5%"}


def test_prose_numbers_sees_a_decimal_ending_a_sentence() -> None:
    # gpumod-t9zu: a sentence-final period is punctuation, not part of the token
    assert prose_numbers("The arm averaged 0.717.") == {"0.717"}
    assert prose_numbers("It passed 88.8%. Then -1.25.\n") == {"88.8%", "-1.25"}
    # a period followed by a digit still makes it a version, not a decimal
    assert prose_numbers("see 1.2.3 and hs69.30") == set()


def test_backed_accepts_a_decimal_ending_a_sentence() -> None:
    assert backed("0.717", "mean 0.717.\n")
    assert not backed("0.71", "mean 0.717.\n")
    assert not backed("1.2", "v1.2.3\n")


def test_check_flags_unbacked_decimal_ending_a_sentence(tmp_path: Path) -> None:
    rendered = render(_inputs())
    skeleton = write_readme(tmp_path / "README.md", rendered, existing=None)
    existing = _set_prose(skeleton, "caveats", "The challenger averaged 0.717.\n")
    text = write_readme(tmp_path / "README.md", rendered, existing=existing)
    assert "unbacked 0.717 in prose caveats" in check_readme(text, rendered)


def test_check_fails_on_missing_and_extra_gen_block(tmp_path: Path) -> None:
    rendered = render(_inputs())
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    missing = re.sub(
        r"<!-- gen:results -->.*?<!-- /gen:results -->\n\n?", "", text, flags=re.DOTALL
    )
    errors = check_readme(missing, rendered)
    assert any("missing gen block results" in e for e in errors)
    stale_render = {k: v for k, v in rendered.items() if k != "launch"}
    errors = check_readme(text, stale_render)
    assert any("launch" in e for e in errors)


def test_check_fails_when_triage_not_run(tmp_path: Path) -> None:
    rendered = render(_inputs(triage=None))
    assert rendered["failures"] == "triage not run\n"
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    errors = check_readme(text, rendered)
    assert any("triage not run" in e for e in errors)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def test_results_table_shows_cis_and_paired_n() -> None:
    rendered = render(_inputs(passed_ch=74))
    results = rendered["results"]
    assert "| qwen36-27b" in results
    assert "| qwen4-35b-a3b-strata-bal" in results
    assert "75/75" in results
    assert "74/75" in results
    assert "1.000" in results
    assert "0.987" in results
    assert "14" in results  # paired n
    assert "[" in results
    assert "]" in results


def test_failures_section_from_triage_counts() -> None:
    rendered = render(_inputs())
    failures = rendered["failures"]
    assert "truncated 1" in failures
    assert "test_failure" in failures
    assert CH in failures
    assert "| 2 | 4 |" in failures
    assert "artefact candidates: 0" in failures


def test_launch_section_lists_missing_flags() -> None:
    row = _launch_row(missing=("--vram-reserve=1000",), ok=False)
    rendered = render(_inputs(launch_checks=(row,)))
    assert "--vram-reserve=1000" in rendered["launch"]
    assert CH in rendered["launch"]
    assert "no" in rendered["launch"].lower()


def test_setup_has_no_local_paths() -> None:
    pin = ModelPin(
        repo="unsloth/Qwen3.6-27B-GGUF",
        revision="0" * 40,
        local_dir="~/models/qwen36-27b",
        files=("Qwen3.6-27B-Q4_K_M.gguf",),
    )
    p = make_protocol(
        arms=(
            ArmProtocol(id=INC, engine="llamacpp", sampler="thinking_coding", models=(pin,)),
            ArmProtocol(id=CH, engine="strata", sampler="qwen4_thinking"),
        )
    )
    arms = {
        INC: _arm_data(INC),
        CH: _arm_data(CH, passed=74, coding_mean=99.0, tc=6.4, ta=31.0),
    }
    inputs = ReportInputs(protocol=p, decision=decide_final(p, arms), triage=_triage())
    setup = render(inputs)["setup"]
    assert protocol_hash(p) in setup
    assert GRADER_VERSION in setup
    assert f"unsloth/Qwen3.6-27B-GGUF@{'0' * 40}" in setup
    for forbidden in ("~/models", "/home", "local_dir"):
        assert forbidden not in setup


# ---------------------------------------------------------------------------
# Appendices
# ---------------------------------------------------------------------------


def test_appendix_dir_table_backed_and_labelled_not_deciding(tmp_path: Path) -> None:
    foreign = "sha256:" + "b" * 64
    appendix = DirAppendix(
        rows=(
            AppendixRow(
                arm=INC,
                hash=foreign,
                aw_mean=55.0,
                aw_ci=(50.0, 60.0),
                aw_n=14,
                coding_mean=None,
            ),
        )
    )
    rendered = render(_inputs(appendices={"aw_sec": appendix}))
    body = rendered["appendix-aw_sec"]
    assert "not deciding" in body
    assert foreign in body
    assert "55.00 [50.00, 60.00]" in body
    assert "14" in body
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    assert check_readme(text, rendered) == []


def test_appendix_file_verbatim_and_checked(tmp_path: Path) -> None:
    content = "# Hand classification\n\n2 real, 4 artefact candidates.\n"
    appendix = FileAppendix(source="screen/FAILURES.md", content=content)
    rendered = render(_inputs(appendices={"screen-failures": appendix}))
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    assert "<!-- gen:appendix-screen-failures source=screen/FAILURES.md -->" in text
    assert _gen_body(text, "appendix-screen-failures") == content
    assert check_readme(text, rendered) == []
    # a changed file renders differently -> the old README is stale
    changed = render(
        _inputs(
            appendices={
                "screen-failures": FileAppendix(
                    source="screen/FAILURES.md", content="# Rewritten\n"
                )
            }
        )
    )
    assert check_readme(text, changed)


def test_appendix_file_unbacked_decimal_fails(tmp_path: Path) -> None:
    appendix = FileAppendix(source="screen/FAILURES.md", content="spread was 55.5 points.\n")
    rendered = render(_inputs(appendices={"screen-failures": appendix}))
    text = write_readme(tmp_path / "README.md", rendered, existing=None)
    errors = check_readme(text, rendered)
    assert any("55.5" in e and "unbacked" in e for e in errors)


# ---------------------------------------------------------------------------
# Input loading + CLI
# ---------------------------------------------------------------------------


def test_launch_rows_parsed_with_launch_check_row(tmp_path: Path) -> None:
    path = tmp_path / "launch_checks.jsonl"
    path.write_text(
        json.dumps(
            {
                "ts": "2026-12-07T00:00:00Z",
                "unit": "u",
                "engine": "strata",
                "expected": [],
                "missing": [],
            }
        )  # 'ok' required, absent
        + "\n"
    )
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps(_decision()[1].to_json()))
    with pytest.raises(ValidationError):
        ReportInputs.load(
            bench_dir=tmp_path,
            protocol=write_protocol(tmp_path / "protocol.yaml"),
            decision=decision,
            launch_checks=path,
        )


def test_cli_rejects_secondary_protocol(tmp_path: Path) -> None:
    yaml_path = write_protocol(
        tmp_path / "protocol.yaml",
        stage="secondary",
        coding=None,
        decision=None,
        name="e2e-secondary",
    )
    rc = main(
        [
            "--bench-dir",
            str(tmp_path),
            "--protocol",
            str(yaml_path),
            "--decision",
            str(tmp_path / "decision.json"),
            "--write",
            str(tmp_path / "README.md"),
        ]
    )
    assert rc == 2


def test_cli_exit_2_on_invalid_launch_row(tmp_path: Path) -> None:
    yaml_path = write_protocol(tmp_path / "protocol.yaml")
    decision = tmp_path / "decision.json"
    decision.write_text("{}\n")
    checks = tmp_path / "launch_checks.jsonl"
    checks.write_text("{}\n")  # not a LaunchCheckRow
    rc = main(
        [
            "--bench-dir",
            str(tmp_path),
            "--protocol",
            str(yaml_path),
            "--decision",
            str(decision),
            "--launch-checks",
            str(checks),
            "--write",
            str(tmp_path / "README.md"),
        ]
    )
    assert rc == 2


def test_cli_exit_2_on_bad_appendix_name(tmp_path: Path) -> None:
    yaml_path = write_protocol(tmp_path / "protocol.yaml")
    decision = tmp_path / "decision.json"
    decision.write_text("{}\n")
    rc = main(
        [
            "--bench-dir",
            str(tmp_path),
            "--protocol",
            str(yaml_path),
            "--decision",
            str(decision),
            "--appendix",
            "Bad Name=" + str(tmp_path),
            "--write",
            str(tmp_path / "README.md"),
        ]
    )
    assert rc == 2


def test_cli_write_then_check_then_tamper(tmp_path: Path) -> None:
    base = [
        "--bench-dir",
        E2E,
        "--protocol",
        f"{E2E}/protocol.yaml",
        "--decision",
        f"{E2E}/decision.json",
        "--triage",
        f"{E2E}/triage.json",
        "--launch-checks",
        f"{E2E}/smoke/launch_checks.jsonl",
        "--appendix",
        f"aw_secondary={E2E}/aw_secondary",
    ]
    readme = tmp_path / "README.md"
    assert main([*base, "--write", str(readme)]) == 0
    assert main([*base, "--check", str(readme)]) == 0
    # hand-added prose decimal -> check fails with exit 1
    text = readme.read_text()
    readme.write_text(_set_prose(text, "caveats", "The spread was 12.3 points.\n"))
    assert main([*base, "--check", str(readme)]) == 1


# ---------------------------------------------------------------------------
# End to end on the committed fixture tree
# ---------------------------------------------------------------------------


def test_end_to_end_fixture_protocol_decision_report(tmp_path: Path) -> None:
    e2e = Path(E2E)
    protocol = load_protocol(e2e / "protocol.yaml")
    committed = json.loads((e2e / "decision.json").read_text())

    # the committed decision.json reproduces in-process (epic gate E6 re-checks via CLI)
    facts = load_probe_facts(e2e / "smoke" / "probes.jsonl")
    arms = {a.id: load_arm_data(e2e, a.id, facts) for a in protocol.arms}
    assert decide_final(protocol, arms).to_json() == committed

    inputs = ReportInputs.load(
        bench_dir=e2e,
        protocol=e2e / "protocol.yaml",
        decision=e2e / "decision.json",
        triage=e2e / "triage.json",
        launch_checks=e2e / "smoke" / "launch_checks.jsonl",
        appendices={"aw_secondary": e2e / "aw_secondary"},
    )
    rendered = render(inputs)
    readme = tmp_path / "README.md"
    text = write_readme(readme, rendered, existing=None)
    assert check_readme(text, rendered) == []
    assert write_readme(tmp_path / "README2.md", render(inputs), existing=None) == text
    # no local filesystem paths anywhere
    for forbidden in ("/home/", "~", "/tmp/"):
        assert forbidden not in text
    # the dir appendix is labelled not deciding (foreign stamp)
    assert "not deciding" in _gen_body(text, "appendix-aw_secondary")
    assert "triage not run" not in text
