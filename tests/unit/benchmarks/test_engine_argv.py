"""Tests for engine launch argv verification (gpumod-n40t.5).

All protocol YAML is written to ``tmp_path`` here; the lane-A
``tests/fixtures/bench_protocol/`` tree is not used.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from gpumod.benchmarks import engine_argv
from gpumod.benchmarks.engine_argv import (
    ENGINE_BINARIES,
    LaunchCheckRow,
    SystemdProcSource,
    find_engine_processes,
    flag_present,
    verify,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


class FakeProcSource:
    """In-memory ProcSource: unit -> pids, pid -> argv."""

    def __init__(
        self,
        units: Mapping[str, Sequence[int]],
        argvs: Mapping[int, Sequence[str]],
    ) -> None:
        self._units = dict(units)
        self._argvs = {pid: tuple(argv) for pid, argv in argvs.items()}

    def unit_pids(self, unit: str) -> list[int]:
        return list(self._units.get(unit, []))

    def argv(self, pid: int) -> tuple[str, ...]:
        return self._argvs.get(pid, ())


# ---------------------------------------------------------------- flag_present


def test_flag_present_bare() -> None:
    assert flag_present(["llama-server", "--flag"], "--flag")
    assert flag_present(["llama-server", "--flag=x"], "--flag")
    assert not flag_present(["llama-server", "--other"], "--flag")


def test_flag_present_equals_form() -> None:
    assert flag_present(["llama-server", "--flag=x"], "--flag=x")
    assert not flag_present(["llama-server", "--flag=y"], "--flag=x")


def test_flag_present_split_form() -> None:
    assert flag_present(["llama-server", "--flag", "x"], "--flag=x")
    assert flag_present(["llama-server", "--flag", "x"], "--flag")


def test_flag_value_mismatch_is_missing() -> None:
    assert not flag_present(["llama-server", "--flag", "y"], "--flag=x")
    assert not flag_present(["llama-server", "--flag=y"], "--flag=x")


def test_flag_split_on_first_equals_only() -> None:
    # --override-kv=a=b: the name is --override-kv, the value is a=b.
    assert flag_present(["server.py", "--override-kv=a=b"], "--override-kv=a=b")
    assert not flag_present(["server.py", "--override-kv=a=c"], "--override-kv=a=b")


def test_engine_binaries_cover_all_engines() -> None:
    assert ENGINE_BINARIES == {
        "llamacpp": ("llama-server",),
        "strata": ("strata-q4-lite",),
        "vllm": ("vllm",),
    }


# ------------------------------------------------- find_engine_processes


def test_strata_child_process_found_in_cgroup() -> None:
    # The Strata GPU process strata-q4-lite is a child of server.py inside the
    # unit cgroup; walking the cgroup must find it (MainPID is the wrong one).
    src = FakeProcSource(
        units={"strata-arm.service": [101, 102]},
        argvs={
            101: ("python", "server.py", "--flag"),
            102: ("strata-q4-lite", "--vram-reserve=2048"),
        },
    )
    procs = find_engine_processes("strata-arm.service", "strata", src)
    assert procs == [(102, ("strata-q4-lite", "--vram-reserve=2048"))]


def test_engine_basename_match() -> None:
    src = FakeProcSource(
        units={"u.service": [7]},
        argvs={7: ("/opt/tools/llama-server", "--port", "8123")},
    )
    procs = find_engine_processes("u.service", "llamacpp", src)
    assert procs == [(7, ("/opt/tools/llama-server", "--port", "8123"))]


def test_all_engine_processes_checked() -> None:
    src = FakeProcSource(
        units={"u.service": [7, 8]},
        argvs={
            7: ("vllm", "--expect-ok"),
            8: ("vllm", "--other"),  # lacks the token
        },
    )
    procs = find_engine_processes("u.service", "vllm", src)
    assert [p for p, _ in procs] == [7, 8]


# ------------------------------------------------------------- verify / row


def test_verify_ok_row() -> None:
    src = FakeProcSource(
        units={"u.service": [9]},
        argvs={9: ("llama-server", "--vram-reserve=2048", "--parallel", "2")},
    )
    row = verify(
        "u.service", "llamacpp", ("--vram-reserve=2048", "--parallel"), src, arm_id="arm1"
    )
    assert row.ok
    assert row.pid == 9
    assert row.missing == ()
    assert row.engine == "llamacpp"
    assert row.unit == "u.service"
    assert row.arm_id == "arm1"
    assert row.expected == ("--vram-reserve=2048", "--parallel")
    assert "T" in row.ts  # ISO timestamp


def _no_engine_src() -> FakeProcSource:
    return FakeProcSource(units={}, argvs={})


def test_engine_process_absent() -> None:
    row = verify("u.service", "llamacpp", ("--flag",), _no_engine_src(), arm_id="arm1")
    assert not row.ok
    assert row.pid is None
    assert row.missing == ("--flag",)


def test_vram_reserve_mib_noop_detected() -> None:
    # The bqt2 failure class: setup's --vram-reserve-mib never reached argv.
    src = FakeProcSource(
        units={"strata.service": [5]},
        argvs={5: ("strata-q4-lite", "--other")},
    )
    row = verify("strata.service", "strata", ("--vram-reserve=2048",), src)
    assert not row.ok
    assert row.missing == ("--vram-reserve=2048",)


def test_launch_check_row_frozen_extra_forbid() -> None:
    row = LaunchCheckRow(
        ts="2026-01-01T00:00:00+00:00",
        arm_id="arm",
        unit="u.service",
        engine="llamacpp",
        pid=1,
        expected=("--flag",),
        missing=(),
        ok=True,
    )
    with pytest.raises(ValidationError):
        row.ts = "nope"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        LaunchCheckRow(
            ts="t",
            unit="u",
            engine="llamacpp",
            expected=(),
            missing=(),
            ok=True,
            argv=(),  # type: ignore[call-arg]
        )


def test_row_never_contains_argv() -> None:
    # The row is allowed to name the engine and unit but never argv (model
    # paths under the home dir would leak through it).
    assert "argv" not in LaunchCheckRow.model_fields
    src = FakeProcSource(
        units={"u.service": [9]},
        argvs={9: ("llama-server", "--model", "/mnt/models/secret.gguf")},
    )
    row = verify("u.service", "llamacpp", ("--flag",), src)
    dumped = row.model_dump_json()
    assert "secret.gguf" not in dumped
    assert "argv" not in json.loads(dumped)


# ------------------------------------------------------------------- SystemdProcSource


def _tmp_cgroup_tree(tmp_path: Path, pids_by_dir: dict[str, list[int]]) -> Path:
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "cgroup.controllers").write_text("cpu io memory\n")
    for rel, pids in pids_by_dir.items():
        d = root / rel
        d.mkdir(parents=True)
        (d / "cgroup.procs").write_text("".join(f"{p}\n" for p in pids))
    return root


def test_systemd_unit_pids_walks_cgroup_recursively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _tmp_cgroup_tree(
        tmp_path,
        {
            "app.slice/app-strata.service": [101],
            "app.slice/app-strata.service/gpu": [102],
        },
    )
    src = SystemdProcSource(cgroup_root=root)
    monkeypatch.setattr(src, "control_group", lambda unit: "app.slice/app-strata.service")
    assert src.unit_pids("app-strata.service") == [101, 102]


def test_systemd_unit_pids_unknown_unit_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _tmp_cgroup_tree(tmp_path, {})
    src = SystemdProcSource(cgroup_root=root)
    monkeypatch.setattr(src, "control_group", lambda unit: None)
    assert src.unit_pids("gone.service") == []


def test_systemd_control_group_uses_list_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(argv: list[str], **kwargs: Any) -> Any:
        captured["argv"] = argv
        return SimpleNamespace(stdout="app.slice/app-u.service\n", stderr="", returncode=0)

    monkeypatch.setattr(engine_argv.subprocess, "run", fake_run)
    src = SystemdProcSource(cgroup_root=tmp_path)
    assert src.control_group("app-u.service") == "app.slice/app-u.service"
    assert captured["argv"] == [
        "systemctl",
        "--user",
        "show",
        "-p",
        "ControlGroup",
        "--value",
        "--",
        "app-u.service",
    ]


def test_systemd_control_group_failure_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(argv: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(stdout="", stderr="Unit not found", returncode=4)

    monkeypatch.setattr(engine_argv.subprocess, "run", fake_run)
    src = SystemdProcSource(cgroup_root=tmp_path)
    assert src.control_group("gone.service") is None


def test_systemd_argv_reads_proc_cmdline() -> None:
    # Read our own /proc/<pid>/cmdline — no fake needed.
    argv = SystemdProcSource().argv(os.getpid())
    assert any("pytest" in part or "python" in part for part in argv)


def test_systemd_cgroup_v1_clear_error(tmp_path: Path) -> None:
    src = SystemdProcSource(cgroup_root=tmp_path)  # no cgroup.controllers -> v1/absent
    with pytest.raises(engine_argv.CgroupV1Error, match="cgroup v2"):
        src.unit_pids("u.service")


# ----------------------------------------------------------------------- CLI


PROTOCOL_YAML = """\
schema_version: 1
name: test-protocol
stage: final
incumbent: qwen36-27b
arms:
  - id: qwen36-27b
    engine: llamacpp
    sampler: thinking_coding
    expected_flags: ["--vram-reserve=2048"]
  - id: qwen36-35b-a3b
    engine: strata
    sampler: thinking_coding
    expected_flags: []
coding:
  iterations: 1
  max_tokens: 100
agentworld: {}
grader_version: fence-v1
decision:
  rule: quality-first-v1
"""


def _write_protocol(tmp_path: Path) -> Path:
    path = tmp_path / "protocol.yaml"
    path.write_text(PROTOCOL_YAML)
    return path


_OK_SRC = FakeProcSource(
    units={"app-u.service": [9]},
    argvs={9: ("llama-server", "--vram-reserve=2048")},
)


def test_cli_ok_exit_0(tmp_path: Path) -> None:
    rc = engine_argv.main(
        [
            "--protocol",
            str(_write_protocol(tmp_path)),
            "--arm",
            "qwen36-27b",
            "--unit",
            "app-u.service",
        ],
        src=_OK_SRC,
    )
    assert rc == 0


def test_cli_missing_token_exit_1(tmp_path: Path) -> None:
    src = FakeProcSource(
        units={"app-u.service": [9]},
        argvs={9: ("llama-server", "--other")},
    )
    rc = engine_argv.main(
        [
            "--protocol",
            str(_write_protocol(tmp_path)),
            "--arm",
            "qwen36-27b",
            "--unit",
            "app-u.service",
        ],
        src=src,
    )
    assert rc == 1


def test_cli_engine_process_absent_exit_1(tmp_path: Path) -> None:
    rc = engine_argv.main(
        [
            "--protocol",
            str(_write_protocol(tmp_path)),
            "--arm",
            "qwen36-27b",
            "--unit",
            "app-u.service",
        ],
        src=_no_engine_src(),
    )
    assert rc == 1


def test_cli_direct_engine_expect_mode() -> None:
    rc = engine_argv.main(
        ["--engine", "llamacpp", "--expect=--vram-reserve=2048", "--unit", "app-u.service"],
        src=_OK_SRC,
    )
    assert rc == 0


def test_cli_protocol_arm_without_expected_flags_exit_2(tmp_path: Path) -> None:
    rc = engine_argv.main(
        [
            "--protocol",
            str(_write_protocol(tmp_path)),
            "--arm",
            "qwen36-35b-a3b",
            "--unit",
            "app-u.service",
        ],
        src=_OK_SRC,
    )
    assert rc == 2


def test_cli_jsonl_append(tmp_path: Path) -> None:
    out = tmp_path / "launch_checks.jsonl"
    rc = engine_argv.main(
        [
            "--protocol",
            str(_write_protocol(tmp_path)),
            "--arm",
            "qwen36-27b",
            "--unit",
            "app-u.service",
            "--jsonl",
            str(out),
        ],
        src=_OK_SRC,
    )
    assert rc == 0
    lines = out.read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["ok"] is True
    assert row["arm_id"] == "qwen36-27b"
    assert row["engine"] == "llamacpp"
    assert row["unit"] == "app-u.service"


def test_cli_wait_polls_until_ok(tmp_path: Path) -> None:
    class LateSource(FakeProcSource):
        def __init__(self) -> None:
            super().__init__(units={}, argvs={9: ("llama-server", "--flag")})
            self.calls = 0

        def unit_pids(self, unit: str) -> list[int]:
            self.calls += 1
            if self.calls >= 2:
                return [9]
            return []

        def argv(self, pid: int) -> tuple[str, ...]:  # pragma: no cover - via super
            return super().argv(pid)

    src = LateSource()
    rc = engine_argv.main(
        ["--engine", "llamacpp", "--expect=--flag", "--unit", "app-u.service", "--wait", "1"],
        src=src,
    )
    assert rc == 0
    assert src.calls == 2


def test_cli_repeated_expect_accumulates() -> None:
    # C6b passes several tokens; repeated --expect must extend, not overwrite.
    rc = engine_argv.main(
        [
            "--engine",
            "llamacpp",
            "--expect=--vram-reserve=2048",
            "--expect=--parallel",
            "--unit",
            "app-u.service",
        ],
        src=FakeProcSource(
            units={"app-u.service": [9]},
            argvs={9: ("llama-server", "--vram-reserve=2048", "--parallel")},
        ),
    )
    assert rc == 0


def test_cli_cgroup_v1_exit_2(tmp_path: Path) -> None:
    # A SystemdProcSource pointed at a v1-shaped (no cgroup.controllers) root.
    rc = engine_argv.main(
        ["--engine", "llamacpp", "--expect=--flag", "--unit", "app-u.service"],
        src=SystemdProcSource(cgroup_root=tmp_path),
    )
    assert rc == 2
