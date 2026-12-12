"""Tests for host-event scanning rows (gpumod-n40t.5)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from gpumod.benchmarks.host_events import (
    CONTRACT_KEYS,
    FileKernelLog,
    HostEventsRow,
    JournalctlKernelLog,
    KernelEvents,
    parse_pinned_host_mib,
    scan_kernel_log,
)

if TYPE_CHECKING:
    from pathlib import Path


# --------------------------------------------------------------- scan_kernel_log


def test_scan_counts_xid() -> None:
    text = "NVRM: Xid 79 fallen off the bus\nkern: NVRM: Xid 62\nnothing\n"
    assert scan_kernel_log(text) == KernelEvents(xid_events=2, oom_events=0, hung_task_events=0)


def test_scan_counts_nvidia_rs_gsp_xid() -> None:
    # The real 2026-12-11 fault block (gpumod-fibk): one fault, two Xid lines.
    text = (
        "kernel: nvidia_rs 0000:01:00.0: ga10x: GSP-RM error log: Xid, runlist, chid 13"
        " 4294967295 4294967295: Graphics SM Warp Exception on (GPC 5, TPC 1, SM 1):"
        " Out Of Range Address\n"
        "kernel: nvidia_rs 0000:01:00.0: ga10x: GSP-RM error log: Xid, runlist, chid 13"
        " 4294967295 4294967295: Graphics Exception: ESR 0x52cfb0=0xc07000e 0x52cfb4=0x20"
        " 0x52cfa8=0xf81eb60 0x52cfac=0x1174\n"
    )
    assert scan_kernel_log(text) == KernelEvents(xid_events=2, oom_events=0, hung_task_events=0)


def test_scan_ignores_non_gpu_xid_token() -> None:
    text = "kernel: r8169 0000:02:00.0 eth0: RTL8125B, XID 641, IRQ 75\n"
    assert scan_kernel_log(text).xid_events == 0


def test_scan_counts_oom_kill_both_spellings() -> None:
    text = (
        "Out of memory: Killed process 1234 (python) total-vm:100kB\n"
        "oom-kill:constraint=CONSTRAINT_NONE\n"
        "unrelated\n"
    )
    assert scan_kernel_log(text) == KernelEvents(xid_events=0, oom_events=2, hung_task_events=0)


def test_scan_counts_hung_task() -> None:
    text = "task fsync:4321 blocked for more than 120 seconds.\nok\n"
    assert scan_kernel_log(text) == KernelEvents(xid_events=0, oom_events=0, hung_task_events=1)


def test_scan_clean_log_zero() -> None:
    assert scan_kernel_log("all fine\nnothing here\n") == KernelEvents(0, 0, 0)


# ------------------------------------------------------- parse_pinned_host_mib


def test_parse_pinned_host_mib_last_line_wins() -> None:
    text = (
        "experts: 128 in VRAM (8.00 GiB), 64 in pinned host memory (3.50 GiB)...\n"
        "later experts: 128 in VRAM (8.00 GiB), 32 in pinned host memory (1.25 GiB)...\n"
    )
    # 1.25 GiB -> 1280 MiB, ceil.
    assert parse_pinned_host_mib(text) == 1280


def test_parse_pinned_host_mib_ceil() -> None:
    text = "experts: 1 in VRAM (0.01 GiB), 1 in pinned host memory (0.33 GiB)\n"
    assert parse_pinned_host_mib(text) == 338  # 0.33 * 1024 = 337.92 -> 338


def test_parse_pinned_absent_none() -> None:
    assert parse_pinned_host_mib("no pinned line here\n") is None


# ------------------------------------------------------------------- the row


def test_host_events_row_frozen_extra_forbid() -> None:
    row = HostEventsRow(
        arm_id="arm",
        label="probe1",
        since="2026-01-01T00:00:00+00:00",
        xid_events=0,
        oom_events=0,
        hung_task_events=0,
        pinned_host_mib=0,
        pinned_source="GGML_CUDA_NO_PINNED",
    )
    with pytest.raises(ValidationError):
        row.arm_id = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        HostEventsRow(
            arm_id="arm",
            label="p",
            since="s",
            xid_events=0,
            oom_events=0,
            hung_task_events=0,
            pinned_host_mib=None,
            pinned_source="nope",  # type: ignore[arg-type]
        )


def test_contract_keys_are_the_four_fields() -> None:
    assert CONTRACT_KEYS == ("xid_events", "oom_events", "hung_task_events", "pinned_host_mib")
    assert set(CONTRACT_KEYS) <= set(HostEventsRow.model_fields)


# ----------------------------------------------------------------------- CLI


def _kernel_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "kern.log"
    path.write_text(text)
    return path


def test_json_prints_exactly_contract_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from gpumod.benchmarks import host_events

    rc = host_events.main(
        [
            "--since",
            "2026-01-01T00:00:00+00:00",
            "--kernel-log-file",
            str(_kernel_file(tmp_path, "NVRM: Xid 79\n")),
            "--engine",
            "llamacpp",
            "--json",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert set(data) == set(CONTRACT_KEYS)
    assert data["xid_events"] == 1
    assert data["pinned_host_mib"] == 0


def test_jsonl_appends_full_row(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from gpumod.benchmarks import host_events

    out = tmp_path / "host_events.jsonl"
    args = [
        "--since",
        "2026-01-01T00:00:00+00:00",
        "--kernel-log-file",
        str(_kernel_file(tmp_path, "clean\n")),
        "--arm-id",
        "arm",
        "--label",
        "probe1",
        "--jsonl",
        str(out),
    ]
    assert host_events.main(args) == 0
    assert host_events.main(args) == 0
    lines = out.read_text().splitlines()
    assert len(lines) == 2
    row = json.loads(lines[1])
    assert row["arm_id"] == "arm"
    assert row["label"] == "probe1"
    assert row["since"] == "2026-01-01T00:00:00+00:00"
    assert row["xid_events"] == 0
    assert row["pinned_host_mib"] is None
    assert row["pinned_source"] == "unknown"


def test_engine_log_gives_pinned_engine_log_source(tmp_path: Path) -> None:
    from gpumod.benchmarks import host_events

    out = tmp_path / "host_events.jsonl"
    engine_log = tmp_path / "engine.log"
    engine_log.write_text("experts: 128 in VRAM (8.00 GiB), 32 in pinned host memory (2.50 GiB)\n")
    rc = host_events.main(
        [
            "--since",
            "2026-01-01T00:00:00+00:00",
            "--kernel-log-file",
            str(_kernel_file(tmp_path, "clean\n")),
            "--engine-log",
            str(engine_log),
            "--engine",
            "strata",
            "--arm-id",
            "arm",
            "--label",
            "probe1",
            "--jsonl",
            str(out),
        ]
    )
    assert rc == 0
    row = json.loads(out.read_text().splitlines()[-1])
    assert row["pinned_host_mib"] == 2560
    assert row["pinned_source"] == "engine_log"


def test_llamacpp_without_engine_log_zero_no_pinned(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from gpumod.benchmarks import host_events

    out = tmp_path / "host_events.jsonl"
    rc = host_events.main(
        [
            "--since",
            "2026-01-01T00:00:00+00:00",
            "--kernel-log-file",
            str(_kernel_file(tmp_path, "clean\n")),
            "--engine",
            "llamacpp",
            "--arm-id",
            "arm",
            "--label",
            "probe1",
            "--jsonl",
            str(out),
        ]
    )
    assert rc == 0
    row = json.loads(out.read_text())
    assert row["pinned_host_mib"] == 0
    assert row["pinned_source"] == "GGML_CUDA_NO_PINNED"


def test_strata_without_pinned_line_none_unknown(tmp_path: Path) -> None:
    from gpumod.benchmarks import host_events

    out = tmp_path / "host_events.jsonl"
    engine_log = tmp_path / "engine.log"
    engine_log.write_text("startup ok\n")
    rc = host_events.main(
        [
            "--since",
            "2026-01-01T00:00:00+00:00",
            "--kernel-log-file",
            str(_kernel_file(tmp_path, "clean\n")),
            "--engine-log",
            str(engine_log),
            "--engine",
            "strata",
            "--arm-id",
            "arm",
            "--label",
            "probe1",
            "--jsonl",
            str(out),
        ]
    )
    assert rc == 0
    row = json.loads(out.read_text())
    assert row["pinned_host_mib"] is None
    assert row["pinned_source"] == "unknown"


def test_unreadable_kernel_log_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from gpumod.benchmarks import host_events

    missing = tmp_path / "does-not-exist.log"
    rc = host_events.main(
        [
            "--since",
            "2026-01-01T00:00:00+00:00",
            "--kernel-log-file",
            str(missing),
            "--engine",
            "llamacpp",
            "--json",
        ]
    )
    assert rc == 2
    assert "error" in capsys.readouterr().err


def test_since_without_offset_exit_2(tmp_path: Path) -> None:
    from gpumod.benchmarks import host_events

    rc = host_events.main(
        [
            "--since",
            "2026-01-01T00:00:00",
            "--kernel-log-file",
            str(_kernel_file(tmp_path, "x\n")),
            "--json",
        ]
    )
    assert rc == 2


def test_file_kernel_log_reads_text(tmp_path: Path) -> None:
    path = _kernel_file(tmp_path, "NVRM: Xid 79\n")
    assert FileKernelLog(path).since("2026-01-01T00:00:00+00:00") == "NVRM: Xid 79\n"


def test_journalctl_kernel_log_uses_list_argv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from types import SimpleNamespace

    captured: dict[str, list[str]] = {}

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        captured["argv"] = argv
        return SimpleNamespace(returncode=0, stdout="boot\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert JournalctlKernelLog().since("2026-01-01T00:00:00+00:00") == "boot\n"
    assert captured["argv"] == [
        "journalctl",
        "-k",
        "-b",
        "all",
        "--since",
        "2026-01-01T00:00:00+00:00",
        "-o",
        "short-iso",
        "--no-pager",
    ]


def test_journalctl_failure_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess
    from types import SimpleNamespace

    import gpumod.benchmarks.host_events as he

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout="", stderr="no journal access")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(he.KernelLogError, match="journalctl"):
        JournalctlKernelLog().since("2026-01-01T00:00:00+00:00")
