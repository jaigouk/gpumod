"""Tests for the host kernel-log reader (gpumod-ht3l; moved from gpumod.benchmarks.host_events)."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING, Any

import pytest

from gpumod.services.kernel_log import (
    FileKernelLog,
    JournalctlKernelLog,
    KernelEvents,
    KernelLogError,
    scan_kernel_log,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestScan:
    def test_scan_counts_both_xid_formats(self) -> None:
        text = (
            "kernel: NVRM: Xid (PCI:0000:01:00): 79, GPU has fallen off the bus.\n"
            "kernel: nvidia_rs: GSP-RM error log: Xid 13, Graphics SM Warp Exception\n"
            "kernel: ixgbe 0000:02:00.0: XID mismatch on queue 3"
        )
        assert scan_kernel_log(text) == KernelEvents(2, 0, 0)

    def test_scan_counts_oom_and_hung_tasks(self) -> None:
        text = (
            "kernel: Out of memory: Killed process 1234 (llama-server)\n"
            "kernel: oom-kill:constraint=CONSTRAINT_NONE\n"
            "kernel: INFO: task kworker:12 blocked for more than 122 seconds."
        )
        assert scan_kernel_log(text) == KernelEvents(0, 2, 1)

    def test_scan_empty_is_zero(self) -> None:
        assert scan_kernel_log("") == KernelEvents(0, 0, 0)


class TestJournalctl:
    def test_journalctl_argv_fixed_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[Any] = []

        def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="line\n", stderr="")

        monkeypatch.setattr("gpumod.services.kernel_log.subprocess.run", fake_run)
        assert JournalctlKernelLog().since("2026-12-12T00:00:00+01:00") == "line\n"
        assert seen == [
            [
                "journalctl",
                "-k",
                "-b",
                "all",
                "--since",
                "2026-12-12T00:00:00+01:00",
                "-o",
                "short-iso",
                "--no-pager",
            ]
        ]

    def test_journalctl_nonzero_raises_kernel_log_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no access")

        monkeypatch.setattr("gpumod.services.kernel_log.subprocess.run", fake_run)
        with pytest.raises(KernelLogError, match="rc=1"):
            JournalctlKernelLog().since("2026-12-12T00:00:00+01:00")

    def test_journalctl_scans_all_boots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """``-k`` implies ``--boot=0``; ``-b all`` must follow it (gpumod-t90k item 6)."""
        seen: list[list[str]] = []

        def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        monkeypatch.setattr("gpumod.services.kernel_log.subprocess.run", fake_run)
        JournalctlKernelLog().since("2026-12-11T16:00:00+01:00")
        argv = seen[0]
        k = argv.index("-k")
        assert argv[k + 1 : k + 3] == ["-b", "all"]

    def test_journalctl_passes_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[dict[str, Any]] = []

        def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen.append(kwargs)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        monkeypatch.setattr("gpumod.services.kernel_log.subprocess.run", fake_run)
        JournalctlKernelLog().since("2026-12-12T00:00:00+01:00")
        JournalctlKernelLog(timeout_s=5.0).since("2026-12-12T00:00:00+01:00")
        assert [kw["timeout"] for kw in seen] == [30.0, 5.0]

    def test_journalctl_timeout_raises_kernel_log_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

        monkeypatch.setattr("gpumod.services.kernel_log.subprocess.run", fake_run)
        with pytest.raises(KernelLogError, match="timed out"):
            JournalctlKernelLog(timeout_s=0.5).since("2026-12-12T00:00:00+01:00")


class TestFileKernelLog:
    def test_reads_whole_file(self, tmp_path: Path) -> None:
        f = tmp_path / "k.log"
        f.write_text("NVRM: Xid 79\n")
        assert FileKernelLog(f).since("ignored") == "NVRM: Xid 79\n"


class TestCompatibility:
    def test_host_events_reexports_same_objects(self) -> None:
        from gpumod.benchmarks import host_events
        from gpumod.services import kernel_log

        for name in (
            "KernelEvents",
            "scan_kernel_log",
            "KernelLogError",
            "KernelLogSource",
            "JournalctlKernelLog",
            "FileKernelLog",
        ):
            assert getattr(host_events, name) is getattr(kernel_log, name), name
