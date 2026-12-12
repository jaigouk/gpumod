"""Host kernel-log reading and Xid/OOM/hung-task counting (gpumod-ht3l).

Moved verbatim out of the benchmarks package's ``host_events`` module so the
production slot watchdog (gpumod-4vcz) no longer depends on bench code; that
module re-exports these names for the bench CLI, ``decision.py`` and older callers.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class KernelEvents:
    xid_events: int
    oom_events: int
    hung_task_events: int


def scan_kernel_log(text: str) -> KernelEvents:
    """Count the kernel signals in ``text`` (one line counts at most once each).

    An Xid is a line in either NVIDIA driver format: the proprietary/open module's
    ``NVRM: Xid`` or the ``nvidia_rs`` module's ``GSP-RM error log: Xid``
    (gpumod-64zl). A bare ``Xid`` token is not enough: NIC drivers log ``XID``.
    The count is Xid *lines*, not faults (one fault can log several lines); the
    only deciding consumer (``decision.py``) tests ``!= 0``, so that is safe.
    """
    xid_events = 0
    oom_events = 0
    hung_task_events = 0
    for line in text.splitlines():
        if "NVRM: Xid" in line or "GSP-RM error log: Xid" in line:
            xid_events += 1
        if "Out of memory: Killed process" in line or "oom-kill:" in line:
            oom_events += 1
        if "blocked for more than" in line and "seconds" in line:
            hung_task_events += 1
    return KernelEvents(xid_events, oom_events, hung_task_events)


class KernelLogError(RuntimeError):
    """The kernel log could not be read (never reported as zero events)."""


class KernelLogSource(Protocol):
    def since(self, iso_ts: str) -> str:
        """The kernel log text for events since ``iso_ts``."""
        ...


class JournalctlKernelLog:
    """``journalctl -k -b all --since <ts> -o short-iso --no-pager`` (list argv, no shell).

    ``-k`` alone implies ``--boot=0``, which silently drops every earlier boot;
    ``-b all`` makes ``--since`` the only bound, so a window spanning reboots is
    scanned whole (gpumod-t90k). The read is bounded by ``timeout_s``: on expiry
    ``subprocess.run`` kills journalctl and a :class:`KernelLogError` is raised.
    """

    def __init__(self, timeout_s: float = 30.0) -> None:
        self._timeout_s = timeout_s

    def since(self, iso_ts: str) -> str:
        argv = [
            "journalctl",
            "-k",
            "-b",
            "all",
            "--since",
            iso_ts,
            "-o",
            "short-iso",
            "--no-pager",
        ]
        try:
            result = subprocess.run(  # noqa: S603 - fixed argv, controlled input
                argv,
                capture_output=True,
                text=True,
                check=False,
                timeout=self._timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            msg = f"journalctl timed out after {self._timeout_s:g} s"
            raise KernelLogError(msg) from exc
        if result.returncode != 0:
            raise KernelLogError(
                f"journalctl failed (rc={result.returncode}): {result.stderr.strip()}"
            )
        return result.stdout


class FileKernelLog:
    """A kernel-log file (tests, offline re-analysis); ``--since`` is recorded, not applied."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def since(self, iso_ts: str) -> str:
        return self._path.read_text()
