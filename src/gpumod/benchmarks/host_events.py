"""Host-event scanning for max-ctx probes (gpumod-n40t.5).

During a ``stress_probe``-style max-ctx probe this counts the kernel signals
(GPU Xid faults in either driver format, ``NVRM: Xid`` or nvidia_rs's
``GSP-RM error log: Xid``; OOM kills; hung tasks) since a given instant, and reads the Strata
engine log's pinned-host-memory figure (NVIDIA page-locking is invisible to
``VmPin``/``Mlocked``, so the engine-reported number is the honest one; llama.cpp
under gpumod runs ``GGML_CUDA_NO_PINNED=1`` and reports 0 by construction).

The four :data:`CONTRACT_KEYS` field names are the contract with R2's
``decision.ProbeFacts`` (which joins host-event rows by ``(arm_id, label)``) —
keep them exact. Evaluating the row is R2's job; merging rows into the bench
records is C6b's probe script's (it appends to ``D/host_events.jsonl`` and never
edits ``probes.jsonl``).

CLI::

    python -m gpumod.benchmarks.host_events --since ISO \\
        [--kernel-log-file F] [--engine-log F] [--engine E]
        (--json | --arm-id A --label L --jsonl OUT)

Exit 0 on a successful scan, 2 if the kernel log is unreadable (an unreadable
log is never zero events) or on a usage error.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Sequence

Engine = Literal["llamacpp", "strata", "vllm"]
PinnedSource = Literal["engine_log", "GGML_CUDA_NO_PINNED", "unknown"]
CONTRACT_KEYS = ("xid_events", "oom_events", "hung_task_events", "pinned_host_mib")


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


_PINNED_RE = re.compile(r"experts:.*in pinned host memory \(([0-9]+(?:\.[0-9]+)?) GiB\)")


def parse_pinned_host_mib(engine_log: str) -> int | None:
    """The **last** Strata ``experts: ... in pinned host memory`` line, GiB -> MiB, ceil."""
    matches = _PINNED_RE.findall(engine_log)
    if not matches:
        return None
    return math.ceil(float(matches[-1]) * 1024)


class KernelLogError(RuntimeError):
    """The kernel log could not be read (never reported as zero events)."""


class KernelLogSource(Protocol):
    def since(self, iso_ts: str) -> str:
        """The kernel log text for events since ``iso_ts``."""
        ...


class JournalctlKernelLog:
    """``journalctl -k --since <ts> -o short-iso --no-pager`` (list argv, no shell)."""

    def since(self, iso_ts: str) -> str:
        result = subprocess.run(  # noqa: S603 - fixed argv, controlled input
            ["journalctl", "-k", "--since", iso_ts, "-o", "short-iso", "--no-pager"],  # noqa: S607 - resolved via PATH
            capture_output=True,
            text=True,
            check=False,
        )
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


class HostEventsRow(BaseModel):
    """One host-event row (``D/host_events.jsonl``); R2 joins it by ``(arm_id, label)``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm_id: str
    label: str
    since: str
    xid_events: int
    oom_events: int
    hung_task_events: int
    pinned_host_mib: int | None
    pinned_source: PinnedSource


def _pinned_without_log(engine: str | None) -> tuple[int | None, PinnedSource]:
    """The pinned figure without an engine log: llama.cpp is 0 by construction."""
    if engine == "llamacpp":
        return 0, "GGML_CUDA_NO_PINNED"
    return None, "unknown"


def _pinned(engine: str | None, engine_log: Path | None) -> tuple[int | None, PinnedSource]:
    if engine_log is None:
        return _pinned_without_log(engine)
    value = parse_pinned_host_mib(engine_log.read_text())
    if value is not None:
        return value, "engine_log"
    return _pinned_without_log(engine)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m gpumod.benchmarks.host_events",
        description="Scan kernel events and the engine's pinned-host figure (read-only).",
    )
    parser.add_argument("--since", required=True, help="ISO timestamp with an offset")
    parser.add_argument(
        "--kernel-log-file", type=Path, help="kernel log file (else journalctl -k)"
    )
    parser.add_argument("--engine-log", type=Path, help="engine log file (pinned host figure)")
    parser.add_argument("--engine", choices=("llamacpp", "strata", "vllm"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--json", action="store_true", help="print exactly the CONTRACT_KEYS")
    mode.add_argument("--arm-id", help="row arm id (writes a full HostEventsRow)")
    parser.add_argument("--label", help="row label (required with --arm-id)")
    parser.add_argument("--jsonl", type=Path, help="output row file (required with --arm-id)")
    return parser


def _validate_since(value: str) -> bool:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.arm_id and (not args.label or not args.jsonl):
        parser.error("--arm-id requires --label and --jsonl")
    if not _validate_since(args.since):
        sys.stderr.write(f"error: --since must be an ISO timestamp with an offset: {args.since}\n")
        return 2
    source: KernelLogSource = (
        FileKernelLog(args.kernel_log_file)
        if args.kernel_log_file is not None
        else JournalctlKernelLog()
    )
    try:
        text = source.since(args.since)
        pinned_host_mib, pinned_source = _pinned(args.engine, args.engine_log)
    except (KernelLogError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    events = scan_kernel_log(text)
    if args.json:
        values = {
            "xid_events": events.xid_events,
            "oom_events": events.oom_events,
            "hung_task_events": events.hung_task_events,
            "pinned_host_mib": pinned_host_mib,
        }
        sys.stdout.write(json.dumps(values) + "\n")
        return 0
    row = HostEventsRow(
        arm_id=args.arm_id,
        label=args.label,
        since=args.since,
        xid_events=events.xid_events,
        oom_events=events.oom_events,
        hung_task_events=events.hung_task_events,
        pinned_host_mib=pinned_host_mib,
        pinned_source=pinned_source,
    )
    with args.jsonl.open("a") as handle:
        handle.write(row.model_dump_json() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
