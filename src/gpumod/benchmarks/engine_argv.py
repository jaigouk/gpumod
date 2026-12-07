"""Engine launch argv verification (gpumod-n40t.5).

Proves that the flags a benchmark protocol expects (e.g. Strata's
``--vram-reserve=<MiB>``) actually reached the engine process argv — the bqt2
smoke found a silent launcher no-op only by hand. Every engine process in the
unit's **cgroup** is checked recursively: the Strata GPU process
(``strata-q4-lite``) is a child of ``server.py``, so the systemd unit's
MainPID is the wrong process.

The resulting :class:`LaunchCheckRow` is a typed, frozen row for C6b's
``D/smoke/launch_checks.jsonl``. It never carries argv — argv contains model
paths under the home directory.

Evaluating the row (safety policy) is R2's job
(:mod:`gpumod.benchmarks.decision`); merging rows is C6b's probe script's.

CLI::

    python -m gpumod.benchmarks.engine_argv \\
        (--protocol P --arm ID | --engine E --expect TOKEN...) --unit U \\
        [--wait S] [--jsonl OUT]

Exit codes: 0 ok; 1 missing engine process or a missing token; 2 usage error.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from gpumod.benchmarks.protocol import (
    BenchProtocol,
    load_protocol,
)
from gpumod.benchmarks.protocol import (
    arm as protocol_arm,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

ENGINE_BINARIES: Mapping[str, tuple[str, ...]] = {
    "llamacpp": ("llama-server",),
    "strata": ("strata-q4-lite",),
    "vllm": ("vllm",),
}
Engine = Literal["llamacpp", "strata", "vllm"]


class ProcSource(Protocol):
    """How the verifier sees running processes (systemd in prod, fakes in tests)."""

    def unit_pids(self, unit: str) -> list[int]:
        """Every pid in the unit's cgroup, recursive."""
        ...

    def argv(self, pid: int) -> tuple[str, ...]:
        """``/proc/<pid>/cmdline`` split on NUL."""
        ...


def flag_present(argv: Sequence[str], token: str) -> bool:
    """Is ``token`` present in ``argv``?

    ``--flag`` matches a bare ``--flag`` or any ``--flag=...``;
    ``--flag=value`` matches ``--flag=value`` or the adjacent form
    ``("--flag", "value")``. Both token and argv entries split on the first
    ``=`` only (``--override-kv=a=b`` has value ``a=b``).
    """
    name, sep, value = token.partition("=")
    for i, entry in enumerate(argv):
        entry_name, entry_sep, entry_value = entry.partition("=")
        if entry_name != name:
            continue
        if not sep:
            return True
        if entry_sep:
            if entry_value == value:
                return True
        elif i + 1 < len(argv) and argv[i + 1] == value:
            return True
    return False


def find_engine_processes(
    unit: str, engine: str, src: ProcSource
) -> list[tuple[int, tuple[str, ...]]]:
    """Every process in ``unit`` whose argv[0] basename is one of ``engine``'s binaries."""
    binaries = ENGINE_BINARIES[engine]
    out: list[tuple[int, tuple[str, ...]]] = []
    for pid in src.unit_pids(unit):
        argv = src.argv(pid)
        if argv and Path(argv[0]).name in binaries:
            out.append((pid, argv))
    return out


class LaunchCheckRow(BaseModel):
    """One launch-time argv verification (``D/smoke/launch_checks.jsonl``).

    Never carries argv: it contains model paths under the home directory.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    ts: str  # UTC ISO
    arm_id: str | None = None
    unit: str
    engine: Engine
    pid: int | None = None  # None when no engine process was found
    expected: tuple[str, ...]
    missing: tuple[str, ...]
    ok: bool


def verify(
    unit: str,
    engine: Engine,
    expected: Sequence[str],
    src: ProcSource,
    *,
    arm_id: str | None = None,
    now: Callable[[], datetime] | None = None,
) -> LaunchCheckRow:
    """Verify ``expected`` tokens against every engine process in ``unit``."""
    timestamp = (now or (lambda: datetime.now(UTC)))().isoformat()
    procs = find_engine_processes(unit, engine, src)
    expected_tuple = tuple(expected)
    if not procs:
        return LaunchCheckRow(
            ts=timestamp,
            arm_id=arm_id,
            unit=unit,
            engine=engine,
            pid=None,
            expected=expected_tuple,
            missing=expected_tuple,
            ok=False,
        )
    missing: set[str] = set()
    for _, argv in procs:
        missing.update(token for token in expected_tuple if not flag_present(argv, token))
    return LaunchCheckRow(
        ts=timestamp,
        arm_id=arm_id,
        unit=unit,
        engine=engine,
        pid=procs[0][0],
        expected=expected_tuple,
        missing=tuple(sorted(missing)),
        ok=not missing,
    )


class CgroupV1Error(RuntimeError):
    """The host is not running the unified (cgroup v2) hierarchy."""


class SystemdProcSource:
    """Real ProcSource: systemctl --user + the unit's cgroup.procs tree."""

    def __init__(self, *, cgroup_root: Path | None = None) -> None:
        self._cgroup_root = cgroup_root if cgroup_root is not None else Path("/sys/fs/cgroup")

    def control_group(self, unit: str) -> str | None:
        """The unit's ControlGroup path (relative to the cgroup root), or None."""
        result = subprocess.run(  # noqa: S603 - fixed argv, controlled input
            ["systemctl", "--user", "show", "-p", "ControlGroup", "--value", "--", unit],  # noqa: S607 - resolved via PATH
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip() or None

    def unit_pids(self, unit: str) -> list[int]:
        if not (self._cgroup_root / "cgroup.controllers").exists():
            raise CgroupV1Error(
                f"{self._cgroup_root} is not a cgroup v2 (unified) hierarchy; "
                "gpumod requires cgroup v2"
            )
        cg = self.control_group(unit)
        if cg is None:
            return []
        # systemctl returns an absolute-looking path ("/user.slice/..."); a
        # leading "/" would make pathlib discard the cgroup root.
        root = self._cgroup_root / cg.lstrip("/")
        pids: list[int] = []
        if root.is_dir():
            for procs_file in sorted(root.rglob("cgroup.procs")):
                for line in procs_file.read_text().split():
                    try:
                        pids.append(int(line))
                    except ValueError:
                        continue
        return pids

    def argv(self, pid: int) -> tuple[str, ...]:
        data = Path(f"/proc/{pid}/cmdline").read_bytes()
        return tuple(part.decode(errors="replace") for part in data.split(b"\0") if part)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m gpumod.benchmarks.engine_argv",
        description="Verify expected engine flags reached the engine argv (read-only).",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--protocol", type=Path, help="bench protocol YAML")
    mode.add_argument("--engine", choices=sorted(ENGINE_BINARIES), help="engine key")
    parser.add_argument("--arm", help="arm id in the protocol (with --protocol)")
    parser.add_argument(
        "--expect",
        nargs="+",
        action="extend",
        default=[],
        help="expected argv tokens (repeatable, with --engine)",
    )
    parser.add_argument("--unit", required=True, help="systemd --user unit name")
    parser.add_argument("--wait", type=int, default=0, metavar="S", help="poll seconds")
    parser.add_argument("--jsonl", type=Path, help="append row.model_dump_json() to this file")
    return parser


def _resolve_check(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[Engine, tuple[str, ...], str | None]:
    if args.protocol is not None:
        if not args.arm:
            parser.error("--protocol requires --arm")
        protocol: BenchProtocol = load_protocol(args.protocol)
        arm_protocol = protocol_arm(protocol, args.arm)
        if not arm_protocol.expected_flags:
            parser.error(f"nothing to verify: arm {args.arm!r} has an empty expected_flags list")
        return arm_protocol.engine, arm_protocol.expected_flags, args.arm
    if not args.expect:
        parser.error("--engine requires --expect TOKEN...")
    engine: Engine = args.engine
    return engine, tuple(args.expect), None


def main(argv: Sequence[str] | None = None, *, src: ProcSource | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        source = src if src is not None else SystemdProcSource()
        try:
            engine, expected, arm_id = _resolve_check(args, parser)
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
    except SystemExit as exit_exc:  # argparse usage errors already printed
        return int(exit_exc.code) if isinstance(exit_exc.code, int) else 2
    deadline = time.monotonic() + max(args.wait, 0)
    while True:
        try:
            row = verify(args.unit, engine, expected, source, arm_id=arm_id)
        except CgroupV1Error as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        except OSError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        if row.ok or time.monotonic() >= deadline:
            break
        time.sleep(1)
    sys.stdout.write(row.model_dump_json() + "\n")
    if args.jsonl is not None:
        with args.jsonl.open("a") as handle:
            handle.write(row.model_dump_json() + "\n")
    return 0 if row.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
