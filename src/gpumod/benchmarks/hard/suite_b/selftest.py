"""Offline selftest of suite B through the full agent path (gpumod-evnw, G5).

No server and no network. For every variant of every family, :func:`run_item`
is driven by two in-module scripted clients over the real bwrap sandbox: the
reference client reads a file, writes the family's reference patch with the
``write`` tool and stops (must score 1.0, no error); the no-op client stops at
once (must score 0.0, no error).

Run as ``python -m gpumod.benchmarks.hard.suite_b.selftest [--count N]
[--seed S] [--families B1,B2]``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import TYPE_CHECKING, Any

from gpumod.benchmarks.hard.suite_b import FAMILIES
from gpumod.benchmarks.hard.suite_b.agent import ChatTurn, ToolCall, run_item
from gpumod.benchmarks.hard.suite_b.sandbox import BwrapSandbox, SandboxUnavailable
from gpumod.benchmarks.hard.suite_b.task import DEFAULT_VARIANTS, build_family_tasks

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from gpumod.benchmarks.hard.suite_b.task import BTaskFamily


class _Scripted:
    """A ``ToolChatClient`` replaying fixed turns, then a final message."""

    def __init__(self, turns: Sequence[ChatTurn]) -> None:
        self._turns = list(turns)

    async def chat(
        self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], **_: Any
    ) -> ChatTurn:
        return self._turns.pop(0) if self._turns else ChatTurn(content="Done.")


def reference_client(patch: Mapping[str, str]) -> _Scripted:
    """Reads the first patched file, then writes every patched file in one turn."""
    first = sorted(patch)[0]
    read = ToolCall("r0", "read", json.dumps({"path": first}))
    writes = tuple(
        ToolCall(f"w{n}", "write", json.dumps({"path": path, "content": source}))
        for n, (path, source) in enumerate(sorted(patch.items()))
    )
    return _Scripted([ChatTurn("", (read,)), ChatTurn("", writes)])


def noop_client() -> _Scripted:
    return _Scripted([])


async def _family(family: BTaskFamily, *, seed: int, count: int, sandbox: BwrapSandbox) -> bool:
    fid = family.family_id
    tasks = build_family_tasks(family, seed=seed, count=count)
    ref_ok = noop_ok = 0
    for task in tasks:
        ref = await run_item(reference_client(family.reference_patch(task)), task, sandbox=sandbox)
        noop = await run_item(noop_client(), task, sandbox=sandbox)
        good_ref = ref.score == 1.0 and ref.error is None
        good_noop = noop.score == 0.0 and noop.error is None
        ref_ok += good_ref
        noop_ok += good_noop
        if not (good_ref and good_noop):
            sys.stdout.write(
                f"{task.task_id}: reference={ref.score:.3f} ({ref.error}) "
                f"noop={noop.score:.3f} ({noop.error}) failed={ref.meta['failed_tests']}\n"
            )
    n = len(tasks)
    sys.stdout.write(f"{fid} selftest: {ref_ok}/{n} reference=1.0, {noop_ok}/{n} noop=0.0\n")
    return ref_ok == noop_ok == n


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m gpumod.benchmarks.hard.suite_b.selftest")
    parser.add_argument("--count", type=int, default=DEFAULT_VARIANTS, help="variants per family")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--families", default=",".join(sorted(FAMILIES)))
    return parser.parse_args(argv)


async def _run(family_ids: Sequence[str], *, seed: int, count: int) -> bool:
    sandbox = BwrapSandbox()
    ok = True
    for fid in family_ids:
        ok &= await _family(FAMILIES[fid], seed=seed, count=count, sandbox=sandbox)
    return ok


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selftest; 0 on success, 1 on any failure (printed)."""
    args = _parse(argv)
    family_ids = [f.strip() for f in args.families.split(",") if f.strip()]
    unknown = [f for f in family_ids if f not in FAMILIES]
    if unknown or not family_ids or args.count < 1:
        sys.stdout.write(f"selftest FAILED: unknown suite B family {unknown} or empty selection\n")
        return 1
    try:
        ok = asyncio.run(_run(family_ids, seed=args.seed, count=args.count))
    except (SandboxUnavailable, ValueError) as exc:
        sys.stdout.write(f"selftest FAILED: {type(exc).__name__}: {exc}\n")
        return 1
    sys.stdout.write("selftest ok\n" if ok else "selftest FAILED\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
