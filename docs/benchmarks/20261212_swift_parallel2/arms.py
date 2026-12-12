"""Derive the gpumod-r1av arms from the installed code-mode unit.

Operator ruling 2026-12-12: do not change the model name or the port. Every arm is the
production unit's own ExecStart (``swift-qwen4-35b-gsq-iq3xxs-xhigh-code``, :7140, prod
``--alias``) with only the flags under test changed, plus ``--host 127.0.0.1`` so no LAN
client reaches an arm during the exclusive window. Pinned by
``tests/unit/test_bench_swift_parallel2_arms.py``.

CLI::

    python arms.py --unit ~/.config/systemd/user/<prod>.service --arm b --print
    python arms.py --unit ... --arm b --launch   # systemd-run --user, unit r1av-arm-b

``--launch`` starts the arm as a transient user unit (own cgroup, so
``gpumod.benchmarks.engine_argv --unit r1av-arm-<x>`` can verify its argv) with a 60 s
stop timeout, after which systemd SIGKILLs (the 2026-12-11 wedge ignored SIGTERM).
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

WINDOW_HOST = "127.0.0.1"

# arm -> (flag, value) replacements, then tokens appended. "0" is the 1-slot reference.
# Since gpumod-7ggy.2 the prod unit itself carries --parallel 2 -kvu, so arm_command first
# strips the unified-KV flags from the base and arm 0 sets --parallel 1 explicitly.
ARMS: dict[str, tuple[dict[str, str], list[str]]] = {
    "0": ({"--parallel": "1"}, []),
    "a": ({"--parallel": "2"}, []),
    "b": ({"--parallel": "2"}, ["-kvu"]),
    "c": ({"--parallel": "2"}, ["-kvu", "--kv-unified-per-slot", "196608"]),
}


def parse_unit(text: str) -> tuple[dict[str, str], list[str]]:
    """Return (Environment= vars, ExecStart argv) of a rendered llama.cpp unit."""
    env: dict[str, str] = {}
    exec_lines: list[str] | None = None
    collecting = False
    for raw in text.splitlines():
        line = raw.strip()
        if collecting and exec_lines is not None:
            exec_lines.append(line.rstrip("\\").strip())
            collecting = line.endswith("\\")
            continue
        if line.startswith("Environment="):
            for item in shlex.split(line.removeprefix("Environment=")):
                key, _, value = item.partition("=")
                env[key] = value
        elif line.startswith("ExecStart="):
            exec_lines = [line.removeprefix("ExecStart=").rstrip("\\").strip()]
            collecting = line.endswith("\\")
    if exec_lines is None:
        raise ValueError("no ExecStart= line in unit")
    return env, shlex.split(" ".join(exec_lines))


def _set(argv: list[str], flag: str, value: str) -> list[str]:
    if flag not in argv:
        raise ValueError(f"{flag} not in prod argv; refusing to invent it")
    out = list(argv)
    out[out.index(flag) + 1] = value
    return out


def _strip_kv_unified(argv: list[str]) -> list[str]:
    """Drop ``-kvu`` and ``--kv-unified-per-slot <n>`` so each arm adds its own."""
    out: list[str] = []
    skip = False
    for tok in argv:
        if skip:
            skip = False
        elif tok == "--kv-unified-per-slot":
            skip = True
        elif tok != "-kvu":
            out.append(tok)
    return out


def arm_command(unit_text: str, arm: str) -> tuple[dict[str, str], list[str]]:
    """(env, argv) for ``arm``: prod argv, host pinned to loopback, the arm's flag diff."""
    replace, append = ARMS[arm]
    env, argv = parse_unit(unit_text)
    argv = _set(_strip_kv_unified(argv), "--host", WINDOW_HOST)
    for flag, value in replace.items():
        argv = _set(argv, flag, value)
    return env, [*argv, *append]


def systemd_run_argv(arm: str, env: dict[str, str], argv: list[str]) -> list[str]:
    cmd = ["systemd-run", "--user", f"--unit=r1av-arm-{arm}", "--property=TimeoutStopSec=60"]
    cmd += [f"--setenv={k}={v}" for k, v in env.items()]
    return [*cmd, *argv]


def main(args: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--unit", type=Path, required=True)
    p.add_argument("--arm", choices=list(ARMS), required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print", action="store_true")
    mode.add_argument("--launch", action="store_true")
    ns = p.parse_args(args)
    env, argv = arm_command(ns.unit.read_text(), ns.arm)
    cmd = systemd_run_argv(ns.arm, env, argv)
    if ns.print:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
