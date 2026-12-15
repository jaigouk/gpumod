#!/usr/bin/env python3
"""Coherence check for one spike completion (gpumod-jzmv, D3).

The model continues `def is_prime(n: int) -> bool:`; the continuation is untrusted,
so it is executed under `bwrap --unshare-net --die-with-parent` (net isolation works
on this host; `unshare --user` does not) in an empty temp cwd, inside `python3 -I`,
with a 10 s timeout. Asserts is_prime on {0, 1, 2, 3, 4, 97, 100}.

Usage: coherence_check.py <response_text_file>. Exit 0 = coherent.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

CASES = [
    ("0", "False"),
    ("1", "False"),
    ("2", "True"),
    ("3", "True"),
    ("4", "False"),
    ("97", "True"),
    ("100", "False"),
]

# the completion prompt the response continues (D3); the model may return the
# body only (already indented) or a full def — handle both
PROMPT = 'def is_prime(n: int) -> bool:\n    """Return True if n is prime."""\n'


def strip_fences(text: str) -> str:
    if "```" in text:
        parts = text.split("```")
        for part in parts[1::2]:
            if part.lstrip().startswith(("python\n", "py\n", "\n")) or len(parts) == 2:
                return part.removeprefix("python\n").removeprefix("py\n")
        return text
    return text


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: coherence_check.py <response_text_file>")
    code = strip_fences(Path(sys.argv[1]).read_text())
    if "def is_prime" not in code:
        code = PROMPT + code
    runner = (
        code
        + "\n"
        + "\n".join(f"assert is_prime({n}) is {v}, {n!r}" for n, v in CASES)
        + "\nprint('COHERENCE-OK')\n"
    )

    with tempfile.TemporaryDirectory(prefix="dsv41-coherence-") as tmp:
        runner_path = Path(tmp) / "runner.py"
        runner_path.write_text(runner)
        cmd = [
            "bwrap",
            "--unshare-net",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",  # noqa: S108 - bwrap mount, not a python tempdir
            # the host tmpdir must be visible INSIDE the sandbox or --chdir fails
            # ("Can't chdir to /tmp/dsv41-...") and every response scores incoherent;
            # later mounts win, so this specific dir overlays the empty tmpfs and the
            # untrusted code still sees nothing else under /tmp
            "--bind",
            tmp,
            tmp,
            "--chdir",
            tmp,
            "python3",
            "-I",
            "runner.py",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=tmp)
        except subprocess.TimeoutExpired:
            print("COHERENCE-FAIL timeout", file=sys.stderr)
            return 1
    if proc.returncode != 0 or "COHERENCE-OK" not in proc.stdout:
        print(f"COHERENCE-FAIL rc={proc.returncode} {proc.stderr[:400]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
