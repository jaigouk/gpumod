"""Execution oracle for suite C haystacks (gpumod-1p96, E3a).

Ground truth is never computed from the generator's model alone: the
generated package is written to a temporary directory, imported in a fresh
isolated interpreter (``-I -S -B``), and every chain's function is called.
The executed answers must agree with the generator model and must differ from
every decoy answer, otherwise the haystack is refused (:class:`OracleError`,
an infrastructure failure that is never scored).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from gpumod.benchmarks.hard.suite_c.generator import Haystack, SuiteCError

ORACLE_TIMEOUT_S: Final = 60.0
_STDERR_TAIL: Final = 2000

# Runs in the child interpreter. Reads the spec from stdin, imports every
# module of the package, calls each chain's function and prints a JSON list
# as the last stdout line.
_DRIVER: Final = """\
import importlib
import json
import sys

spec = json.loads(sys.stdin.read())
sys.path.insert(0, spec["root"])
package = spec["package"]
for name in spec["modules"]:
    importlib.import_module(package + "." + name)
results = []
for module, function, arg in spec["calls"]:
    results.append(getattr(sys.modules[package + "." + module], function)(arg))
sys.stdout.write("\\n" + json.dumps(results) + "\\n")
sys.stdout.flush()
"""


class OracleError(SuiteCError):
    """The package could not be executed, or execution disagrees with the model."""


@dataclass(frozen=True)
class VerifiedHaystack:
    """A haystack whose three answers were obtained by executing it."""

    haystack: Haystack
    answers: tuple[int, int, int]


def _tail(text: str) -> str:
    return text[-_STDERR_TAIL:]


def _parse(stdout: str, stderr: str, n_calls: int) -> tuple[int, ...]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise OracleError(f"oracle printed nothing; stderr: {_tail(stderr)}")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise OracleError(
            f"oracle output is not JSON ({exc}): {lines[-1][:200]!r}; stderr: {_tail(stderr)}"
        ) from exc
    if not isinstance(payload, list) or len(payload) != n_calls:
        raise OracleError(f"oracle returned {payload!r}, expected {n_calls} results")
    for value in payload:
        if type(value) is not int:
            raise OracleError(f"oracle returned a non-int result: {value!r}")
    return tuple(payload)


def execute_chains(h: Haystack, *, timeout_s: float = ORACLE_TIMEOUT_S) -> tuple[int, ...]:
    """Import every module of ``h`` in a subprocess and call each chain's function.

    Raises:
        OracleError: non-zero exit, timeout, non-JSON output, or a non-int result.
    """
    with tempfile.TemporaryDirectory(prefix="gpumod-suitec-") as root:
        package_dir = Path(root) / h.package
        package_dir.mkdir()
        (package_dir / "__init__.py").write_text("", encoding="utf-8")
        for module in h.modules:
            (package_dir / f"{module.name}.py").write_text(module.source, encoding="utf-8")
        spec = {
            "root": root,
            "package": h.package,
            "modules": [m.name for m in h.modules],
            "calls": [[c.module, c.function, c.arg] for c in h.chains],
        }
        try:
            proc = subprocess.run(  # noqa: S603 (fixed argv; spec goes via stdin)
                [sys.executable, "-I", "-S", "-B", "-c", _DRIVER],
                input=json.dumps(spec),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=root,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else exc.stderr or ""
            raise OracleError(
                f"oracle timed out after {timeout_s}s; stderr: {_tail(stderr)}"
            ) from exc
    if proc.returncode != 0:
        raise OracleError(f"oracle exited with {proc.returncode}; stderr: {_tail(proc.stderr)}")
    return _parse(proc.stdout, proc.stderr, len(h.chains))


def verify_haystack(h: Haystack, *, timeout_s: float = ORACLE_TIMEOUT_S) -> VerifiedHaystack:
    """Execute ``h`` and check every answer against the model and the decoys.

    Raises:
        OracleError: execution failed, an executed answer disagrees with the
            generator model, or an executed answer equals a decoy answer.
    """
    executed = execute_chains(h, timeout_s=timeout_s)
    for k, (chain, answer) in enumerate(zip(h.chains, executed, strict=True)):
        if answer != chain.expected:
            raise OracleError(
                f"chain {k}: generator model and execution disagree "
                f"(model {chain.expected}, executed {answer})"
            )
        if answer in chain.decoy_answers:
            raise OracleError(
                f"chain {k}: executed answer {answer} equals a decoy answer {chain.decoy_answers}"
            )
    return VerifiedHaystack(haystack=h, answers=(executed[0], executed[1], executed[2]))
