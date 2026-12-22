#!/usr/bin/env python3
"""Co-residency verification for the ASR burst (gpumod-njtb, Step 7 / G8).

With the single-slot coding member running, run ONE transcribe-cli CUDA smoke
and measure the VRAM burst with the libcuda probe (works on this host despite
the broken nvidia-smi/NVML — the CUDA driver API is fine).

Applies the pre-registered co-residency rule (one margin, stated once):
    gemma_usage + transcribe_peak + 1000 <= measured_total
which is equivalent to: free VRAM AFTER the smoke >= --expect-free-mb
(default 1000). If the rule fires, the preset falls back to the Q6_K GGUF
(model_path + vram_mb 2700), re-render (QG5), re-measure — see the ticket.

Contention refusal (NOT a second gate margin): before the smoke, the script
refuses to run when free VRAM < --burst-estimate-mb (default 2900, the
ticket's own burst estimate) + expect_free_mb — attempting the burst in that
state could not pass the rule and would contend with the resident GPU owner
(one-owner rule). Refusal exits 1 with a "run after the single-slot cutover"
message; pass --burst-estimate-mb 0 in the operator window to force the real
measurement.

Host probe note (gpumod-njtb, 2026-12-22): VRAMTracker WORKS under nvdriver
via pynvml — only the interactive nvidia-smi CLI is broken ("Unknown Error").
Ticket design D7's "VRAM preflight is non-blocking by construction on this
host" premise therefore does NOT hold while the tracker can query: the ASR
preflight VRAM check is error-severity until the single-slot cutover frees
VRAM (free ≈2646 MiB under multi2 vs 3712 required → rc=1; expected ≈4600
free post-cutover → passes). The libcuda probe below stays as the
independent, NVML-free cross-check.

All invocations are routed through scripts/safe-run.sh (the CLI burst is an
unbounded-allocation risk class):
    ./scripts/safe-run.sh --mem 10G --time 600 -- uv run python \
        scripts/verify_transcribe_coresidency.py --expect-free-mb 1000

The LAST stdout line is the machine-readable verdict:
    coresident-ok transcribe_peak=<X>MiB free_after=<Y>MiB
Exit 0 only when the CLI succeeded AND free_after >= expect.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

_HOME = Path(os.environ.get("HOME", "~")).expanduser()
_DEFAULT_BIN = _HOME / "bin" / "transcribe.cpp" / "build" / "bin" / "transcribe-cli"
_DEFAULT_MODEL = (
    _HOME / "bin" / "models" / "cohere-transcribe-2.0" / "cohere-transcribe-2.0-Q8_0.gguf"
)
_DEFAULT_WAV = _HOME / "bin" / "transcribe.cpp" / "samples" / "jfk.wav"
_DEFAULT_EXPECT_FREE_MB = 1000  # the pre-registered rule's margin
_DEFAULT_BURST_ESTIMATE_MB = 2900  # contention-refusal threshold, NOT a gate margin


def _free_vram_mib() -> int:
    """Free VRAM in MiB via the libcuda primary-context probe (no NVML).

    cuMemGetInfo is scoped to the CURRENT context; retaining the device's
    primary context and querying inside it reports device-wide free/total.
    """
    lib = ctypes.CDLL("libcuda.so.1")
    rc = lib.cuInit(0)
    if rc != 0:
        msg = f"cuInit failed rc={rc}"
        raise RuntimeError(msg)
    device = ctypes.c_int()
    rc = lib.cuDeviceGet(ctypes.byref(device), 0)
    if rc != 0:
        msg = f"cuDeviceGet failed rc={rc}"
        raise RuntimeError(msg)
    ctx = ctypes.c_void_p()
    rc = lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), device)
    if rc != 0:
        msg = f"cuDevicePrimaryCtxRetain failed rc={rc}"
        raise RuntimeError(msg)
    try:
        rc = lib.cuCtxSetCurrent(ctx)
        if rc != 0:
            msg = f"cuCtxSetCurrent failed rc={rc}"
            raise RuntimeError(msg)
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        rc = lib.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
        if rc != 0:
            msg = f"cuMemGetInfo_v2 failed rc={rc}"
            raise RuntimeError(msg)
        return free.value // (1024 * 1024)
    finally:
        lib.cuCtxSetCurrent(None)
        lib.cuDevicePrimaryCtxRelease(device)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bin", type=Path, default=_DEFAULT_BIN, help="transcribe-cli path")
    parser.add_argument("--model", type=Path, default=_DEFAULT_MODEL, help="GGUF model path")
    parser.add_argument("--wav", type=Path, default=_DEFAULT_WAV, help="16 kHz mono WAV input")
    parser.add_argument(
        "--language",
        default="en",
        help="BCP-47 language hint passed as -l (auto-language yields no label)",
    )
    parser.add_argument(
        "--expect-free-mb",
        type=int,
        default=_DEFAULT_EXPECT_FREE_MB,
        help=(
            "minimum free VRAM after the smoke (MiB); the pre-registered "
            "co-residency rule's margin (default %(default)s)"
        ),
    )
    parser.add_argument(
        "--burst-estimate-mb",
        type=int,
        default=_DEFAULT_BURST_ESTIMATE_MB,
        help=(
            "contention-refusal threshold (MiB): refuse to start the smoke "
            "when free VRAM < burst_estimate + expect_free_mb. NOT a gate "
            "margin — the gate margin is --expect-free-mb. 0 disables the "
            "refusal (default %(default)s)"
        ),
    )
    return parser.parse_args()


def _fail(msg: str, code: int) -> NoReturn:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)


def _probe_free_mib() -> tuple[int, str]:
    try:
        return _free_vram_mib(), ""
    except (OSError, RuntimeError) as exc:
        return -1, str(exc)


def _run_smoke(args: argparse.Namespace) -> str:
    """Run the CLI smoke, print the transcript; raise SystemExit(1) on failure."""
    cmd = [
        str(args.bin),
        "-m",
        str(args.model),
        "-l",
        args.language,
        "--timestamps",
        "word",
        "-q",
        str(args.wav),
    ]
    print(f"smoke: {' '.join(cmd)}", file=sys.stderr)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        _fail(
            f"transcribe-cli failed rc={proc.returncode}\n"
            f"stdout tail:\n{proc.stdout[-2000:]}\nstderr tail:\n{proc.stderr[-2000:]}",
            1,
        )
    text_line = next(
        (line[6:] for line in proc.stdout.splitlines() if line.startswith("text: ")),
        None,
    )
    if text_line is None:
        _fail(f"no 'text:' line in transcribe-cli stdout:\n{proc.stdout[-2000:]}", 1)
    print(f"transcript: {text_line}")
    return text_line or ""


def main() -> int:
    args = _parse_args()
    for label, path in (("transcribe-cli", args.bin), ("model", args.model), ("wav", args.wav)):
        if not Path(path).is_file():
            _fail(f"{label} not found: {path}", 2)

    free_before, probe_err = _probe_free_mib()
    if free_before < 0:
        _fail(f"VRAM probe failed: {probe_err}", 2)

    if args.burst_estimate_mb > 0:
        needed = args.burst_estimate_mb + args.expect_free_mb
        if free_before < needed:
            _fail(
                f"free VRAM {free_before} MiB < burst estimate "
                f"{args.burst_estimate_mb} + expect {args.expect_free_mb} = "
                f"{needed} MiB — attempting the smoke could not pass the "
                "pre-registered rule and would contend with the resident GPU "
                "owner (one-owner rule). Run after the single-slot cutover "
                "(mode code-16gb), or override with --burst-estimate-mb 0 in "
                "the operator window",
                1,
            )

    _run_smoke(args)

    free_after, probe_err = _probe_free_mib()
    if free_after < 0:
        _fail(f"VRAM probe failed: {probe_err}", 2)

    transcribe_peak = max(free_before - free_after, 0)
    verdict = "coresident-ok" if free_after >= args.expect_free_mb else "coresident-fail"
    # LAST line — machine-readable verdict (G8 evidence).
    print(f"{verdict} transcribe_peak={transcribe_peak}MiB free_after={free_after}MiB")
    if verdict == "coresident-fail":
        _fail(
            f"free_after {free_after} MiB < expect {args.expect_free_mb} MiB — "
            "pre-registered rule fired: apply the Q6_K fallback "
            "(model_path + vram_mb 2700), re-render (QG5), re-measure",
            1,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
