"""The hard-suite pilot window script under a PATH shim (gpumod-t7rl, H3).

Every host command the script could mutate the host with (``systemctl``, ``install``,
``uv`` -> ``gpumod`` / harness, ``curl`` to a model port) is replaced by a shim that
appends its argv to a log; ``nvidia-smi`` and ``journalctl`` return canned output.
``PILOT_DIR``, ``XDG_RUNTIME_DIR``, ``UNIT_DIR`` and the eGPU paths point into a tmp
dir, so even the live-mode tests touch nothing real.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
PILOT = REPO / "docs" / "benchmarks" / "20261212_hard_suite_pilot"
SCRIPT = PILOT / "run_window.sh"
PI = "qwen38-27b-pi-q4xl-mtp-nb"
INC = "swift-qwen4-35b-gsq-iq3xxs-xhigh"
PREREG = ("PREREG.md", "protocol.yaml", "hard_protocol.yaml", "items_A.json", "run_window.sh")

_SHIM = """#!/usr/bin/env bash
printf '%s' "{name}" >> "$SHIM_LOG"; printf ' %s' "$@" >> "$SHIM_LOG"; printf '\\n' >> "$SHIM_LOG"
{body}
"""

_BODIES = {
    "systemctl": textwrap.dedent(
        """\
        args=" $* "
        case "$args" in
          *" -p RefuseManualStart "*) echo yes ;;
          *" -p MainPID "*) echo 4242 ;;
          *" is-active -q "*) exit 0 ;;
          *" is-active "*) echo active ;;
        esac
        exit 0
        """
    ),
    "nvidia-smi": textwrap.dedent(
        """\
        case " $* " in
          *--query-compute-apps*) ;;
          *memory.used*) echo 1000 ;;
          *memory.total*) echo 24564 ;;
        esac
        exit 0
        """
    ),
    "journalctl": textwrap.dedent(
        """\
        case " $* " in *" -k "*)
          n=$(( $(cat "$SHIM_STATE/jk" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$SHIM_STATE/jk"
          if [ -n "$XID_AFTER" ] && [ "$n" -gt "$XID_AFTER" ]; then
            echo "kernel: NVRM: Xid (PCI:0000:01:00): 79, GPU has fallen off the bus."
          fi ;;
        esac
        exit 0
        """
    ),
    "curl": textwrap.dedent(
        """\
        case " $* " in *" -w "*) printf 200 ;; esac
        exit 0
        """
    ),
    "uv": textwrap.dedent(
        """\
        # `harness pin` really edits the (tmp) hard protocol so the script sees C pinned.
        if [[ " $* " == *" gpumod.benchmarks.hard.harness pin "* ]]; then
          pinned="sha256:$(printf 'a%.0s' $(seq 64))"; prev=""
          for a in "$@"; do
            [ "$prev" = "--hard-protocol" ] && sed -i "s/sha256:0\\{64\\}/$pinned/" "$a"
            prev="$a"; done
        fi
        exit 0
        """
    ),
    "install": "exit 0\n",
    "sleep": "exec /bin/sleep 0.01\n",
}

MUTATING = re.compile(
    r"^(systemctl .*\b(start|stop|restart|daemon-reload|reset-failed)\b"
    r"|install "
    r"|uv run gpumod "
    r"|uv run python -m gpumod\.benchmarks\.hard\.harness (items|pin|run) "
    r"|curl )"
)


@dataclass
class Env:
    tmp: Path
    pilot: Path
    log: Path
    env: dict[str, str]

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def iso(self) -> str:
        f = self.pilot / "isolation.log"
        return f.read_text() if f.exists() else ""


def _tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(str(f.relative_to(d)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


@pytest.fixture
def shim(tmp_path: Path) -> Env:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in _BODIES.items():
        f = bin_dir / name
        f.write_text(_SHIM.format(name=name, body=body))
        f.chmod(0o755)
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    for name in PREREG:
        shutil.copy(PILOT / name, pilot / name)
    units = tmp_path / "units"
    units.mkdir()
    for unit in (PI, INC):
        (units / f"{unit}.service").write_text("[Service]\n")
    integrity = tmp_path / "integrity.sh"
    integrity.write_text("#!/usr/bin/env bash\necho ' 0 passes corrupted'\necho 'VERDICT: PASS'\n")
    integrity.chmod(0o755)
    state = tmp_path / "state"
    state.mkdir()
    (tmp_path / "xdg").mkdir()
    log = tmp_path / "calls.log"
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": os.environ.get("HOME", str(tmp_path)),
        "SHIM_LOG": str(log),
        "SHIM_STATE": str(state),
        "PILOT_DIR": str(pilot),
        "UNIT_DIR": str(units),
        "XDG_RUNTIME_DIR": str(tmp_path / "xdg"),
        "EGPU_INTEGRITY": str(integrity),
        "EGPU_MARKER": str(tmp_path / "no-such-marker"),
        "MIN_MEMAVAIL_MIB": "0",
        "PAUSE": "0",
        "WATCH_INTERVAL": "0.01",
        "TMPDIR": str(tmp_path),
    }
    return Env(tmp_path, pilot, log, env)


def _run(e: Env, **extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 (fixed argv: bash + the committed script)
        ["bash", str(SCRIPT)],
        env={**e.env, **extra},
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        cwd=REPO,
    )


# --------------------------------------------------------------------------- dry run


def test_dry_run_makes_no_mutating_systemd_gpumod_or_harness_call(shim: Env) -> None:
    r = _run(shim, DRY_RUN="1")
    assert r.returncode == 0, r.stdout + r.stderr
    bad = [c for c in shim.calls() if MUTATING.match(c)]
    assert bad == []
    # the mutating steps were planned (printed), not executed
    for needle in (
        "DRY-RUN: install -D",
        "DRY-RUN: systemctl --user stop gpumod-llama-swap.service",
        "DRY-RUN: uv run gpumod mode switch blank",
        f"DRY-RUN: uv run gpumod service start {PI}",
        "gpumod.benchmarks.hard.harness pin",
        "gpumod.benchmarks.hard.harness run",
        "DRY-RUN: uv run gpumod mode switch code",
    ):
        assert needle in r.stdout, needle
    assert "### DONE" in r.stdout


def test_dry_run_writes_nothing_under_pilot_dir(shim: Env) -> None:
    before = _tree_hash(shim.pilot)
    r = _run(shim, DRY_RUN="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert _tree_hash(shim.pilot) == before
    assert not (shim.pilot / "isolation.log").exists()
    assert list((shim.tmp / "xdg").iterdir()) == []  # no drop-in installed


# --------------------------------------------------------------------------- live mode (shimmed)


def test_live_mode_refuses_without_ack_clients_off_before_any_mutation(shim: Env) -> None:
    r = _run(shim, DRY_RUN="0")
    assert r.returncode != 0
    assert [c for c in shim.calls() if MUTATING.match(c)] == []
    assert not any(c.startswith("uv ") for c in shim.calls())
    iso = shim.iso()
    assert "RUN_BEGIN dry_run=0 ack_clients_off=0" in iso
    assert " ABORT set ACK_CLIENTS_OFF=1" in iso
    assert "BLOCK installed" not in iso
    assert "mode switch" not in r.stdout


def test_blocked_units_are_llama_swap_and_both_members(shim: Env) -> None:
    r = _run(shim, DRY_RUN="1")
    assert r.returncode == 0, r.stdout + r.stderr
    installed = re.findall(
        r"DRY-RUN: install -D .*/([^/]+)\.service\.d/99-bench-block\.conf", r.stdout
    )
    assert installed == [
        "gpumod-llama-swap",
        "swift-qwen4-35b-gsq-iq3xxs-xhigh-code",
        "qwen38-27b-pi-q4xl-mtp",
    ]
    text = SCRIPT.read_text()
    assert 'BLOCKED_UNITS=("$LLAMA_SWAP" "$PROD" "$PI_PROD")' in text
    body = text[text.index("isolation (mutating)") :]
    assert (
        body.index("block_units") < body.index("stop_llama_swap") < body.index("mode switch blank")
    )


def test_restore_checks_7145_and_7140_health(shim: Env) -> None:
    r = _run(shim, DRY_RUN="0", ACK_CLIENTS_OFF="1")
    assert r.returncode == 0, r.stdout + r.stderr
    iso = shim.iso()
    assert re.search(r"RESTORE \S+ /health=200 llama-swap :7140 /health=200", iso)
    assert "UNBLOCK removed" in iso
    assert "RUN_BEGIN dry_run=0 ack_clients_off=1" in iso
    assert "EGPU_INTEGRITY rc=0" in iso
    assert re.search(r"GPU after blank: compute_pids=\[ *\]", iso)
    assert not re.search(r" (XID|CONTAMINATION|CONTAMINATED|ABORT) ", iso)
    calls = shim.calls()
    curls = [c for c in calls if c.startswith("curl ")]
    assert any("http://127.0.0.1:7145/health" in c for c in curls)
    assert any("http://127.0.0.1:7140/health" in c for c in curls)
    # order: arms pi then incumbent; C pinned before any scored run; restore at the end
    harness = [c for c in calls if "gpumod.benchmarks.hard.harness" in c]
    kinds = [re.search(r"harness (\w+)", c).group(1) for c in harness]  # type: ignore[union-attr]
    assert kinds == ["verify", "items", "pin", "run", "run", "run", "run"]
    runs = [c for c in harness if "hard.harness run " in c]
    assert [(PI in c, " --suite A " in c) for c in runs] == [
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ]
    assert "--ctx-size 163840" in runs[1]
    assert "--ctx-size 262144" in runs[3]
    assert "--counter server --base-url http://127.0.0.1:7128" in harness[1]
    starts = [c for c in calls if c.startswith("uv run gpumod service start")]
    assert starts == [f"uv run gpumod service start {PI}", f"uv run gpumod service start {INC}"]
    assert calls.index(next(c for c in calls if "mode switch code" in c)) > calls.index(
        f"uv run gpumod service stop {INC}"
    )
    assert "systemctl --user start gpumod-llama-swap.service" in calls
    assert "/home/" not in iso


def test_xid_delta_stops_the_arm_and_aborts(shim: Env) -> None:
    r = _run(shim, DRY_RUN="0", ACK_CLIENTS_OFF="1", XID_AFTER="1")
    assert r.returncode != 0
    iso = shim.iso()
    assert f" XID {PI} delta=1" in iso
    assert f" ABORT Xid during arm {PI}" in iso
    calls = shim.calls()
    assert f"systemctl --user stop {PI}.service" in calls
    assert not any("hard.harness run " in c for c in calls)  # nothing scored after the Xid
    assert not any(f"service start {INC}" in c for c in calls)  # the next arm never starts
    assert "UNBLOCK removed" in iso  # the trap still restores the host
    assert any("mode switch code" in c for c in calls)
