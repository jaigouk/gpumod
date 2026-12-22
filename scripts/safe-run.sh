#!/usr/bin/env bash
# safe-run.sh — run a command under a hard memory ceiling with swap disabled, so a
# runaway allocation is SIGKILLed inside its own cgroup instead of thrashing swap
# and freezing the host.
#
# Why: this host has a large swap file. An unbounded allocation (a bad binary read,
# a runaway helper, a model load gone wrong) does not get OOM-killed — the kernel
# swaps, the machine stops responding, and nothing is written to the kernel log
# before the hard reboot. A systemd user scope with MemoryMax= and MemorySwapMax=0
# converts that class of failure into an immediate kill of the offending process
# tree, leaving the desktop alive.
#
# Usage:
#   scripts/safe-run.sh [--mem 1G] [--time 600] -- <command> [args...]
#   SAFE_MEM=2G SAFE_TIME=1800 scripts/safe-run.sh -- python3 helper.py
#
# Env:
#   SAFE_MEM   memory ceiling (default 1G) — the scope's MemoryMax
#   SAFE_TIME  wall-clock limit in seconds (default 600; 0 = no limit)
# Exit:
#   the command's own exit status; 137 (SIGKILL) means the memory ceiling fired.
set -euo pipefail

MEM=${SAFE_MEM:-1G}
TIME=${SAFE_TIME:-600}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --mem)
            [ "$#" -ge 2 ] || { echo "safe-run: --mem needs a value" >&2; exit 2; }
            MEM="$2"
            shift 2
            ;;
        --time)
            [ "$#" -ge 2 ] || { echo "safe-run: --time needs a value" >&2; exit 2; }
            TIME="$2"
            shift 2
            ;;
        -h | --help)
            sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done

if [ "$#" -eq 0 ]; then
    echo "usage: $(basename "$0") [--mem 1G] [--time 600] -- <command> [args...]" >&2
    echo "safe-run: no command given" >&2
    exit 2
fi

if command -v systemd-run >/dev/null 2>&1 && systemctl --user ping >/dev/null 2>&1; then
    props=(-p "MemoryMax=$MEM" -p "MemorySwapMax=0")
    if [ "$TIME" != "0" ]; then
        props+=(-p "RuntimeMaxSec=$TIME")
    fi
    exec systemd-run --user --scope --quiet "${props[@]}" -- "$@"
fi

# Fallback (no user systemd session): address-space limit + timeout. Less exact than
# a cgroup (it counts virtual, not resident, memory) but still bounded.
bytes=$(numfmt --from=iec "$MEM" 2>/dev/null || echo 1073741824)
if [ "$TIME" != "0" ] && command -v timeout >/dev/null 2>&1; then
    set -- timeout "$TIME" "$@"
fi
(
    ulimit -v $((bytes / 1024)) || true
    exec "$@"
)
