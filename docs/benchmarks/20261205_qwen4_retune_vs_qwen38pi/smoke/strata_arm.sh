#!/usr/bin/env bash
# gpumod-bqt2.2 Strata launcher (shared with the C4 screen): rewrite the run config with
# setup.sh --no-start, check a MemAvailable floor, then start Strata's server as a transient
# user unit. The GPU process (strata-q4-lite) is a child of server.py inside the unit's cgroup,
# so `systemctl --user stop <unit>` (KillMode=control-group) stops both.
#
#   UNIT    transient unit name = registry id           (default qwen4-35b-a3b-strata-bal)
#   MODEL   Compact|Balanced|Ultra                       (default Balanced)
#   CTX     --context                                    (default 196608)
#   KV      --kv                                         (default int8)
#   MTP     --mtp on|off|auto                            (default on)
#   LOOP    --loop on|off (on forces MTP off, one slot)   (default off)
#   EFFORT  --effort off|low|high|xhigh (config default)  (default high)
#   RESERVE setup's --vram-reserve-mib (default unset). MEASURED NO-OP for the Balanced build:
#           setup persists it in the config (user_args) but the engine argv never carries it
#           (strata-q4-lite's own flag is --vram-reserve). When unset it is stripped from the
#           config again, because setup would otherwise re-apply the previous value.
#   PAR     setup's --parallel. MEASURED NO-OP: the engine still ran 2 slots at 131072/98304.
#   SRV_PAR server.py --parallel N (engine slots for this run, config unchanged)  (default unset;
#           server picked 1 slot at 196608, 2 at 131072/98304, 3 at 65536)
#   PORT    (default 7130)
#
# Floor (epic pushback 9): MemAvailable >= PLE size + 1024 + 2048 MiB, from the file size.
# No --open / browser; host 127.0.0.1; memlock is NOT raised (PREP section 4).
# Usage: [CTX=.. MTP=.. LOOP=.. EFFORT=..] strata_arm.sh start|stop
set -euo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
S="$HOME/bin/strata-v0.2.28"
UNIT="${UNIT:-qwen4-35b-a3b-strata-bal}"
MODEL="${MODEL:-Balanced}"; PORT="${PORT:-7130}"
CFG="strata-qwen4-35b-a3b-$(echo "$MODEL" | tr '[:upper:]' '[:lower:]').json"
PLE="$HOME/bin/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf"

case "${1:?start|stop}" in
  stop)
    systemctl --user stop "$UNIT" 2>/dev/null || true
    for _ in $(seq 1 30); do pgrep -x strata-q4-lite >/dev/null || break; timeout 2 tail -f /dev/null; done
    if pgrep -x strata-q4-lite >/dev/null; then echo "strata-q4-lite survived the unit stop" >&2; exit 1; fi
    ;;
  start)
    if systemctl --user is-active --quiet "$UNIT" || pgrep -x strata-q4-lite >/dev/null; then
      echo "a Strata server is already running" >&2; exit 1
    fi
    cd "$S"
    ./setup.sh --family qwen4-35b-a3b --model "$MODEL" \
      --data-dir "$S/data" --models-dir "$HOME/bin/models" \
      --context "${CTX:-196608}" --kv "${KV:-int8}" --mtp "${MTP:-on}" --effort "${EFFORT:-high}" \
      --loop "${LOOP:-off}" --vision no --host 127.0.0.1 --port "$PORT" \
      ${RESERVE:+--vram-reserve-mib "$RESERVE"} ${PAR:+--parallel "$PAR"} --yes --no-start --no-browser
    if [ -z "${RESERVE:-}" ]; then
      python3 -I - "$S/terminal/$CFG" <<'PY'
import json, sys
p = sys.argv[1]; d = json.load(open(p))
def strip(a):
    out, i = [], 0
    while i < len(a):
        if a[i] == "--vram-reserve-mib": i += 2; continue
        out.append(a[i]); i += 1
    return out
for k in ("args", "args_written", "user_args"):
    if isinstance(d.get(k), list): d[k] = strip(d[k])
json.dump(d, open(p, "w"), indent=1)
PY
    fi
    need=$(( $(stat -c %s "$PLE") / 1048576 + 1024 + 2048 ))
    have=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$have" -lt "$need" ]; then echo "MemAvailable $have MiB < floor $need MiB" >&2; exit 3; fi
    echo "MemAvailable $have MiB >= floor $need MiB"
    systemd-run --user --unit="$UNIT" --collect -p KillMode=control-group -p TimeoutStopSec=60 \
      --working-directory="$S/terminal" -- \
      "$S/terminal/.venv/bin/python" serve/server.py --engine strata --config "$CFG" --port "$PORT" \
      ${SRV_PAR:+--parallel "$SRV_PAR"}
    ;;
  *) echo "usage: strata_arm.sh start|stop" >&2; exit 2 ;;
esac
