#!/usr/bin/env bash
# gpumod-r1av: --parallel 2 spike on the eGPU host, ONE exclusive GPU window.
#
# Operator ruling 2026-12-12: no new port and no new model name. Every arm runs the
# installed prod code unit's own ExecStart (:7140, --alias swift-qwen4-35b-gsq-iq3xxs-xhigh-code)
# via arms.py, as a transient user unit r1av-arm-<x>, with only the flags under test changed
# and --host 127.0.0.1 so no LAN client reaches an arm. Arms, in this order:
#   0  prod argv (1-slot reference)      a  --parallel 2 (split: 131072 per slot)
#   b  a + -kvu (one shared 262144 pool, + pool-full test)
#   c  b + --kv-unified-per-slot 196608
# Isolation copies screen/run_screen.sh of 20261212_swift_gsq_iq3xxs_vs_qwen38pi: prod
# blocked (RefuseManualStart drop-in) before mode blank, integrity gate, per-arm watchdog
# (foreign compute PID -> CONTAMINATION; kernel Xid delta in any driver format -> stop the
# arm, copy its rows to *.xid.<arm>, ABORT: launch-note constraint 6, comment on gpumod-fibk).
#
# USAGE (inside `tmux new -s bench`; monitor from a SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261212_swift_parallel2/run_window.sh
#   ACK_CLIENTS_OFF=1 bash docs/benchmarks/20261212_swift_parallel2/run_window.sh \
#       2>&1 | tee -a docs/benchmarks/20261212_swift_parallel2/run.log
#   ARMS="b" ...   run a subset (default "0 a b c").
#
# OPERATOR STEPS (the agent has no sudo; the script pauses for each, PAUSE=0 skips):
#   - before: LAN apps + daily GPU agents stopped (then ACK_CLIENTS_OFF=1);
#     /run/egpu-link-unsafe absent; the script runs the integrity checker (as the screen run).
#   - per arm: page-cold load: `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`.
# Restore (trap): stop arm unit, unblock, `gpumod mode switch code`, restart llama-swap if
#   it was running, then member /health and LAN-port /health.
#
# gpumod-no7z.2 (2026-12-12): llama-swap owns LAN :7140 and the code unit is a loopback
#   member on :7145 (arms inherit the unit's --port). `mode switch blank` is no longer
#   isolation by itself: llama-swap restarts a member on the next LAN request. So the
#   window blocks (RefuseManualStart) llama-swap AND both members, stops llama-swap before
#   blank, and the trap restores llama-swap.
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

DRY_RUN="${DRY_RUN:-0}"; PAUSE="${PAUSE:-1}"; WATCH_INTERVAL="${WATCH_INTERVAL:-15}"
ARMS="${ARMS:-0 a b c}"
D=docs/benchmarks/20261212_swift_parallel2
SP="$(mktemp -d)"
if [ "$DRY_RUN" = "1" ]; then OUT="$SP/artifacts"; ISO="$SP/isolation.log"  # dry run writes nothing in the repo
else OUT="$D/artifacts"; ISO="$D/isolation.log"; fi
mkdir -p "$OUT"; RES="$OUT/results.jsonl"; HE="$OUT/host_events.jsonl"
PROD=swift-qwen4-35b-gsq-iq3xxs-xhigh-code; PORT=7145; MODE=code  # PORT: the member's loopback port
PI=qwen38-27b-pi-q4xl-mtp
LLAMA_SWAP=gpumod-llama-swap; LAN_PORT=7140
BLOCKED_UNITS=("$LLAMA_SWAP" "$PROD" "$PI")  # llama-swap first: it would restart members
LLAMA_SWAP_WAS_ACTIVE=0
UNITFILE="$HOME/.config/systemd/user/$PROD.service"
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
dropin_dir() { echo "$XDG_RUNTIME_DIR/systemd/user/$1.service.d"; }
BASE="http://127.0.0.1:$PORT"

ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
run() { if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: $*"; else "$@"; fi; }
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
pause() { [ "$PAUSE" = "1" ] && [ "$DRY_RUN" != "1" ] && read -r -p ">>> OPERATOR: $* then press Enter " _; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_total_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
main_pid() { systemctl --user show -p MainPID --value "$1.service" 2>/dev/null; }
xid_count() { journalctl -k -b --no-pager -q 2>/dev/null | grep -c Xid || true; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
is_descendant() { local p="$1"; while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do
  [ "$p" = "$2" ] && return 0; p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"; done; return 1; }

BLOCK_ACTIVE=0; WD_PID=""; CUR=""; CLEANED=0
block_units() {  # RefuseManualStart on llama-swap + both members (gpumod-no7z.2)
  printf '[Unit]\nRefuseManualStart=yes\n' > "$SP/99-bench-block.conf"
  BLOCK_ACTIVE=1
  for u in "${BLOCKED_UNITS[@]}"; do
    run install -D -m 0644 "$SP/99-bench-block.conf" "$(dropin_dir "$u")/99-bench-block.conf" \
      || die "BLOCK install failed for $u"
  done
  run systemctl --user daemon-reload
  [ "$DRY_RUN" = "1" ] && return 0
  for u in "${BLOCKED_UNITS[@]}"; do
    [ "$(systemctl --user show -p RefuseManualStart --value "$u.service")" = "yes" ] || die "BLOCK not effective on $u"
  done
  iso "BLOCK installed (RefuseManualStart=yes on ${BLOCKED_UNITS[*]})"
}
unblock_units() {
  [ "$BLOCK_ACTIVE" = "1" ] || return 0
  for u in "${BLOCKED_UNITS[@]}"; do
    run rm -f "$(dropin_dir "$u")/99-bench-block.conf"; run rmdir --ignore-fail-on-non-empty "$(dropin_dir "$u")"
  done
  run systemctl --user daemon-reload
  BLOCK_ACTIVE=0; iso "UNBLOCK removed the drop-ins on ${BLOCKED_UNITS[*]}"
}
stop_llama_swap() {  # before blank: otherwise a LAN request restarts a member mid-window
  systemctl --user is-active -q "$LLAMA_SWAP.service" && LLAMA_SWAP_WAS_ACTIVE=1
  run systemctl --user stop "$LLAMA_SWAP.service"
  iso "LLAMA_SWAP stopped (was_active=$LLAMA_SWAP_WAS_ACTIVE)"
}
watchdog() {  # $1=arm unit
  local u="$1" peak=0 seen=" " used main pid xn
  while :; do
    used="$(gpu_used_mib)"; if [ -n "$used" ] && [ "$used" -gt "$peak" ] 2>/dev/null; then peak="$used"; echo "$peak" > "$SP/peak_$u"; fi
    main="$(main_pid "$u")"
    if [ -n "$main" ] && [ "$main" != "0" ]; then
      for pid in $(compute_pids); do
        is_descendant "$pid" "$main" && continue
        case "$seen" in *" $pid "*) continue ;; esac
        seen="$seen$pid "; touch "$SP/contam_$u"
        iso "CONTAMINATION $u foreign_pid=$pid comm=$(cat "/proc/$pid/comm" 2>/dev/null || echo '?')"
      done
    fi
    xn="$(xid_count)"
    if [ "${xn:-0}" -gt "$XIDBASE" ] && [ ! -f "$SP/xid_$u" ]; then
      touch "$SP/xid_$u"; iso "XID $u delta=$((xn - XIDBASE)): stopping $u"
      systemctl --user stop "$u.service" >/dev/null 2>&1
    fi
    sleep "$WATCH_INTERVAL"
  done
}
stop_arm() {  # $1=unit
  [ -n "$1" ] || return 0
  run systemctl --user stop "$1.service"; run systemctl --user reset-failed "$1.service" 2>/dev/null
  iso "ARM_STOP $1"
}
cleanup() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null
  stop_arm "$CUR"; unblock_units
  echo "### restore: mode switch $MODE $(ts)"
  run uv run gpumod mode switch "$MODE" > "$SP/restore.log" 2>&1
  [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ] && run systemctl --user start "$LLAMA_SWAP.service"
  if [ "$DRY_RUN" != "1" ]; then
    for _ in $(seq 1 60); do curl -sf "$BASE/health" >/dev/null && break; sleep 5; done
    lan="n/a"
    if [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ]; then
      for _ in $(seq 1 12); do curl -sf "http://127.0.0.1:$LAN_PORT/health" >/dev/null && break; sleep 5; done
      lan="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$LAN_PORT/health")"
    fi
    iso "RESTORE $PROD /health=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/health") llama-swap :$LAN_PORT /health=$lan (operator: check from a LAN client, restart LAN apps + agents)"
  fi
  iso "RUN_END contamination_lines=$(grep -c CONTAMINATION "$ISO") xid_now=$(xid_count) base=$XIDBASE"
  rm -rf "$SP"
}
trap cleanup EXIT
# shellcheck disable=SC2064  # $sig is meant to expand now, once per signal
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig"; done

# ------------------------------------------------------------------- pre-window
[ -r "$UNITFILE" ] || die "prod unit file missing: run gpumod template install first"
XIDBASE="$(xid_count)"
iso "RUN_BEGIN dry_run=$DRY_RUN arms=[$ARMS] driver=$(head -1 /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1) nvidia_rs=$(lsmod | grep -c nvidia_rs) xidbase=$XIDBASE"
if [ "${ACK_CLIENTS_OFF:-0}" != "1" ] && [ "$DRY_RUN" != "1" ]; then
  die "set ACK_CLIENTS_OFF=1 after the LAN apps and daily GPU agents are stopped"
fi
block_units
stop_llama_swap
run uv run gpumod mode switch blank > "$SP/blank.log" 2>&1 || [ "$DRY_RUN" = "1" ] || die "mode switch blank failed"
[ "$DRY_RUN" = "1" ] || sleep 10
for sc in "${SIDECARS[@]}"; do iso "SIDECAR $sc=$(systemctl --user is-active "$sc" 2>/dev/null)"; done
pids="$(compute_pids | tr '\n' ' ')"; iso "GPU after blank: compute_pids=[$pids] used=$(gpu_used_mib) MiB"
[ -z "${pids// /}" ] || [ "$DRY_RUN" = "1" ] || die "compute apps still on the GPU: $pids"
[ -e "$EGPU_MARKER" ] && die "$EGPU_MARKER present: operator clears it with egpu-verify-link.sh 32 10"
if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: $INTEGRITY 32 10"
else
  "$INTEGRITY" 32 10 > "$SP/integrity.log" 2>&1; rc=$?
  iso "EGPU_INTEGRITY rc=$rc $(grep -E 'passes corrupted|VERDICT' "$SP/integrity.log" | tr -s ' ' | tr '\n' ' ')"
  [ "$rc" = "0" ] && grep -q 'VERDICT: PASS' "$SP/integrity.log" || die "eGPU link integrity FAILED, no GPU work"
fi
iso "MemAvailable=$(mem_avail_mib) MiB"

# ------------------------------------------------------------------- per arm
expect_tokens() {  # one --expect=<flag>[=value] per token (argparse rejects bare dash tokens)
  local t="--expect=--port=$PORT --expect=--alias=$PROD --expect=--host=127.0.0.1"
  case "$1" in
    0) echo "$t --expect=--parallel=1" ;;
    a) echo "$t --expect=--parallel=2" ;;
    b) echo "$t --expect=--parallel=2 --expect=-kvu" ;;
    c) echo "$t --expect=--parallel=2 --expect=-kvu --expect=--kv-unified-per-slot=196608" ;;
  esac
}
measure() { run uv run python "$D/measure.py" "$1" --arm "$2" --out "$RES"; }

for arm in $ARMS; do
  u="r1av-arm-$arm"
  echo "### arm $arm $(ts)"
  pause "page-cold: sync && echo 3 | sudo tee /proc/sys/vm/drop_caches"
  since="$(date -Iseconds)"
  run uv run gpumod preflight all --service-id "$PROD" > "$SP/preflight_$arm.log" 2>&1 \
    || [ "$DRY_RUN" = "1" ] || die "preflight refused arm $arm: $(tail -2 "$SP/preflight_$arm.log")"
  uv run python "$D/arms.py" --unit "$UNITFILE" --arm "$arm" --print | sed "s#$HOME#~#g" > "$OUT/cmd_$arm.txt"
  run uv run python "$D/arms.py" --unit "$UNITFILE" --arm "$arm" --launch || die "launch $arm failed"
  CUR="$u"; t0=$(date +%s)
  if [ "$DRY_RUN" != "1" ]; then
    watchdog "$u" & WD_PID=$!
    for _ in $(seq 1 120); do curl -sf "$BASE/health" >/dev/null && break
      systemctl --user is-active -q "$u.service" || die "arm $arm unit died during load"; sleep 5; done
    curl -sf "$BASE/health" >/dev/null || die "arm $arm /health never 200"
    iso "LOADED $arm in $(( $(date +%s) - t0 )) s"
    # shellcheck disable=SC2046  # expect_tokens output is meant to word-split
    uv run python -m gpumod.benchmarks.engine_argv --engine llamacpp --unit "$u" \
      $(expect_tokens "$arm") --jsonl "$OUT/launch_checks.jsonl" || die "arm $arm argv check failed"
    journalctl --user -u "$u.service" --since "$since" --no-pager -o cat 2>/dev/null \
      | grep -E "n_ctx_seq|n_ctx |n_seq_max|kv_unified|offloaded|draft|mtp|MTP|KV buffer|slot +init|n_slots" \
      | sed "s#$HOME#~#g" > "$OUT/load_$arm.txt"
  fi
  measure slots "$arm"; measure single "$arm"; measure concurrent "$arm"; measure needle "$arm"
  [ "$arm" = "b" ] && measure poolfull "$arm"
  measure slots "$arm"
  run uv run python -m gpumod.benchmarks.host_events --since "$since" --engine llamacpp \
    --arm-id "$arm" --label window --jsonl "$HE"
  if [ "$DRY_RUN" != "1" ]; then
    kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null; WD_PID=""
    peak="$(cat "$SP/peak_$u" 2>/dev/null || echo NA)"
    printf '%s\t%s\t%s\n' "$arm" "$peak" "$(gpu_total_mib)" >> "$OUT/vram_peak.tsv"
    iso "PEAK $arm used=$peak MiB total=$(gpu_total_mib) MiB"
    if [ -f "$SP/xid_$u" ]; then
      for f in "$RES" "$HE"; do cp "$f" "$f.xid.$arm"; done
      die "Xid during arm $arm: rows copied to *.xid.$arm; comment on gpumod-fibk; do not retry blindly"
    fi
    [ -f "$SP/contam_$u" ] && iso "CONTAMINATED arm $arm: rerun it after removing the consumer"
  fi
  stop_arm "$u"; CUR=""
done
echo "### DONE $(ts)"
