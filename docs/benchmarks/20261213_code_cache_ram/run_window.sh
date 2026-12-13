#!/usr/bin/env bash
# gpumod-m8gu: the code member at --cache-ram 8192 / 4096 / 0, ONE exclusive GPU window.
#
# Each arm is the installed prod code unit's own ExecStart (loopback :7145, prod --alias,
# --parallel 2 -kvu) with only --cache-ram N set, run as the transient user unit
# m8gu-arm-<N> (measure.py arm). The committed preset is never edited during the window.
# Method, workload and decision rule: PREREG.md (committed before this script ran).
#
# Isolation copies docs/benchmarks/20261212_swift_parallel2/run_window.sh: llama-swap and
# both members blocked (RefuseManualStart drop-ins) BEFORE llama-swap is stopped and the
# mode goes blank (llama-swap restarts a member on the next request), no compute app left on
# the card, eGPU link-integrity PASS, per-arm watchdog: foreign compute PID ->
# CONTAMINATION; kernel Xid delta -> stop the arm and ABORT (a gpumod-fibk recurrence:
# record it on gpumod-fibk); MemAvailable < 2 GiB -> stop the arm (.claude/CLAUDE.md).
#
# USAGE (inside `tmux new -s bench`; monitor from a SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261213_code_cache_ram/run_window.sh
#   ACK_CLIENTS_OFF=1 bash docs/benchmarks/20261213_code_cache_ram/run_window.sh \
#       2>&1 | tee -a docs/benchmarks/20261213_code_cache_ram/run.log
#   ARMS="4096" ...   run a subset (default "8192 4096 0", the PREREG order).
#
# OPERATOR STEP: before the run, stop LAN apps + daily GPU agents (then ACK_CLIENTS_OFF=1).
# Restore (trap): stop the arm unit, unblock, `gpumod mode switch code`, restart llama-swap if
#   it was running, then member /health (:7145) and llama-swap /health (:7140).
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

DRY_RUN="${DRY_RUN:-0}"; WATCH_INTERVAL="${WATCH_INTERVAL:-5}"
ARMS="${ARMS:-8192 4096 0}"
MEM_STOP_MIB="${MEM_STOP_MIB:-2048}"
D=docs/benchmarks/20261213_code_cache_ram
SP="$(mktemp -d)"
if [ "$DRY_RUN" = "1" ]; then OUT="$SP/artifacts"; ISO="$SP/isolation.log"  # dry run writes nothing in the repo
else OUT="$D/artifacts"; ISO="$D/isolation.log"; fi
mkdir -p "$OUT"; RES="$OUT/results.jsonl"; HE="$OUT/host_events.jsonl"
PROD=swift-qwen4-35b-gsq-iq3xxs-xhigh-code; PORT=7145; MODE=code
PI=qwen38-27b-pi-q4xl-mtp
LLAMA_SWAP=gpumod-llama-swap; LAN_PORT=7140
BLOCKED_UNITS=("$LLAMA_SWAP" "$PROD" "$PI")
LLAMA_SWAP_WAS_ACTIVE=0
UNITFILE="$HOME/.config/systemd/user/$PROD.service"
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
dropin_dir() { echo "$XDG_RUNTIME_DIR/systemd/user/$1.service.d"; }
BASE="http://127.0.0.1:$PORT"
M="uv run python $D/measure.py"

ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
run() { if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: $*"; else "$@"; fi; }
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
main_pid() { systemctl --user show -p MainPID --value "$1.service" 2>/dev/null; }
xid_count() { journalctl -k -b --no-pager -q 2>/dev/null | grep -cE "NVRM: Xid|GSP-RM error log: Xid" || true; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
is_descendant() { local p="$1"; while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do
  [ "$p" = "$2" ] && return 0; p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"; done; return 1; }

BLOCK_ACTIVE=0; WD_PID=""; CUR=""; CLEANED=0
block_units() {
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
stop_llama_swap() {
  systemctl --user is-active -q "$LLAMA_SWAP.service" && LLAMA_SWAP_WAS_ACTIVE=1
  run systemctl --user stop "$LLAMA_SWAP.service"
  iso "LLAMA_SWAP stopped (was_active=$LLAMA_SWAP_WAS_ACTIVE)"
}
watchdog() {  # $1=arm unit
  local u="$1" peak=0 seen=" " used main pid xn mem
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
    mem="$(mem_avail_mib)"
    if [ "$mem" -lt "$MEM_STOP_MIB" ] && [ ! -f "$SP/mem_$u" ]; then
      touch "$SP/mem_$u"; iso "MEM_STOP $u MemAvailable=$mem MiB < $MEM_STOP_MIB: stopping $u"
      systemctl --user stop "$u.service" >/dev/null 2>&1
    fi
    sleep "$WATCH_INTERVAL"
  done
}
stop_arm() {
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
    iso "RESTORE $PROD /health=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/health") llama-swap :$LAN_PORT /health=$lan (operator: restart LAN apps + agents)"
  fi
  iso "RUN_END contamination_lines=$(grep -c CONTAMINATION "$ISO") xid_now=$(xid_count) base=$XIDBASE"
  rm -rf "$SP"
}
trap cleanup EXIT
# shellcheck disable=SC2064
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig"; done

# ------------------------------------------------------------------- pre-window
[ -r "$UNITFILE" ] || die "prod unit file missing: run gpumod template install first"
[ -f "$D/PREREG.md" ] || die "PREREG.md missing: pre-register before the window"
git diff --quiet HEAD -- "$D/PREREG.md" "$D/measure.py" || [ "$DRY_RUN" = "1" ] \
  || die "PREREG.md / measure.py differ from HEAD: commit the pre-registration first"
XIDBASE="$(xid_count)"
iso "RUN_BEGIN dry_run=$DRY_RUN arms=[$ARMS] commit=$(git rev-parse --short HEAD) driver=$(head -1 /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1) xidbase=$XIDBASE"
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
# The iGPU sidecars are part of code mode and their Vulkan GTT is carved from the same DDR5:
# start them again so the RAM picture matches production (they are not on the NVIDIA card).
for sc in "${SIDECARS[@]}"; do run uv run gpumod service start "$sc" > "$SP/sidecar_$sc.log" 2>&1
  iso "SIDECAR_START $sc rc=$? active=$(systemctl --user is-active "$sc" 2>/dev/null)"; done
pids="$(compute_pids | tr '\n' ' ')"
[ -z "${pids// /}" ] || [ "$DRY_RUN" = "1" ] || die "a sidecar start put a compute app on the NVIDIA card: $pids"
iso "MemAvailable=$(mem_avail_mib) MiB (sidecars up)"

# ------------------------------------------------------------------- per arm
for arm in $ARMS; do
  u="m8gu-arm-$arm"
  echo "### arm $arm $(ts)"
  since="$(date -Iseconds)"; xa="$(xid_count)"
  run uv run gpumod preflight all --service-id "$PROD" > "$SP/preflight_$arm.log" 2>&1 \
    || [ "$DRY_RUN" = "1" ] || die "preflight refused arm $arm: $(tail -2 "$SP/preflight_$arm.log")"
  $M arm --unit "$UNITFILE" --cache-ram "$arm" --print | sed "s#$HOME#~#g" > "$OUT/cmd_$arm.txt"
  run $M arm --unit "$UNITFILE" --cache-ram "$arm" --launch || die "launch $arm failed"
  CUR="$u"; t0=$(date +%s)
  if [ "$DRY_RUN" != "1" ]; then
    watchdog "$u" & WD_PID=$!
    for _ in $(seq 1 120); do curl -sf "$BASE/health" >/dev/null && break
      systemctl --user is-active -q "$u.service" || die "arm $arm unit died during load"; sleep 5; done
    curl -sf "$BASE/health" >/dev/null || die "arm $arm /health never 200"
    iso "LOADED $arm in $(( $(date +%s) - t0 )) s MemAvailable=$(mem_avail_mib) MiB"
    uv run python -m gpumod.benchmarks.engine_argv --engine llamacpp --unit "$u" \
      --expect=--port=$PORT --expect=--alias=$PROD --expect=--host=127.0.0.1 \
      --expect=--parallel=2 --expect=-kvu --expect=--cache-ram="$arm" \
      --jsonl "$OUT/launch_checks.jsonl" || die "arm $arm argv check failed"
    pid="$(main_pid "$u")"
    $M workload --arm "$arm" --pid "$pid" --out "$RES" || iso "WORKLOAD $arm exited non-zero"
    $M cc16 --arm "$arm" --out "$RES" --json-out "$SP/cc16_$arm.json"; iso "CC16 $arm rc=$?"
    journalctl --user -u "$u.service" --since "$since" --no-pager -o cat 2>/dev/null \
      | grep -E "cache state|prompt cache|making room|cache_ram|cache-ram|n_ctx_seq|n_seq_max|kv_unified" \
      | sed "s#$HOME#~#g" > "$OUT/journal_$arm.txt"
  fi
  run uv run python -m gpumod.benchmarks.host_events --since "$since" --engine llamacpp \
    --arm-id "$arm" --label window --jsonl "$HE"
  if [ "$DRY_RUN" != "1" ]; then
    kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null; WD_PID=""
    xd=$(( $(xid_count) - xa )); ms=0; [ -f "$SP/mem_$u" ] && ms=1
    $M flags --arm "$arm" --xid-delta "$xd" --mem-stop "$ms" --out "$RES"
    iso "PEAK $arm vram_used=$(cat "$SP/peak_$u" 2>/dev/null || echo NA) MiB xid_delta=$xd mem_stop=$ms"
    if [ -f "$SP/xid_$u" ]; then
      for f in "$RES" "$HE"; do cp "$f" "$f.xid.$arm"; done
      die "Xid during arm $arm: rows copied to *.xid.$arm; record on gpumod-fibk; do not retry blindly"
    fi
    [ -f "$SP/contam_$u" ] && iso "CONTAMINATED arm $arm: rerun it after removing the consumer"
  fi
  stop_arm "$u"; CUR=""
done
if [ "$DRY_RUN" != "1" ]; then
  $M decide --results "$RES" > "$OUT/decision.json" && iso "DECISION $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['decision_cache_ram'], d['verdicts'])" "$OUT/decision.json")"
fi
echo "### DONE $(ts)"
