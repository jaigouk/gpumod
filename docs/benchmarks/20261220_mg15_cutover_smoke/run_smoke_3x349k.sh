#!/usr/bin/env bash
# gpumod-f57c: smoke window for the code-mode cutover preset mg15-q4xl-low-3x349k
# (:7149, --parallel 3, slots 1048576/3 = 349525). Same isolation prelude as the
# 20261219 smoke windows (block llama-swap + code members, stop llama-swap, mode
# blank, link integrity PASS), then ONE arm:
#   mg15-q4xl-low-3x349k -> journal (n_ctx_slot 349525, kv_unified 'false')
#   -> needles depth 0.1/0.5/0.9 @349525 (reuses the 20261219 needle.py)
#   -> VRAM peak -> 3 concurrent chat probes directly on :7149 (llama-swap is
#      off in the window; the router-level check runs after the flip)
# Restore: STOP the member FIRST (holds ~23.4 GiB), then mode switch code +
# llama-swap up + /health checks.
#
# Pass criteria (declared BEFORE the window, per the gpumod-f57c ACs):
#   - journal: n_ctx_slot 349525 and kv_unified 'false'
#   - needles found:true at all three depths @349525 (wrong answer = no-go,
#     recorded with the response head, NOT retried)
#   - 3 concurrent chat probes: 3x HTTP 200 with sane completions
#   - VRAM peak leaves >= 256 MiB free on the 23649 usable MiB (902 MiB
#     driver Reserved bucket, gpumod-ztvm); preset vram_mb updated to the
#     measured peak afterwards.
#
# PREREQUISITES (operator): sudo /usr/local/sbin/egpu-link-integrity.sh 32 10
# runnable (the script calls it), LAN apps + daily GPU agents stopped; run with
# ACK_ROUTER_OFF=1 and XDG_RUNTIME_DIR=/run/user/$(id -u) exported.
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1

DRY_RUN="${DRY_RUN:-0}"
HEALTH_TRIES="${HEALTH_TRIES:-120}"
BENCH=docs/benchmarks/20261219_muse_glimmer15_vs_qwen38pi
NEEDLE_PY="$BENCH/smoke/needle.py"
OUT=docs/benchmarks/20261220_mg15_cutover_smoke
SP="$(mktemp -d)"
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

SVC=mg15-q4xl-low-3x349k
PORT=7149
CTX=349525
PROD=swift-qwen4-35b-gsq-iq3xxs-xhigh-code
PROD_PORT=7145
PROD_MODE=code
PI=qwen38-27b-pi-q4xl-mtp
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
LLAMA_SWAP=gpumod-llama-swap
BLOCKED_UNITS=("$LLAMA_SWAP" "$PROD" "$PI")

if [ "$DRY_RUN" = "1" ]; then ISO="$SP/isolation.log"; else mkdir -p "$OUT"; ISO="$OUT/isolation.log"; fi

ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
run() { if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi; "$@"; }
quiet() { local log="$SP/$1.log"; shift
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  "$@" >> "$log" 2>&1 || { local rc=$?; echo "!! FAIL rc=$rc: $* (see $log)"; return "$rc"; }; }
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }

BLOCK_ACTIVE=0; CLEANED=0
dropin_dir() { echo "$XDG_RUNTIME_DIR/systemd/user/$1.service.d"; }
block_units() {
  printf '[Unit]\nRefuseManualStart=yes\n' > "$SP/99-bench-block.conf"; BLOCK_ACTIVE=1
  for u in "${BLOCKED_UNITS[@]}"; do
    run install -D -m 0644 "$SP/99-bench-block.conf" "$(dropin_dir "$u")/99-bench-block.conf" || die "BLOCK install failed for $u"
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
cleanup() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  [ "$DRY_RUN" = "1" ] && { unblock_units; return 0; }
  # stop the smoke member FIRST (it holds ~23.4 GiB and would refuse the
  # code-mode preflight), then restore the code mode.
  quiet "stop_$SVC" uv run gpumod service stop "$SVC"
  unblock_units
  echo "### restore: mode switch $PROD_MODE $(ts)"
  run uv run gpumod mode switch "$PROD_MODE" > "$SP/restore.log" 2>&1
  [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ] && run systemctl --user start "$LLAMA_SWAP.service"
  for _ in $(seq 1 60); do curl -sf "http://127.0.0.1:$PROD_PORT/health" >/dev/null && break; sleep 5; done
  iso "RESTORE $PROD /health=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PROD_PORT/health")"
  iso "RUN_END"
  rm -rf "$SP"
}
trap cleanup EXIT
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig"; done

echo "### gpumod-f57c 3x349k smoke $(ts)  DRY_RUN=$DRY_RUN"
iso "RUN_BEGIN arm=$SVC port=$PORT ctx=$CTX"
if [ "${ACK_ROUTER_OFF:-0}" != "1" ] && [ "$DRY_RUN" != "1" ]; then
  die "set ACK_ROUTER_OFF=1 after the LAN apps and daily GPU agents are stopped"
fi
block_units
stop_llama_swap
quiet mode_blank uv run gpumod mode switch blank || die "mode switch blank failed"
[ "$DRY_RUN" = "1" ] || sleep 15
pids="$(compute_pids | tr '\n' ' ')"
iso "GPU after blank: compute_pids=[${pids}] memory.used=$(gpu_used_mib) MiB"
[ -z "${pids// /}" ] || [ "$DRY_RUN" = "1" ] || die "compute apps still on the GPU: $pids"
[ -e "$EGPU_MARKER" ] && die "$EGPU_MARKER present"
if [ "$DRY_RUN" = "1" ]; then run "$INTEGRITY" 32 10
else
  "$INTEGRITY" 32 10 > "$SP/integrity.log" 2>&1; rc=$?
  iso "EGPU_INTEGRITY rc=$rc $(grep -E 'passes corrupted|VERDICT' "$SP/integrity.log" | tr -s ' ' | tr '\n' ' ')"
  [ "$rc" = "0" ] && grep -q 'VERDICT: PASS' "$SP/integrity.log" || die "link integrity FAILED"
fi

# ---- the arm ---------------------------------------------------------------
iso "ARM_BEGIN $SVC ctx=$CTX MemAvailable=$(awk '/^MemAvailable:/{printf "%d",$2/1024}' /proc/meminfo) MiB"
if [ "$DRY_RUN" = "1" ]; then
  echo "DRY-RUN: start $SVC on :$PORT, needles depth 0.1/0.5/0.9 @$CTX (n-predict 1024), 3 concurrent probes, VRAM peak"
  iso "RUN_END (dry run)"
  echo "### DONE (dry run) $(ts)"
  exit 0
fi
quiet "start_$SVC" uv run gpumod service start "$SVC" || die "ARM_START_FAIL $SVC"
for _ in $(seq 1 "$HEALTH_TRIES"); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 5; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || die "ARM_HEALTH_TIMEOUT $SVC"
journalctl --user -u "$SVC.service" --no-pager -o cat 2>/dev/null \
  | grep -oE 'n_ctx = [0-9]+|n_ctx_slot = [0-9]+|kv_unified = .[a-z]+.' | tail -6 > "$OUT/journal_$SVC.txt"
iso "JOURNAL $SVC: $(tr '\n' ' ' < "$OUT/journal_$SVC.txt")"
grep -q "n_ctx_slot = $CTX" "$OUT/journal_$SVC.txt" || iso "WARN: n_ctx_slot $CTX not in journal (see journal_$SVC.txt)"
grep -q "kv_unified = 'false'" "$OUT/journal_$SVC.txt" || iso "WARN: kv_unified 'false' not confirmed (see journal_$SVC.txt)"

idle="$(gpu_used_mib)"
( local_peak=0
  while [ ! -f "$SP/stop_peak" ]; do
    u="$(gpu_used_mib)"; [ -n "$u" ] && [ "$u" -gt "$local_peak" ] 2>/dev/null && local_peak="$u"
    sleep 2
  done; echo "$local_peak" > "$SP/peak" ) & PEAK_PID=$!

for depth in 0.1 0.5 0.9; do
  uv run python -I "$NEEDLE_PY" "$PORT" "$CTX" --depth "$depth" --n-predict 1024 \
    >> "$OUT/needles_$SVC.jsonl" 2>>"$OUT/needle_err.log" \
    || iso "NEEDLE_FAIL depth=$depth (see needle_err.log)"
done

# 3 concurrent chat probes on :7149 (llama-swap is off in the window)
iso "CONCURRENCY_BEGIN 3 clients on :$PORT"
conc_fail=0
for i in 1 2 3; do
  curl -s -o "$SP/conc_$i.json" -w "%{http_code}" -m 300 \
    "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"code\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly the word OK-$i and nothing else.\"}],\"max_tokens\":16,\"temperature\":0}" \
    > "$SP/conc_$i.code" &
done
wait
for i in 1 2 3; do
  code="$(cat "$SP/conc_$i.code" 2>/dev/null)"
  body="$(head -c 200 "$SP/conc_$i.json" 2>/dev/null)"
  iso "CONCURRENCY client=$i http=$code body=${body}"
  [ "$code" = "200" ] || conc_fail=1
done
[ "$conc_fail" = "0" ] || iso "CONCURRENCY_FAIL at least one client did not return 200"

touch "$SP/stop_peak"; wait $PEAK_PID 2>/dev/null
peak="$(cat "$SP/peak" 2>/dev/null || echo NA)"
found=$(grep -c '"found": true' "$OUT/needles_$SVC.jsonl" 2>/dev/null || echo 0)
iso "ARM_PEAK $SVC idle=${idle} peak=${peak} found=${found}/3 free=$((24564 - peak)) MiB"
printf '%s\t%s\t%s\t%s\n' "$(ts)" "$SVC" "$idle" "$peak" >> "$OUT/vram_peak.tsv"

quiet "stop_$SVC" uv run gpumod service stop "$SVC"
sleep 15
iso "RUN_END 3x349k smoke complete"
echo "### DONE $(ts)"
