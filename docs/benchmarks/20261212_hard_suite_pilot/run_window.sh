#!/usr/bin/env bash
# gpumod-t7rl (E4): hard-suite pilot window on the eGPU host, ONE exclusive GPU window.
#
# Re-pre-registered after attempt 1 (PREREG.md). Two arms on llama.cpp v1.1.1, run in order:
#   code  swift-qwen4-35b-gsq-iq3xxs-xhigh-code  :7145  ctx 262144  --parallel 2 -kvu
#         (challenger = the evaluated arm: the prod code-mode preset, run as in prod)
#   inc   swift-qwen4-35b-gsq-iq3xxs-xhigh       :7141  ctx 262144  --parallel 1
#         (incumbent / reference: the Swift S-x bench twin)
# Per arm: preflight -> `gpumod service start` -> /health -> engine_argv check -> warmup ->
#   [code only, if the suite C hash is still the placeholder: size suite C live against
#    the code arm's /tokenize (`harness items --counter server`) and `harness pin` it]
#   -> `harness run --suite A` (20 min budget) -> `harness run --suite C` (35 min budget)
#   -> host_events row -> `gpumod service stop`.
# Isolation follows 20261212_swift_parallel2/run_window.sh: RefuseManualStart drop-ins on
# llama-swap and its pi member (NOT on the code unit: it is an arm, and the drop-in would make
# `gpumod service start` refuse it; llama-swap is what would otherwise start it), llama-swap
# stopped before `mode switch blank`, no compute PID after blank, eGPU integrity gate, per-arm
# watchdog (foreign compute PID -> CONTAMINATION; kernel Xid delta -> stop the arm unit,
# ABORT; do not retry, record it on gpumod-fibk). Restore (trap, always): stop the arm, remove
# the drop-ins, `gpumod mode switch code` (starts the code unit), restart llama-swap if it was
# active, then log member :7145 and LAN :7140 /health.
#
# USAGE (repo root, inside `tmux new -s bench`; monitor from a SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261212_hard_suite_pilot/run_window.sh
#   ACK_CLIENTS_OFF=1 bash docs/benchmarks/20261212_hard_suite_pilot/run_window.sh \
#       2>&1 | tee -a docs/benchmarks/20261212_hard_suite_pilot/run.log
#   ARMS="inc" ...  run a subset (default "code inc"; the code arm must run first: it pins C).
# ABORT (both restore the host): `tmux send-keys -t bench C-c` (SIGINT to the pipeline; tee
#   dies too), or `kill -TERM <script pid>` (the script's own PID; `pgrep -f run_window.sh`).
#   The signal trap ignores further INT/TERM/HUP/PIPE, sends its own output to
#   isolation.restore.log (stdout may be a dead tee), kills the running harness step, and the
#   restore always completes. Never `kill -9` it: that skips the restore.
# DRY_RUN=1 touches no systemd unit, no GPU and no model port, and writes nothing under
# PILOT_DIR: every mutating command goes through run()/quiet() and is only printed.
# Tests: PILOT_DIR, UNIT_DIR, EGPU_INTEGRITY, EGPU_MARKER, MIN_MEMAVAIL_MIB override host values.
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

DRY_RUN="${DRY_RUN:-0}"; PAUSE="${PAUSE:-1}"; WATCH_INTERVAL="${WATCH_INTERVAL:-15}"
HEALTH_TRIES="${HEALTH_TRIES:-120}"; QUIESCE_S="${QUIESCE_S:-60}"; MIN_MEMAVAIL_MIB="${MIN_MEMAVAIL_MIB:-2048}"
ARMS="${ARMS:-code inc}"
PILOT_DIR="${PILOT_DIR:-docs/benchmarks/20261212_hard_suite_pilot}"
UNIT_DIR="${UNIT_DIR:-$HOME/.config/systemd/user}"
HP="$PILOT_DIR/hard_protocol.yaml"; PARENT="$PILOT_DIR/protocol.yaml"
ITEMS_A="$PILOT_DIR/items_A.json"; ITEMS_C="$PILOT_DIR/items_C.json"
PLACEHOLDER="sha256:0000000000000000000000000000000000000000000000000000000000000000"
A_WALL_MIN=20; C_WALL_MIN=35; C_TIERS=64k,128k; C_PER_TIER=10; C_FIRST_SEED=1000
SP="$(mktemp -d)"
if [ "$DRY_RUN" = "1" ]; then OUT="$SP/out"; ISO="$SP/isolation.log"  # dry run writes nothing under PILOT_DIR
else OUT="$PILOT_DIR"; ISO="$PILOT_DIR/isolation.log"; fi
mkdir -p "$OUT"; HE="$OUT/host_events.jsonl"
RESTORE_OUT="${ISO%.log}.restore.log"  # the trap's stdout/stderr once a signal arrived
PROD=swift-qwen4-35b-gsq-iq3xxs-xhigh-code; PORT=7145; MODE=code  # restored member, loopback :7145
PI_PROD=qwen38-27b-pi-q4xl-mtp
LLAMA_SWAP=gpumod-llama-swap; LAN_PORT=7140
BLOCKED_UNITS=("$LLAMA_SWAP" "$PI_PROD")  # llama-swap first: it would start members; $PROD is an arm
LLAMA_SWAP_WAS_ACTIVE=0
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER="${EGPU_MARKER:-/run/egpu-link-unsafe}"
dropin_dir() { echo "$XDG_RUNTIME_DIR/systemd/user/$1.service.d"; }
H=(uv run python -m gpumod.benchmarks.hard.harness)

arm_id()  { case "$1" in code) echo "$PROD" ;; inc) echo swift-qwen4-35b-gsq-iq3xxs-xhigh ;; esac; }
arm_port() { case "$1" in code) echo 7145 ;; inc) echo 7141 ;; esac; }
arm_ctx()  { case "$1" in code) echo 262144 ;; inc) echo 262144 ;; esac; }
arm_expect() {  # engine_argv tokens beyond port/ctx/host: the arm's slot layout
  case "$1" in code) echo "--expect=--parallel=2 --expect=-kvu" ;; inc) echo "--expect=--parallel=1" ;; esac
}

ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
run() {  # a side-effecting command, or print it under DRY_RUN
  if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi
  "$@"
}
CHILD=""
bgwait() {  # run "$@" as a background child and `wait` for it: a trapped INT/TERM interrupts
  "$@" & CHILD=$!  # `wait` at once, while a foreground child would defer the trap until it ends
  wait "$CHILD"; local rc=$?
  CHILD=""; return "$rc"
}
kill_child() {  # the trap: stop the step in flight (a background child ignores SIGINT)
  [ -n "$CHILD" ] || return 0
  pkill -TERM -P "$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null
  wait "$CHILD" 2>/dev/null; CHILD=""
}
long() {  # like run(), for the long steps (sizing, scored runs): interruptible
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  bgwait "$@"
}
quiet() {  # $1=log name: like run(), output to $SP/<name>.log (gpumod output can quote $HOME paths)
  local log="$SP/$1.log"; shift
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  bgwait "$@" >> "$log" 2>&1 || { local rc=$?; echo "!! FAIL rc=$rc: $*"; return "$rc"; }
}
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
pause() { [ "$PAUSE" = "1" ] && [ "$DRY_RUN" != "1" ] && read -r -p ">>> OPERATOR: $* then press Enter " _; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_total_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
main_pid() { systemctl --user show -p MainPID --value "$1.service" 2>/dev/null; }
xid_count() { journalctl -k -b --no-pager -q 2>/dev/null | grep -c Xid || true; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
http_code() { curl -s -o /dev/null -m 10 -w '%{http_code}' "$1"; }
is_descendant() { local p="$1"; while [ -n "$p" ] && [ "$p" != "0" ] && [ "$p" != "1" ]; do
  [ "$p" = "$2" ] && return 0; p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"; done; return 1; }
c_pinned() { grep -qE "item_set_sha256: $PLACEHOLDER" "$HP" && return 1; return 0; }

MUTATED=0; BLOCK_ACTIVE=0; WD_PID=""; CUR=""; CLEANED=0; XIDBASE=0
block_units() {  # RefuseManualStart on llama-swap + both members
  printf '[Unit]\nRefuseManualStart=yes\n' > "$SP/99-bench-block.conf"
  BLOCK_ACTIVE=1
  for u in "${BLOCKED_UNITS[@]}"; do
    run install -D -m 0644 "$SP/99-bench-block.conf" "$(dropin_dir "$u")/99-bench-block.conf" \
      || die "BLOCK install failed for $u"
  done
  run systemctl --user daemon-reload
  if [ "$DRY_RUN" != "1" ]; then
    for u in "${BLOCKED_UNITS[@]}"; do
      [ "$(systemctl --user show -p RefuseManualStart --value "$u.service")" = "yes" ] || die "BLOCK not effective on $u"
    done
  fi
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
watchdog() {  # $1=arm unit (service id)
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
start_watchdog() {  # $1=unit
  rm -f "$SP/peak_$1" "$SP/contam_$1" "$SP/xid_$1"
  if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: watchdog $1 every ${WATCH_INTERVAL}s (compute PIDs vs MainPID, Xid delta)"; return 0; fi
  watchdog "$1" & WD_PID=$!
  iso "WATCHDOG start $1 interval=${WATCH_INTERVAL}s"
}
stop_watchdog() {
  [ -n "$WD_PID" ] || return 0
  kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null; WD_PID=""
}
xid_gate() {  # $1=unit: synchronous Xid check (the watchdog only ticks every WATCH_INTERVAL)
  [ "$DRY_RUN" = "1" ] && return 0
  local xn; xn="$(xid_count)"
  if [ "${xn:-0}" -gt "$XIDBASE" ] && [ ! -f "$SP/xid_$1" ]; then
    touch "$SP/xid_$1"; iso "XID $1 delta=$((xn - XIDBASE)): stopping $1"
    systemctl --user stop "$1.service" >/dev/null 2>&1
  fi
  [ -f "$SP/xid_$1" ] && die "Xid during arm $1: arm stopped; record it on gpumod-fibk; do not retry"
  return 0
}
stop_arm() {  # $1=service id
  [ -n "$1" ] || return 0
  quiet "stop_$1" uv run gpumod service stop "$1"
  iso "ARM_STOP $1"
}
cleanup() {
  # First: no second signal and no dead stdout (SIGPIPE from a killed tee) may cut the restore
  # short. With PIPE ignored a write to a dead pipe is only an EPIPE error, never fatal.
  trap '' INT TERM HUP PIPE
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  kill_child
  stop_watchdog
  if [ "$MUTATED" = "1" ]; then
    stop_arm "$CUR"; CUR=""; unblock_units
    echo "### restore: mode switch $MODE $(ts)"
    quiet restore uv run gpumod mode switch "$MODE"
    [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ] && run systemctl --user start "$LLAMA_SWAP.service"
    if [ "$DRY_RUN" != "1" ]; then
      for _ in $(seq 1 60); do curl -sf -m 10 "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 5; done
      lan="n/a"
      if [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ]; then
        for _ in $(seq 1 12); do curl -sf -m 10 "http://127.0.0.1:$LAN_PORT/health" >/dev/null && break; sleep 5; done
        lan="$(http_code "http://127.0.0.1:$LAN_PORT/health")"
      fi
      iso "RESTORE $PROD /health=$(http_code "http://127.0.0.1:$PORT/health") llama-swap :$LAN_PORT /health=$lan (operator: check from a LAN client, restart LAN apps + agents)"
    fi
  fi
  iso "RUN_END contamination_lines=$(grep -c CONTAMINATION "$ISO") xid_now=$(xid_count) base=$XIDBASE"
  rm -rf "$SP"
}
on_signal() {  # $1=signal name. Ignore further signals, move our output off the (maybe dead)
  trap '' INT TERM HUP PIPE  # stdout, log the signal, then exit into cleanup (the EXIT trap)
  exec >> "$RESTORE_OUT" 2>&1
  iso "SIGNAL $1 (restore output -> $(basename "$RESTORE_OUT"))"
  exit 1
}
trap cleanup EXIT
# shellcheck disable=SC2064  # $sig is meant to expand now, once per signal
for sig in INT TERM HUP PIPE; do trap "on_signal $sig" "$sig"; done

# ------------------------------------------------------------------- pre-window (read-only)
XIDBASE="$(xid_count)"; XIDBASE="${XIDBASE:-0}"
iso "RUN_BEGIN dry_run=$DRY_RUN ack_clients_off=${ACK_CLIENTS_OFF:-0} arms=[$ARMS] driver=$(head -1 /proc/driver/nvidia/version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1) nvidia_rs=$(lsmod 2>/dev/null | grep -c nvidia_rs) xidbase=$XIDBASE"
if [ "${ACK_CLIENTS_OFF:-0}" != "1" ] && [ "$DRY_RUN" != "1" ]; then
  die "set ACK_CLIENTS_OFF=1 after the LAN apps and daily GPU agents are stopped"
fi
for a in $ARMS; do
  id="$(arm_id "$a")"; [ -n "$id" ] || die "unknown arm key $a (use code, inc)"
  [ -r "$UNIT_DIR/$id.service" ] || die "unit file missing for $id: run gpumod template install first"
done
"${H[@]}" verify --hard-protocol "$HP" --parent "$PARENT" --suite A --items "$ITEMS_A" --regenerate \
  > "$SP/verify.log" 2>&1 || die "pre-registration verify failed: $(tail -1 "$SP/verify.log")"
iso "PREREG verify ok (suite A regenerates; parent hash matches; C pinned=$(c_pinned && echo yes || echo no))"
case " $ARMS " in *" code "*) ;; *) c_pinned || die "suite C is still the placeholder: the code arm must run first (it sizes and pins C)" ;; esac
case "$ARMS" in code*|"") ;; *) case " $ARMS " in *" code "*) die "the code arm must run first (it sizes and pins C): ARMS=\"code inc\"" ;; esac ;; esac

# ------------------------------------------------------------------- isolation (mutating)
MUTATED=1
block_units
stop_llama_swap
quiet blank uv run gpumod mode switch blank || die "mode switch blank failed"
[ "$DRY_RUN" = "1" ] || sleep 10
for sc in "${SIDECARS[@]}"; do iso "SIDECAR $sc=$(systemctl --user is-active "$sc" 2>/dev/null)"; done
pids="$(compute_pids | tr '\n' ' ')"; iso "GPU after blank: compute_pids=[$pids] used=$(gpu_used_mib) MiB"
[ -z "${pids// /}" ] || [ "$DRY_RUN" = "1" ] || die "compute apps still on the GPU: $pids"
[ -e "$EGPU_MARKER" ] && die "$EGPU_MARKER present: operator clears it with egpu-verify-link.sh 32 10"
if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: $INTEGRITY 32 10"
else
  "$INTEGRITY" 32 10 > "$SP/integrity.log" 2>&1; rc=$?
  iso "EGPU_INTEGRITY rc=$rc $(grep -E 'passes corrupted|VERDICT' "$SP/integrity.log" | tr -s ' ' | tr '\n' ' ')"
  if [ "$rc" != "0" ] || ! grep -q 'VERDICT: PASS' "$SP/integrity.log"; then die "eGPU link integrity FAILED, no GPU work"; fi
fi
ma="$(mem_avail_mib)"; iso "MemAvailable=$ma MiB"
[ "${ma:-0}" -ge "$MIN_MEMAVAIL_MIB" ] || [ "$DRY_RUN" = "1" ] || die "MemAvailable ${ma} MiB < $MIN_MEMAVAIL_MIB MiB"

# ------------------------------------------------------------------- per arm
wait_health() {  # $1=unit $2=port
  [ "$DRY_RUN" = "1" ] && { echo "DRY-RUN: poll http://127.0.0.1:$2/health (${HEALTH_TRIES} x 5 s)"; return 0; }
  for _ in $(seq 1 "$HEALTH_TRIES"); do
    curl -sf -m 10 "http://127.0.0.1:$2/health" >/dev/null && return 0
    systemctl --user is-active -q "$1.service" || die "arm $1 unit died during load"
    sleep 5
  done
  die "arm $1 /health never 200"
}
warmup() {  # $1=unit $2=port: one untimed request, excluded from every result
  local body='{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":64}'
  [ "$DRY_RUN" = "1" ] && { echo "DRY-RUN: warmup POST http://127.0.0.1:$2/v1/chat/completions"; return 0; }
  local t0; t0=$(date +%s)
  curl -fsS -m 600 "http://127.0.0.1:$2/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "$body" > /dev/null 2>&1; local rc=$?
  iso "WARMUP $1 rc=$rc took=$(( $(date +%s) - t0 ))s"
}
size_and_pin_c() {  # code arm only: live sizing against its /tokenize, then the one-time pin
  local port="$1"
  if c_pinned; then iso "PIN suite C already pinned: skip sizing"; return 0; fi
  if [ -f "$ITEMS_C" ]; then iso "PIN reusing the existing $(basename "$ITEMS_C")"
  else
    long "${H[@]}" items --suite C --tiers "$C_TIERS" --per-tier "$C_PER_TIER" --first-seed "$C_FIRST_SEED" \
      --counter server --base-url "http://127.0.0.1:$port" --out "$ITEMS_C" || die "suite C sizing failed"
  fi
  run "${H[@]}" pin --hard-protocol "$HP" --suite C --items "$ITEMS_C" || die "suite C pin failed"
  iso "PIN suite C item_set_sha256 pinned (before any scored request)"
}
harness_run() {  # $1=arm id $2=suite $3=port [$4=ctx]; rc of the harness
  local id="$1" suite="$2" port="$3" ctx="$4" items wall extra=()
  if [ "$suite" = "A" ]; then items="$ITEMS_A"; wall="$A_WALL_MIN"
  else items="$ITEMS_C"; wall="$C_WALL_MIN"; extra=(--ctx-size "$ctx"); fi
  iso "SUITE_BEGIN $id $suite"
  long "${H[@]}" run --hard-protocol "$HP" --parent "$PARENT" --arm "$id" --suite "$suite" \
    --items "$items" --bench-dir "$PILOT_DIR" --base-url "http://127.0.0.1:$port" \
    "${extra[@]}" --max-wall-min "$wall" --resume
  local rc=$?
  iso "SUITE_END $id $suite rc=$rc"
  return "$rc"
}

for a in $ARMS; do
  id="$(arm_id "$a")"; port="$(arm_port "$a")"; ctx="$(arm_ctx "$a")"
  echo "### arm $a $id :$port ctx=$ctx $(ts)"
  pids="$(compute_pids | tr '\n' ' ')"
  [ -z "${pids// /}" ] || [ "$DRY_RUN" = "1" ] || die "CONTAMINATION pre-start $id compute_pids=[$pids]"
  pause "page-cold: sync && echo 3 | sudo tee /proc/sys/vm/drop_caches"
  since="$(date -Iseconds)"
  iso "ARM_BEGIN $id port=$port ctx=$ctx MemAvailable=$(mem_avail_mib) MiB"
  quiet "preflight_$a" uv run gpumod preflight all --service-id "$id" || die "preflight refused $id"
  CUR="$id"
  quiet "start_$a" uv run gpumod service start "$id" || die "service start failed for $id"
  start_watchdog "$id"
  t0=$(date +%s)
  wait_health "$id" "$port"
  iso "LOADED $id in $(( $(date +%s) - t0 )) s"
  # shellcheck disable=SC2046  # arm_expect is a fixed list of space-free tokens
  run uv run python -m gpumod.benchmarks.engine_argv --engine llamacpp --unit "$id" \
    $(arm_expect "$a") --expect=--port="$port" --expect=--ctx-size="$ctx" --expect=--host=127.0.0.1 \
    --jsonl "$OUT/launch_checks.jsonl" || die "arm $id argv check failed"
  warmup "$id" "$port"
  xid_gate "$id"
  if [ "$a" = "code" ]; then size_and_pin_c "$port"; xid_gate "$id"; fi
  [ "$DRY_RUN" = "1" ] || c_pinned || die "suite C not pinned before the scored runs"
  harness_run "$id" A "$port"; rc=$?; xid_gate "$id"; [ "$rc" = "0" ] || die "harness run A failed for $id rc=$rc"
  harness_run "$id" C "$port" "$ctx"; rc=$?; xid_gate "$id"; [ "$rc" = "0" ] || die "harness run C failed for $id rc=$rc"
  run uv run python -m gpumod.benchmarks.host_events --since "$since" --engine llamacpp \
    --arm-id "$id" --label window --jsonl "$HE"
  if [ "$DRY_RUN" != "1" ]; then
    stop_watchdog
    peak="$(cat "$SP/peak_$id" 2>/dev/null || echo NA)"
    printf '%s\t%s\t%s\n' "$id" "$peak" "$(gpu_total_mib)" >> "$OUT/vram_peak.tsv"
    iso "PEAK $id used=$peak MiB total=$(gpu_total_mib) MiB"
    [ -f "$SP/contam_$id" ] && iso "CONTAMINATED arm $id: its results are not clean (W3)"
  fi
  stop_arm "$id"; CUR=""
  iso "ARM_END $id"
  [ "$DRY_RUN" = "1" ] || sleep "$QUIESCE_S"  # >= 60 s between a stop and the next start
done
echo "### DONE $(ts)"
echo "next: ${H[*]} verify --hard-protocol $HP --parent $PARENT --results $PILOT_DIR/hard --min-paired 18 --incumbent $(arm_id inc) --challenger $(arm_id code)"
echo "next: ${H[*]} summarize --hard $PILOT_DIR/hard --incumbent $(arm_id inc) --challenger $(arm_id code) --out $PILOT_DIR"
