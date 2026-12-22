#!/usr/bin/env bash
# gpumod-38l2.1: PAIRED BAKE-OFF — incumbent gemma4-12b-qat-mtp-q4-multi2 vs the
# declared SmolSwarm-9B Q8_0 arm, on the 16 GB dGPU desktop host (RTX 4060 Ti,
# nvdriver). Both arms served IN-WINDOW (never stored baselines), one resident
# at a time, frozen order: INCUMBENT FIRST, then the declared arm, 60 s quiesce
# between arms (PREREG.md).
#
# Per arm: one untimed warmup, coding L1-L5 x 5 iterations (max_tokens 32768,
# fence-v2 grader) via scripts/run_qwen36_benchmark.py, AgentWorldBench
# --sample 2 via scripts/run_agentworld_benchmark.py (judge claude -p, opus).
# Each arm runs its FROZEN recipe (PREREG):
#   incumbent: production recipe from its committed preset (thinking on,
#     temp 1.0/top_p 0.95/top_k 64/rep 1.05) via `gpumod service start`;
#     coding/AgentWorld sampling = registry GEMMA_CODING.
#   declared:  direct launch of the frozen command (thinking OFF server-side,
#     card sampler); coding/AgentWorld sampling = SMOLSWARM_CODING.
#
# ISOLATION: same reclaim contract as run_fit_window.sh — block llama-swap +
# the incumbent unit with RefuseManualStart drop-ins, stop both, flux suspend
# kustomization apps FIRST, scale gemma + ASR to 0, poll MEASURED free VRAM.
# The incumbent unit is UNBLOCKED (its drop-in removed) before its arm starts —
# llama-swap itself stays blocked+stopped so nothing can restart a member
# behind our back. A foreign compute PID during an arm renames that attempt's
# JSONs to *.contaminated (re-run after removing the consumer).
#
# MEMORY SAFETY (2026-12-21 host-freeze class): the declared arm runs inside a
# systemd user scope (MemoryMax=16G, MemorySwapMax=0); every benchmark runner
# runs under scripts/safe-run.sh (its own ceiling, swap-free, no wall-clock
# limit) so a runaway allocation dies in its own cgroup, not in swap.
#
# USAGE (operator, ON THIS HOST, inside `tmux new -s bench`; monitor from a
# SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261221_smolswarm_vs_gemma4_16gb/run_bakeoff.sh
#   ACK_RECLAIM=1 bash docs/benchmarks/20261221_smolswarm_vs_gemma4_16gb/run_bakeoff.sh \
#       2>&1 | tee -a "$HOME/.notes/2026-12-21/bakeoff.runlog"
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1
export GGML_CUDA_NO_PINNED=1
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

DRY_RUN="${DRY_RUN:-0}"
OUT=docs/benchmarks/20261221_smolswarm_vs_gemma4_16gb
SAFE_RUN=scripts/safe-run.sh
SP="$(mktemp -d)"
if [ "$DRY_RUN" = "1" ]; then ISO="$SP/isolation.log"; else mkdir -p "$OUT"; ISO="$OUT/isolation.log"; fi

# ---- frozen arms (PREREG.md; changing any of these is a new operator ruling) --
INC_RID="gemma4-12b-qat-mtp-q4"                # registry id (incumbent)
INC_SVC="gemma4-12b-qat-mtp-q4-multi2"         # preset/unit id
INC_PORT=7107; INC_SAMPLER="gemma_coding"
SWARM_RID="smolswarm-9b-q8-4x131072-kv4"       # registry id == preset id
SWARM_PORT=7155; SWARM_SAMPLER="smolswarm_coding"
MODEL_REL="SmolSwarm-9B/SmolSwarm-9B-Q8_0.gguf"
MODEL_SIZE=9527502048
MODEL_SHA256="49dfe7e7c72abe7e90568b67cc4b803e465381d9e17da195a6f01b66cfa06a77"

ITERATIONS=5
JUDGE_MODEL=opus
GEN_MAX_TOKENS=32768
QUIESCE_S=60
WATCH_INTERVAL=10
HEALTH_TRIES=120

LLAMA_BIN="$HOME/bin/llama.cpp/build/bin/llama-server"
LLAMA_VERSION="9784"
MODEL_FILE="$HOME/bin/models/$MODEL_REL"
RSS_CAP_MB=10240
RECLAIM_FREE_MIB=14000
MEM_FLOOR_MIB=2048
FLUX_KS="apps"
DEPLOY_GEMMA="gemma-12b"; NS_GEMMA="gemma"
DEPLOY_ASR="transcribe";  NS_ASR="transcribe"
LAN_PORT=7140
LLAMA_SWAP="gpumod-llama-swap"
BLOCKED_UNITS=("$LLAMA_SWAP" "$INC_SVC")

# ---- helpers ----------------------------------------------------------------
ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
log() { echo "[$(ts)] $*"; }
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
run() {  # side-effecting command, or print it under DRY_RUN
  if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi
  "$@"
}
quiet() {  # $1=log name: like run(), but output goes to $SP/<name>.log
  local l="$SP/$1.log"; shift
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  "$@" >> "$l" 2>&1 || { local rc=$?; echo "!! FAIL rc=$rc: $* (see $l)"; return "$rc"; }
}
gpu_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }

is_descendant() {  # $1=pid $2=ancestor: true if pid == ancestor or descends from it
  local p="$1"
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
    [ "$p" = "$2" ] && return 0
    p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"
  done
  return 1
}

wait_health() {  # $1=label $2=port
  if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: poll http://127.0.0.1:$2/health (${HEALTH_TRIES} x 5 s)"; return 0; fi
  for i in $(seq 1 "$HEALTH_TRIES"); do
    curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i*5))s"; return 0; }
    sleep 5
  done
  echo "!! HEALTH TIMEOUT $1"; return 1
}

warmup() {  # $1=label $2=port $3=model: one identical untimed request, excluded from results
  local body="{\"model\":\"$3\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":64}"
  if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: POST http://127.0.0.1:$2/v1/chat/completions (warmup, untimed)"; return 0; fi
  local t0 t1; t0=$(date +%s)
  curl -fsS -m 600 "http://127.0.0.1:$2/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "$body" > /dev/null 2>&1; local rc=$?
  t1=$(date +%s); iso "WARMUP $1 rc=$rc took=$((t1 - t0))s"
}

# ---- block / watchdog / trap ---------------------------------------------------
BLOCK_ACTIVE=0; WD_PID=""; CURRENT_MAIN=""; CURRENT_KEY=""; SERVER_PID=""
LLAMA_SWAP_WAS_ACTIVE=0; INCUMBENT_WAS_ACTIVE=0; CLEANED=0
dropin_dir() { echo "$XDG_RUNTIME_DIR/systemd/user/$1.service.d"; }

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

unblock_unit() {  # $1=unit: remove ONE drop-in (before that unit's own arm starts)
  run rm -f "$(dropin_dir "$1")/99-bench-block.conf"
  run rmdir --ignore-fail-on-non-empty "$(dropin_dir "$1")" 2>/dev/null
  iso "UNBLOCK removed the drop-in on $1"
}

unblock_all() {
  [ "$BLOCK_ACTIVE" = "1" ] || return 0
  for u in "${BLOCKED_UNITS[@]}"; do unblock_unit "$u"; done
  run systemctl --user daemon-reload
  BLOCK_ACTIVE=0
}

watchdog() {  # $1=arm key $2=main pid. Foreign compute PID -> CONTAMINATION.
  local key="$1" main="$2" peak=0 seen=" " used pid
  while :; do
    used="$(gpu_used_mib)"
    if [ -n "$used" ] && [ "$used" -gt "$peak" ] 2>/dev/null; then peak="$used"; echo "$peak" > "$SP/peak_$key"; fi
    [ -n "$main" ] && [ "$(cat "$SP/main_$key" 2>/dev/null)" = "$main" ] || main="$(cat "$SP/main_$key" 2>/dev/null)"
    if [ -z "$main" ] || [ "$main" = "0" ]; then
      iso "WATCHDOG $key main pid gone (arm down?)"
    else
      for pid in $(compute_pids); do
        is_descendant "$pid" "$main" && continue
        case "$seen" in *" $pid "*) continue ;; esac
        seen="$seen$pid "
        touch "$SP/contam_$key"
        iso "CONTAMINATION $key foreign_pid=$pid comm=$(cat "/proc/$pid/comm" 2>/dev/null || echo '?') main_pid=$main"
      done
    fi
    m=$(mem_avail_mib)
    [ -n "$m" ] && { [ ! -f "$SP/mem_min" ] || [ "$m" -lt "$(cat "$SP/mem_min")" ] 2>/dev/null; } && echo "$m" > "$SP/mem_min"
    sleep "$WATCH_INTERVAL"
  done
}

start_watchdog() {  # $1=arm key $2=main pid
  rm -f "$SP/peak_$1" "$SP/contam_$1" "$SP/mem_min"; echo "$2" > "$SP/main_$1"
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY-RUN: watchdog $1 (main pid $2) every ${WATCH_INTERVAL}s"
    return 0
  fi
  watchdog "$1" "$2" & WD_PID=$!
  iso "WATCHDOG start $1 pid=$WD_PID interval=${WATCH_INTERVAL}s"
}

stop_watchdog() {
  [ -n "$WD_PID" ] || return 0
  kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null
  iso "WATCHDOG stop pid=$WD_PID"; WD_PID=""
}

restore() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  stop_watchdog
  if [ -n "$SERVER_PID" ]; then
    iso "CLEANUP stopping the declared arm (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null; sleep 5; kill -9 "$SERVER_PID" 2>/dev/null; SERVER_PID=""
  fi
  if [ -n "$CURRENT_MAIN" ] && [ "$CURRENT_KEY" = "$INC_RID" ]; then
    iso "CLEANUP stopping in-flight incumbent $INC_SVC"
    [ "$DRY_RUN" = "1" ] || systemctl --user stop "$INC_SVC.service" 2>/dev/null
  fi
  unblock_all
  [ "$DRY_RUN" = "1" ] && { echo "(dry-run scratch dir: $SP)"; return 0; }
  [ "$RECLAIMED" = "1" ] || return 0
  # ORDER MATTERS (2026-12-21 lesson): the pre-run steady state on this host is
  # the member unit ON the card while the k3s gemma pod fails admission (that is
  # the rollback tier's normal posture). Scaling k3s up FIRST hands the card to
  # the pod and the member can never start again. Member first, then k3s.
  if [ "$INCUMBENT_WAS_ACTIVE" = "1" ]; then
    systemctl --user reset-failed "$INC_SVC.service" 2>/dev/null
    systemctl --user start "$INC_SVC.service" >> "$SP/restore.log" 2>&1 \
      || iso "RESTORE-WARN: starting $INC_SVC failed (see $SP/restore.log)"
    code_inc=000
    for i in $(seq 1 120); do
      code_inc=$(curl -s -o /dev/null -w '%{http_code}' -m 10 "http://127.0.0.1:$INC_PORT/health" 2>/dev/null)
      [ "$code_inc" = "200" ] && break
      sleep 5
    done
    iso "RESTORE incumbent :$INC_PORT /health=$code_inc"
    [ "$code_inc" = "200" ] || iso "RESTORE-WARN: incumbent /health != 200"
  fi
  iso "RESTORE scaling k3s back to pre-run replicas gated on measured free VRAM — free=$(gpu_free_mib) MiB"
  for ns_dep in "$NS_GEMMA/$DEPLOY_GEMMA:$GEMMA_PRE_REPL" "$NS_ASR/$DEPLOY_ASR:$ASR_PRE_REPL"; do
    ns="${ns_dep%%/*}"; rest="${ns_dep#*/}"; dep="${rest%%:*}"; rep="${rest##*:}"
    [ -n "$rep" ] || rep=1
    kubectl -n "$ns" scale deploy "$dep" --replicas="$rep" >> "$SP/restore.log" 2>&1 \
      || iso "RESTORE-WARN: scale up $ns/$dep to $rep failed (see $SP/restore.log)"
  done
  kubectl wait -n "$NS_GEMMA" deploy "$DEPLOY_GEMMA" --for=condition=available --timeout=300s >> "$SP/restore.log" 2>&1 \
    || iso "RESTORE-WARN: gemma not Available — while the member holds the card the pod stays unscheduled (UnexpectedAdmissionError = VRAM still held); that is the pre-run steady state"
  flux resume kustomization "$FLUX_KS" >> "$SP/restore.log" 2>&1
  flux reconcile kustomization "$FLUX_KS" --with-source >> "$SP/restore.log" 2>&1
  if [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ]; then
    systemctl --user start "$LLAMA_SWAP.service" >> "$SP/restore.log" 2>&1 \
      || iso "RESTORE-WARN: starting $LLAMA_SWAP failed"
    code_lan=$(curl -s -o /dev/null -w '%{http_code}' -m 60 "http://127.0.0.1:$LAN_PORT/health" 2>/dev/null)
    iso "RESTORE router :$LAN_PORT /health=$code_lan"
    [ "$code_lan" = "200" ] || iso "RESTORE-WARN: router /health != 200"
  fi
  iso "RESTORE done. flux: $(flux get kustomizations 2>/dev/null | grep "$FLUX_KS" | head -1)"
}
trap restore EXIT
# shellcheck disable=SC2064  # $sig is meant to expand now, once per signal
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig"; done

# ---- registry/sampler identity check (each arm's registry sampler IS the config)
check_arms() {
  uv run python -I -c '
import sys
from gpumod.benchmarks.coding.sampler_config import get_config
from gpumod.benchmarks.model_registry import REGISTRY
for pair in sys.argv[1:]:
    rid, sname = pair.split(chr(58), 1)  # chr(58) = ':' (bash single-quote block)
    spec = REGISTRY[rid]
    if get_config(sname) is not spec.sampler:
        sys.exit(f"{rid}: sampler {sname} does not match registry config")
' "$INC_RID:$INC_SAMPLER" "$SWARM_RID:$SWARM_SAMPLER"
}

# ---- preconditions ---------------------------------------------------------------
echo "### gpumod-38l2.1 bake-off $(ts)  DRY_RUN=$DRY_RUN  OUT=$OUT"
check_arms || die "registry/sampler identity check failed"
"$LLAMA_BIN" --version 2>&1 | grep -q "$LLAMA_VERSION" || die "llama-server is not build $LLAMA_VERSION"
lsmod | grep -q "^nvidia_rs" || die "nvdriver (nvidia_rs) not loaded — run only under nvdriver"
lsmod | grep -q "^nvidia " && die "stock nvidia.ko is loaded — nvdriver adoption broken"
[ -s "$MODEL_FILE" ] || die "missing model file: $MODEL_FILE"
fsize=$(stat -c %s "$MODEL_FILE" 2>/dev/null)
[ "$fsize" = "$MODEL_SIZE" ] || die "model file size $fsize != pinned $MODEL_SIZE"
if [ "$DRY_RUN" != "1" ]; then
  fsha=$(sha256sum "$MODEL_FILE" | awk '{print $1}')
  [ "$fsha" = "$MODEL_SHA256" ] || die "model file sha256 MISMATCH: got $fsha want $MODEL_SHA256"
  iso "MODEL sha256 OK (pinned)"
fi
XID_BASE=$(journalctl -k --since '-3 hours' --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid')
iso "RUN_BEGIN dry_run=$DRY_RUN arms=$INC_RID(:$INC_PORT, first) then $SWARM_RID(:$SWARM_PORT) Xid_base=$XID_BASE"

if [ "${ACK_RECLAIM:-0}" != "1" ]; then
  if [ "$DRY_RUN" = "1" ]; then log "WARN: ACK_RECLAIM=1 not set (required for a real run)"
  else die "set ACK_RECLAIM=1 to confirm the dGPU reclaim (desktop stays up; RSS cap $RSS_CAP_MB MiB)"; fi
fi

# Judge probe: AgentWorld is part of acceptance, so it is a hard gate.
if [ "$DRY_RUN" = "1" ]; then
  echo "DRY-RUN: echo ping | timeout 60 claude -p --model $JUDGE_MODEL   (hard gate)"
else
  # 120 s: the 60 s probe cold-started into a timeout on the first real window.
  command -v claude >/dev/null 2>&1 && echo ping | timeout 120 claude -p --model "$JUDGE_MODEL" >/dev/null 2>&1 \
    || die "judge claude -p --model $JUDGE_MODEL not reachable"
  iso "JUDGE OK claude -p --model $JUDGE_MODEL"
fi

# ---- reclaim ---------------------------------------------------------------------
block_units
if [ "$DRY_RUN" != "1" ]; then
  systemctl --user is-active -q "$LLAMA_SWAP.service" && LLAMA_SWAP_WAS_ACTIVE=1
  GEMMA_PRE_REPL=$(kubectl -n "$NS_GEMMA" get deploy "$DEPLOY_GEMMA" -o jsonpath='{.spec.replicas}' 2>/dev/null)
  ASR_PRE_REPL=$(kubectl -n "$NS_ASR" get deploy "$DEPLOY_ASR" -o jsonpath='{.spec.replicas}' 2>/dev/null)
  iso "PRE-STATE $LLAMA_SWAP active=$LLAMA_SWAP_WAS_ACTIVE; k3s replicas gemma=${GEMMA_PRE_REPL:-?} transcribe=${ASR_PRE_REPL:-?}"
  systemctl --user is-active -q "$INC_SVC.service" && INCUMBENT_WAS_ACTIVE=1
  systemctl --user stop "$LLAMA_SWAP.service" || die "stopping $LLAMA_SWAP failed"
  systemctl --user stop "$INC_SVC.service"    || die "stopping $INC_SVC failed"
  sleep 5
  flux suspend kustomization "$FLUX_KS" >> "$SP/flux.log" 2>&1 || die "flux suspend failed"
  RECLAIMED=1
  kubectl -n "$NS_GEMMA" scale deploy "$DEPLOY_GEMMA" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down gemma failed"
  kubectl -n "$NS_ASR" scale deploy "$DEPLOY_ASR" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down ASR failed"
  iso "RECLAIM waiting for VRAM (measured, never a timer)"
  for i in $(seq 1 60); do
    pids="$(compute_pids | tr '\n' ' ')"
    free="$(gpu_free_mib)"
    [ -z "${pids// /}" ] && [ "$free" -gt "$RECLAIM_FREE_MIB" ] && break
    sleep 10
  done
  pids="$(compute_pids | tr '\n' ' ')"
  free="$(gpu_free_mib)"
  [ -z "${pids// /}" ] || die "compute apps still on the card after reclaim: $pids"
  [ "$free" -gt "$RECLAIM_FREE_MIB" ] || die "free VRAM $free MiB still <= $RECLAIM_FREE_MIB after reclaim"
  iso "RECLAIM OK: free=$free MiB; MemAvailable=$(mem_avail_mib) MiB"
else
  iso "DRY-RUN reclaim skipped (block+stop units, flux suspend, scale to 0, poll compute_pids empty AND free > ${RECLAIM_FREE_MIB} MiB)"
fi
ma="$(mem_avail_mib)"
[ "$ma" -ge "$MEM_FLOOR_MIB" ] || [ "$DRY_RUN" = "1" ] || die "MemAvailable ${ma} MiB < 2 GiB"

# ---- per-arm run -------------------------------------------------------------------
VRAM_TSV="$OUT/vram_peak.tsv"
[ "$DRY_RUN" = "1" ] || { [ -f "$VRAM_TSV" ] || printf 'ts\tarm\tidle\theight\n' >> "$VRAM_TSV"; }

run_coding() {  # $1=registry id $2=port
  "$SAFE_RUN" --mem 4G --time 0 -- \
    uv run python -u scripts/run_qwen36_benchmark.py --model "$1" \
      --base-url "http://localhost:$2" --iterations "$ITERATIONS" --max-tokens "$GEN_MAX_TOKENS" \
      --output-dir "$OUT"
}
run_agentworld() {  # $1=registry id $2=port $3=sampler
  "$SAFE_RUN" --mem 4G --time 0 -- \
    uv run python -u scripts/run_agentworld_benchmark.py --model-name "$1" \
      --base-url "http://localhost:$2/v1" --sample 2 --gen-max-tokens "$GEN_MAX_TOKENS" \
      --sampler "$3" --judge-model "$JUDGE_MODEL" --output-dir "$OUT"
}

contam_check() {  # $1=key $2..=produced files: rename to *.contaminated if flagged
  local key="$1"; shift
  if [ -f "$SP/contam_$key" ]; then
    iso "CONTAMINATION $key: renaming this attempt's results to *.contaminated"
    local f
    for f in "$@"; do [ -f "$f" ] && run mv --backup=numbered "$f" "$f.contaminated"; done
    return 1
  fi
  return 0
}

# ARM 1: incumbent (frozen order: incumbent FIRST)
run_incumbent_arm() {
  local coding="$OUT/result_$INC_RID.json" aw="$OUT/result_agentworld_$INC_RID.json" idle mpid
  if [ -f "$coding" ] && [ -f "$aw" ]; then iso "SKIP $INC_RID: both results present"; return 0; fi
  iso "ARM_BEGIN $INC_RID unit=$INC_SVC port=$INC_PORT sampler=$INC_SAMPLER MemAvailable=$(mem_avail_mib) MiB"
  unblock_unit "$INC_SVC"   # gpumod must be able to start it; llama-swap stays blocked
  if [ "$DRY_RUN" != "1" ]; then
    quiet "start_$INC_SVC" uv run gpumod service start "$INC_SVC" \
      || { iso "ARM_START_FAIL $INC_RID"; systemctl --user stop "$INC_SVC.service" 2>/dev/null; sleep 60; return 1; }
    wait_health "$INC_RID" "$INC_PORT" || { iso "ARM_HEALTH_TIMEOUT $INC_RID"; systemctl --user stop "$INC_SVC.service" 2>/dev/null; sleep 60; return 1; }
    mpid="$(systemctl --user show -p MainPID --value "$INC_SVC.service" 2>/dev/null)"
    idle="$(gpu_used_mib)"
    iso "ARM_UP $INC_RID MainPID=$mpid vram_after_load=${idle} MiB"
    journalctl --user -u "$INC_SVC.service" --no-pager -o cat 2>/dev/null | grep -oE 'n_ctx = [0-9]+' | tail -1 \
      | { read -r ctx_line; iso "SERVED_CTX $INC_RID ${ctx_line:-unparsed}"; }
  else
    run uv run gpumod service start "$INC_SVC"
    echo "DRY-RUN: wait_health $INC_RID :$INC_PORT"
    mpid="MAINPID"; idle="$(gpu_used_mib)"
  fi
  CURRENT_MAIN="$mpid"; CURRENT_KEY="$INC_RID"
  warmup "$INC_RID" "$INC_PORT" "$INC_RID"
  start_watchdog "$INC_RID" "$mpid"
  if [ -f "$coding" ]; then echo "--- skip coding $INC_RID (exists) ---"
  else
    echo "--- coding $INC_RID $(ts) ---"
    run run_coding "$INC_RID" "$INC_PORT"
  fi
  if [ ! -f "$SP/contam_$INC_RID" ] && [ -f "$aw" ]; then echo "--- skip agentworld $INC_RID (exists) ---"
  elif [ -f "$SP/contam_$INC_RID" ]; then iso "$INC_RID contaminated during coding: skipping agentworld"
  else
    echo "--- agentworld $INC_RID $(ts) ---"
    run run_agentworld "$INC_RID" "$INC_PORT" "$INC_SAMPLER"
  fi
  stop_watchdog
  local peak; peak="$(cat "$SP/peak_$INC_RID" 2>/dev/null || echo NA)"
  iso "VRAM $INC_RID idle=${idle} MiB peak=${peak} MiB; MemAvailable end=$(mem_avail_mib) MiB (min=$(cat "$SP/mem_min" 2>/dev/null || echo "$ma"))"
  [ "$DRY_RUN" = "1" ] || printf '%s\t%s\t%s\t%s\n' "$(ts)" "$INC_RID" "$idle" "$peak" >> "$VRAM_TSV"
  contam_check "$INC_RID" "$coding" "$aw"
  [ "$DRY_RUN" = "1" ] || systemctl --user stop "$INC_SVC.service"
  CURRENT_MAIN=""; CURRENT_KEY=""
  iso "ARM_END $INC_RID"
  [ "$DRY_RUN" = "1" ] || { iso "QUIESCE ${QUIESCE_S}s"; sleep "$QUIESCE_S"; }
}

# ARM 2: declared SmolSwarm arm (direct launch of the frozen command)
# ERRATUM (2026-12-21, recorded for verdict.md): the PREREG launch line's
# `--load-mode mmap --lazy-mode on` does not exist in build 9784 (v1.1.1-era
# flags; the first fit-window attempt died instantly on the unknown argument).
# mmap is the 9784 default, so the intent is preserved by omitting both.
launch_swarm_arm() {
  # systemd-run --user --scope EXECs the command, so $! is the llama-server PID.
  GGML_CUDA_NO_PINNED=1 systemd-run --user --scope --quiet \
    -p MemoryMax=16G -p MemorySwapMax=0 -p RuntimeMaxSec=7200 -- \
    "$LLAMA_BIN" \
    --model "$MODEL_FILE" \
    --alias smolswarm-fit --host 127.0.0.1 --port "$SWARM_PORT" \
    --jinja --no-mmproj --n-gpu-layers 999 --flash-attn on \
    --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size 524288 --parallel 4 \
    --ctx-checkpoints 4 --reasoning off --temp 1.0 --top-p 1.0 --top-k 40 --min-p 0.0 \
    > "$SP/server_swarm.log" 2>&1 &
  SERVER_PID=$!
}

run_swarm_arm() {
  local coding="$OUT/result_$SWARM_RID.json" aw="$OUT/result_agentworld_$SWARM_RID.json" idle
  if [ -f "$coding" ] && [ -f "$aw" ]; then iso "SKIP $SWARM_RID: both results present"; return 0; fi
  iso "ARM_BEGIN $SWARM_RID direct-launch port=$SWARM_PORT sampler=$SWARM_SAMPLER MemAvailable=$(mem_avail_mib) MiB"
  if [ "$DRY_RUN" != "1" ]; then
    launch_swarm_arm
    wait_health "$SWARM_RID" "$SWARM_PORT" \
      || { iso "ARM_HEALTH_TIMEOUT $SWARM_RID"; kill "$SERVER_PID" 2>/dev/null; SERVER_PID=""; sleep 60; return 1; }
    # Scope guard: the server MUST sit in the memory-capped swap-free cgroup
    # (memory.swap.max reads 0 exactly when MemorySwapMax=0 is effective).
    cg=$(awk '/^0::/{print $3}' "/proc/$SERVER_PID/cgroup" 2>/dev/null)
    swap_max=$(cat "/sys/fs/cgroup${cg}/memory.swap.max" 2>/dev/null)
    if [ "$swap_max" = "0" ]; then iso "SCOPE OK pid=$SERVER_PID memory.swap.max=0 ($cg)"
    else iso "WARN cannot confirm swap-free scope on pid $SERVER_PID (memory.swap.max=${swap_max:-unreadable})"; fi
    idle="$(gpu_used_mib)"
    iso "ARM_UP $SWARM_RID pid=$SERVER_PID vram_after_load=${idle} MiB"
    # Build 9784 logs the per-slot ctx as `n_ctx_seq` (= n_ctx / n_seq_max with
    # kv_unified false) — the quantity PREREG calls n_ctx_slot.
    grep -oE 'n_slots = [0-9]+|n_ctx_seq + = [0-9]+|kv_unified + = (true|false)' "$SP/server_swarm.log" | tail -3 \
      | { read -r j1 j2 j3; iso "SERVED_SHAPE $SWARM_RID ${j1:-} ${j2:-} ${j3:-}"; }
    # Thinking must stay OFF (PREREG edge case): a reasoning trace is a recipe
    # failure to record, not a sampler knob; response-level checking happens
    # in the graders (a think-tag in the server log is the observable here).
    if grep -q '🤔🧠💭' "$SP/server_swarm.log" 2>/dev/null; then iso "REASONING-TRACE (think-tag emoji in server log) — recorded"; fi
  else
    echo "DRY-RUN: launch_swarm_arm (MemoryMax=16G MemorySwapMax=0 scope, port $SWARM_PORT)"
    echo "DRY-RUN: wait_health $SWARM_RID :$SWARM_PORT"
    idle="$(gpu_used_mib)"
  fi
  CURRENT_MAIN="${SERVER_PID:-MAINPID}"; CURRENT_KEY="$SWARM_RID"
  warmup "$SWARM_RID" "$SWARM_PORT" "smolswarm-fit"
  start_watchdog "$SWARM_RID" "${SERVER_PID:-MAINPID}"
  if [ -f "$coding" ]; then echo "--- skip coding $SWARM_RID (exists) ---"
  else
    echo "--- coding $SWARM_RID $(ts) ---"
    run run_coding "$SWARM_RID" "$SWARM_PORT"
  fi
  if [ ! -f "$SP/contam_$SWARM_RID" ] && [ -f "$aw" ]; then echo "--- skip agentworld $SWARM_RID (exists) ---"
  elif [ -f "$SP/contam_$SWARM_RID" ]; then iso "$SWARM_RID contaminated during coding: skipping agentworld"
  else
    echo "--- agentworld $SWARM_RID $(ts) ---"
    run run_agentworld "$SWARM_RID" "$SWARM_PORT" "$SWARM_SAMPLER"
  fi
  stop_watchdog
  local peak; peak="$(cat "$SP/peak_$SWARM_RID" 2>/dev/null || echo NA)"
  iso "VRAM $SWARM_RID idle=${idle} MiB peak=${peak} MiB; MemAvailable end=$(mem_avail_mib) MiB (min=$(cat "$SP/mem_min" 2>/dev/null || echo "$ma"))"
  [ "$DRY_RUN" = "1" ] || printf '%s\t%s\t%s\t%s\n' "$(ts)" "$SWARM_RID" "$idle" "$peak" >> "$VRAM_TSV"
  contam_check "$SWARM_RID" "$coding" "$aw"
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""
  fi
  iso "ARM_END $SWARM_RID"
}

run_incumbent_arm
run_swarm_arm

iso "RUN_END contamination lines this file: $(grep -c CONTAMINATION "$ISO")"
echo "### DONE $(ts)"; ls "$OUT"/result_*.json "$OUT"/result_agentworld_*.json 2>/dev/null | grep -v contaminated || true

cat <<'EOF'

############################################################################
# REMINDER (operator):
#   1. Restore ran on exit (unblock, scale-up gated on measured free VRAM,
#      flux resume + reconcile, router restarted only if it was active).
#   2. grep CONTAMINATION isolation.log: every KEPT result must have none.
#   3. Same-domain assertion (PREREG): check both agentworld JSONs list the
#      same domain set before the verdict (D4).
#   4. Artifacts to commit: result_*.json x4, vram_peak.tsv, isolation.log
#      (sanitised) — PII gate on the staged dir first.
############################################################################
EOF
