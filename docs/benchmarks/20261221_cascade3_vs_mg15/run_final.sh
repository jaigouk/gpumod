#!/usr/bin/env bash
# gpumod-fbx6: Cascade-3 30B-A3B (Patriot IQ4_NL) vs mg15-q4xl-low-3x349k FINAL,
# on the eGPU host (24 GB card, PCIe Gen1, llama.cpp muse-1.1.1 for every arm).
# Each arm: L1-L5 coding (15 iters @ 32768) + AgentWorldBench, deciding protocol
# only (per-arm --sampler: muse_default = Meta defaults; nemotron_cascade = the
# Cascade-3 card recipe); judge = claude -p, opus.
# Copy of the 20261219 run_final.sh; deltas (gpumod-fbx6, PREREG.md in this dir —
# committed BEFORE any result artifact):
#   1. ARMS: incumbent = the PRODUCTION member unit mg15-q4xl-low-3x349k
#      (port 7149, NOT the registry default 7146 — explicit --base-url per arm);
#      challenger = cascade3-30b-iq4nl (port 7156; measured at 7155 — see the report errata). Adopted bin tag muse-1.1.1
#      and adopted ctx rung 262144 are frozen in PREREG.md (G1/G2 smoke evidence
#      in smoke/feature_probe.md and smoke/probes.jsonl).
#   2. Per-arm in-window NIAH probe at the paired context (262144, depths
#      0.1/0.5/0.9) after health — the F5 measurement (smoke/niah_inwindow.jsonl),
#      plus one 262144 reference row for the incumbent.
#   3. Isolation: block llama-swap + the two rollback members
#      (swift-qwen4-35b-gsq-iq3xxs-xhigh-code, qwen38-27b-pi-q4xl-mtp); the
#      incumbent arm is the prod member unit itself, started explicitly as arm 1.
#      Restore: unblock + mode switch code + llama-swap + health on :7140/:7149.
#
# USAGE (inside `tmux new -s bench`; monitor from a SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261221_cascade3_vs_mg15/run_final.sh
#   REPORT_ONLY=1 bash docs/benchmarks/20261221_cascade3_vs_mg15/run_final.sh
#   ACK_ROUTER_OFF=1 bash docs/benchmarks/20261221_cascade3_vs_mg15/run_final.sh \
#       2>&1 | tee -a docs/benchmarks/20261221_cascade3_vs_mg15/run.log
#
# OPERATOR PRECONDITIONS (the script cannot check these, hence ACK_ROUTER_OFF=1):
#   - the router's on-demand leg is OFF (a router-triggered `gpumod mode switch`
#     would kill the arm); LAN apps + daily GPU agents stopped; k3s falls to its
#     next tier while the code-mode members are blocked.
#
# CTX / KV: owned by the presets (cascade3 262144 f16 KV; mg15 1M pool q8_0 K/V).
# This script passes NO ctx/KV flags.
# RESUMABLE: an arm whose result_<id>.json AND result_agentworld_<id>.json both exist
#   is skipped; a contaminated attempt renames its JSONs to *.contaminated.
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1

DRY_RUN="${DRY_RUN:-0}"
REPORT_ONLY="${REPORT_ONLY:-0}"
WATCH_INTERVAL="${WATCH_INTERVAL:-30}"
HEALTH_TRIES="${HEALTH_TRIES:-120}"
JUDGE_MODEL=opus
ITERATIONS=15
PAIR_CTX=262144
BENCH=docs/benchmarks/20261221_cascade3_vs_mg15
OUT="$BENCH"
SMOKE="$BENCH/smoke"
SP="$(mktemp -d)"
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

PROD_MODE=code
INCUMBENT=mg15-q4xl-low-3x349k   # the prod code-mode member (gpumod-f57c)
INCUMBENT_PORT=7149
ROLLBACK_A=swift-qwen4-35b-gsq-iq3xxs-xhigh-code
ROLLBACK_B=qwen38-27b-pi-q4xl-mtp
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
LLAMA_SWAP=gpumod-llama-swap
BLOCKED_UNITS=("$LLAMA_SWAP" "$ROLLBACK_A" "$ROLLBACK_B")
if [ "$DRY_RUN" = "1" ] || [ "$REPORT_ONLY" = "1" ]; then ISO="$SP/isolation.log"; else mkdir -p "$OUT/artifacts"; ISO="$OUT/artifacts/isolation_log.txt"; fi

# Arms in run order. Each line: "registry-id service-id port sampler-name".
ARMS=(
  "mg15-q4xl-low mg15-q4xl-low-3x349k 7149 muse_default"
  "cascade3-30b-iq4nl cascade3-30b-iq4nl 7156 nemotron_cascade"
)
# G7-style identity check: each arm's registry sampler IS the named config.
check_arms() {
  uv run python -I -c '
import sys
from gpumod.benchmarks.coding.sampler_config import get_config
from gpumod.benchmarks.model_registry import REGISTRY
for line in sys.argv[1:]:
    rid, _svc, _port, sname = line.split()
    spec = REGISTRY[rid]
    if get_config(sname) is not spec.sampler:
        sys.exit(f"{rid}: sampler {sname} does not match registry config")
' "${ARMS[@]}"
}

# ----------------------------------------------------------------------------- helpers
ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
run() {  # run a side-effecting command, or print it under DRY_RUN
  if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi
  "$@"
}
quiet() {  # $1=log name: like run(), but output goes to $SP/<name>.log
  local log="$SP/$1.log"; shift
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  "$@" >> "$log" 2>&1 || { local rc=$?; echo "!! FAIL rc=$rc: $* (see $log)"; return "$rc"; }
}
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
main_pid() { systemctl --user show -p MainPID --value "$1.service" 2>/dev/null; }
majflt() { awk '{print $12}' "/proc/$1/stat" 2>/dev/null || echo NA; }  # $1=pid, major faults

is_descendant() {  # $1=pid $2=ancestor: true if pid == ancestor or descends from it
  local p="$1"
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
    [ "$p" = "$2" ] && return 0
    p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"
  done
  return 1
}

warmup() {  # $1=label $2=port: one identical untimed request, excluded from results
  local body='{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":64}'
  if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: POST http://127.0.0.1:$2/v1/chat/completions $body"; return 0; fi
  local t0 t1; t0=$(date +%s)
  curl -fsS -m 600 "http://127.0.0.1:$2/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "$body" > /dev/null 2>&1; local rc=$?
  t1=$(date +%s); iso "WARMUP $1 rc=$rc took=$((t1 - t0))s"
}

wait_health() {  # $1=label $2=port
  if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: poll http://127.0.0.1:$2/health (${HEALTH_TRIES} x 5 s)"; return 0; fi
  for i in $(seq 1 "$HEALTH_TRIES"); do
    curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i*5))s"; return 0; }
    sleep 5
  done
  echo "!! HEALTH TIMEOUT $1"; return 1
}

# ---------------------------------------------------------------- block / watchdog / trap
BLOCK_ACTIVE=0; WD_PID=""; CURRENT_SVC=""; LLAMA_SWAP_WAS_ACTIVE=0; CLEANED=0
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
  # resumed window: a previous pass already stopped it (block drop-in present)
  [ -f "$(dropin_dir "$LLAMA_SWAP")/99-bench-block.conf" ] && LLAMA_SWAP_WAS_ACTIVE=1
  run systemctl --user stop "$LLAMA_SWAP.service"
  iso "LLAMA_SWAP stopped (was_active=$LLAMA_SWAP_WAS_ACTIVE)"
}

watchdog() {  # $1=arm (registry id) $2=service id. Foreign compute PID -> CONTAMINATION.
  local key="$1" svc="$2" peak=0 seen=" " used main pid
  while :; do
    used="$(gpu_used_mib)"
    if [ -n "$used" ] && [ "$used" -gt "$peak" ] 2>/dev/null; then peak="$used"; echo "$peak" > "$SP/peak_$key"; fi
    main="$(main_pid "$svc")"
    if [ -z "$main" ] || [ "$main" = "0" ]; then
      iso "WATCHDOG $key MainPID=0 (unit $svc down?)"
    else
      for pid in $(compute_pids); do
        is_descendant "$pid" "$main" && continue
        case "$seen" in *" $pid "*) continue ;; esac
        seen="$seen$pid "
        touch "$SP/contam_$key"
        iso "CONTAMINATION $key foreign_pid=$pid comm=$(cat "/proc/$pid/comm" 2>/dev/null || echo '?') main_pid=$main"
      done
    fi
    sleep "$WATCH_INTERVAL"
  done
}

start_watchdog() {  # $1=arm $2=service
  rm -f "$SP/peak_$1" "$SP/contam_$1"
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY-RUN: watchdog $1 (unit $2) every ${WATCH_INTERVAL}s"
    echo "         dry tick: compute_pids=[$(compute_pids | tr '\n' ' ')] memory.used=$(gpu_used_mib) MiB MainPID=$(main_pid "$2")"
    return 0
  fi
  watchdog "$1" "$2" & WD_PID=$!
  iso "WATCHDOG start $1 (unit $2) pid=$WD_PID interval=${WATCH_INTERVAL}s"
}

stop_watchdog() {
  [ -n "$WD_PID" ] || return 0
  kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null
  iso "WATCHDOG stop pid=$WD_PID"; WD_PID=""
}

xids() { journalctl -k -b --no-pager -q 2>/dev/null | grep -c Xid || true; }
XID0="$(xids)"

cleanup() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  stop_watchdog
  if [ -n "$CURRENT_SVC" ]; then
    iso "CLEANUP stopping in-flight unit $CURRENT_SVC"
    quiet "stop_$CURRENT_SVC" uv run gpumod service stop "$CURRENT_SVC"
  fi
  unblock_units
  if [ "$DRY_RUN" = "1" ]; then echo "(dry-run scratch dir removed: $SP)"; fi
  rm -rf "$SP"
}
trap cleanup EXIT
# shellcheck disable=SC2064  # $sig is meant to expand now, once per signal
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig" ; done

# ---------------------------------------------------------------------------- report (function)
write_report() {  # unified report from the result JSONs in $OUT
  echo "### unified report $(ts)"
  local arm k CODING=() AWR=() RPT AW_ARGS
  for arm in "${ARMS[@]}"; do
    k="${arm%% *}"
    { [ -f "$OUT/result_$k.json" ] || [ "$DRY_RUN" = "1" ]; } && CODING+=("$OUT/result_$k.json")
    { [ -f "$OUT/result_agentworld_$k.json" ] || [ "$DRY_RUN" = "1" ]; } && AWR+=("$OUT/result_agentworld_$k.json")
  done
  if [ "${#CODING[@]}" -le 0 ]; then echo "!! no result files, report skipped"; return 0; fi
  local caveats=(
    --caveat "FINAL RUN (gpumod-fbx6), paired: both arms served in-window, 15 coding iterations (75 levels) each. Decision rule frozen in PREREG.md (committed before artifacts): ADOPT cascade3-30b-iq4nl iff F1 score(C3) >= score(MG) - 2.0 AND F2 >= 73/75 levels AND F3 AW(C3) >= AW(MG) - 10 AND F4 fit (ctx >= 131072, >= 1000 MiB free) AND F5 NIAH 3/3 at 262144 both arms; else KEEP mg15-q4xl-low-3x349k. Applied mechanically in verdict.md."
    --caveat "Each arm runs its own sampler recipe via --sampler (MG muse_default = Meta defaults, effort low server-side; C3 nemotron_cascade = the card recipe, thinking ON). AgentWorld is protocol-sensitive; the 10-point F3 margin absorbs that mismatch (PREREG)."
    --caveat "Context and KV come from the presets: C3 262144 f16 KV (hybrid Mamba-2/MoE, 6 attn layers, muse-1.1.1 build); MG 1M pool q8_0 K/V over 3 x 349696 slots, text-only, effort low server-side; served ctx confirmed in isolation.log."
    --caveat "One untimed warm-up request per arm runs before iteration 1; major faults are logged per arm in isolation.log."
  )
  RPT="$SP/report"
  AW_ARGS=(); [ "${#AWR[@]}" -gt 0 ] && AW_ARGS=(--agentworld "${AWR[@]}")
  run uv run python -u scripts/run_benchmarks.py --coding "${CODING[@]}" "${AW_ARGS[@]}" \
    --output-dir "$RPT" \
    --title "FINAL RUN: Nemotron-Labs Cascade-3 30B-A3B (IQ4_NL) vs Muse-Glimmer-1.5-30B — both served in-window: coding (L1-L5, 15 iters) + paired AgentWorldBench (eGPU host, 24 GB card, Gen1)" \
    "${caveats[@]}"
  if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: cp $RPT/README.md $OUT/REPORT.md; cp -r $RPT/charts $OUT/charts"; return 0; fi
  cp "$RPT/README.md" "$OUT/REPORT.md"
  rm -rf "$OUT/charts"
  cp -r "$RPT/charts" "$OUT/charts"
}

# ---------------------------------------------------------------------------- preconditions
echo "### gpumod-fbx6 final $(ts)  DRY_RUN=$DRY_RUN  REPORT_ONLY=$REPORT_ONLY  arms=${#ARMS[@]}  OUT=$OUT"
check_arms || die "registry/sampler identity check failed"
if [ "$REPORT_ONLY" = "1" ]; then
  write_report
  echo "### DONE (report only) $(ts)"; ls "$OUT"/REPORT.md "$OUT"/charts/*.png 2>/dev/null || true
  rm -rf "$SP"
  exit 0
fi
iso "RUN_BEGIN final dry_run=$DRY_RUN arms=$(printf '%s,' "${ARMS[@]%% *}")"

if [ "${ACK_ROUTER_OFF:-0}" != "1" ]; then
  if [ "$DRY_RUN" = "1" ]; then echo "WARN: ACK_ROUTER_OFF=1 not set (required for a real run)"
  else die "set ACK_ROUTER_OFF=1 after turning the router leg OFF and stopping the daily GPU agents (k3s falls to its next tier while the code-mode members are blocked)"; fi
fi

# 1. judge probe (claude -p, opus): AgentWorld is part of acceptance, so it is a hard gate.
if [ "$DRY_RUN" = "1" ]; then
  echo "DRY-RUN: echo ping | timeout 60 claude -p --model $JUDGE_MODEL   (hard gate)"
else
  command -v claude >/dev/null 2>&1 && echo ping | timeout 60 claude -p --model "$JUDGE_MODEL" >/dev/null 2>&1 \
    || die "judge claude -p --model $JUDGE_MODEL not reachable"
  iso "JUDGE OK claude -p --model $JUDGE_MODEL"
fi

# 2. block llama-swap + the rollback members BEFORE blanking (NOT the incumbent arm:
#    mg15-q4xl-low-3x349k IS the prod member and arm 1 — it is started explicitly).
block_units

# 3. stop llama-swap (it would restart a member on the next request), then mode blank.
stop_llama_swap
echo "### mode blank $(ts)"
quiet mode_blank uv run gpumod mode switch blank || die "mode switch blank failed"
[ "$DRY_RUN" = "1" ] || sleep 15
for sc in "${SIDECARS[@]}"; do
  st="$(systemctl --user is-active "$sc" 2>/dev/null)"
  iso "SIDECAR $sc=$st"
  case "$st" in inactive|failed) ;; *) [ "$DRY_RUN" = "1" ] || die "sidecar $sc is '$st', expected inactive" ;; esac
done
pids="$(compute_pids | tr '\n' ' ')"
iso "GPU after blank: compute_pids=[${pids}] memory.used=$(gpu_used_mib) MiB"
[ -z "${pids// /}" ] || [ "$DRY_RUN" = "1" ] || die "compute apps still on the GPU after blank: $pids"

# 4. eGPU link-integrity gate (DMA byte-compare; PASS = 0 bad bytes). Skipped under DRY_RUN.
[ -e "$EGPU_MARKER" ] && die "$EGPU_MARKER present: boot-time link verification FAILED"
if [ "$DRY_RUN" = "1" ]; then
  [ -x "$INTEGRITY" ] && echo "integrity checker present: $INTEGRITY" || echo "WARN: integrity checker missing: $INTEGRITY"
  run "$INTEGRITY" 32 10
else
  [ -x "$INTEGRITY" ] || die "integrity checker missing: $INTEGRITY"
  "$INTEGRITY" 32 10 > "$SP/integrity.log" 2>&1; rc=$?
  iso "EGPU_INTEGRITY rc=$rc $(grep -E 'H2D throughput|passes corrupted|VERDICT' "$SP/integrity.log" | tr -s ' ' | tr '\n' ' ')"
  [ "$rc" = "0" ] && grep -q 'VERDICT: PASS' "$SP/integrity.log" && grep -qE ' 0 bad bytes' "$SP/integrity.log" \
    || die "eGPU link integrity FAILED, no GPU work (see $SP/integrity.log)"
fi
iso "integrity PASS, 0 bad bytes"

# 5. MemAvailable (also logged per arm).
ma="$(mem_avail_mib)"; iso "MemAvailable=${ma} MiB (pre-run)"
[ "$ma" -ge 2048 ] || [ "$DRY_RUN" = "1" ] || die "MemAvailable ${ma} MiB < 2 GiB"

# ---------------------------------------------------------------------------- in-window NIAH (F5)
niah() {  # $1=arm key $2=port: 3 needles at the paired ctx; appends to smoke/niah_inwindow.jsonl
  local key="$1" port="$2" ctx="$PAIR_CTX" d rc found=0 rows=()
  [ "$DRY_RUN" = "1" ] && { echo "DRY-RUN: needle.py $port $ctx at 0.1/0.5/0.9"; return 0; }
  for d in 0.1 0.5 0.9; do
    local out; out="$(uv run python -I "$SMOKE/needle.py" "$port" "$ctx" --depth "$d" 2>/dev/null)"; rc=$?
    [ "$rc" -eq 0 ] && found=$((found + 1))
    echo "$out" | uv run python -c "import json,sys; r=json.load(sys.stdin); r['arm_id']='$key'; r['in_window']=True; print(json.dumps(r))" \
      >> "$SMOKE/niah_inwindow.jsonl" 2>/dev/null || iso "NIAH_ROW_FAIL $key depth=$d"
    iso "NIAH $key ctx=$ctx depth=$d found_rc=$rc $(echo "$out" | head -c 120)"
  done
  iso "F5_PROBE $key ctx=$ctx found=$found/3"
}

# --------------------------------------------------------------------------------- per arm
run_arm() {  # $1=registry-id $2=service-id $3=port $4=sampler-name
  local key="$1" svc="$2" port="$3" sampler="$4"
  local coding="$OUT/result_$key.json" aw="$OUT/result_agentworld_$key.json"
  local produced=() pids
  if [ -f "$coding" ] && [ -f "$aw" ]; then echo "### skip $key: both results present"; return 0; fi

  pids="$(compute_pids | tr '\n' ' ')"
  if [ -n "${pids// /}" ] && [ "$DRY_RUN" != "1" ]; then
    iso "CONTAMINATION $key pre-start compute_pids=[$pids]: arm skipped"; return 1
  fi
  iso "ARM_BEGIN $key unit=$svc port=$port sampler=$sampler MemAvailable=$(mem_avail_mib) MiB"
  CURRENT_SVC="$svc"
  quiet "start_$svc" uv run gpumod service start "$svc" \
    || { iso "ARM_START_FAIL $key"; quiet "stop_$svc" uv run gpumod service stop "$svc"; CURRENT_SVC=""; sleep 60; return 1; }
  if ! wait_health "$key" "$port"; then
    iso "ARM_HEALTH_TIMEOUT $key"; quiet "stop_$svc" uv run gpumod service stop "$svc"; CURRENT_SVC=""; sleep 60; return 1
  fi
  local idle mpid flt0; idle="$(gpu_used_mib)"; mpid="$(main_pid "$svc")"; flt0="$(majflt "$mpid")"
  iso "ARM_UP $key MainPID=$mpid vram_after_load=${idle} MiB majflt=$flt0"
  # Confirm the SERVED context from the server's own log.
  journalctl --user -u "$svc.service" --no-pager -o cat 2>/dev/null | grep -oE 'n_ctx = [0-9]+' | tail -1 \
    | { read -r ctx_line; iso "SERVED_CTX $key ${ctx_line:-unparsed}"; }
  warmup "$key" "$port"
  start_watchdog "$key" "$svc"

  # In-window NIAH probe (F5 measurement): 3 needles at the paired ctx.
  niah "$key" "$port"
  [ -f "$SP/contam_$key" ] && iso "NIAH $key ran under contamination flag (results renamed below)"

  if [ -f "$coding" ]; then echo "--- skip coding $key (exists) ---"
  else
    echo "--- coding $key $(ts): streams per level/iteration ---"
    run uv run python -u scripts/run_qwen36_benchmark.py --model "$key" \
      --base-url "http://localhost:$port" --iterations "$ITERATIONS" --max-tokens 32768 --output-dir "$OUT"
    produced+=("$coding")
  fi
  if [ -f "$SP/contam_$key" ]; then echo "!! $key contaminated during coding: skipping agentworld"
  elif [ -f "$aw" ]; then echo "--- skip agentworld $key (exists) ---"
  else
    echo "--- agentworld $key $(ts): streams [i/N] per sample ---"
    run uv run python -u scripts/run_agentworld_benchmark.py --model-name "$key" \
      --base-url "http://localhost:$port/v1" --sample 2 --gen-max-tokens 32768 --sampler "$sampler" \
      --judge-model "$JUDGE_MODEL" --output-dir "$OUT"
    produced+=("$aw")
  fi

  stop_watchdog
  local peak; peak="$(cat "$SP/peak_$key" 2>/dev/null || echo NA)"
  iso "VRAM $key idle=${idle} MiB peak=${peak} MiB"
  iso "MAJFLT $key start=$flt0 end=$(majflt "$mpid") MemAvailable=$(mem_avail_mib) MiB"
  iso "XID $key delta=$(( $(xids) - XID0 ))"
  [ "$DRY_RUN" = "1" ] || printf '%s\t%s\t%s\t%s\n' "$(ts)" "$key" "$idle" "$peak" >> "$OUT/vram_peak.tsv"

  if [ -f "$SP/contam_$key" ]; then
    iso "CONTAMINATION $key: renaming this attempt's results to *.contaminated"
    for f in "${produced[@]}"; do [ -f "$f" ] && run mv --backup=numbered "$f" "$f.contaminated"; done
  fi
  quiet "stop_$svc" uv run gpumod service stop "$svc"
  CURRENT_SVC=""
  iso "ARM_END $key"
  [ "$DRY_RUN" = "1" ] || sleep 60   # quiesce: >= 60 s between a stop and the next start
}

for arm in "${ARMS[@]}"; do
  # shellcheck disable=SC2086
  set -- $arm
  echo "### arm $1 :$3 $(ts)  unit=$2 sampler=$4"
  run_arm "$1" "$2" "$3" "$4"
done

# ------------------------------------------------------------------------------------ report
write_report

# ----------------------------------------------------------------------------------- restore
echo "### restore prod $(ts)"
unblock_units
quiet restore_mode uv run gpumod mode switch "$PROD_MODE"
if [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ]; then
  quiet restore_lanaswap systemctl --user start "$LLAMA_SWAP.service"
  if wait_health "llama-swap" "7140"; then iso "RESTORE llama-swap /health OK on :7140"
  else iso "RESTORE FAIL llama-swap /health on :7140"; fi
fi
if wait_health "$INCUMBENT" "$INCUMBENT_PORT"; then iso "RESTORE mode $PROD_MODE: $INCUMBENT /health OK on :$INCUMBENT_PORT"
else iso "RESTORE FAIL $INCUMBENT /health on :$INCUMBENT_PORT"; fi
iso "restore verified"
iso "RUN_END contamination lines this file: $(grep -c CONTAMINATION "$ISO")"

cat <<'EOF'

############################################################################
# REMINDER (operator):
#   1. Turn the router leg back ON (k3s returns to its tier-1 member).
#   2. Restart the daily GPU agents / IDE assistants.
#   3. grep CONTAMINATION isolation_log.txt: every KEPT result must map to a
#      committed *.contaminated artifact (G8), the kept attempt clean.
#   4. PII gate on the dir before committing (scripts/check-pii.sh on the staged dir).
############################################################################
EOF
echo "### DONE $(ts)"; ls "$OUT"/result_*.json "$OUT"/REPORT.md 2>/dev/null || true
