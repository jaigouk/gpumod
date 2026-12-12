#!/usr/bin/env bash
# gpumod-v1rx (Swift GSQ-RCO bench, part 2): 4-arm SCREEN on the eGPU host (RTX 4090 24 GB,
# PCIe Gen1, nvidia_rs 0.2.0 + 580.196.07, llama.cpp v1.1.1 for every arm):
#   I   qwen38-27b-pi-q4xl-mtp-nb          :7128  incumbent (pi twin), thinking off
#   S-x swift-qwen4-35b-gsq-iq3xxs-xhigh   :7141  challenger, effort xhigh
#   S-h swift-qwen4-35b-gsq-iq3xxs         :7142  challenger, template default high
#   K   qwen4-35b-gsq-iq3xxs-xhigh-mtp     :7144  knowledge arm (ISTA xhigh), never adoptable
# Qwen4 arms: ctx 262144 + MTP n1 (part 1 adopted rows, ../smoke/probes.jsonl).
# Each arm: L1-L5 coding (5 iters @ 32768) + AgentWorldBench (own --sampler, judge opus).
# Copy of docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/screen/run_screen.sh; deltas
# (gpumod-v1rx Design):
#   1. BENCH/PROBES point here; arm order pi-nb, S-x, S-h, K.
#   2. Xid gate: XIDBASE at RUN_BEGIN; every watchdog tick compares the kernel Xid count.
#      On a delta: "XID <arm> delta=N", touch xid_<arm>, stop the arm unit (ends the
#      runner's requests, also catches the gpumod-fibk wedge); the arm's results are
#      renamed *.xid and the run dies (ABORT).
#   3. The RUN_END summary is lowercase (never matches the G6 XID/CONTAMINATION tokens).
#   4. Driver string read from /proc/driver/nvidia/version + lsmod nvidia_rs at start.
#   5. Title and caveats updated (K = pre-registered knowledge arm; ru5q vs q545 disclosure).
#   6. Restore = unblock, `gpumod mode switch code`, :7121 health check.
#   7. Re-runs: an arm with both result JSONs is skipped. Before re-running after an abort
#      or contamination, move ALL prior result_*.json into screen/attempt-<n>/ so the new
#      run is one session with all 4 arms.
#
# USAGE (inside `tmux new -s bench`; monitor from a SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/screen/run_screen.sh
#   REPORT_ONLY=1 bash docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/screen/run_screen.sh
#   ACK_ROUTER_OFF=1 bash docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/screen/run_screen.sh \
#       2>&1 | tee -a docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/screen/run.log
#
# OPERATOR PRECONDITIONS (the script cannot check these, hence ACK_ROUTER_OFF=1):
#   - the router's on-demand leg is OFF. A router-triggered `gpumod mode switch` stops every
#     running service (services/manager.py) and would kill the arm.
#   - the daily GPU agents / IDE assistants are stopped.
#   - pi is tier 1 of the k3s fallback chain (binds 0.0.0.0, gpumod-lnel): while it is
#     blocked, k3s clients fall through to their next tier until the restore.
#
# ENV knobs:
#   DRY_RUN=1          print every side-effecting command; start NO GPU process and touch NO
#                      systemd state. Read-only probes still run.
#   REPORT_ONLY=1      regenerate REPORT.md + charts/ from the result JSONs only.
#   SCREEN_OUT=DIR     output dir (default: this script's dir).
#   WATCH_INTERVAL=30  watchdog period in seconds.
#   HEALTH_TRIES=120   /health polls x 5 s per start (default 10 min).
#
# CTX / KV: owned by the presets (smoke-ladder adopted rows: GSQ 524288 q8_0, no MTP).
# This script passes NO ctx/KV flags.
#
# RESUMABLE: an arm whose result_<id>.json AND result_agentworld_<id>.json both exist is
# skipped; a phase whose JSON exists is skipped. A contaminated attempt renames its JSONs to
# *.contaminated, so the next run redoes that arm.
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1

DRY_RUN="${DRY_RUN:-0}"
REPORT_ONLY="${REPORT_ONLY:-0}"
WATCH_INTERVAL="${WATCH_INTERVAL:-30}"
HEALTH_TRIES="${HEALTH_TRIES:-120}"
JUDGE_MODEL=opus
ITERATIONS=5
BENCH=docs/benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi
PROBES="$BENCH/smoke/probes.jsonl"
SKIPPED="$BENCH/screen/skipped.txt"
OUT="${SCREEN_OUT:-$BENCH/screen}"
SP="$(mktemp -d)"
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

PROD=qwen38-27b-pi-q4xl-mtp        # prod unit (pi, tier 1 of the k3s fallback chain)
PROD_PORT=7121
PROD_MODE=code                     # modes/code.yaml: pi + the iGPU sidecars
INCUMBENT=qwen38-27b-pi-q4xl-mtp-nb
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
DROPIN_DIR="$XDG_RUNTIME_DIR/systemd/user/$PROD.service.d"
DROPIN="$DROPIN_DIR/99-bench-block.conf"

# Arms in run order (re-groom): pi-nb, t06, S1, S3, S4; any other adopted arm after them.
# Each line: "registry-id service-id port sampler-name". The sampler name is the
# sampler_config entry whose object IS REGISTRY[id].sampler (G7 checks the same identity).
build_arms() {
  uv run python -I -c '
import json, pathlib, sys
from gpumod.benchmarks.coding.sampler_config import config_names, get_config
from gpumod.benchmarks.model_registry import REGISTRY
probes, skipped, incumbent = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in pathlib.Path(probes).read_text().splitlines() if l.strip()]
adopted = [r["arm_id"] for r in rows if r.get("adopted") is True]
sk = pathlib.Path(skipped)
skip = set(sk.read_text().split()) if sk.exists() else set()
order = [incumbent, "swift-qwen4-35b-gsq-iq3xxs-xhigh", "swift-qwen4-35b-gsq-iq3xxs", "qwen4-35b-gsq-iq3xxs-xhigh-mtp"]
arms = [incumbent] + [a for a in dict.fromkeys(adopted) if a not in skip and a != incumbent]
arms.sort(key=lambda a: order.index(a) if a in order else len(order))
for a in arms:
    spec = REGISTRY[a]
    names = [n for n in config_names() if get_config(n) is spec.sampler]
    if len(names) != 1:
        sys.exit(f"{a}: sampler resolves to {names}, expected exactly one name")
    print(a, spec.service_id, spec.port, names[0])
' "$PROBES" "$SKIPPED" "$INCUMBENT"
}
mapfile -t ARMS < <(build_arms)
[ "${#ARMS[@]}" -ge 2 ] || { echo "!! ABORT: arm list empty or incumbent-only (${#ARMS[@]})" >&2; exit 1; }

if [ "$DRY_RUN" = "1" ] || [ "$REPORT_ONLY" = "1" ]; then ISO="$SP/isolation.log"; else mkdir -p "$OUT"; ISO="$OUT/isolation.log"; fi

# ---------------------------------------------------------------------------------- helpers
ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
run() {  # run a side-effecting command, or print it under DRY_RUN
  if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi
  "$@"
}
quiet() {  # $1=log name: like run(), but output goes to $SP/<name>.log (gpumod/systemd output can
          # quote unit paths under $HOME; stdout is tee'd into the committed run.log)
  local log="$SP/$1.log"; shift
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  "$@" >> "$log" 2>&1 || { local rc=$?; echo "!! FAIL rc=$rc: $* (see $log)"; return "$rc"; }
}
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
main_pid() { systemctl --user show -p MainPID --value "$1.service" 2>/dev/null; }
xid_count() { journalctl -k -b --no-pager -q 2>/dev/null | grep -c Xid || true; }
XIDBASE=""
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
BLOCK_ACTIVE=0; WD_PID=""; CURRENT_SVC=""; CLEANED=0

block_prod() {
  printf '[Unit]\nRefuseManualStart=yes\n' > "$SP/99-bench-block.conf"
  [ -e "$DROPIN" ] && iso "BLOCK note: $PROD drop-in pre-existed (leftover?), overwriting; trap removes it"
  run install -D -m 0644 "$SP/99-bench-block.conf" "$DROPIN" || die "BLOCK install failed"
  BLOCK_ACTIVE=1
  run systemctl --user daemon-reload || die "BLOCK daemon-reload failed"
  iso "BLOCK installed 99-bench-block.conf (RefuseManualStart=yes on $PROD.service)"
  if [ "$DRY_RUN" = "1" ]; then
    run systemctl --user show -p RefuseManualStart --value "$PROD.service"
    run systemctl --user start "$PROD.service"
    iso "BLOCK check skipped (dry run): a real run requires the start above to be REFUSED"
    return 0
  fi
  local v; v="$(systemctl --user show -p RefuseManualStart --value "$PROD.service")"
  [ "$v" = "yes" ] || die "BLOCK not effective: RefuseManualStart=$v"
  # Refused-start check: the manual start MUST be refused.
  if systemctl --user start "$PROD.service" 2> "$SP/refuse.err"; then
    iso "BLOCK FAIL: manual start of $PROD was NOT refused, stopping it"
    systemctl --user stop "$PROD.service"
    die "prod unit start not refused"
  fi
  if grep -qi 'refuse' "$SP/refuse.err"; then
    iso "BLOCK OK: manual start refused ($(head -1 "$SP/refuse.err" | cut -c1-160))"
  else
    iso "BLOCK ?: start failed but not with 'refused': $(head -1 "$SP/refuse.err" | cut -c1-160)"
    die "refused-start check inconclusive"
  fi
}

unblock_prod() {
  [ "$BLOCK_ACTIVE" = "1" ] || return 0
  run rm -f "$DROPIN"
  run rmdir --ignore-fail-on-non-empty "$DROPIN_DIR"
  run systemctl --user daemon-reload
  BLOCK_ACTIVE=0
  iso "UNBLOCK removed the $PROD drop-in + daemon-reload"
}

watchdog() {  # $1=arm (registry id, for files/logs) $2=service id. Foreign compute PID -> CONTAMINATION.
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
    xn="$(xid_count)"
    if [ -n "$XIDBASE" ] && [ "${xn:-0}" -gt "$XIDBASE" ] && [ ! -f "$SP/xid_$key" ]; then
      touch "$SP/xid_$key"
      iso "XID $key delta=$((xn - XIDBASE)) count=$xn base=$XIDBASE: stopping unit $svc"
      systemctl --user stop "$svc.service" >/dev/null 2>&1
    fi
    sleep "$WATCH_INTERVAL"
  done
}

start_watchdog() {  # $1=arm $2=service
  rm -f "$SP/peak_$1" "$SP/contam_$1" "$SP/xid_$1"
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY-RUN: watchdog $1 (unit $2) every ${WATCH_INTERVAL}s in background (compute-app PIDs vs MainPID, peak memory.used)"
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

cleanup() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  stop_watchdog
  if [ -n "$CURRENT_SVC" ]; then
    iso "CLEANUP stopping in-flight unit $CURRENT_SVC"
    quiet "stop_$CURRENT_SVC" uv run gpumod service stop "$CURRENT_SVC"
  fi
  unblock_prod
  if [ "$DRY_RUN" = "1" ]; then echo "(dry-run scratch dir removed: $SP)"; fi
  rm -rf "$SP"   # scratch: dry-run isolation log, per-unit logs, report dir
}
trap cleanup EXIT
# shellcheck disable=SC2064  # $sig is meant to expand now, once per signal
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig"; done

# ------------------------------------------------------------------------- report (function)
write_report() {  # unified report from the result JSONs in $OUT -> $OUT/REPORT.md + charts/
  echo "### unified report $(ts)"
  local arm k CODING=() AWR=() RPT AW_ARGS
  for arm in "${ARMS[@]}"; do
    k="${arm%% *}"
    { [ -f "$OUT/result_$k.json" ] || [ "$DRY_RUN" = "1" ]; } && CODING+=("$OUT/result_$k.json")
    { [ -f "$OUT/result_agentworld_$k.json" ] || [ "$DRY_RUN" = "1" ]; } && AWR+=("$OUT/result_agentworld_$k.json")
  done
  if [ "${#CODING[@]}" -eq 0 ]; then echo "!! no result files, report skipped"; return 0; fi
  local caveats=(
    --caveat "SCREEN, not the final run: 5 coding iterations per arm (25 levels). Deciding rule = README amendment A1 (strict parity: ctx >= 163840, 25/25, AW >= AW(pi) - 5, Tc and Ta <= 1.05x pi). promotion.json (screen:25/25+E2+AW>=pi-10) and verdict.json (ru5q:25/25+AW>=pi-10+Tc<=2x+Ta<=2x) are computed as inputs and reported. The 20261210 verdict.json used q545+E1+E2; the screen rule is unchanged."
    --caveat "K = qwen4-35b-gsq-iq3xxs-xhigh-mtp is a PRE-REGISTERED KNOWLEDGE ARM (ISTA weights on the Swift arms' block): measured, never adoptable. S-x vs K is the weights-only comparison."
    --caveat "All arms on llama.cpp v1.1.1. The pi arm is qwen38-27b-pi-q4xl-mtp-nb, a twin of the production pick (163840 q4_0 K/V, MTP n2, thinking OFF). Qwen4 arms: 262144 q8_0 K/V + MTP n1 (q8_0 draft KV), --ple ngram Q8_0 (lazy CPU mmap), thinking ON."
    --caveat "AgentWorld runs the deciding protocol only: each arm's own sampler recipe via --sampler (pi-nb non_thinking; Qwen4 arms qwen4_thinking = the card defaults). --gen-max-tokens 32768. n = 14 is directional (paired SE about 6-8 points in 20261210)."
    --caveat "Isolation: prod blocked, mode blank, eGPU integrity gate, per-arm watchdog for foreign compute PIDs and kernel Xid lines (nvidia_rs, gpumod-fibk). One untimed warm-up request per arm runs before iteration 1."
  )
  RPT="$SP/report"
  AW_ARGS=(); [ "${#AWR[@]}" -gt 0 ] && AW_ARGS=(--agentworld "${AWR[@]}")
  run uv run python -u scripts/run_benchmarks.py --coding "${CODING[@]}" "${AW_ARGS[@]}" \
    --output-dir "$RPT" \
    --title "Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS screen (xhigh + high, ISTA xhigh knowledge arm) vs qwen38-27b-pi-q4xl-mtp: coding (L1-L5, 5 iters) + AgentWorldBench (RTX 4090 eGPU, Gen1)" \
    --llamacpp-version "v1.1.1 (~/bin/llama.cpp-v1.1.1, commit 1579b02, includes PR #33626)" \
    --driver-version "$DRIVER_VER userspace + nvidia_rs.ko 0.2.0 ($NVRS_MODS nvidia_rs modules loaded; nvdriver, for the whole run window)" \
    "${caveats[@]}"
  run cp "$RPT/README.md" "$OUT/REPORT.md"
  run rm -rf "$OUT/charts"
  run cp -r "$RPT/charts" "$OUT/charts"
}

# ---------------------------------------------------------------------------- preconditions
echo "### gpumod-v1rx screen $(ts)  DRY_RUN=$DRY_RUN  REPORT_ONLY=$REPORT_ONLY  arms=${#ARMS[@]}  OUT=$OUT"
if [ "$REPORT_ONLY" = "1" ]; then
  write_report
  echo "### DONE (report only) $(ts)"; ls "$OUT"/REPORT.md "$OUT"/charts/*.png 2>/dev/null || true
  rm -rf "$SP"
  exit 0
fi
DRIVER_VER="$(head -1 /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
NVRS_MODS="$(lsmod | grep -c nvidia_rs || true)"
XIDBASE="$(xid_count)"
iso "RUN_BEGIN dry_run=$DRY_RUN arms=$(printf '%s,' "${ARMS[@]%% *}")"
iso "XIDBASE count=$XIDBASE driver=$DRIVER_VER nvidia_rs_modules=$NVRS_MODS"

if [ "${ACK_ROUTER_OFF:-0}" != "1" ]; then
  if [ "$DRY_RUN" = "1" ]; then echo "WARN: ACK_ROUTER_OFF=1 not set (required for a real run)"
  else die "set ACK_ROUTER_OFF=1 after turning the router leg OFF and stopping the daily GPU agents (k3s falls to its next tier while pi is blocked)"; fi
fi

# 1. judge probe (claude -p, opus): AgentWorld is part of acceptance, so it is a hard gate.
if [ "$DRY_RUN" = "1" ]; then
  echo "DRY-RUN: echo ping | timeout 60 claude -p --model $JUDGE_MODEL   (hard gate)"
else
  command -v claude >/dev/null 2>&1 && echo ping | timeout 60 claude -p --model "$JUDGE_MODEL" >/dev/null 2>&1 \
    || die "judge claude -p --model $JUDGE_MODEL not reachable"
  iso "JUDGE OK claude -p --model $JUDGE_MODEL"
fi

# 2. block the prod unit BEFORE blanking, so nothing can restart it in between.
block_prod

# 3. mode switch blank, then assert sidecars down and no compute apps on the card.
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
#    Only summary lines go to isolation.log (the full output quotes host-named journal lines).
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

# 5. MemAvailable (also logged per arm).
ma="$(mem_avail_mib)"; iso "MemAvailable=${ma} MiB (pre-run)"
[ "$ma" -ge 2048 ] || [ "$DRY_RUN" = "1" ] || die "MemAvailable ${ma} MiB < 2 GiB"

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
  warmup "$key" "$port"
  start_watchdog "$key" "$svc"

  if [ -f "$coding" ]; then echo "--- skip coding $key (exists) ---"
  else
    echo "--- coding $key $(ts): streams per level/iteration ---"
    run uv run python -u scripts/run_qwen36_benchmark.py --model "$key" \
      --base-url "http://localhost:$port" --iterations "$ITERATIONS" --max-tokens 32768 --output-dir "$OUT"
    produced+=("$coding")
  fi
  if [ -f "$SP/xid_$key" ]; then echo "!! $key Xid during coding: skipping agentworld"
  elif [ -f "$SP/contam_$key" ]; then echo "!! $key contaminated during coding: skipping agentworld"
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
  [ "$DRY_RUN" = "1" ] || printf '%s\t%s\t%s\t%s\n' "$(ts)" "$key" "$idle" "$peak" >> "$OUT/vram_peak.tsv"

  if [ -f "$SP/xid_$key" ]; then
    for f in "${produced[@]}"; do [ -f "$f" ] && run mv --backup=numbered "$f" "$f.xid"; done
    quiet "stop_$svc" uv run gpumod service stop "$svc"; CURRENT_SVC=""
    die "Xid during arm $key: results renamed *.xid (Edge case 1: comment on gpumod-fibk, do not retry blindly)"
  fi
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
unblock_prod
quiet restore_prod uv run gpumod mode switch "$PROD_MODE"
if wait_health "$PROD" "$PROD_PORT"; then iso "RESTORE mode $PROD_MODE: $PROD /health OK on :$PROD_PORT"
else iso "RESTORE FAIL $PROD /health on :$PROD_PORT"; fi
iso "RUN_END contamination lines: $(grep -c ' CONTAMINATION ' "$ISO"), xid lines: $(grep -c ' XID ' "$ISO"), xid count now: $(xid_count) (base $XIDBASE)"

cat <<'EOF'

############################################################################
# REMINDER (operator):
#   1. Turn the router leg back ON (k3s returns to tier 1 = pi on its own).
#   2. Restart the daily GPU agents / IDE assistants.
#   3. grep CONTAMINATION isolation.log: every KEPT result must have none.
#   4. PII gate on the dir before committing (scripts/check-pii.sh on the staged dir).
############################################################################
EOF
echo "### DONE $(ts)"; ls "$OUT"/result_*.json "$OUT"/REPORT.md 2>/dev/null || true
