#!/usr/bin/env bash
# gpumod-erxi.2 — Arm OFFSETS only: qwen38-27b-pi-q4xl-mtp (as its v1.1.1 twin -nb) on the
# eGPU host (RTX 4090 24 GB, PCIe Gen1 link, llama.cpp v1.1.1), with the SAME nvdriver stack
# as the 20261211 baseline (nvidia_rs.ko 0.2.0 + 580.196.07 GSP, disable_cuda_p2=1) PLUS the
# moderate offset tier ACTIVE: gpc_clk_offset_mhz=180 mem_clk_offset_mhz=1500 (gpumod-erxi.1
# smoke ADOPT; flip window P3: temp conf + update-initramfs -u + reboot, registry-verified).
# Arm: L1-L5 coding (15 iters @ 32768) + AgentWorldBench (judge = claude -p, opus).
# Copy of the etq5.4 script (20261211); changes: OUT, offsets-active registry precondition,
# caveats/title/reminder retargeted, verdict rule pre-registered in REPORT.md vs the
# 20261211 nvdriver baseline. Arm config is otherwise IDENTICAL to the baseline arm — the
# ONLY intended variable is the offset tier.
#
# Dir date = 20261211.
#
# BASELINE ("before"): docs/benchmarks/20261211_nvdriver_vs_stock/ — 15 iters, decode TPS
# 75.70, coding prefill 76.1 (committed 2026-12-11). ADOPT iff mean coding prefill >
# 1.05 x 76.1 = 79.9 AND coding >= 99.0 AND decode >= 71.9 AND AgentWorld >= 48.2.
#
# USAGE (inside `tmux new -s bench`; monitor from a SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261211_nvdriver_tuning_vs_20261211/run_bench.sh
#   REPORT_ONLY=1 bash docs/benchmarks/20261211_nvdriver_tuning_vs_20261211/run_bench.sh
#   ACK_ROUTER_OFF=1 bash docs/benchmarks/20261211_nvdriver_tuning_vs_20261211/run_bench.sh \
#       2>&1 | tee -a docs/benchmarks/20261211_nvdriver_tuning_vs_20261211/run.log
#
# OPERATOR PRECONDITIONS (the script cannot check these, hence ACK_ROUTER_OFF=1):
#   - the router's on-demand pi leg is OFF. A router-triggered `gpumod mode switch`
#     stops every running service (services/manager.py) and would kill the arm.
#   - the daily GPU agents / IDE assistants are stopped (operator-approved 2026-12-11).
#   - k3s clients fall through to their next tier while pi (:7121) is blocked (etq5.3 note).
#   - the OFFSETS flip window is DONE and verified (see the registry precondition below).

# ARGS-vs-baseline guard for human reviewers: the arm passes NO ctx/KV/sampler flags;
# config lives in the presets exactly as in the 20261211 baseline run.
#
# ENV knobs:
#   DRY_RUN=1          print every side-effecting command; start NO GPU process and touch NO
#                      systemd state. Read-only probes (nvidia-smi query, is-active, MemAvailable)
#                      still run so the dry run shows the real host state.
#   REPORT_ONLY=1      regenerate REPORT.md + charts/ from the committed result JSONs ONLY.
#                      Skips the ACK, judge, block, blank, integrity, arm and restore
#                      sections: no GPU, no systemd, no isolation.log/vram_peak.tsv writes.
#                      Combine with DRY_RUN=1 to print just the report commands.
#                      NOTE (erxi.2): the generated REPORT.md is the single-arm machine
#                      report; the committed REPORT.md is the hand-written A/B comparison
#                      vs the 20261211 nvdriver baseline (pre-registered rule inside).
#   WATCH_INTERVAL=30  watchdog period in seconds.
#   HEALTH_TRIES=120   /health polls x 5 s per start (default 10 min).
#
# CTX / KV: owned by the presets (q545.2 ladder: Qwen4 212992 q8_0 K/V no MTP; pi twin =
# hs69.30 163840 q4_0 K/V). This script passes NO ctx/KV/sampler flags.
#
# RESUMABLE: an arm whose result_<id>.json AND result_agentworld_<id>.json both exist is
# skipped; a phase whose JSON exists is skipped. A contaminated attempt renames its JSONs to
# *.contaminated, so the next run redoes that arm. Delete a result_*.json to force a re-run.
#
# COMPARABILITY (do not "improve" without re-baselining):
#   - coding: --iterations 15 --max-tokens 32768 (runner default; 20260720 constant).
#   - agentworld: --sample 2 --gen-max-tokens 32768 --gen-temp 0.6 --judge-model opus.
#     32768 is the gpumod-8d9n / hs69.5 13:54 decision; NOT comparable with the older
#     bench dirs that ran at 2048. Report n_truncated per arm.
#   - per-arm samplers / reasoning come from the presets + runner registry (QWEN4_THINKING,
#     NON_THINKING x2).
#
# REPORT: scripts/run_benchmarks.py always writes <output-dir>/README.md. To keep the
# hand-written README.md, it is pointed at a scratch dir and its README.md is copied to
# $OUT/REPORT.md (+ charts/).
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1

DRY_RUN="${DRY_RUN:-0}"
REPORT_ONLY="${REPORT_ONLY:-0}"
WATCH_INTERVAL="${WATCH_INTERVAL:-30}"
HEALTH_TRIES="${HEALTH_TRIES:-120}"
JUDGE_MODEL=opus
OUT=docs/benchmarks/20261211_nvdriver_tuning_vs_20261211
ART="$OUT/artifacts"   # result JSONs live under artifacts/ (erxi.2 AC-2)
SP="$(mktemp -d)"
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

PROD=qwen38-27b-pi-q4xl-mtp        # prod unit (pi pick on :7121; was qwen38-27b-q4xl-mtp :7120 in q545.4)
PROD_PORT=7121
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
DROPIN_DIR="$XDG_RUNTIME_DIR/systemd/user/$PROD.service.d"
DROPIN="$DROPIN_DIR/99-bench-block.conf"

# Arms in run order: "service-id port" (service id == registry key == --model / --model-name).
# erxi.2: OFFSETS arm only — the baseline arm is the committed 20261211 NVDRIVER run
# (docs/benchmarks/20261211_nvdriver_vs_stock/, referenced not re-run); the smoke (erxi.1)
# adopted NO -ub rung, so there is no UB arm and no COMBINED arm.
ARMS=(
  "qwen38-27b-pi-q4xl-mtp-nb 7128"
)

if [ "$DRY_RUN" = "1" ] || [ "$REPORT_ONLY" = "1" ]; then ISO="$SP/isolation.log"; else mkdir -p "$OUT" "$ART"; ISO="$OUT/isolation.log"; fi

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
majflt() { awk '{print $12}' "/proc/$1/stat" 2>/dev/null || echo NA; }  # $1=pid, major faults

is_descendant() {  # $1=pid $2=ancestor — true if pid == ancestor or descends from it
  local p="$1"
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
    [ "$p" = "$2" ] && return 0
    p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"
  done
  return 1
}

warmup() {  # $1=label $2=port — one identical untimed request, excluded from results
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
BLOCK_ACTIVE=0; WD_PID=""; CURRENT_ARM=""; CLEANED=0

block_prod() {
  printf '[Unit]\nRefuseManualStart=yes\n' > "$SP/99-bench-block.conf"
  [ -e "$DROPIN" ] && iso "BLOCK note: $DROPIN pre-existed (leftover?) — overwriting; trap removes it"
  run install -D -m 0644 "$SP/99-bench-block.conf" "$DROPIN" || die "BLOCK install failed"
  BLOCK_ACTIVE=1
  run systemctl --user daemon-reload || die "BLOCK daemon-reload failed"
  iso "BLOCK installed $DROPIN (RefuseManualStart=yes on $PROD.service)"
  if [ "$DRY_RUN" = "1" ]; then
    run systemctl --user show -p RefuseManualStart --value "$PROD.service"
    run systemctl --user start "$PROD.service"
    iso "BLOCK check skipped (dry run) — real run requires the start above to be REFUSED"
    return 0
  fi
  local v; v="$(systemctl --user show -p RefuseManualStart --value "$PROD.service")"
  [ "$v" = "yes" ] || die "BLOCK not effective: RefuseManualStart=$v"
  # Refused-start check (grooming): the manual start MUST be refused.
  if systemctl --user start "$PROD.service" 2> "$SP/refuse.err"; then
    iso "BLOCK FAIL: manual start of $PROD was NOT refused — stopping it"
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
  iso "UNBLOCK removed $DROPIN + daemon-reload"
}

watchdog() {  # $1=arm (background loop). Foreign compute PID -> CONTAMINATION.
  local key="$1" peak=0 seen=" " used main pid
  while :; do
    used="$(gpu_used_mib)"
    if [ -n "$used" ] && [ "$used" -gt "$peak" ] 2>/dev/null; then peak="$used"; echo "$peak" > "$SP/peak_$key"; fi
    main="$(main_pid "$key")"
    if [ -z "$main" ] || [ "$main" = "0" ]; then
      iso "WATCHDOG $key MainPID=0 (unit down?)"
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

start_watchdog() {  # $1=arm
  rm -f "$SP/peak_$1" "$SP/contam_$1"
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY-RUN: watchdog $1 every ${WATCH_INTERVAL}s in background (compute-app PIDs vs MainPID, peak memory.used)"
    echo "         dry tick: compute_pids=[$(compute_pids | tr '\n' ' ')] memory.used=$(gpu_used_mib) MiB MainPID=$(main_pid "$1")"
    return 0
  fi
  watchdog "$1" & WD_PID=$!
  iso "WATCHDOG start $1 pid=$WD_PID interval=${WATCH_INTERVAL}s"
}

stop_watchdog() {
  [ -n "$WD_PID" ] || return 0
  kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null
  iso "WATCHDOG stop pid=$WD_PID"; WD_PID=""
}

cleanup() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  stop_watchdog
  if [ -n "$CURRENT_ARM" ]; then
    iso "CLEANUP stopping in-flight arm $CURRENT_ARM"
    quiet "stop_$CURRENT_ARM" uv run gpumod service stop "$CURRENT_ARM"
  fi
  unblock_prod
  [ "$DRY_RUN" = "1" ] && echo "(dry-run isolation log: $ISO)"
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
    { [ -f "$ART/result_$k.json" ] || [ "$DRY_RUN" = "1" ]; } && CODING+=("$ART/result_$k.json")
    { [ -f "$ART/result_agentworld_$k.json" ] || [ "$DRY_RUN" = "1" ]; } && AWR+=("$ART/result_agentworld_$k.json")
  done
  if [ "${#CODING[@]}" -eq 0 ]; then echo "!! no result files — report skipped"; return 0; fi
  local caveats=(
    --caveat "Arm OFFSETS (gpumod-erxi.2): same kernel stack as the 20261211 baseline (nvidia_rs.ko 0.2.0 (nvdriver, https://github.com/nvdriver/nvdriver) + 580.196.07 GSP, disable_cuda_p2=1) with the moderate offset tier ACTIVE: gpc_clk_offset_mhz=180 mem_clk_offset_mhz=1500, applied via temp modprobe conf + update-initramfs + reboot; /proc registry Gpc/Mem verified before the run."
    --caveat "The baseline ('before') is the committed 20261211 NVDRIVER arm (docs/benchmarks/20261211_nvdriver_vs_stock/, 15 iters, decode TPS 75.70, coding prefill 76.1): same harness, preset, port 7128, llama.cpp v1.1.1, same nvdriver stack WITHOUT clock offsets (registry 0/0). Operator-approved single-fresh-arm design; the ONLY intended variable is the offset tier. The offsets were adopted on integrity/soak/revert evidence in the gpumod-erxi.1 smoke, not on benchmark numbers."
    --caveat "The pi arm is qwen38-27b-pi-q4xl-mtp-nb, the same twin the 20261211 baseline arm ran (differs from the prod pick qwen38-27b-pi-q4xl-mtp :7121 only in build/port/alias). Thinking OFF; 163840 q4_0 K/V + MTP n2, FA on."
    --caveat "One untimed warm-up request runs before iteration 1; major faults are logged per arm in isolation.log."
    --caveat "AgentWorld --gen-temp 0.6 --gen-max-tokens 32768, judge opus — identical to the 20261211 baseline arm, so the AW guardrail comparison is apples-to-apples."
  )
  local VERDICT_ARGS=()  # verdict.md is written after the numbers are seen; absent on the first pass
  [ -f "$OUT/verdict.md" ] && VERDICT_ARGS=(--verdict-file "$OUT/verdict.md")
  RPT="$SP/report"
  AW_ARGS=(); [ "${#AWR[@]}" -gt 0 ] && AW_ARGS=(--agentworld "${AWR[@]}")
  run uv run python -u scripts/run_benchmarks.py --coding "${CODING[@]}" "${AW_ARGS[@]}" \
    --output-dir "$RPT" \
    --title "offsets arm (gpc=180/mem=1500) — qwen38-27b-pi-q4xl-mtp, vs the 20261211 nvdriver baseline (RTX 4090 eGPU, Gen1)" \
    "${caveats[@]}" \
    "${VERDICT_ARGS[@]}"
  # erxi.2: REPORT.md is the hand-written pre-registered A/B comparison — do NOT clobber it;
  # the generated single-arm machine report lands in REPORT_machine.md.
  run cp "$RPT/README.md" "$OUT/REPORT_machine.md"
  run rm -rf "$OUT/charts"
  run cp -r "$RPT/charts" "$OUT/charts"
}

# ---------------------------------------------------------------------------- preconditions
echo "### erxi.2 offsets bench $(ts)  DRY_RUN=$DRY_RUN  REPORT_ONLY=$REPORT_ONLY  arms=${#ARMS[@]}  OUT=$OUT"
if [ "$REPORT_ONLY" = "1" ]; then   # gpumod-hs69.35: report block only, nothing else
  write_report
  echo "### DONE (report only) $(ts)"; ls "$OUT"/REPORT.md "$OUT"/charts/*.png 2>/dev/null || true
  rm -rf "$SP"   # scratch report dir + scratch isolation log; nothing else lives there
  exit 0
fi
iso "RUN_BEGIN dry_run=$DRY_RUN arms=$(printf '%s,' "${ARMS[@]%% *}")"

if [ "${ACK_ROUTER_OFF:-0}" != "1" ]; then
  if [ "$DRY_RUN" = "1" ]; then echo "WARN: ACK_ROUTER_OFF=1 not set (required for a real run)"
  else die "set ACK_ROUTER_OFF=1 after turning the router qwen38 leg OFF and stopping the daily GPU agents"; fi
fi

# 1. judge probe (claude -p, opus) — AgentWorld is part of acceptance, so it is a hard gate.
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

# 4. eGPU link-integrity gate (DMA byte-compare; PASS = 0 bad bytes). Runs a short CUDA
#    process, so it is skipped under DRY_RUN. Only summary lines go to isolation.log (the
#    full output quotes kernel journal lines that carry the host name).
[ -e "$EGPU_MARKER" ] && die "$EGPU_MARKER present — boot-time link verification FAILED"

# 3b. OFFSETS-arm precondition (gpumod-erxi.2): the moderate tier must be ACTIVE — the
#     operator flip window (temp conf + update-initramfs -u + reboot) ran and stuck. The
#     arm is meaningless without it, and a silent 0/0 registry would just re-run the
#     baseline. Idle nvidia-smi clocks do NOT show offsets — the registry is the proof.
REG=/proc/driver/nvidia/gpus/0000:01:00.0/registry
[ -r "$REG" ] || die "cannot read $REG"
grep -q '^GpcClkOffsetMhz=180' "$REG" && grep -q '^MemClkOffsetMhz=1500' "$REG" \
  || die "offsets NOT active in $REG — run the P3 flip window first (conf + update-initramfs -u + reboot; verify Gpc=180/Mem=1500)"
iso "OFFSETS ACTIVE $(grep -E '^(Gpc|Mem)ClkOffsetMhz' "$REG" | tr '\n' ' ')"
if [ "$DRY_RUN" = "1" ]; then
  [ -x "$INTEGRITY" ] && echo "integrity checker present: $INTEGRITY" || echo "WARN: integrity checker missing: $INTEGRITY"
  run "$INTEGRITY" 32 10
else
  [ -x "$INTEGRITY" ] || die "integrity checker missing: $INTEGRITY"
  "$INTEGRITY" 32 10 > "$SP/integrity.log" 2>&1; rc=$?
  iso "EGPU_INTEGRITY rc=$rc $(grep -E 'H2D throughput|passes corrupted|VERDICT' "$SP/integrity.log" | tr -s ' ' | tr '\n' ' ')"
  [ "$rc" = "0" ] && grep -q 'VERDICT: PASS' "$SP/integrity.log" && grep -qE ' 0 bad bytes' "$SP/integrity.log" \
    || die "eGPU link integrity FAILED — no GPU work (see $SP/integrity.log)"
fi

# 5. MemAvailable (also logged per arm).
ma="$(mem_avail_mib)"; iso "MemAvailable=${ma} MiB (pre-run)"
[ "$ma" -ge 2048 ] || [ "$DRY_RUN" = "1" ] || die "MemAvailable ${ma} MiB < 2 GiB"

# --------------------------------------------------------------------------------- per arm
run_arm() {  # $1=service-id $2=port
  local key="$1" port="$2"
  local coding="$ART/result_$key.json" aw="$ART/result_agentworld_$key.json"
  local produced=() pids
  if [ -f "$coding" ] && [ -f "$aw" ]; then echo "### skip $key — both results present"; return 0; fi

  pids="$(compute_pids | tr '\n' ' ')"
  if [ -n "${pids// /}" ] && [ "$DRY_RUN" != "1" ]; then
    iso "CONTAMINATION $key pre-start compute_pids=[$pids] — arm skipped"; return 1
  fi
  iso "ARM_BEGIN $key port=$port MemAvailable=$(mem_avail_mib) MiB"
  CURRENT_ARM="$key"
  quiet "start_$key" uv run gpumod service start "$key" \
    || { iso "ARM_START_FAIL $key"; quiet "stop_$key" uv run gpumod service stop "$key"; CURRENT_ARM=""; return 1; }
  if ! wait_health "$key" "$port"; then
    iso "ARM_HEALTH_TIMEOUT $key"; quiet "stop_$key" uv run gpumod service stop "$key"; CURRENT_ARM=""; sleep 15; return 1
  fi
  local idle mpid flt0; idle="$(gpu_used_mib)"; mpid="$(main_pid "$key")"; flt0="$(majflt "$mpid")"
  iso "ARM_UP $key MainPID=$mpid vram_after_load=${idle} MiB majflt=$flt0"
  warmup "$key" "$port"
  start_watchdog "$key"

  if [ -f "$coding" ]; then echo "--- skip coding $key (exists) ---"
  else
    echo "--- coding $key $(ts) — streams per level/iteration ---"
    run uv run python -u scripts/run_qwen36_benchmark.py --model "$key" \
      --base-url "http://localhost:$port" --iterations 15 --max-tokens 32768 --output-dir "$ART"
    produced+=("$coding")
  fi
  if [ -f "$SP/contam_$key" ]; then echo "!! $key contaminated during coding — skipping agentworld"
  elif [ -f "$aw" ]; then echo "--- skip agentworld $key (exists) ---"
  else
    echo "--- agentworld $key $(ts) — streams [i/N] per sample ---"
    run uv run python -u scripts/run_agentworld_benchmark.py --model-name "$key" \
      --base-url "http://localhost:$port/v1" --sample 2 --gen-max-tokens 32768 --gen-temp 0.6 \
      --judge-model "$JUDGE_MODEL" --output-dir "$ART"
    produced+=("$aw")
  fi

  stop_watchdog
  local peak; peak="$(cat "$SP/peak_$key" 2>/dev/null || echo NA)"
  iso "VRAM $key idle=${idle} MiB peak=${peak} MiB"
  iso "MAJFLT $key start=$flt0 end=$(majflt "$mpid") MemAvailable=$(mem_avail_mib) MiB"
  [ "$DRY_RUN" = "1" ] || printf '%s\t%s\t%s\t%s\n' "$(ts)" "$key" "$idle" "$peak" >> "$OUT/vram_peak.tsv"

  if [ -f "$SP/contam_$key" ]; then
    iso "CONTAMINATION $key — renaming this attempt's results to *.contaminated"
    for f in "${produced[@]}"; do [ -f "$f" ] && run mv --backup=numbered "$f" "$f.contaminated"; done
  fi
  quiet "stop_$key" uv run gpumod service stop "$key"
  CURRENT_ARM=""
  iso "ARM_END $key"
  [ "$DRY_RUN" = "1" ] || sleep 15   # quiesce
}

for arm in "${ARMS[@]}"; do
  # shellcheck disable=SC2086
  set -- $arm
  echo "### arm $1 :$2 $(ts)"
  run_arm "$1" "$2"
done

# ------------------------------------------------------------------------------------ report
write_report

# ----------------------------------------------------------------------------------- restore
echo "### restore prod $(ts)"
unblock_prod
# erxi.2: pre-window state is mode blank + prod pi :7121 running (the flip-window reboot
# lands with the operator's standard startup; the arm ran blank + blocked). Reproduce it:
# stay blank, start the prod unit, health-check. (`mode switch $PROD` would flip the mode,
# which the operator did not ask for.)
quiet restore_prod uv run gpumod service start "$PROD"
if wait_health "$PROD" "$PROD_PORT"; then iso "RESTORE $PROD /health OK on :$PROD_PORT"
else iso "RESTORE FAIL $PROD /health on :$PROD_PORT"; fi
iso "RESTORE mode blank + prod running (pre-run state); contamination lines this file: $(grep -c CONTAMINATION "$ISO")"

cat <<'EOF'

############################################################################
# REMINDER (operator):
#   1. Turn the router's on-demand pi leg back ON.
#   2. Restart the daily GPU agents / IDE assistants.
#   3. grep CONTAMINATION isolation.log — every KEPT result must have none.
#   4. PII gate on the dir before committing (scripts/check-pii.sh on the staged dir).
#   5. REVERT THE OFFSETS after the arm window (operator, sudo): delete the temp
#      /etc/modprobe.d/nvdriver-*-offsets.conf + sudo update-initramfs -u -k $(uname -r)
#      + reboot; then verify the registry shows Gpc=0/Mem=0 and prod :7121 is healthy.
#   6. erxi.2 verdict is pre-registered in REPORT.md: ADOPT iff mean coding prefill >
#      1.05 x 76.1 = 79.9 t/s AND coding >= 99.0 AND decode >= 71.9 AND AgentWorld >= 48.2;
#      apply mechanically, no threshold changes post-first-arm.
############################################################################
EOF
echo "### DONE $(ts)"; ls "$ART"/result_*.json "$OUT"/REPORT.md 2>/dev/null || true
