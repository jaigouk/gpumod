#!/usr/bin/env bash
# Throwaway gpumod-bqt2.2 Strata probe: start one rung via strata_arm.sh (env passes through:
# UNIT MODEL CTX KV MTP LOOP EFFORT), wait for /health "loaded": true (10 min cap), then
# record the engine's tiering line (experts in VRAM / in pinned host memory), VRAM, MemAvailable,
# the unit's MainPID and whether strata-q4-lite is in the unit's cgroup; run strata_smoke.py
# (SMOKE=1, default), effort.py (EFFORT_RUN=1) and needle_chat.py at CTX per depth (NEEDLE=1).
#
# Guard (CLAUDE.md intervention table): a 5 s sampler stops the unit and marks the row on
# MemAvailable < 2048 MiB, VRAM free < 500 MiB for > 30 s, or an "Out of memory"/Xid kernel line.
# After the stop it waits QUIESCE s (default 60). Appends one row to probes.jsonl
# (engine "strata", mtp/loop as "on"|"off" strings, pinned_experts_gib). Raw engine/server logs go
# to RAW (default .notes/2026-12-06/bqt2-raw), outside docs/.
#
# Usage: [ARM_ID=.. CTX=.. MTP=.. LOOP=.. EFFORT=.. NEEDLE=1 EFFORT_RUN=1] strata_probe.sh <label>
set -uo pipefail
LABEL="${1:?label}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
RAW="${RAW:-$REPO/.notes/2026-12-06/bqt2-raw}"
mkdir -p "$RAW/logs" "$RAW/rungs"
UNIT="${UNIT:-qwen4-35b-a3b-strata-bal}"; PORT="${PORT:-7130}"; SID="${SID:-qwen4-35b-a3b-balanced}"
CTX="${CTX:-196608}"; MTP="${MTP:-on}"; LOOP="${LOOP:-off}"; EFFORT="${EFFORT:-high}"
ELOG="$HOME/bin/strata-v0.2.28/terminal/strata-qwen4-35b-a3b-$(echo "${MODEL:-Balanced}" | tr '[:upper:]' '[:lower:]').log"
LOG="$RAW/logs/${LABEL}.log"; MON="$RAW/logs/${LABEL}.mon"
: > "$LOG"; ln -sfn "$LOG" "$RAW/logs/current.log"; ln -sfn "$MON" "$RAW/logs/current.mon"
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
vused() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
memavail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
nap() { timeout "$1" tail -f /dev/null; }
alive() { systemctl --user is-active --quiet "$UNIT"; }

for _ in $(seq 1 30); do [ "$(vused)" -lt 200 ] && break; nap 2; done
n0=$(wc -l < "$ELOG" 2>/dev/null || echo 0)
mem0=$(memavail); since="$(date '+%Y-%m-%d %H:%M:%S')"; t0=$(date +%s)
CTX=$CTX MTP=$MTP LOOP=$LOOP EFFORT=$EFFORT UNIT=$UNIT RESERVE="${RESERVE:-}" PAR="${PAR:-}" SRV_PAR="${SRV_PAR:-}" "$HERE/strata_arm.sh" start > "$RAW/logs/${LABEL}.setup" 2>&1
rc=$?
status=load_fail
if [ $rc = 0 ]; then
  : > "$MON"; rm -f "$MON.guard"
  ( low=0
    while alive; do
      m=$(memavail); f=$(vfree); echo "$(date +%s) $m $f" >> "$MON"; reason=""
      [ "$m" -lt 2048 ] && reason="memavail_lt_2GiB($m)"
      if [ "$f" -lt 500 ]; then low=$((low + 1)); else low=0; fi
      [ "$low" -gt 6 ] && reason="vram_free_lt_500_30s($f)"
      k=$(journalctl -k --since "$since" --no-pager -q 2>/dev/null | grep -cE 'Out of memory|NVRM: Xid')
      [ "${k:-0}" -gt 0 ] && reason="kernel_oom_or_xid"
      if [ -n "$reason" ]; then echo "$reason" > "$MON.guard"; systemctl --user stop "$UNIT"; break; fi
      nap 5
    done ) &
  SAMPLER=$!
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/health" | grep -q '"loaded": *true'; then status=ok; break; fi
    alive || break
    nap 5
  done
fi
load_s=$(( $(date +%s) - t0 ))
mem_loaded=$(memavail); used_loaded=$(vused)
mainpid=$(systemctl --user show -p MainPID --value "$UNIT" 2>/dev/null)
gpid=$(pgrep -x strata-q4-lite | head -1)
cg_main=$(cat "/proc/$mainpid/cgroup" 2>/dev/null); cg_gpu=$(cat "/proc/$gpid/cgroup" 2>/dev/null)
same_cg=false; [ -n "$cg_gpu" ] && [ "$cg_main" = "$cg_gpu" ] && same_cg=true
ppid_gpu=$(awk '{print $4}' "/proc/$gpid/stat" 2>/dev/null)
smoke=null; needles=null
if [ "$status" = ok ]; then
  if [ "${SMOKE:-1}" = 1 ]; then
    smoke=$(cd "$HERE" && python3 -I strata_smoke.py "$PORT" --model "$SID" --out "$RAW/rungs/rung_${LABEL}.jsonl" 2>>"$LOG" | tail -1)
    [ -z "$smoke" ] && smoke=null
  fi
  if [ "${EFFORT_RUN:-0}" = 1 ]; then
    (cd "$REPO" && uv run python "$HERE/effort.py" --port "$PORT" --engine strata --effort "$EFFORT" \
      --model "$SID" --out "${EFFORT_OUT:-$HERE/effort.jsonl}") > "$RAW/logs/${LABEL}.effort" 2>&1
  fi
  if [ "${NEEDLE:-0}" = 1 ]; then
    rows=""
    for d in ${NEEDLE_DEPTHS:-0.1 0.5 0.9}; do
      alive || break
      rows+="$(cd "$HERE" && python3 -I needle_chat.py "$PORT" "$CTX" --model "$SID" --depth "$d" || true)"$'\n'
    done
    needles=$(jq -s -c 'if length > 0 then . else null end' <<<"$rows")
  fi
fi
free_mb=$(vfree); used_mb=$(vused); mem1=$(memavail)
guard=""; [ -s "$MON.guard" ] && guard=$(cat "$MON.guard")
[ -n "$guard" ] && status="guard:$guard"
[ "$status" = ok ] && ! alive && status=died
tail -n +"$((n0 + 1))" "$ELOG" > "$LOG" 2>/dev/null   # this start's lines only (the engine log appends)
"$HERE/strata_arm.sh" stop >> "$RAW/logs/${LABEL}.setup" 2>&1; stoprc=$?
kill "${SAMPLER:-0}" 2>/dev/null
journalctl --user -u "$UNIT" --since "$since" --no-pager -q > "$RAW/logs/${LABEL}.journal" 2>/dev/null

ex=$(grep -oE 'experts: [0-9]+ in VRAM \([0-9.]+ GiB\), [0-9]+ in pinned host memory \([0-9.]+ GiB\)' "$LOG" | tail -1)
vram_gib=$(sed -E 's/.*in VRAM \(([0-9.]+) GiB\).*/\1/' <<<"$ex")
pin_gib=$(sed -E 's/.*pinned host memory \(([0-9.]+) GiB\).*/\1/' <<<"$ex")
num() { [[ "$1" =~ ^[0-9.]+$ ]] && echo "$1" || echo null; }
mem_min=$(awk 'NR==1||$2<m{m=$2}END{print (NR?m:"null")}' "$MON" 2>/dev/null || echo null)
free_min=$(awk 'NR==1||$3<m{m=$3}END{print (NR?m:"null")}' "$MON" 2>/dev/null || echo null)
mtp_eff="$MTP"; [ "$LOOP" = on ] && mtp_eff=off   # --loop on forces the drafter off
spec=$(grep -oE -- '--spec [0-9]+' "$LOG" | head -1 | awk '{print $2}')
slots=$(grep -oE 'arena [0-9.]+ MiB for [0-9]+ slot' "$LOG" | head -1 | grep -oE '[0-9]+ slot' | grep -oE '[0-9]+')

jq -n -c --arg label "$LABEL" --arg arm_id "${ARM_ID:-}" --arg status "$status" --arg load_s "$load_s" \
  --arg ctx "$CTX" --arg mtp "$mtp_eff" --arg mtp_flag "$MTP" --arg loop "$LOOP" --arg effort "$EFFORT" \
  --arg reserve "${RESERVE:-}" --arg par "${SRV_PAR:-${PAR:-}}" --arg slots "$slots" --arg kv "${KV:-int8}" --arg model "${MODEL:-Balanced}" --arg spec "${spec:-}" \
  --arg used_loaded "$used_loaded" --arg used "$used_mb" --arg free "$free_mb" \
  --argjson free_min "$(num "$free_min")" \
  --arg mem0 "$mem0" --arg meml "$mem_loaded" --arg mem1 "$mem1" --argjson memmin "$(num "$mem_min")" \
  --argjson vgib "$(num "$vram_gib")" --argjson pgib "$(num "$pin_gib")" --arg exline "$ex" \
  --arg mainpid "$mainpid" --arg ppid_gpu "${ppid_gpu:-}" --argjson same_cg "$same_cg" --arg stoprc "$stoprc" \
  --argjson smoke "$smoke" --argjson needles "$needles" \
  '{label:$label, arm_id:(if $arm_id=="" then null else $arm_id end), engine:"strata", adopted:false,
    status:$status, load_s:($load_s|tonumber), ctx:($ctx|tonumber), model:$model, kvk:$kv, kvv:$kv,
    par:$par, slots:(if $slots=="" then null else ($slots|tonumber) end), vram_reserve_mib:(if $reserve=="" then null else ($reserve|tonumber) end), mtp:$mtp, mtp_flag:$mtp_flag, spec:$spec, loop:$loop, effort:$effort,
    vram_load_mb:($used_loaded|tonumber), vram_peak_mb:($used|tonumber), vram_free_mb:($free|tonumber),
    vram_free_min_mb:$free_min,
    memavail_before_mb:($mem0|tonumber), memavail_loaded_mb:($meml|tonumber),
    memavail_after_mb:($mem1|tonumber), memavail_min_mb:$memmin,
    experts_vram_gib:$vgib, pinned_experts_gib:$pgib, experts_line:$exline,
    main_pid_is_parent:($mainpid != "" and $mainpid == $ppid_gpu), gpu_pid_in_unit_cgroup:$same_cg,
    stop_clean:($stoprc == "0"), smoke:$smoke, needles:$needles}' | tee -a "$HERE/probes.jsonl"

nap "${QUIESCE:-60}"
