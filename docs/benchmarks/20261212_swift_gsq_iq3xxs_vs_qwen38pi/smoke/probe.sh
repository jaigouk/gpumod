#!/usr/bin/env bash
# Throwaway gpumod-n34r probe (copied from the gpumod-95i6 smoke and extended): start one arm
# via arm.sh (env passes through: CTX NMAX PAR KVK KVV KVD UB LAZY PLE EFFORT), wait for
# /health (10 min cap), run smoke.sh (REPS, default 5: 512-token decode x REPS + one ~8K
# prefill) and, with NEEDLE=1, needle.py at CTX per depth in NEEDLE_DEPTHS (default
# "0.1 0.5 0.9"; ~CTX-2048 prompt tokens each).
#
# Records VRAM load/peak/free, MemAvailable before start / after load / after the 8K smoke /
# after the needles, the minimum MemAvailable seen (5 s sampler), VmRSS of the server PID
# (after load, after 8K, max), system pgmajfault delta and the server's own majflt, KV size,
# the "offloaded N/N layers" lines, CPU_Mapped buffers, and the --ple / split load lines.
#
# Guard (CLAUDE.md intervention table): the sampler stops the server and marks the row when
# MemAvailable < 2048 MiB, when VRAM free < 500 MiB for > 30 s, or on any "Out of memory" /
# Xid kernel line since the start. After the server stops, waits QUIESCE s (default 60)
# before returning, so the next start always follows a >= 60 s quiesce.
#
# Appends one JSON line to probes.jsonl. Raw server logs and per-request rung files go to
# RAW (default .notes/2026-12-06/bqt2-raw, outside docs/: logs carry absolute paths).
#
# EFFORT_RUN=1 runs effort.py (L1-L5, QWEN4_THINKING, 32768) after the smoke and appends to
# effort.jsonl, labelled with EFFORT (default high = the template default).
#
# gpumod-n34r additions:
#   - kernel guard matches any 'Xid' (nvidia_rs logs 'GSP-RM error log: Xid', no 'NVRM:')
#   - ADOPTED=1 marks the row adopted:true (was hard-coded false)
#   - EFFORT_RUN=1 passes --arm-id to effort.py
#   - RECALL=1 runs recall.py (probe B) after the needles -> recall.jsonl
#   - LONGGEN=1 runs one 8192-token ignore_eos /completion last -> longgen.jsonl, with the
#     Xid line delta since the probe started (xid_delta)
#   - raw log / rung file names carry the arm (probe A reuses labels across arms)
#
# Usage: [ARM_ID=.. CTX=.. NMAX=.. PLE=.. LAZY=.. UB=.. EFFORT=.. ADOPTED=1 NEEDLE=1 \
#         EFFORT_RUN=1 RECALL=1 LONGGEN=1 SMOKE=0] probe.sh gsq|swift <label>
set -uo pipefail
ARM="${1:?arm}"; LABEL="${2:?label}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
RAW="${RAW:-$REPO/.notes/$(date +%F)/swift-raw}"
TAG="${ARM}_${LABEL}"
mkdir -p "$RAW/logs" "$RAW/rungs"; LOG="$RAW/logs/${TAG}.log"; MON="$RAW/logs/${TAG}.mon"
: > "$LOG"; ln -sfn "$LOG" "$RAW/logs/current.log"; ln -sfn "$MON" "$RAW/logs/current.mon"
vram()  { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
memavail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
majflt() { awk '/^pgmajfault/{print $2}' /proc/vmstat; }
rss()   { awk '/^VmRSS/{print int($2/1024)}' "/proc/$1/status" 2>/dev/null || echo null; }
pflt()  { awk '{print $12}' "/proc/$1/stat" 2>/dev/null || echo null; }
nap()   { timeout "$1" tail -f /dev/null; }
xids()  { journalctl -k -b --no-pager -q 2>/dev/null | grep -c Xid || true; }

for _ in $(seq 1 30); do [ "$(vram)" -lt 200 ] && break; nap 2; done
mem0=$(memavail); flt0=$(majflt); since="$(date '+%Y-%m-%d %H:%M:%S')"; xid0=$(xids)
"$HERE/arm.sh" "$ARM" > "$LOG" 2>&1 &
PID=$!
stop_server() {
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; nap 1; done
    kill -9 "$PID" 2>/dev/null
  fi
  wait "$PID" 2>/dev/null
}

# 5 s sampler + guard: "t memavail_mib vram_free_mib rss_mib" per line; writes GUARD on a trip.
: > "$MON"; rm -f "$MON.guard"
(
  low=0
  while kill -0 "$PID" 2>/dev/null; do
    m=$(memavail); f=$(vfree); r=$(rss "$PID")
    echo "$(date +%s) $m $f $r" >> "$MON"
    reason=""
    [ "$m" -lt 2048 ] && reason="memavail_lt_2GiB($m)"
    if [ "$f" -lt 500 ]; then low=$((low + 1)); else low=0; fi
    [ "$low" -gt 6 ] && reason="vram_free_lt_500_30s($f)"
    k=$(journalctl -k --since "$since" --no-pager -q 2>/dev/null | grep -cE 'Out of memory|Xid')
    [ "${k:-0}" -gt 0 ] && reason="kernel_oom_or_xid"
    if [ -n "$reason" ]; then echo "$reason" > "$MON.guard"; kill "$PID" 2>/dev/null; break; fi
    nap 5
  done
) &
SAMPLER=$!
trap 'stop_server; kill "$SAMPLER" 2>/dev/null' EXIT

status=load_fail; t0=$(date +%s)
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:7199/health >/dev/null; then status=ok; break; fi
  kill -0 "$PID" 2>/dev/null || break
  nap 5
done
load_s=$(( $(date +%s) - t0 ))

load_mb=$(vram); mem_loaded=$(memavail); rss_loaded=$(rss "$PID"); pflt0=$(pflt "$PID")
smoke=null; needles=null; mem_8k=null; rss_8k=null
if [ "$status" = ok ]; then
  if [ "${SMOKE:-1}" = 1 ]; then
    RUNGDIR="$RAW/rungs" REPS="${REPS:-5}" "$HERE/smoke.sh" "$TAG" 7199 > /dev/null
    smoke=$(jq -s -c '{
      decode_tps: ([.[]|select(.kind=="decode")|.predicted_per_second]|add/length),
      prefill_tps: ([.[]|select(.kind=="prefill")|.prompt_per_second][0]),
      accept: (([.[]|select(.kind=="decode")|.draft_n_accepted]|add) as $a
              | ([.[]|select(.kind=="decode")|.draft_n]|add) as $d
              | (if ($d // 0) > 0 then $a/$d else null end))}' "$RAW/rungs/rung_${TAG}.jsonl" \
      2>/dev/null || echo null)
    [ -z "$smoke" ] && smoke=null
    mem_8k=$(memavail); rss_8k=$(rss "$PID")
  fi
  if [ "${EFFORT_RUN:-0}" = 1 ]; then  # rung (a): effort.jsonl row; effort is set by arm.sh
    kw="${TKW:-}"; [ -z "$kw" ] && [ -n "${EFFORT:-}" ] && kw="{\"reasoning_effort\":\"$EFFORT\"}"
    (cd "$REPO" && uv run python "$HERE/effort.py" --port 7199 --engine llamacpp \
      --effort "${EFFORT:-high}" ${kw:+--kwargs "$kw"} ${ARM_ID:+--arm-id "$ARM_ID"} \
      --out "$HERE/effort.jsonl") > "$RAW/logs/${TAG}.effort" 2>&1
  fi
  if [ "${NEEDLE:-0}" = 1 ]; then
    rows=""; NEEDLE_DEPTHS="${NEEDLE_DEPTHS:-0.1 0.5 0.9}"
    for d in ${NEEDLE_DEPTHS//,/ }; do
      kill -0 "$PID" 2>/dev/null || break
      rows+="$(python3 -I "$HERE/needle.py" 7199 "${CTX:-212992}" --depth "$d" || true)"$'\n'
    done
    needles=$(jq -s -c 'if length > 0 then . else null end' <<<"$rows")
  fi
  if [ "${RECALL:-0}" = 1 ] && kill -0 "$PID" 2>/dev/null; then  # probe B (descriptive)
    python3 -I "$HERE/recall.py" --arm-id "${ARM_ID:?RECALL needs ARM_ID}" --port 7199 \
      --ctx "${CTX:-212992}" --out "$HERE/recall.jsonl" > "$RAW/logs/${TAG}.recall" 2>&1
  fi
  if [ "${LONGGEN:-0}" = 1 ] && kill -0 "$PID" 2>/dev/null; then  # 8192-token hang gate
    lg_body=$(jq -n '{prompt:"<|im_start|>user\nWrite a long, detailed technical history of operating-system schedulers.<|im_end|>\n<|im_start|>assistant\n",
      n_predict:8192, ignore_eos:true, temperature:0, seed:42, cache_prompt:false}')
    t_lg=$(date +%s)
    lg=$(curl -s --max-time 1800 -X POST http://127.0.0.1:7199/completion \
      -H 'Content-Type: application/json' -d "$lg_body" || true)
    lg_wall=$(( $(date +%s) - t_lg )); xid_lg=$(( $(xids) - xid0 ))
    jq -c -n --arg arm_id "${ARM_ID:-}" --arg label "$LABEL" --argjson wall "$lg_wall" \
      --argjson xd "$xid_lg" --arg resp "$lg" '($resp | fromjson? // {}) as $r |
      {arm_id:(if $arm_id=="" then null else $arm_id end), label:$label, n_predict:8192,
       predicted_n:($r.timings.predicted_n // null), stop_type:($r.stop_type // "error"),
       predicted_per_second:($r.timings.predicted_per_second // null), wall_s:$wall,
       xid_delta:$xd}' | tee -a "$HERE/longgen.jsonl"
  fi
fi
peak_mb=$(vram); free_mb=$(vfree); mem1=$(memavail); flt1=$(majflt)
rss1=$(rss "$PID"); pflt1=$(pflt "$PID")
alive=1; kill -0 "$PID" 2>/dev/null || alive=0
guard=""; [ -s "$MON.guard" ] && guard=$(cat "$MON.guard")
[ -n "$guard" ] && status="guard:$guard"
[ "$status" = ok ] && [ "$alive" = 0 ] && status=died
stop_server; kill "$SAMPLER" 2>/dev/null; trap - EXIT

mem_min=$(awk 'NR==1||$2<m{m=$2}END{print m+0}' "$MON")
rss_max=$(awk '$4!="null"&&$4>r{r=$4}END{print r+0}' "$MON")
kv=$(grep -oE 'llama_kv_cache: size = +[0-9.]+ MiB \( *[0-9]+ cells, +[0-9]+ layers' "$LOG" \
     | sed -E 's/.*= +([0-9.]+) MiB \( *([0-9]+) cells, +([0-9]+) layers/\1:\2:\3/' | paste -sd, -)
offl=$(grep -oE 'offloaded [0-9]+/[0-9]+ layers to GPU' "$LOG" | paste -sd, -)
cpumap=$(grep -oE 'CPU_Mapped model buffer size = +[0-9.]+ MiB' "$LOG" | grep -oE '[0-9.]+' | paste -sd, -)
oom=$(grep -c 'cudaMalloc failed' "$LOG")
plelog=$(grep -cE 'skipping GGUF split|appended extra GGUF shard' "$LOG")
T="~"; ple_rel=null; [ -n "${PLE:-}" ] && ple_rel="\"${PLE/#$HOME/$T}\""
isnum() { [[ "$1" =~ ^[0-9]+$ ]] && echo "$1" || echo null; }
dflt=null; [[ "$pflt0" =~ ^[0-9]+$ && "$pflt1" =~ ^[0-9]+$ ]] && dflt=$((pflt1 - pflt0))

jq -n -c --arg label "$LABEL" --arg arm "$ARM" --arg status "$status" --arg load_s "$load_s" \
  --arg arm_id "${ARM_ID:-}" --arg adopted "${ADOPTED:-0}" \
  --arg ctx "${CTX:-212992}" --arg nmax "${NMAX:-0}" --arg par "${PAR:-1}" \
  --arg kvk "${KVK:-q8_0}" --arg kvv "${KVV:-q8_0}" --arg kvd "${KVD:-}" --arg ub "${UB:-}" \
  --arg lazy "${LAZY:-on}" --argjson ple "$ple_rel" --arg effort "${EFFORT:-}" --arg tkw "${TKW:-}" \
  --arg load "$load_mb" --arg peak "$peak_mb" --arg free "$free_mb" \
  --arg mem0 "$mem0" --argjson meml "$(isnum "$mem_loaded")" --argjson mem8 "$(isnum "$mem_8k")" \
  --arg mem1 "$mem1" --arg memmin "$mem_min" --arg dflt "$((flt1 - flt0))" --argjson pdflt "$dflt" \
  --argjson rssl "$(isnum "$rss_loaded")" --argjson rss8 "$(isnum "$rss_8k")" \
  --argjson rss1 "$(isnum "$rss1")" --arg rssmax "$rss_max" \
  --arg kv "$kv" --arg offl "$offl" --arg cpumap "$cpumap" --arg oom "$oom" --arg plelog "$plelog" \
  --argjson smoke "$smoke" --argjson needles "$needles" \
  '{label:$label, arm_id:(if $arm_id=="" then null else $arm_id end), engine:"llamacpp",
    adopted:($adopted=="1"), arm:$arm, status:$status, load_s:($load_s|tonumber), ctx:($ctx|tonumber),
    nmax:($nmax|tonumber), par:$par, kvk:$kvk, kvv:$kvv, kvd:$kvd, ub:$ub, lazy:$lazy,
    ple:$ple, effort:$effort, tkw:$tkw,
    vram_load_mb:($load|tonumber), vram_peak_mb:($peak|tonumber), vram_free_mb:($free|tonumber),
    memavail_before_mb:($mem0|tonumber), memavail_loaded_mb:$meml, memavail_after_8k_mb:$mem8,
    memavail_after_mb:($mem1|tonumber), memavail_min_mb:($memmin|tonumber),
    majflt_delta:($dflt|tonumber), proc_majflt_delta:$pdflt,
    rss_mib:(if $rss1 == null then $rss8 else $rss1 end), rss_loaded_mib:$rssl,
    rss_8k_mib:$rss8, rss_max_mib:($rssmax|tonumber),
    kv:$kv, offloaded:$offl, cpu_mapped_mb:$cpumap, oom_lines:($oom|tonumber),
    ple_load_lines:($plelog|tonumber), smoke:$smoke, needles:$needles}' | tee -a "$HERE/probes.jsonl"

nap "${QUIESCE:-60}"
