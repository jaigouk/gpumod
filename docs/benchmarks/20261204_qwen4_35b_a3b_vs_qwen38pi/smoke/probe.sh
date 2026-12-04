#!/usr/bin/env bash
# Throwaway gpumod-q545.2 probe: start one arm via arm.sh (env passes through), wait for
# /health (engram mmap load can be slow: 10 min cap), run smoke.sh (REPS, default 5) and,
# with NEEDLE=1, needle.py at CTX per depth in NEEDLE_DEPTHS (default "0.1 0.5 0.9").
# Records VRAM load/peak/free, MemAvailable, pgmajfault delta, KV size, the
# "offloaded N/N layers" lines and CPU_Mapped buffers. Stops only its own server.
# Appends one JSON line to probes.jsonl; keeps the server log as logs/<label>.log.
#
# Usage: [CTX=.. NMAX=.. PAR=.. KVK=.. KVV=.. KVD=.. NEEDLE=1 SMOKE=0] probe.sh <arm> <label>
set -uo pipefail
ARM="${1:?arm}"; LABEL="${2:?label}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/logs"; LOG="$HERE/logs/${LABEL}.log"
vram()  { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
vfree() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
memavail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
majflt() { awk '/^pgmajfault/{print $2}' /proc/vmstat; }

for _ in $(seq 1 30); do [ "$(vram)" -lt 200 ] && break; timeout 2 tail -f /dev/null; done
mem0=$(memavail); flt0=$(majflt)
"$HERE/arm.sh" "$ARM" > "$LOG" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null' EXIT

status=load_fail; t0=$(date +%s)
for _ in $(seq 1 120); do
  if curl -sf http://127.0.0.1:7199/health >/dev/null; then status=ok; break; fi
  kill -0 "$PID" 2>/dev/null || break
  timeout 5 tail -f /dev/null
done
load_s=$(( $(date +%s) - t0 ))

load_mb=$(vram); smoke=null; needles=null
if [ "$status" = ok ]; then
  if [ "${SMOKE:-1}" = 1 ]; then
    REPS="${REPS:-5}" "$HERE/smoke.sh" "$LABEL" 7199 > /dev/null
    smoke=$(jq -s -c '{
      decode_tps: ([.[]|select(.kind=="decode")|.predicted_per_second]|add/length),
      prefill_tps: ([.[]|select(.kind=="prefill")|.prompt_per_second][0]),
      accept: (([.[]|select(.kind=="decode")|.draft_n_accepted]|add) as $a
              | ([.[]|select(.kind=="decode")|.draft_n]|add) as $d
              | (if ($d // 0) > 0 then $a/$d else null end))}' "$HERE/rung_${LABEL}.jsonl")
  fi
  if [ "${NEEDLE:-0}" = 1 ]; then
    rows=""; NEEDLE_DEPTHS="${NEEDLE_DEPTHS:-0.1 0.5 0.9}"
    for d in ${NEEDLE_DEPTHS//,/ }; do
      rows+="$(python3 -I "$HERE/needle.py" 7199 "${CTX:-163840}" --depth "$d" || true)"$'\n'
    done
    needles=$(jq -s -c 'if length > 0 then . else null end' <<<"$rows")
  fi
fi
peak_mb=$(vram); free_mb=$(vfree); mem1=$(memavail); flt1=$(majflt)
kv=$(grep -oE 'llama_kv_cache: size = +[0-9.]+ MiB \( *[0-9]+ cells, +[0-9]+ layers' "$LOG" \
     | sed -E 's/.*= +([0-9.]+) MiB \( *([0-9]+) cells, +([0-9]+) layers/\1:\2:\3/' | paste -sd, -)
offl=$(grep -oE 'offloaded [0-9]+/[0-9]+ layers to GPU' "$LOG" | paste -sd, -)
cpumap=$(grep -oE 'CPU_Mapped model buffer size = +[0-9.]+ MiB' "$LOG" | grep -oE '[0-9.]+' | paste -sd, -)
oom=$(grep -c 'cudaMalloc failed' "$LOG")

jq -n -c --arg label "$LABEL" --arg arm "$ARM" --arg status "$status" --arg load_s "$load_s" \
  --arg ctx "${CTX:-163840}" --arg nmax "${NMAX:-0}" --arg par "${PAR:-}" \
  --arg kvk "${KVK:-}" --arg kvv "${KVV:-}" --arg kvd "${KVD:-}" --arg fa "${FA:-}" \
  --arg load "$load_mb" --arg peak "$peak_mb" --arg free "$free_mb" \
  --arg mem0 "$mem0" --arg mem1 "$mem1" --arg dflt "$((flt1 - flt0))" \
  --arg kv "$kv" --arg offl "$offl" --arg cpumap "$cpumap" --arg oom "$oom" \
  --argjson smoke "$smoke" --argjson needles "$needles" \
  '{label:$label, arm:$arm, status:$status, load_s:($load_s|tonumber), ctx:($ctx|tonumber),
    nmax:($nmax|tonumber), par:$par, kvk:$kvk, kvv:$kvv, kvd:$kvd, fa:$fa,
    vram_load_mb:($load|tonumber), vram_peak_mb:($peak|tonumber), vram_free_mb:($free|tonumber),
    memavail_before_mb:($mem0|tonumber), memavail_after_mb:($mem1|tonumber),
    majflt_delta:($dflt|tonumber), kv:$kv, offloaded:$offl, cpu_mapped_mb:$cpumap,
    oom_lines:($oom|tonumber), smoke:$smoke, needles:$needles}' | tee -a "$HERE/probes.jsonl"
