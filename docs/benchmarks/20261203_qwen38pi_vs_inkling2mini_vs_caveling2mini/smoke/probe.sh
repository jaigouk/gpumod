#!/usr/bin/env bash
# Throwaway gpumod-hs69.8 probe: start one arm via arm.sh (env CTX/UB/NMAX/LORA pass
# through), wait for /health, then run smoke.sh (REPS, default 2) and, with NEEDLE=1,
# needle.py at CTX. Stops only its own child server. Appends one summary JSON line to
# probes.jsonl and keeps the server log as logs/<label>.log.
#
# Usage: [CTX=.. UB=.. NMAX=.. NEEDLE=1 SMOKE=0] probe.sh <arm> <label>
set -uo pipefail
ARM="${1:?arm}"; LABEL="${2:?label}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/logs"; LOG="$HERE/logs/${LABEL}.log"
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }

for _ in $(seq 1 30); do   # previous probe's server must have released its VRAM
  [ "$(vram)" -lt 200 ] && break
  timeout 2 tail -f /dev/null
done
"$HERE/arm.sh" "$ARM" > "$LOG" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null' EXIT

status=load_fail
for _ in $(seq 1 60); do
  if curl -sf http://127.0.0.1:7199/health >/dev/null; then status=ok; break; fi
  kill -0 "$PID" 2>/dev/null || break
  timeout 5 tail -f /dev/null
done

load_mb=$(vram); smoke=null; needle=null
if [ "$status" = ok ]; then
  if [ "${SMOKE:-1}" = 1 ]; then
    REPS="${REPS:-2}" "$HERE/smoke.sh" "$LABEL" 7199 > /dev/null
    smoke=$(jq -s -c '{
      decode_tps: ([.[]|select(.kind=="decode")|.predicted_per_second]|add/length),
      prefill_tps: ([.[]|select(.kind=="prefill")|.prompt_per_second][0]),
      accept: (([.[]|select(.kind=="decode")|.draft_n_accepted]|add) as $a
              | ([.[]|select(.kind=="decode")|.draft_n]|add) as $d
              | (if ($d // 0) > 0 then $a/$d else null end))}' "$HERE/rung_${LABEL}.jsonl")
  fi
  if [ "${NEEDLE:-0}" = 1 ]; then
    needle=$(python3 -I "$HERE/needle.py" 7199 "${CTX:-98304}" || true)
    [ -z "$needle" ] && needle=null
  fi
fi
peak_mb=$(vram)
kv=$(grep -oE 'llama_kv_cache: size = +[0-9.]+ MiB \( *[0-9]+ cells, +[0-9]+ layers' "$LOG" \
     | sed -E 's/.*= +([0-9.]+) MiB \( *([0-9]+) cells, +([0-9]+) layers/\1:\2:\3/' | paste -sd, -)
cbuf=$(grep -oE 'CUDA0 compute buffer size = +[0-9.]+' "$LOG" | grep -oE '[0-9.]+$' | head -1)
oom=$(grep -c 'cudaMalloc failed' "$LOG")

jq -n -c --arg label "$LABEL" --arg arm "$ARM" --arg status "$status" \
  --arg ctx "${CTX:-98304}" --arg ub "${UB:-512}" --arg nmax "${NMAX:-2}" --arg lora "${LORA:-1}" \
  --arg load "$load_mb" --arg peak "$peak_mb" --arg kv "$kv" --arg cbuf "${cbuf:-}" --arg oom "$oom" \
  --argjson smoke "$smoke" --argjson needle "$needle" \
  '{label:$label, arm:$arm, status:$status, ctx:($ctx|tonumber), ub:($ub|tonumber),
    nmax:($nmax|tonumber), lora:($lora|tonumber), vram_load_mb:($load|tonumber),
    vram_peak_mb:($peak|tonumber), kv:$kv, compute_buf_mb:$cbuf, oom_lines:($oom|tonumber),
    smoke:$smoke, needle:$needle}' | tee -a "$HERE/probes.jsonl"
