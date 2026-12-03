#!/usr/bin/env bash
# Throwaway gpumod-hs69.8: pi LoRA vs base Qwen3.8 at temp 0 on two prompts more likely
# to show the adapter (agentic task, open-ended explanation). One server start per side.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
P1='You are a coding agent working in a git repository. The test suite fails with "ModuleNotFoundError: No module named yaml". Describe the exact steps and shell commands you would run to diagnose and fix this.'
P2='Explain in about 200 words the trade-offs between optimistic and pessimistic locking in databases.'
side() {  # $1 LORA (0|1)  $2 tag
  for _ in $(seq 1 30); do [ "$(vram)" -lt 200 ] && break; timeout 2 tail -f /dev/null; done
  LORA=$1 "$HERE/arm.sh" pi > "$HERE/logs/resp2_$2.log" 2>&1 & local pid=$!
  for _ in $(seq 1 60); do curl -sf localhost:7199/health >/dev/null && break; timeout 5 tail -f /dev/null; done
  local i=0
  for q in "$P1" "$P2"; do i=$((i+1))
    curl -s localhost:7199/v1/chat/completions -H 'Content-Type: application/json' \
      -d "$(jq -n --arg q "$q" '{messages:[{role:"user",content:$q}],max_tokens:600,temperature:0,seed:42}')" \
      | jq -r '.choices[0].message.content' > "$HERE/logs/resp2_$2_p$i.txt"
  done
  kill "$pid"; wait "$pid" 2>/dev/null
}
side 1 pi; side 0 base
for i in 1 2; do
  a="$HERE/logs/resp2_pi_p$i.txt"; b="$HERE/logs/resp2_base_p$i.txt"
  if cmp -s "$a" "$b"; then r=IDENTICAL; else r="DIFFER ($(diff "$a" "$b" | grep -c '^[<>]') changed lines)"; fi
  echo "{\"check\":\"pi_vs_base_p$i\",\"result\":\"$r\",\"pi_len\":$(wc -c <"$a"),\"base_len\":$(wc -c <"$b")}" | tee -a "$HERE/respcheck.jsonl"
done
