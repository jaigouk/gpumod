#!/usr/bin/env bash
# Throwaway gpumod-hs69.8 response checks: thinking state is taken from the RESPONSES,
# not the flags; pi vs base Qwen3.8 at temp 0. Appends JSON lines to respcheck.jsonl.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="$HERE/respcheck.jsonl"
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
Q='Write a Python function that returns the n-th Fibonacci number iteratively.'
run() {  # $1 arm  $2 label  (env passes through to arm.sh)
  for _ in $(seq 1 30); do [ "$(vram)" -lt 200 ] && break; timeout 2 tail -f /dev/null; done
  "$HERE/arm.sh" "$1" > "$HERE/logs/resp_$2.log" 2>&1 & local pid=$!
  for _ in $(seq 1 60); do curl -sf localhost:7199/health >/dev/null && break; timeout 5 tail -f /dev/null; done
  curl -s localhost:7199/v1/chat/completions -H 'Content-Type: application/json' \
    -d "$(jq -n --arg q "$Q" '{messages:[{role:"user",content:$q}],max_tokens:1500,temperature:0,seed:42}')" \
  | tee "$HERE/logs/resp_$2.json" | jq -c --arg l "$2" '{label:$l, finish:.choices[0].finish_reason,
      reasoning_chars:((.choices[0].message.reasoning_content // "")|length),
      think_tag_in_content:((.choices[0].message.content // "")|test("<think>")),
      content_len:((.choices[0].message.content // "")|length),
      content_head:((.choices[0].message.content // "")|.[0:120])}' | tee -a "$OUT"
  kill "$pid"; wait "$pid" 2>/dev/null
}
[ "${ONLY_PI:-0}" = 1 ] || run qwen36 q36_thinking
LORA=1 run pi pi_lora
LORA=0 run pi qwen38_base_nolora
jq -r '.choices[0].message.content' "$HERE/logs/resp_pi_lora.json" > "$HERE/logs/resp_pi_lora.txt"
jq -r '.choices[0].message.content' "$HERE/logs/resp_qwen38_base_nolora.json" > "$HERE/logs/resp_qwen38_base_nolora.txt"
if cmp -s "$HERE/logs/resp_pi_lora.txt" "$HERE/logs/resp_qwen38_base_nolora.txt"; then echo "pi_vs_base: IDENTICAL"; else
  echo "pi_vs_base: DIFFER ($(diff "$HERE/logs/resp_pi_lora.txt" "$HERE/logs/resp_qwen38_base_nolora.txt" | grep -c '^[<>]') changed lines)"; fi | tee -a "$OUT"
