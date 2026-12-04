#!/usr/bin/env bash
# Throwaway gpumod-q545.2 response check: the thinking state is read from the RESPONSES, not
# the flags. One coding prompt per Qwen4 arm via /v1/chat/completions; the thinking arm must
# return reasoning_content, the non-thinking arm must not (and no <think> in content).
# Env (KVK/KVV/PAR/CTX/NMAX) passes through to arm.sh. Appends to respcheck.jsonl.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="$HERE/respcheck.jsonl"; mkdir -p "$HERE/logs"
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
Q='Write a Python function that returns the n-th Fibonacci number iteratively.'
run() {  # $1 arm
  for _ in $(seq 1 30); do [ "$(vram)" -lt 200 ] && break; timeout 2 tail -f /dev/null; done
  "$HERE/arm.sh" "$1" > "$HERE/logs/resp_$1.log" 2>&1 & local pid=$!
  for _ in $(seq 1 120); do curl -sf localhost:7199/health >/dev/null && break; timeout 5 tail -f /dev/null; done
  curl -s localhost:7199/v1/chat/completions -H 'Content-Type: application/json' \
    -d "$(jq -n --arg q "$Q" '{messages:[{role:"user",content:$q}],max_tokens:4000}')" \
  | tee "$HERE/logs/resp_$1.json" | jq -c --arg l "$1" '{arm:$l, finish:.choices[0].finish_reason,
      reasoning_chars:((.choices[0].message.reasoning_content // "")|length),
      think_tag_in_content:((.choices[0].message.content // "")|test("<think>")),
      content_len:((.choices[0].message.content // "")|length),
      content_head:((.choices[0].message.content // "")|.[0:120])}' | tee -a "$OUT"
  kill "$pid"; wait "$pid" 2>/dev/null
}
run qwen4
run qwen4-nothink
