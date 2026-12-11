#!/usr/bin/env bash
# Throwaway speed-only smoke (from gpumod-hs69.2; RUNGDIR added for gpumod-bqt2.1) (llama.cpp speed-delta ladder).
# NOT a benchmark: fixed prompt, n_predict 512 x REPS (decode) + one ~8K-token
# prefill probe. cache_prompt:false on every request so prefill is re-measured.
#
# Usage: smoke.sh <rung-label> [port]
#   writes rung_<label>.jsonl to $RUNGDIR (default: next to this script) (one JSON object per request).
set -euo pipefail

LABEL="${1:?usage: smoke.sh <rung-label> [port]}"
PORT="${2:-7102}"
REPS="${REPS:-5}"
URL="http://127.0.0.1:${PORT}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${RUNGDIR:-$HERE}/rung_${LABEL}.jsonl"
: > "$OUT"

curl -sf "${URL}/health" >/dev/null || { echo "server not healthy on ${URL}" >&2; exit 1; }

DECODE_PROMPT='<|im_start|>user
Write a complete, well-commented Python module implementing an LRU cache with TTL expiry, thread safety, and unit tests using pytest. Explain the design first.<|im_end|>
<|im_start|>assistant
'

# ~8K-token deterministic prefill prompt (synthetic code lines, no randomness).
PREFILL_PROMPT="$(python3 -c '
lines = [f"def helper_{i}(x):\n    return (x * {i} + {i % 7}) % {i + 13}\n" for i in range(290)]
print("".join(lines) + "\n# Summarise what the functions above do in one sentence:\n")
')"

run() {  # $1 kind, $2 rep, $3 prompt, $4 n_predict
  local body resp
  body="$(jq -n --arg p "$3" --argjson n "$4" \
    '{prompt:$p, n_predict:$n, cache_prompt:false, temperature:0, seed:42}')"
  resp="$(curl -sf -X POST "${URL}/completion" -H 'Content-Type: application/json' -d "$body")"
  jq -c --arg k "$1" --arg r "$2" --arg l "$LABEL" '{
      rung:$l, kind:$k, rep:($r|tonumber),
      prompt_n:.timings.prompt_n, prompt_per_second:.timings.prompt_per_second,
      predicted_n:.timings.predicted_n, predicted_per_second:.timings.predicted_per_second,
      draft_n:(.timings.draft_n // null), draft_n_accepted:(.timings.draft_n_accepted // null)
    }' <<<"$resp" | tee -a "$OUT"
}

for r in $(seq 1 "$REPS"); do run decode "$r" "$DECODE_PROMPT" 512; done
run prefill 1 "$PREFILL_PROMPT" 32

jq -s --arg l "$LABEL" '{
    rung:$l,
    decode_tps_mean: ([.[]|select(.kind=="decode")|.predicted_per_second]|add/length),
    decode_prompt_tps_mean: ([.[]|select(.kind=="decode")|.prompt_per_second]|add/length),
    accept_rate: (([.[]|select(.kind=="decode")|.draft_n_accepted]|add) as $a
               | ([.[]|select(.kind=="decode")|.draft_n]|add) as $d
               | (if ($d // 0) > 0 then ($a/$d) else null end)),
    prefill_prompt_n: ([.[]|select(.kind=="prefill")|.prompt_n][0]),
    prefill_tps: ([.[]|select(.kind=="prefill")|.prompt_per_second][0])
  }' "$OUT"
