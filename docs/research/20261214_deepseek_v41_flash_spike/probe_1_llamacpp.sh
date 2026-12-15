#!/usr/bin/env bash
# probe_1_llamacpp.sh — P1/P1b probe for the DeepSeek-V4.1-Flash spike (gpumod-jzmv).
# P1 : llama.cpp v1.1.1 --fit on --lazy-mode on (no -ngl: --fit aborts when -ngl is user-set)
# P1b: same + --no-op-offload (NO_OP_OFFLOAD=1); pre-registered: only if P1 is
#      health_ok and ttft_2k_s > 120.
# Raw llama-server outside gpumod; run inside window.sh for isolation.
# Fixed conditions: GGML_CUDA_NO_PINDED=1, 127.0.0.1:7199, -c 163840, -np 1,
# --load-mode mmap. One row per run -> artifacts/probes.jsonl; raw logs ->
# .notes/2026-12-14/dsv41-raw/ (gitignored).
# shellcheck source=lib_probe.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib_probe.sh"
set -u

fail() { echo "FAIL: $*" >&2; exit 1; }
trap cleanup EXIT

BUNDLE_DIR=$(cd "$(dirname "$0")" && pwd) || fail "cannot resolve bundle dir"
REPO_ROOT=$(cd "$BUNDLE_DIR/../../.." && pwd) || fail "cannot resolve repo root"
ART_DIR="$BUNDLE_DIR/artifacts"
NOTES_DIR=${NOTES_DIR:-"$REPO_ROOT/.notes/2026-12-14/dsv41-raw"}

MODEL_DIR=${MODEL_DIR:-"$HOME/bin/models/DeepSeek-V4.1-Flash/GSQ-RCO"}
LLAMACPP_BIN=${LLAMACPP_BIN:-"$HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server"}
SPIKE_PORT=${SPIKE_PORT:-7199}
CTX=${CTX:-163840}
QUANT=IQ2_XXS
SHARD1="DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf"
PROMPT_FILE="$ART_DIR/.probe_prompt.txt"
BODY_FILE="$ART_DIR/.probe_body.json"
PREFLIGHT_ONLY=0
[ "${1:-}" = "--preflight-only" ] && PREFLIGHT_ONLY=1

SERVER_PID=""
SAMPLER_PID=""

cleanup() {
  [ -n "$SAMPLER_PID" ] && kill "$SAMPLER_PID" 2>/dev/null
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
  rm -f "$PROMPT_FILE" "$BODY_FILE"
}

validate_inputs() {
  [ -d "$MODEL_DIR" ] || fail "model dir not found: $MODEL_DIR"
  for i in 1 2 3 4 5 6; do
    local shard="$MODEL_DIR/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000${i}-of-00006.gguf"
    [ -e "$shard" ] || fail "missing shard: $shard"
  done
  [ -e "$MODEL_DIR/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" ] || fail "missing Engram file"
  [ -x "$LLAMACPP_BIN" ] || fail "llama-server binary not executable: $LLAMACPP_BIN"
  [ -f "$REPO_ROOT/src/gpumod/preflight/ram_check.py" ] || fail "repo root not found at $REPO_ROOT"
  (cd "$REPO_ROOT" && sha256sum -c "$ART_DIR/prereg.sha256" >/dev/null) \
    || fail "PREREG hash check failed (prereg.sha256 does not match PREREG.md)"
}

preconditions() {
  if ss -ltn | grep -q ":${SPIKE_PORT} "; then
    fail "port ${SPIKE_PORT} is busy"
  fi
  # VRAM and compute-PID are stateful preconditions that hold only after
  # window.sh has blanked the mode; skip them in --preflight-only (which runs
  # before any isolation, per D3).
  if [ "$PREFLIGHT_ONLY" = "0" ]; then
    local vram
    vram=$(vram_used_mib)
    [ "${vram:-9999}" -lt 1000 ] || fail "VRAM in use (${vram} MiB >= 1000); run inside window.sh"
    if pgrep -f '[l]lama.cpp-v1.1.1.*llama-server' > /dev/null 2>&1; then
      fail "a llama-server compute process is already running"
    fi
  fi
}

write_row() {
  # $1 = props file (key<TAB>value per line); $2 = probes.jsonl to append to.
  # Both must be passed as argv: argv[1] = props, argv[2] = output jsonl.
  python3 -I - "$1" "$2" <<'PYEOF'
import json, sys
props = {}
for line in open(sys.argv[1]):
    line = line.rstrip("\n")
    if not line:
        continue
    k, v = line.split("\t", 1)
    props[k] = v
for k in ("ctx", "prompt_n"):
    props[k] = int(props[k])
for k in ("load_ok", "health_ok", "coherent", "env_retry"):
    props[k] = props[k] == "true"
for k in ("load_s", "decode_tps", "prefill_tps", "ttft_2k_s", "peak_vram_mib",
          "min_memavail_mib", "swap_used_delta_mib", "ssd_read_mbps",
          "max_sampler_gap_s", "peak_psi_io_full", "peak_psi_mem_full"):
    props[k] = float(props[k])
props["decode_tps_reps"] = json.loads(props["decode_tps_reps"])
row = {
    "probe": props["probe"], "engine": "llamacpp", "bin_version": props["bin_version"],
    "flags": props["flags"], "ctx": props["ctx"], "quant": props["quant"],
    "prereg_sha256": props["prereg_sha256"],
    "load_ok": props["load_ok"], "health_ok": props["health_ok"],
    "load_s": props["load_s"], "coherent": props["coherent"],
    "decode_tps": props["decode_tps"], "decode_tps_reps": props["decode_tps_reps"],
    "prefill_tps": props["prefill_tps"], "ttft_2k_s": props["ttft_2k_s"],
    "prompt_n": props["prompt_n"], "peak_vram_mib": props["peak_vram_mib"],
    "min_memavail_mib": props["min_memavail_mib"],
    "swap_used_delta_mib": props["swap_used_delta_mib"],
    "ssd_read_mbps": props["ssd_read_mbps"],
    "max_sampler_gap_s": props["max_sampler_gap_s"], "guard": props["guard"],
    "load_log": props["load_log"], "peak_psi_io_full": props["peak_psi_io_full"],
    "peak_psi_mem_full": props["peak_psi_mem_full"],
    "env_retry": props["env_retry"],
}
with open(sys.argv[2], "a") as f:
    f.write(json.dumps(row, sort_keys=True) + "\n")
PYEOF
}
PROBES_JSONL="$ART_DIR/probes.jsonl"

# ---------------------------------------------------------------- validation
validate_inputs || fail "input validation failed"
PROBE=P1
EXTRA_FLAGS=()
if [ "${NO_OP_OFFLOAD:-0}" = "1" ]; then
  PROBE=P1b
  EXTRA_FLAGS=(--no-op-offload)
fi
preconditions || fail "preconditions failed"

if [ "$PREFLIGHT_ONLY" = "1" ]; then
  echo "PREFLIGHT OK ${PROBE}"
  cleanup
  exit 0
fi

# ---------------------------------------------------------------- measure
mkdir -p "$NOTES_DIR"
START_ISO=$(date -Is)
LOG="$NOTES_DIR/$(printf '%s' "$PROBE" | tr 'A-Z' 'a-z')_server.log"
TSV="$NOTES_DIR/$(printf '%s' "$PROBE" | tr 'A-Z' 'a-z')_sampler.tsv"
GUARD_FILE="$NOTES_DIR/$(printf '%s' "$PROBE" | tr 'A-Z' 'a-z')_guard.txt"
: > "$GUARD_FILE"

printf 'def is_prime(n: int) -> bool:\n    """Return True if n is prime."""\n' > "$PROMPT_FILE"
PREREG_SHA=$(awk '{print $1}' "$ART_DIR/prereg.sha256")
SWAP_START=$(swap_used_mib)
SECTORS_START=$(nvme_read_sectors)

# --fit computes the device split itself; it aborts when -ngl is user-set
# (v1.1.1: "n_gpu_layers already set by user ... abort" -> CUDA0 OOM), so no -ngl
GGML_CUDA_NO_PINDED=1 "$LLAMACPP_BIN" \
  -m "$MODEL_DIR/$SHARD1" \
  --host 127.0.0.1 --port "$SPIKE_PORT" \
  -c "$CTX" -np 1 \
  --load-mode mmap --lazy-mode on --fit on "${EXTRA_FLAGS[@]}" \
  > "$LOG" 2>&1 &
SERVER_PID=$!

T0=$(date +%s)
if ! health_wait 1800; then
  fail "${PROBE}: server did not become healthy within 1800 s (see log in .notes)"
fi
LOAD_S=$(( $(date +%s) - T0 ))

sampler_loop "$TSV" "$SERVER_PID" "$GUARD_FILE" &
SAMPLER_PID=$!

# load_log: path-free extracts from the server log.
LOAD_LOG=$(grep -E 'CPU_Mapped|CUDA0 buffer|KV buffer|n-cpu-moe|load_tensors' "$LOG" \
  | head -c 600 | tr '\n' ';')

# decode reps: 3 x n_predict 128, ignore_eos, temp 0; median predicted_per_second.
python3 -I - "$PROMPT_FILE" "$BODY_FILE" <<'PYEOF'
import json, sys
prompt = open(sys.argv[1]).read()
body = {
    "prompt": prompt, "n_predict": 128, "temperature": 0.0,
    "cache_prompt": False, "ignore_eos": True,
    "stop": ["\ndef ", "\nclass ", "\nif __name__"],
}
open(sys.argv[2], "w").write(json.dumps(body))
PYEOF

REPS_FILE="$NOTES_DIR/$(printf '%s' "$PROBE" | tr 'A-Z' 'a-z')_reps.txt"
: > "$REPS_FILE"
DECODE_WALL=0
for rep in 1 2 3; do
  R0=$(date +%s%N)
  RESP=$(post_completion "$BODY_FILE")
  R1=$(date +%s%N)
  DECODE_WALL=$(( DECODE_WALL + (R1 - R0) / 1000000000 ))
  echo "$RESP" >> "$REPS_FILE"
  [ "$rep" = "1" ] && printf '%s' "$RESP" > "$NOTES_DIR/rep1.json"
done

REPS_JSON=$(python3 -I - "$REPS_FILE" <<'PYEOF'
import json, sys
tps = []
content = ""
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    d = json.loads(line)
    tps.append(float(d["timings"]["predicted_per_second"]))
    if not content:
        content = d.get("content", "")
print(json.dumps({"tps": tps, "content": content}))
PYEOF
)
DECODE_TPS=$(printf '%s' "$REPS_JSON" | python3 -I -c 'import json,sys; r=json.load(sys.stdin)["tps"]; r.sort(); print(r[len(r)//2])')
DECODE_TPS_REPS=$(printf '%s' "$REPS_JSON" | python3 -I -c 'import json,sys; print(json.dumps(json.load(sys.stdin)["tps"]))')
printf '%s' "$REPS_JSON" | python3 -I -c 'import json,sys; open(sys.argv[1],"w").write(json.load(sys.stdin)["content"])' \
  "$NOTES_DIR/rep1_content.txt"

# coherence under bwrap: 10 s timeout, untrusted output executed in python3 -I.
COHERENT=false
if python3 -I "$BUNDLE_DIR/coherence_check.py" "$NOTES_DIR/rep1_content.txt" 2>/dev/null; then
  COHERENT=true
fi

# prefill: head of ram_check.py cut to ~2048 tokens via /tokenize, n_predict 1.
PREFILL_SRC="$REPO_ROOT/src/gpumod/preflight/ram_check.py"
PREFILL_TXT="$NOTES_DIR/prefill_prompt.txt"
cp "$PREFILL_SRC" "$PREFILL_TXT"
while [ "$(tokenize_count "$PREFILL_TXT")" -gt 2048 ]; do
  total_lines=$(wc -l < "$PREFILL_TXT")
  keep=$(( total_lines * 9 / 10 ))
  head -n "$keep" "$PREFILL_TXT" > "${PREFILL_TXT}.next" && mv -f "${PREFILL_TXT}.next" "$PREFILL_TXT"
done
python3 -I -c 'import json,sys; print(json.dumps({"prompt": open(sys.argv[1]).read(), "n_predict": 1, "temperature": 0.0, "cache_prompt": False}))' \
  "$PREFILL_TXT" > "$BODY_FILE"
R0=$(date +%s%N)
PREFILL_RESP=$(post_completion "$BODY_FILE")
R1=$(date +%s%N)
PREFILL_TPS=$(printf '%s' "$PREFILL_RESP" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["timings"]["prompt_per_second"])')
TTFT_2K_S=$(printf '%s' "$PREFILL_RESP" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["timings"]["prompt_ms"] / 1000)')
PROMPT_N=$(printf '%s' "$PREFILL_RESP" | python3 -I -c 'import json,sys; print(int(json.load(sys.stdin)["timings"]["prompt_n"]))')

SECTORS_END=$(nvme_read_sectors)
SSD_READ_MBPS=$(python3 -I -c "print((($SECTORS_END - $SECTORS_START) * 512) / ($DECODE_WALL or 1) / 1e6)")

# sampler aggregates: peaks, minimum MemAvailable, largest sampling gap.
read -r PEAK_VRAM MIN_MEMAVAIL PEAK_PSI_IO PEAK_PSI_MEM MAX_GAP <<EOF
$(awk -F'\t' 'NR > 1 {
  if ($4 + 0 > pv) pv = $4 + 0
  if (mm == "" || $2 + 0 < mm) mm = $2 + 0
  if ($5 + 0 > pi) pi = $5 + 0
  if ($6 + 0 > pm) pm = $6 + 0
  if (prev != "" && $1 - prev > g) g = $1 - prev
  prev = $1
} END {printf "%d %d %.4f %.4f %d", pv, mm, pi, pm, g}' "$TSV")
EOF

GUARD="none"
if [ -s "$GUARD_FILE" ]; then
  GUARD=$(head -n 1 "$GUARD_FILE")
elif KR=$(guard_kernel_reason "$START_ISO"); then
  GUARD="$KR"
fi
GUARD_REASON="$GUARD"
if [ "$GUARD" != "none" ]; then
  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
fi

SWAP_DELTA=$(( $(swap_used_mib) - SWAP_START ))
ENV_RETRY=false
[ "${ENV_RETRY_SET:-0}" = "1" ] && ENV_RETRY=true
BIN_VERSION=$("$LLAMACPP_BIN" --version 2>&1 | head -n 1)

PROPS_FILE="$NOTES_DIR/$(printf '%s' "$PROBE" | tr 'A-Z' 'a-z')_row_props.txt"
{
  printf 'probe\t%s\n' "$PROBE"
  printf 'bin_version\t%s\n' "$BIN_VERSION"
  printf 'flags\t%s\n' "--fit on --lazy-mode on ${EXTRA_FLAGS[*]}"
  printf 'ctx\t%s\n' "$CTX"
  printf 'quant\t%s\n' "$QUANT"
  printf 'prereg_sha256\t%s\n' "$PREREG_SHA"
  printf 'load_ok\t%s\n' "true"
  printf 'health_ok\t%s\n' "true"
  printf 'load_s\t%s\n' "$LOAD_S"
  printf 'coherent\t%s\n' "$COHERENT"
  printf 'decode_tps\t%s\n' "$DECODE_TPS"
  printf 'decode_tps_reps\t%s\n' "$DECODE_TPS_REPS"
  printf 'prefill_tps\t%s\n' "$PREFILL_TPS"
  printf 'ttft_2k_s\t%s\n' "$TTFT_2K_S"
  printf 'prompt_n\t%s\n' "$PROMPT_N"
  printf 'peak_vram_mib\t%s\n' "$PEAK_VRAM"
  printf 'min_memavail_mib\t%s\n' "$MIN_MEMAVAIL"
  printf 'swap_used_delta_mib\t%s\n' "$SWAP_DELTA"
  printf 'ssd_read_mbps\t%s\n' "$SSD_READ_MBPS"
  printf 'max_sampler_gap_s\t%s\n' "$MAX_GAP"
  printf 'guard\t%s\n' "$GUARD_REASON"
  printf 'load_log\t%s\n' "$LOAD_LOG"
  printf 'peak_psi_io_full\t%s\n' "$PEAK_PSI_IO"
  printf 'peak_psi_mem_full\t%s\n' "$PEAK_PSI_MEM"
  printf 'env_retry\t%s\n' "$ENV_RETRY"
} > "$PROPS_FILE"
write_row "$PROPS_FILE" "$PROBES_JSONL"
echo "ROW ${PROBE} decode_tps=${DECODE_TPS} ttft_2k_s=${TTFT_2K_S} guard=${GUARD_REASON}"
