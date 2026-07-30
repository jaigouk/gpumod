#!/usr/bin/env bash
# gpumod-ijec — daily-driver bake-off on the RTX 4090 eGPU host (PCIe Gen1 link):
# three fully-VRAM-resident challengers vs the established gemma4-26b-a4b-qat-q4
# baseline (REUSED from 20260720, not re-run).
#   - qwen36-27b-mtp-q4          dense 27B + MTP, UD-Q4_K_XL   (port 7102)
#   - qwen36-35b-a3b-mtp-iq4xs   MoE 35B/3B-active + MTP, IQ4_XS (port 7103)
#   - laguna-xs-2.1-q4km         laguna MoE 33B/3B-active, Q4_K_M (port 7119)
#
# Question: does any fully-resident challenger beat gemma4-26b (coding 98.3, 120 TPS)
# on QUALITY (coding L1-L5 x15 + AgentWorldBench), and at what TPS? Companion to
# gpumod-3kf7 (Laguna S 2.1 Q2, CPU-split, lost on every axis at 16.8 TPS).
#
# RESUMABLE: run_arm skips any arm whose result JSONs already exist. Delete a
# result_*.json to force a re-run. The orchestrator re-runs this after filling the
# --verdict placeholders to regenerate README + charts with the real numbers.
#
# COMPARABILITY (do not "improve" without re-baselining):
#   - coding max_tokens = 32768, 15 iters (baseline runner default).
#   - agentworld --sample 2 --gen-max-tokens 2048 (baseline defaults).
#   - all arms --reasoning on; runner normalizers fall back to reasoning_content.
#   - each model at ITS OWN recommended sampler (qwen THINKING_CODING temp 0.6;
#     laguna-xs LAGUNA_CODING temp 1.0) — NOT iso-sampler, by design.
#
# HOST PREREQ: eGPU link integrity check must PASS; the iGPU Vulkan embedding/
# reranking sidecars share DDR5 — `mode switch blank` stops them. MTP arms need
# --parallel 1 + no --mmproj (preset-encoded).
set +e
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1
OUT=docs/benchmarks/20260729_qwen36_lagunaxs_vs_gemma4_26b
BASE=docs/benchmarks/20260720_gemma4_26b_a4b_vs_31b_qat   # reused gemma baseline
SP="$(mktemp -d)"
mkdir -p "$OUT"

start_wait() {  # $1=service $2=port
  uv run gpumod service start "$1" > "$SP/start_$1.log" 2>&1 || { echo "!! START FAIL $1"; tail -8 "$SP/start_$1.log"; return 1; }
  for i in $(seq 1 90); do curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i*5))s"; return 0; }; sleep 5; done
  echo "!! HEALTH TIMEOUT $1"; return 1
}

# Judge gate: AgentWorldBench needs `claude -p` (opus). Probe once; if absent,
# run coding-only and the README marks AgentWorld N/A.
JUDGE_OK=0
if command -v claude >/dev/null 2>&1 && echo ping | timeout 60 claude -p >/dev/null 2>&1; then
  JUDGE_OK=1; echo "judge: claude -p reachable -> full agentworld arm"
else
  echo "judge: claude -p NOT reachable -> coding-only, agentworld descoped"
fi

run_arm() {  # $1=service-id $2=port
  local key="$1" port="$2"
  local coding="$OUT/result_$key.json"
  local aw="$OUT/result_agentworld_$key.json"
  if [ -f "$coding" ] && { [ "$JUDGE_OK" != "1" ] || [ -f "$aw" ]; }; then
    echo "### skip $key — results already present"; return 0
  fi
  if start_wait "$key" "$port"; then
    echo "--- VRAM after load $key ---"; nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
    echo "--- free RAM ---"; free -g | awk '/Mem/{print "available:", $7, "GiB"}'
    if [ -f "$coding" ]; then echo "--- skip coding $key (exists) ---"; else
      echo "--- coding $key $(date +%T) — streams per level/iteration ---"
      uv run python -u scripts/run_qwen36_benchmark.py --model "$key" --iterations 15 --max-tokens 32768 --output-dir "$OUT"
    fi
    if [ "$JUDGE_OK" = "1" ]; then
      if [ -f "$aw" ]; then echo "--- skip agentworld $key (exists) ---"; else
        echo "--- agentworld $key $(date +%T) — streams [i/N] per sample ---"
        uv run python -u scripts/run_agentworld_benchmark.py --model-name "$key" --base-url "http://localhost:$port/v1" --sample 2 --output-dir "$OUT"
      fi
    fi
  fi
  uv run gpumod service stop "$key" >/dev/null 2>&1; sleep 15
}

echo "### mode blank $(date +%T)"; uv run gpumod mode switch blank; sleep 15
echo "### Qwen3.6-27B-MTP $(date +%T)";        run_arm qwen36-27b-mtp-q4 7102
echo "### Qwen3.6-35B-A3B-MTP $(date +%T)";    run_arm qwen36-35b-a3b-mtp-iq4xs 7103
echo "### Laguna XS 2.1 $(date +%T)";          run_arm laguna-xs-2.1-q4km 7119

echo "### unified report $(date +%T)"
# Coding always compares all 3 challengers + reused gemma. AgentWorld likewise if judge ran.
CODING_ARGS=(--coding
  "$OUT/result_qwen36-27b-mtp-q4.json"
  "$OUT/result_qwen36-35b-a3b-mtp-iq4xs.json"
  "$OUT/result_laguna-xs-2.1-q4km.json"
  "$BASE/result_gemma4-26b-a4b-qat-q4.json")
AW_ARGS=()
if [ "$JUDGE_OK" = "1" ]; then
  AW_ARGS=(--agentworld
    "$OUT/result_agentworld_qwen36-27b-mtp-q4.json"
    "$OUT/result_agentworld_qwen36-35b-a3b-mtp-iq4xs.json"
    "$OUT/result_agentworld_laguna-xs-2.1-q4km.json"
    "$BASE/result_agentworld_gemma4-26b-a4b-qat-q4.json")
fi
uv run python -u scripts/run_benchmarks.py \
  "${CODING_ARGS[@]}" "${AW_ARGS[@]}" \
  --output-dir "$OUT" \
  --title "Qwen3.6 MTP (27B + 35B-A3B) + Laguna XS 2.1 vs gemma4-26b-a4b-qat-q4 — coding (L1-L5) + AgentWorldBench (RTX 4090 eGPU, Gen1)" \
  --caveat "Directional comparison against a REUSED baseline (20260720), not an iso-run. Asymmetries: quant UD-Q4_K_XL (27b) / UD-IQ4_XS (35b) / Q4_K_M (laguna-xs) vs QAT UD-Q4_K_XL (gemma); builds 5839ba3 (qwen) / b10087 (laguna-xs) vs 571d0d5 (gemma); arch dense-27B+MTP / moe-35B-A3B+MTP / laguna moe-33B-A3B vs moe-26B-A4B (gemma). All --reasoning on." \
  --caveat "qwen arms use MTP speculative decoding (--spec-type draft-mtp --spec-draft-n-max 2): ~1.4-2x (dense 27b) / ~1.15-1.25x (MoE 35b) speedup, no accuracy loss (Unsloth). laguna-xs and gemma have NO spec decode. Each model at its OWN recommended sampler (qwen THINKING_CODING temp 0.6; laguna-xs LAGUNA_CODING temp 1.0; gemma GEMMA_CODING temp 1.0 + rep-pen 1.05) — not iso-sampler, by design." \
  --caveat "All three challengers are FULLY GPU-resident (no CPU split) — decode is GPU-bound, Gen1 affects load only. Contrast the CPU-split Laguna S 2.1 Q2 (gpumod-3kf7: coding 77.0/sigma 18.7 @16.8 TPS, AgentWorld 38.8 @4/14 — lost on every axis)." \
  --caveat "TPS favors the MTP models; the meaningful axis is QUALITY (coding score + AgentWorld coverage). Interpret TPS against the ~124 tok/s host ceiling and the Gen1 link (cluster-setup eGPU guide)." \
  --verdict "qwen36-27b-mtp-q4=Coding 94.7 (sigma 9.54, CI [89.4,99.9]) — near-parity with gemma 98.3 (CIs overlap); TPS 74.3 (dense 27B, slowest of the field); AgentWorld 20.7 @7/14 (half the samples failed to score). Coding ~ties but TPS and AgentWorld lose. Not a daily-driver replacement." \
  --verdict "qwen36-35b-a3b-mtp-iq4xs=Fastest (TPS 130.3, MTP 82% accept); coding 91.0 (sigma 11.98, CI [84.4,97.6]); AgentWorld 19.6 @14/14 (weakest). Speed champion, but coding and AgentWorld both fall below gemma. Not a replacement." \
  --verdict "laguna-xs-2.1-q4km=Coding 71.0 (sigma 20.46, high variance, CI [59.7,82.3]) — weakest of the field; TPS 110.5 (full offload, no MTP); AgentWorld 30.7 @14/14 (2nd after gemma). Poolside Q4_K_M coding quality disappoints; world-modeling respectable. Not a coding-driver replacement." \
  --verdict "gemma4-26b-a4b-qat-q4=BASELINE (reused 20260720): coding 98.3 (15 iters, sigma 6.45), TPS 120.3, AgentWorld 38.6 @14/14, VRAM 19552 MB. This host's daily-driver coding model."
echo "### DONE $(date +%T)"; ls "$OUT"/result_*.json "$OUT"/README.md 2>/dev/null
