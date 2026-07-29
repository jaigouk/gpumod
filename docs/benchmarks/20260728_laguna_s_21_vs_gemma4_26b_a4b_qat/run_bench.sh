#!/usr/bin/env bash
# gpumod-3kf7 — Laguna S 2.1 (118B-A8B MoE, UD-Q2_K_XL) vs the established
# gemma4-26b-a4b-qat-q4 baseline, on the RTX 4090 eGPU host (PCIe Gen1 link).
#
# Research question: does poolside's 118B agentic-coding MoE, at a 2-bit dynamic
# quant with a CPU/GPU expert split, beat this host's daily-driver gemma4-26b-a4b
# on QUALITY (coding L1-L5 + AgentWorldBench), and at what TPS cost?
#
# SINGLE NEW ARM. The gemma4-26b-a4b-qat-q4 numbers are REUSED from the existing
# 20260720 bench (result_*.json below) — we do NOT re-run gemma. This makes the
# comparison directional, not contract-grade: every asymmetry is a --caveat.
#
# RESUMABLE: run_arm skips any phase whose result JSON already exists. Delete a
# result_*.json to force a re-run. The orchestrator re-runs this after filling the
# --verdict placeholder to regenerate README.md + charts/ with the real numbers.
#
# COMPARABILITY (do not "improve" without re-baselining):
#   - coding max_tokens = 32768, 15 iters (matches the baseline runner default).
#   - agentworld --sample 2 --gen-max-tokens 2048 (baseline defaults).
#   - both arms --reasoning on; runner normalizers fall back to reasoning_content.
#   - laguna ctx = 131072 (preset; covers agentworld's ~81K web/os prompts and the
#     32768 coding budget). gemma ran at 256K — residual asymmetry negligible for
#     coverage (both exceed the max prompt).
#
# HOST PREREQ: the eGPU link integrity check must PASS before GPU work, and the
# iGPU Vulkan embedding/reranking sidecars share DDR5 — keep the host quiet. The
# laguna preset's --fit split is only deterministic on an idle card (mode blank).
set +e
cd "$(git rev-parse --show-toplevel)"
export PYTHONUNBUFFERED=1
OUT=docs/benchmarks/20260728_laguna_s_21_vs_gemma4_26b_a4b_qat
BASE=docs/benchmarks/20260720_gemma4_26b_a4b_vs_31b_qat   # reused gemma baseline
SP="$(mktemp -d)"
mkdir -p "$OUT"

start_wait() {  # $1=service $2=port
  uv run gpumod service start "$1" > "$SP/start_$1.log" 2>&1 || { echo "!! START FAIL $1"; tail -8 "$SP/start_$1.log"; return 1; }
  for i in $(seq 1 90); do curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i*5))s"; return 0; }; sleep 5; done
  echo "!! HEALTH TIMEOUT $1"; return 1
}

# Judge gate: AgentWorldBench needs `claude -p` (opus). Probe it once; if absent,
# run coding-only and the README marks AgentWorld N/A (step 9 of gpumod-3kf7).
JUDGE_OK=0
if command -v claude >/dev/null 2>&1 && echo ping | timeout 60 claude -p >/dev/null 2>&1; then
  JUDGE_OK=1; echo "judge: claude -p reachable -> full agentworld arm"
else
  echo "judge: claude -p NOT reachable -> coding-only, agentworld descoped"
fi

run_laguna() {
  local key=laguna-s-2.1-q2kxl port=7118
  local coding="$OUT/result_$key.json"
  local aw="$OUT/result_agentworld_$key.json"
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
echo "### Laguna S 2.1 $(date +%T)"; run_laguna

echo "### unified report $(date +%T)"
# Coding always compares laguna + reused gemma. AgentWorld only if the judge ran.
CODING_ARGS=(--coding "$OUT/result_laguna-s-2.1-q2kxl.json" "$BASE/result_gemma4-26b-a4b-qat-q4.json")
AW_ARGS=()
if [ "$JUDGE_OK" = "1" ] && [ -f "$OUT/result_agentworld_laguna-s-2.1-q2kxl.json" ]; then
  AW_ARGS=(--agentworld "$OUT/result_agentworld_laguna-s-2.1-q2kxl.json" "$BASE/result_agentworld_gemma4-26b-a4b-qat-q4.json")
fi
uv run python -u scripts/run_benchmarks.py \
  "${CODING_ARGS[@]}" "${AW_ARGS[@]}" \
  --output-dir "$OUT" \
  --title "Laguna S 2.1 (118B-A8B, Q2_K_XL) vs gemma4-26b-a4b-qat-q4 — coding (L1-L5) + AgentWorldBench (RTX 4090 eGPU, Gen1)" \
  --caveat "Directional comparison against a REUSED baseline (20260720), not an iso-run. Asymmetries: quant UD-Q2_K_XL (laguna) vs QAT UD-Q4_K_XL (gemma); llama.cpp b10087 (laguna, first build with the laguna arch) vs 571d0d5 (gemma); context 131072 (laguna) vs 262144 (gemma); ~8B active of 118B total (laguna, top-10/256 MoE) vs 4B active of 26B (gemma). Both --reasoning on." \
  --caveat "Laguna runs a CPU/GPU expert split (llama.cpp --fit on): all 49 layers on GPU with 27 partially overflowing to host mmap (CUDA0 model 18522 MiB + KV 3264 MiB + compute 598 MiB = 22440 MiB; CPU_Mapped 37675 MiB). Decode is therefore part host-bandwidth-bound across the Gen1 OCuLink link — read TPS against that, not against a full-offload card." \
  --caveat "TPS favors gemma (4B-active, full offload) heavily; the meaningful axis is QUALITY (coding score + AgentWorld coverage). Interpret laguna TPS against the ~124 tok/s host ceiling and the Gen1 link (cluster-setup eGPU guide)." \
  --verdict "gemma4-26b-a4b-qat-q4=BASELINE (reused 20260720): coding 98.3 (15 iters, sigma 6.45), TPS 120.3, AgentWorld 38.6 @14/14, VRAM 19552 MB. This host's daily-driver coding model." \
  --verdict "laguna-s-2.1-q2kxl=LOSES on every axis: coding 77.0 (15 iters, sigma 18.7, CI [66.7,87.3]) vs gemma 98.3; TPS 16.8 vs 120.3; AgentWorld 38.8 but only @4/14 (10/14 timed out — too slow for time-bounded tasks, biased subset like the 31B precedent); VRAM 22922 MB (CPU/GPU expert split). The 118B model's advantage does NOT survive 2-bit quant on this 24 GB card. gemma4-26b stays the daily driver."
echo "### DONE $(date +%T)"; ls "$OUT"/result_*.json "$OUT"/README.md 2>/dev/null
