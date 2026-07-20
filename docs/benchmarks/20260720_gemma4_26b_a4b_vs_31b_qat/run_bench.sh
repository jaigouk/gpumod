#!/usr/bin/env bash
# gpumod-1wre unified driver — Gemma 4 26B-A4B QAT (MoE 26B / 4B-active) vs
# Gemma 4 31B QAT (dense 31B) on this host (RTX 4090, fixed OCuLink link).
# Each arm: L1-L5 coding (15 iters) + AgentWorldBench (judge = claude -p, opus).
# Research question: does the dense 31B's full-param activation buy QUALITY
# (coding + world-modeling) over the 4B-active 26B-A4B, and is the TPS cost
# (dense 31B << 4B-active MoE on this host's Gen1 x4 / 124 tok/s ceiling) worth it?
#
# RESUMABLE: run_arm skips any arm whose result JSONs already exist, so re-running
# this script after a partial run executes ONLY the missing arm(s) and then
# regenerates the full report. Delete a result_*.json to force an arm to re-run.
# The orchestrator also re-runs this after filling in the --verdict placeholders
# below to regenerate the README with the real recommendation.
#
# COMPARABILITY (do not "improve" without re-baselining):
#   - coding max_tokens = 32768, 15 iters (the runner default; matches prior benches).
#   - agentworld --sample 2 and --gen-max-tokens 2048 (defaults) — matches the
#     ornith baseline. Change both arms or neither.
#   - iso-quant (both QAT UD-Q4_K_XL), iso-sampler (GEMMA_CODING), iso-build
#     ($HOME/bin/llama.cpp @ 571d0d5), both --reasoning on (gpumod-k0fx recipe).
#   Context (preset, NOT generation budget): 26B=262144, 31B=131072 (bumped 32K->128K
#   in this ticket's prep so it covers AgentWorld's ~81K web/os prompts). Both exceed
#   the max prompt; the residual asymmetry is negligible for coverage.
#
# ORDER: 26B FIRST (comfortable ~13.6 GB VRAM), 31B LAST (tight ~22.8 GB @ 128K).
#
# HOST PREREQ for the tight 31B arm (~22.8 GB / ~1.2 GB free on a 24 GB card):
#   stop clamav first (frees ~0.9 GB) and keep heavy desktop apps / IDE agents
#   closed (benchmark isolation):
#     sudo systemctl stop clamav-daemon      # re-start after the run
#   Monitor nvidia-smi during the 31B arm (tight ~1.2 GB headroom). VRAM is stable
#   (KV pre-allocated, flat curve — does NOT grow even on the ~81K prompts), so the
#   risk is transient-allocation headroom, not a leak.
set +e
cd "$(git rev-parse --show-toplevel)"
# Live progress: PYTHONUNBUFFERED + `python -u` so the runners' per-level
# ("L1: Basic Queue... PASS") and per-iteration ("--- Iteration 3/15 ---") lines
# stream in real time. NO `| tail` anywhere — tail buffers until the phase ends.
export PYTHONUNBUFFERED=1
OUT=docs/benchmarks/20260720_gemma4_26b_a4b_vs_31b_qat
SP="$(mktemp -d)"
mkdir -p "$OUT"

start_wait() {  # $1=service $2=port
  uv run gpumod service start "$1" > "$SP/start_$1.log" 2>&1 || { echo "!! START FAIL $1"; tail -8 "$SP/start_$1.log"; return 1; }
  for i in $(seq 1 90); do curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i*5))s"; return 0; }; sleep 5; done
  echo "!! HEALTH TIMEOUT $1"; return 1
}

run_arm() {  # $1=service $2=port $3=model-key (== registry id == --model-name)
  # RESUMABLE: skip a phase whose result JSON already exists, so re-running the
  # script only does missing arms. Delete a result_*.json to force that arm to re-run.
  local coding="$OUT/result_$3.json"
  local aw="$OUT/result_agentworld_$3.json"
  if [ -f "$coding" ] && [ -f "$aw" ]; then
    echo "### skip $3 — both results already present"; return 0
  fi
  if start_wait "$1" "$2"; then
    echo "--- VRAM after load $3 ---"; nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
    if [ -f "$coding" ]; then echo "--- skip coding $3 (exists) ---"; else
      echo "--- coding $3 $(date +%T) — streams per level/iteration ---"
      uv run python -u scripts/run_qwen36_benchmark.py --model "$3" --iterations 15 --max-tokens 32768 --output-dir "$OUT"
    fi
    if [ -f "$aw" ]; then echo "--- skip agentworld $3 (exists) ---"; else
      echo "--- agentworld $3 $(date +%T) — streams [i/N] per sample ---"
      uv run python -u scripts/run_agentworld_benchmark.py --model-name "$3" --base-url "http://localhost:$2/v1" --sample 2 --output-dir "$OUT"
    fi
  fi
  uv run gpumod service stop "$1" >/dev/null 2>&1; sleep 15   # quiesce
}

echo "### mode blank $(date +%T)"; uv run gpumod mode switch blank; sleep 15
echo "### Gemma 4 26B-A4B QAT $(date +%T)"; run_arm gemma4-26b-a4b-qat-q4 7110 gemma4-26b-a4b-qat-q4
# 31B arm: TIGHT (~22.8 GB @ 128K, ~1.2 GB free). Stop clamav + monitor nvidia-smi
# before this arm (see HOST PREREQ at the top). Re-start clamav after the run.
echo "### Gemma 4 31B QAT     $(date +%T)"; run_arm gemma4-31b-qat-q4     7111 gemma4-31b-qat-q4

echo "### unified report (2 arms) $(date +%T)"
# NOTE: the --verdict strings are PLACEHOLDERS. The orchestrator fills them in after
# seeing the results, then re-runs this resumable script (both arms skip) to
# regenerate README.md + charts/ with the real recommendation.
uv run python -u scripts/run_benchmarks.py \
  --coding "$OUT"/result_gemma4-26b-a4b-qat-q4.json "$OUT"/result_gemma4-31b-qat-q4.json \
  --agentworld "$OUT"/result_agentworld_gemma4-26b-a4b-qat-q4.json "$OUT"/result_agentworld_gemma4-31b-qat-q4.json \
  --output-dir "$OUT" \
  --title "Gemma 4 26B-A4B vs 31B QAT — coding (L1-L5) + AgentWorldBench (RTX 4090)" \
  --caveat "31B runs at 128K context (preset bumped 32K->128K in this ticket's prep) so it covers AgentWorld's largest web/os world-model prompts (~81K tokens); measured 22822 MiB / ~1.2 GB free, VRAM-stable (KV pre-allocated, flat curve — does NOT grow even on the ~81K prompts). TIGHT on a 24 GB card: clamav stopped + heavy apps closed for the run (ornith tight-35B precedent). Residual context asymmetry (26B 256K vs 31B 128K) is negligible for coverage — both exceed the max prompt." \
  --caveat "q8_0 KV buys nothing here (tested): 128K + q8_0 KV measured 22918 MiB — identical to f16 (the 17.3 GB weights dominate; Gemma's sliding-window attention keeps the KV small). The bare f16-KV recipe is kept (also avoids the preset's documented q8+FA decode-collapse warning). 128K leaves NO MTP headroom — 128K + MTP can't both fit 24 GB; gpumod-gaf2 must re-add MTP at a LOWER context, not on this preset." \
  --caveat "TPS is expected to favor the 26B heavily (4B-active MoE vs dense 31B on Gen1 x4); the meaningful axis is QUALITY (coding score + AgentWorld), not TPS. Interpret TPS against the 124 tok/s host ceiling (RCA: .notes/20260719-egpu-oculink-pcie-gen1-downtrain.md — fixed link, hardware not a preset deficiency). Both arms --reasoning on; runner normalizers extract from content, fall back to reasoning_content. Coding max_tokens=32768 + AgentWorld --gen-max-tokens 2048 (match the ornith baseline — change both arms or neither). AgentWorld judge = claude -p (opus), --sample 2 (7 domains x 2 samples x 2 models = 28 generations + judge calls; bounded + comparable to the baseline)." \
  --verdict "gemma4-26b-a4b-qat-q4=WINNER: coding tied (98.3) at ~15x the TPS (120 vs 7.9); AgentWorld 38.6 over all 14 samples; 19.5 GB / 4.5 GB headroom. This host's primary opencode coding model." \
  --verdict "gemma4-31b-qat-q4=Coding tied (98.3) but ~15x slower (7.9 TPS); AgentWorld timed out on 9/14 samples (too slow for time-bounded tasks; 45.0 over a biased 5/14 subset, not comparable); 22.8 GB tight. No quality edge to justify the cost."
echo "### DONE $(date +%T)"; ls "$OUT"/result_*.json "$OUT"/README.md 2>/dev/null
