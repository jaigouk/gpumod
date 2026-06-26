#!/usr/bin/env bash
# gpumod-y2l8 unified driver — Ornith-1.0 (9B Q8 + 35B Q4_K_M) + Gemma 4 12B Q5
# vs the daily-driver baseline gemma4-26b-a4b-qat-mtp-q4. Each RUN arm: L1-L5
# coding (15 iters) + AgentWorldBench (judge = claude -p). The 26B gemma arm is
# REUSED from docs/benchmarks/20260625_unified (same llama.cpp build) — copied
# into $OUT. Gemma 4 12B QAT UD-Q4_K_XL + MTP was added (gpumod-zbxn) as the
# candidate model for the hermes-vibe-2x mode. Download it first:
#   hf download unsloth/gemma-4-12B-it-qat-GGUF gemma-4-12B-it-qat-UD-Q4_K_XL.gguf --local-dir ~/bin
#   hf download unsloth/gemma-4-12B-it-qat-GGUF MTP/gemma-4-12B-it-Q8_0-MTP.gguf --local-dir ~/bin
#   mv ~/bin/MTP/gemma-4-12B-it-Q8_0-MTP.gguf ~/bin/ && rmdir ~/bin/MTP   # ~7.1 GB
#
# RESUMABLE: run_arm skips any arm whose result JSON already exists, so re-running
# this script after the first 3-arm run executes ONLY gemma4-12b-q5 and then
# regenerates the full 4-arm report. Delete a result_*.json to force a re-run.
#
# COMPARABILITY (do not "improve" without re-baselining gemma):
#   - coding max_tokens = 32768 (the runner default; the value the gemma baseline
#     used). Ornith is verbose, but raising this would make the reused gemma
#     baseline non-comparable — you'd have to re-run gemma at the same budget.
#   - agentworld --sample 2 and --gen-max-tokens 2048 (defaults) — what the gemma
#     baseline used. Same reasoning: change both arms or neither.
#   Context (preset, NOT generation budget): 9B=131072, 35B=65536. 32768 generation
#   fits in both. 35B at 65536 is the VRAM-safe ceiling; do NOT raise to 128K.
#
# ORDER: 9B FIRST (comfortable ~13 GB VRAM), 35B LAST (tight ~21.7 GB @ 64K).
#
# HOST PREREQ for the 35B (20 GB model on a 30 GB host): system RAM must allow the
#   mmap (preflight floor ~19.2 GB MemAvailable). Stop clamav first:
#     sudo systemctl stop clamav-daemon      # frees ~0.9 GB; re-start after the run
#   and keep heavy desktop apps / IDE agents closed (benchmark isolation).
set +e
cd "$(git rev-parse --show-toplevel)"
# Live progress: PYTHONUNBUFFERED + `python -u` so the runners' per-level
# ("L1: Basic Queue... PASS") and per-iteration ("--- Iteration 3/15 ---") lines
# stream in real time. NO `| tail` anywhere — tail buffers until the phase ends,
# which is what made the log sit silent on "coding started" for minutes.
export PYTHONUNBUFFERED=1
OUT=docs/benchmarks/20260626_ornith_vs_gemma4_26b_qat_mtp
SP="$(mktemp -d)"
mkdir -p "$OUT"

start_wait() {  # $1=service $2=port
  uv run gpumod service start "$1" > "$SP/start_$1.log" 2>&1 || { echo "!! START FAIL $1"; tail -8 "$SP/start_$1.log"; return 1; }
  for i in $(seq 1 90); do curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i*5))s"; return 0; }; sleep 5; done
  echo "!! HEALTH TIMEOUT $1"; return 1
}

run_arm() {  # $1=service $2=port $3=model-key (== registry id == --model-name)
  # RESUMABLE: skip a phase whose result JSON already exists, so re-running the
  # script only does missing arms (e.g. adding gemma4-12b-q5 without redoing the
  # multi-hour 9B/35B). Delete a result_*.json to force that arm to re-run.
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
echo "### Ornith 9B        $(date +%T)"; run_arm ornith1-9b-q8        7116 ornith1-9b-q8
echo "### Gemma 12B QAT+MTP $(date +%T)"; run_arm gemma4-12b-qat-mtp-q4 7107 gemma4-12b-qat-mtp-q4
echo "### Ornith 35B       $(date +%T)"; run_arm ornith1-35b-q4km     7117 ornith1-35b-q4km

echo "### unified report (4 arms) $(date +%T)"
uv run python -u scripts/run_benchmarks.py \
  --coding "$OUT"/result_ornith1-9b-q8.json "$OUT"/result_ornith1-35b-q4km.json "$OUT"/result_gemma4-12b-qat-mtp-q4.json "$OUT"/result_gemma4-26b-a4b-qat-mtp-q4.json \
  --agentworld "$OUT"/result_agentworld_ornith1-9b-q8.json "$OUT"/result_agentworld_ornith1-35b-q4km.json "$OUT"/result_agentworld_gemma4-12b-qat-mtp-q4.json "$OUT"/result_agentworld_gemma4-26b-a4b-qat-mtp-q4.json \
  --output-dir "$OUT" \
  --title "Ornith-1.0 vs Gemma 4 — coding (L1-L5) + AgentWorldBench (RTX 4090, llama.cpp b9784)" \
  --caveat "Both Ornith arms route reasoning to the API reasoning_content field (card: <think>...</think> surfaced via the qwen3 reasoning parser); runner normalizers extract from content and fall back to reasoning_content. Ornith sampler = card values (temp 0.6/top_p 0.95/top_k 20) PLUS repetition_penalty=1.05 (card omits it) to break a degeneration loop seen in the 9B coding run; matches the gemma baseline's loop protection. BUDGET CAVEAT: the Ornith card recommends max_tokens 512-2048; the coding arm runs at 32768 (to match the reused gemma baseline + allow single-shot codegen), 16x the card max — the rep-penalty mitigates the extra rambling room. AgentWorldBench uses gen-max-tokens 2048 (within card spec). 35B ran at 64K ctx (VRAM ceiling) so its AgentWorldBench coverage is below the 9B (131072) — the 9B is the iso-context agentworld comparison. Gemma 4 12B QAT UD-Q4_K_XL + MTP (gemma4-12b-qat-mtp-q4, GEMMA_CODING sampler) benchmarked as the hermes-vibe-2x candidate model — QAT near-bf16 quality at 4-bit + MTP speculative decoding (quality-neutral, faster); MTP boosts its TPS vs the non-speculative arms. Both gemma arms reused/run on the same b9784 build (26B baseline reused from 20260625_unified, ~1-day-old; TPS carries a small host-load caveat). Judge = Claude via 'claude -p' (opus)." \
  --caveat "35B AgentWorldBench n=12, NOT 14: 2 of 14 samples failed to generate because the prompt exceeded the model's context — the largest web + os world-model prompts (~81K tokens) do not fit the 35B's 64K window (GEN ERROR), so they were dropped. The 9B (131072 ctx) scored all 14. Because the dropped samples are the two highest-context domains, the 35B AgentWorldBench mean is over its easier/shorter prompts only and is biased upward — it is NOT directly comparable to the 9B/gemma n=14 means. Raising the 35B context to cover these would exceed this host's VRAM freeze floor; the proper fix is a higher-VRAM GPU or a smaller-context AgentWorldBench subset." \
  --caveat "35B coding L1 runaways: ornith1-35b-q4km passes L2-L5 perfectly (15/15 each) but only 9/15 on L1 (Basic Queue, the SIMPLEST task). The failures are generation runaways — despite repetition_penalty 1.05 the 35B occasionally rambles to the 32768 max_tokens cap and emits no extractable code. So its 90.0 coding mean is dragged down by an L1 stability/verbosity issue on short prompts, NOT a coding-ability gap (L2-L5 = 100). rep_pen 1.05 reduced the runaways (the unprotected first run looped on nearly every L1) but did not eliminate them on the 35B; the 9B at the same sampler is clean (L1 14/15)." \
  --verdict "ornith1-9b-q8=Trails both Gemma arms on coding (88) & world-modeling (22.9); slowest (no MTP). Not a daily-driver upgrade." \
  --verdict "ornith1-35b-q4km=L2-L5 coding perfect but L1 runaways drag it to 90; agents VRAM-capped (n=12). No edge over Gemma 26B." \
  --verdict "gemma4-12b-qat-mtp-q4=Best value: perfect coding (100) at 9.5 GB / 159 TPS — validated for hermes-vibe-2x." \
  --verdict "gemma4-26b-a4b-qat-mtp-q4=Daily-driver baseline: best world-modeling (31.1) and fastest (233 TPS)."
echo "### DONE $(date +%T)"; ls "$OUT"/result_*.json "$OUT"/README.md 2>/dev/null
