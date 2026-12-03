#!/usr/bin/env bash
# Throwaway launcher for gpumod-hs69.8 probes: one bench arm in the foreground on
# private port 7199 (no daily client can reach it). It mirrors the arm presets' common
# block (v1.1.0, full offload, flash-attn, q8_0 KV, --parallel 1, NO_PINNED). The env
# vars below change one variable at a time.
#
#   CTX   context size                  (default 98304)
#   UB    -ub micro-batch               (default: llama.cpp default 512)
#   NMAX  --spec-draft-n-max; 0 = no drafter at all   (default 2)
#   LORA  pi arm only: 0 drops the LoRA (default 1)
#   KVK   --cache-type-k                (default q8_0)          [hs69.30]
#   KVV   --cache-type-v                (default q8_0)          [hs69.30]
#   DUB   --spec-draft-n-ubatch, drafter only (default: unset = same as -ub) [hs69.30]
#   KVD   drafter/MTP KV type, -ctkd/-ctvd (default: unset = llama.cpp f16) [hs69.30]
#   BIN   llama-server binary           (default: the v1.1.0 side-by-side build)
#
# Usage: [CTX=.. UB=.. NMAX=..] arm.sh caveling|inkling-nvfp4|inkling-q4xl|pi|qwen36
set -euo pipefail
ARM="${1:?usage: arm.sh caveling|inkling-nvfp4|inkling-q4xl|pi|qwen36}"
M="$HOME/bin/models"
BIN="${BIN:-$HOME/bin/llama.cpp-v1.1.0/build/bin/llama-server}"
CTX="${CTX:-98304}"; NMAX="${NMAX:-2}"; LORA="${LORA:-1}"
KVK="${KVK:-q8_0}"; KVV="${KVV:-q8_0}"
export CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1

INKLING_SAMPLER=(--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0)
case "$ARM" in
  caveling)      MODEL="$M/Caveling-2-Mini/Caveling-2-Mini-NVFP4.gguf"
                 DRAFT="$M/Caveling-2-Mini/dspark-Caveling-2-Mini-Q8_0.gguf"
                 SPEC=draft-dspark; ARGS=("${INKLING_SAMPLER[@]}") ;;
  inkling-nvfp4) MODEL="$M/Inkling-2-Mini-NVFP4/Inkling-2-Mini-NVFP4.gguf"
                 DRAFT="$M/Inkling-2-Mini/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"
                 SPEC=draft-dspark; ARGS=("${INKLING_SAMPLER[@]}") ;;
  inkling-q4xl)  MODEL="$M/Inkling-2-Mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf"
                 DRAFT="$M/Inkling-2-Mini/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf"
                 SPEC=draft-dspark; ARGS=("${INKLING_SAMPLER[@]}") ;;
  pi)            MODEL="$M/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf"
                 DRAFT="$M/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf"
                 SPEC=draft-mtp; ARGS=(--chat-template-kwargs '{"enable_thinking":false}')
                 [ "$LORA" = 1 ] && ARGS+=(--lora "$M/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf") ;;
  qwen36)        MODEL="$M/Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf"; DRAFT=""   # MTP heads are built in
                 SPEC=draft-mtp; ARGS=(--chat-template-kwargs '{"enable_thinking":true}') ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

if [ "$NMAX" != 0 ]; then
  [ -n "$DRAFT" ] && ARGS+=(--model-draft "$DRAFT" --n-gpu-layers-draft 999)
  ARGS+=(--spec-type "$SPEC" --spec-draft-n-max "$NMAX")
  [ -n "${DUB:-}" ] && ARGS+=(--spec-draft-n-ubatch "$DUB")
  [ -n "${KVD:-}" ] && ARGS+=(-ctkd "$KVD" -ctvd "$KVD")
fi
[ -n "${UB:-}" ] && ARGS+=(-ub "$UB")

exec "$BIN" --model "$MODEL" --port 7199 --host 127.0.0.1 --ctx-size "$CTX" \
    --n-gpu-layers 999 --jinja --flash-attn on --parallel 1 --threads 16 \
    --cache-type-k "$KVK" --cache-type-v "$KVV" -lv 4 "${ARGS[@]}"
