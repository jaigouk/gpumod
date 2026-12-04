#!/usr/bin/env bash
# Throwaway launcher for the gpumod-q545.2 smoke ladder: one arm in the foreground on
# private port 7199 (no daily client can reach it). Each env var changes ONE thing.
#
# qwen4 / qwen4-nothink = the official Unsloth recipe verbatim (engram shard mmapped on
# CPU, lazy) + the flags the gpumod template always renders (--ctx-size,
# --n-gpu-layers 999, --jinja). Nothing else unless an env var asks for it.
#   CTX   context size                          (default 163840)
#   NMAX  --spec-draft-n-max; 0 = no MTP        (default 0 = R0)
#   PAR   --parallel                            (default unset)
#   KVK / KVV   --cache-type-k / -v             (default unset = f16)
#   KVD   MTP KV type, -ctkd/-ctvd              (default unset)
#   FA    --flash-attn on|off                   (default unset)
#
# pi-nb = the qwen38-27b-pi-q4xl-mtp preset's ExecStart on the NEW build (build delta).
#   BIN   llama-server binary (default: the v1.1.1 side-by-side build)
#
# Usage: [CTX=.. NMAX=.. PAR=..] arm.sh qwen4|qwen4-nothink|pi-nb
set -euo pipefail
ARM="${1:?usage: arm.sh qwen4|qwen4-nothink|pi-nb}"
M="$HOME/bin/models"
BIN="${BIN:-$HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server}"
export CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1

case "$ARM" in
  qwen4|qwen4-nothink)
    CTX="${CTX:-163840}"; NMAX="${NMAX:-0}"
    ARGS=(--model "$M/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
          --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU)
    if [ "$ARM" = qwen4 ]; then
      ARGS+=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    else
      ARGS+=(--reasoning off --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5)
    fi
    [ "$NMAX" != 0 ] && ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$NMAX")
    [ -n "${PAR:-}" ] && ARGS+=(--parallel "$PAR")
    [ -n "${KVK:-}" ] && ARGS+=(--cache-type-k "$KVK")
    [ -n "${KVV:-}" ] && ARGS+=(--cache-type-v "$KVV")
    [ -n "${KVD:-}" ] && ARGS+=(-ctkd "$KVD" -ctvd "$KVD")
    [ -n "${FA:-}" ]  && ARGS+=(--flash-attn "$FA")
    ;;
  pi-nb)
    CTX="${CTX:-163840}"
    ARGS=(--model "$M/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf" --flash-attn on
          --parallel 1 --threads 16 --cache-type-k q4_0 --cache-type-v q4_0 -ctkd q8_0 -ctvd q8_0
          --lora "$M/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf"
          -md "$M/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf" --n-gpu-layers-draft 999
          --spec-type draft-mtp --spec-draft-n-max 2
          --chat-template-kwargs '{"enable_thinking":false}')
    ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

"$BIN" --version
exec "$BIN" --port 7199 --host 127.0.0.1 --ctx-size "$CTX" --n-gpu-layers 999 --jinja \
    -lv 4 "${ARGS[@]}"
