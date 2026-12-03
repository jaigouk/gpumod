#!/usr/bin/env bash
# Launch one rung of the gpumod-hs69.2 speed-delta ladder in the foreground
# (run inside tmux). Base = ExecStart of `gpumod template generate
# qwen36-27b-mtp-q4`; each rung changes exactly ONE thing vs the previous.
# Port 7199 instead of the preset's 7102 so no daily client can reach it.
#   i   global llama-server (5839ba3), GGML_CUDA_NO_PINNED=1, 40960 f16 KV
#   ii  = i  but $HOME/bin/llama.cpp-v1.1.0 binary (1715275)
#   iii = ii but GGML_CUDA_NO_PINNED unset
#   iv  = iii + --ctx-size 98304 --cache-type-k q8_0 --cache-type-v q8_0
set -euo pipefail
RUNG="${1:?usage: run_rung.sh i|ii|iii|iv}"

GLOBAL_BIN="$HOME/.local/bin/llama-server"
NEW_BIN="$HOME/bin/llama.cpp-v1.1.0/build/bin/llama-server"
BIN="$NEW_BIN"; CTX=40960; EXTRA=()
export CUDA_VISIBLE_DEVICES=0
export GGML_CUDA_NO_PINNED=1
case "$RUNG" in
  i)   BIN="$GLOBAL_BIN" ;;
  ii)  ;;
  iii) unset GGML_CUDA_NO_PINNED ;;
  iv)  unset GGML_CUDA_NO_PINNED; CTX=98304
       EXTRA=(--cache-type-k q8_0 --cache-type-v q8_0) ;;
  *) echo "unknown rung $RUNG" >&2; exit 2 ;;
esac

"$BIN" --version
exec "$BIN" \
    --model "$HOME/bin/models/Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf" \
    --port 7199 --host 127.0.0.1 \
    --ctx-size "$CTX" \
    --n-gpu-layers -1 --jinja --flash-attn on \
    --parallel 1 --threads 16 --spec-type draft-mtp --spec-draft-n-max 2 \
    --chat-template-kwargs '{"enable_thinking":true}' \
    "${EXTRA[@]}"
