#!/usr/bin/env bash
# Launcher for the gpumod-erxi.1 smoke (copied from the 20261210 gsq smoke arm.sh and
# retargeted): one arm in the foreground on private port 7199 (no daily client reaches it).
# The defaults are the bench twin preset qwen38-27b-pi-q4xl-mtp-nb (llama.cpp v1.1.1,
# ctx 163840, q4_0 K/V, q8_0 MTP KV, pi LoRA, -md MTP drafter, draft-mtp n2, default batch
# sizes) — exactly the config of the committed 20261211 baseline, ONE model, config-only
# arms. Thinking OFF (preset: --chat-template-kwargs '{"enable_thinking":false}').
#
#   UB      --ubatch-size                                  (default unset = 512)
#   CTX     context size                                   (default 163840)
#   NMAX    --spec-draft-n-max                             (default 2)
#   BIN     llama-server binary                            (default the v1.1.1 twin build)
#
# Usage: [UB=..] arm.sh twin
set -euo pipefail
ARM="${1:?usage: arm.sh twin}"
M="$HOME/bin/models/Qwen3.8-27B"
BIN="${BIN:-$HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server}"
export CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1

case "$ARM" in
  twin) W="$M/Qwen3.8-27B-UD-Q4_K_XL.gguf" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

CTX="${CTX:-163840}"; NMAX="${NMAX:-2}"
ARGS=(--model "$W"
      --parallel 1 --threads 16
      --cache-type-k q4_0 --cache-type-v q4_0
      --flash-attn on
      --lora "$HOME/bin/models/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf"
      -md "$M/mtp-Qwen3.8-27B-Q4_0.gguf" --n-gpu-layers-draft 999
      --chat-template-kwargs '{"enable_thinking":false}')
[ "$NMAX" != 0 ]     && ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$NMAX")
[ -n "${UB:-}" ]     && ARGS+=(--ubatch-size "$UB")

"$BIN" --version
exec "$BIN" --port 7199 --host 127.0.0.1 --ctx-size "$CTX" --n-gpu-layers 999 --jinja \
    "${ARGS[@]}"
