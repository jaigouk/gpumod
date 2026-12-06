#!/usr/bin/env bash
# Throwaway launcher for the gpumod-bqt2.1 smoke ladder (copied from the q545 smoke and
# extended): one arm in the foreground on private port 7199 (no daily client can reach it).
# Each env var changes ONE thing. The defaults are the q545 adopted thinking arm
# (ctx_212992_n0): UD-IQ4_XS, ctx 212992, q8_0 K/V, --parallel 1, no MTP, engram lazy.
#
# qwen4    = UD-IQ4_XS shard 1 (its own shard 2 is the engram unless PLE is set)
# qwen4-nl = UD-IQ4_NL shard 1 (shard 2 is a hard link to the byte-identical IQ4_XS shard 2)
# Both: Unsloth thinking recipe TR (--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0),
#   --load-mode mmap -ot per_layer_token_embd=CPU, + the flags the gpumod template always
#   renders (--ctx-size, --n-gpu-layers 999, --jinja). No --flash-attn (q545 precedent).
#
#   CTX     context size                                   (default 212992)
#   NMAX    --spec-draft-n-max; 0 = no MTP                 (default 0)
#   PAR     --parallel                                     (default 1)
#   KVK/KVV --cache-type-k / -v                            (default q8_0 / q8_0)
#   KVD     MTP KV type, -ctkd/-ctvd                       (default unset)
#   UB      --ubatch-size                                  (default unset = 512)
#   LAZY    --lazy-mode on|off                             (default on)
#   PLE     --ple <engram file>                            (default unset = shard 2)
#   EFFORT  --chat-template-kwargs '{"reasoning_effort":E}' (default unset = template high)
#   TKW     raw --chat-template-kwargs JSON, overrides EFFORT's kwargs (default unset). Needed for
#           off: llama-server passes enable_thinking=true, and the Qwen4 template raises
#           "Conflicting thinking settings" at startup for reasoning_effort=off alone.
#
# Usage: [CTX=.. NMAX=.. PLE=.. LAZY=.. UB=.. EFFORT=..] arm.sh qwen4|qwen4-nl
set -euo pipefail
ARM="${1:?usage: arm.sh qwen4|qwen4-nl}"
M="$HOME/bin/models/Qwen4-35B-A3B"
BIN="${BIN:-$HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server}"
export CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1

case "$ARM" in
  qwen4)    W="$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ;;
  qwen4-nl) W="$M/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

CTX="${CTX:-212992}"; NMAX="${NMAX:-0}"
ARGS=(--model "$W" --load-mode mmap --lazy-mode "${LAZY:-on}" -ot per_layer_token_embd=CPU
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
      --parallel "${PAR:-1}"
      --cache-type-k "${KVK:-q8_0}" --cache-type-v "${KVV:-q8_0}")
[ "$NMAX" != 0 ]     && ARGS+=(--spec-type draft-mtp --spec-draft-n-max "$NMAX")
[ -n "${KVD:-}" ]    && ARGS+=(-ctkd "$KVD" -ctvd "$KVD")
[ -n "${UB:-}" ]     && ARGS+=(--ubatch-size "$UB")
[ -n "${PLE:-}" ]    && ARGS+=(--ple "$PLE")
if [ -n "${TKW:-}" ]; then ARGS+=(--chat-template-kwargs "$TKW")
elif [ -n "${EFFORT:-}" ]; then ARGS+=(--chat-template-kwargs "{\"reasoning_effort\":\"$EFFORT\"}"); fi

"$BIN" --version
exec "$BIN" --port 7199 --host 127.0.0.1 --ctx-size "$CTX" --n-gpu-layers 999 --jinja \
    -lv 4 "${ARGS[@]}"
