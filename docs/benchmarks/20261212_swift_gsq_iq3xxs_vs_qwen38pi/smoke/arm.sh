#!/usr/bin/env bash
# Throwaway launcher for the gpumod-n34r Swift smoke ladder (copied from the gpumod-95i6
# smoke; adds the swift arm): one arm in the foreground on private port 7199 (no daily client can reach it).
# Each env var changes ONE thing. The defaults are the GSQ adopted-block sketch
# (IQ3_XXS shard 1 + --ple ngram Q8_0, ctx 262144, q8_0 K/V, --parallel 1, no MTP,
# effort = template default high).
#
# gsq   = ISTA-DASLab GSQ-RCO IQ3_XXS shard 1 (knowledge arm K).
# swift = ukisai Swift GSQ-RCO IQ3_XXS shard 1 (same ISTA allocation, post-trained weights,
#         revision a8525bde); shares the ISTA Q8_0 n-gram table byte-for-byte (no copy).
# The --ple file is the Q8_0 n-gram table
# (PLE-only: llama.cpp v1.1.1 skips the absent backbone shard 2 when the --ple file
# covers it, gpumod-8dk2). Token embd and the n-gram table stay on CPU for any -ngl
# (card); -ot per_layer_token_embd=CPU is kept from the proven e8 block as
# belt-and-braces. Thinking sampling = the card defaults (= QWEN4_THINKING):
#   --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
#   --load-mode mmap -ot per_layer_token_embd=CPU, + the flags the gpumod template
# always renders (--ctx-size, --n-gpu-layers 999, --jinja). No --flash-attn (q545 precedent).
#
#   CTX     context size                                   (default 262144)
#   NMAX    --spec-draft-n-max; 0 = no MTP                 (default 0)
#   PAR     --parallel                                     (default 1)
#   KVK/KVV --cache-type-k / -v                            (default q8_0 / q8_0)
#   KVD     MTP KV type, -ctkd/-ctvd                       (default unset)
#   UB      --ubatch-size                                  (default unset = 512)
#   LAZY    --lazy-mode on|off                             (default on)
#   PLE     --ple <ngram file> ("none" = omit --ple)       (default the Q8_0 ngram table)
#   EFFORT  --chat-template-kwargs '{"reasoning_effort":E}' (default unset = template high)
#   TKW     raw --chat-template-kwargs JSON, overrides EFFORT's kwargs (default unset). Needed for
#           off: llama-server passes enable_thinking=true, and the Qwen4 template raises
#           "Conflicting thinking settings" at startup for reasoning_effort=off alone.
#
# Usage: [CTX=.. NMAX=.. PLE=.. LAZY=.. UB=.. EFFORT=..] arm.sh gsq|swift
set -euo pipefail
ARM="${1:?usage: arm.sh gsq|swift}"
M="$HOME/bin/models/Qwen4-35B-A3B/GSQ-RCO"
SW="$HOME/bin/models/Qwen4-35B-A3B/Swift-GSQ-RCO"
NGRAM="$M/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
BIN="${BIN:-$HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server}"
export CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1

case "$ARM" in
  gsq)   W="$M/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" ;;
  swift) W="$SW/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

CTX="${CTX:-262144}"; NMAX="${NMAX:-0}"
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
