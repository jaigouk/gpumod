#!/usr/bin/env bash
# Throwaway launcher for the gpumod-ru5q pi options smoke ladder (copied from the
# gpumod-95i6 GSQ smoke arm.sh and retargeted): one arm in the foreground on private
# port 7199 (no daily client can reach it). Each env var changes ONE thing.
#
# Arms (all: unsloth Qwen3.8-27B GGUF base + harness-hub pi LoRA F16 + unsloth MTP
# draft head, llama.cpp v1.1.1, --parallel 1, flash-attn on, GGML_CUDA_NO_PINNED=1
# via the environment, no --ple / --lazy (dense model, fits without them)):
#
#   pi          = the incumbent block: UD-Q4_K_XL base, ctx 163840, q4_0 K/V +
#                 -ctkd/-ctvd q8_0 (MTP KV), MTP n2, thinking OFF
#                 (--chat-template-kwargs '{"enable_thinking":false}'). Byte-equal
#                 flags to the prod preset qwen38-27b-pi-q4xl-mtp(-nb).yaml.
#   pi_sampler08= identical to pi (the S1 sampler recipe lives client-side in
#                 sampler_config.PI_TRAINING, sent per request by the runner).
#   pi_xhigh    = pi with ONE kwarg change: '{"reasoning_effort":"xhigh"}'
#                 (enable_thinking unset -> the template's thinking default).
#   pi_q5xl     = pi with the base swapped to UD-Q5_K_XL (CTX comes from the env;
#                 the ctx climb rung re-derives it).
#   pi_q6xl     = pi with the base swapped to UD-Q6_K_XL (pre-registered OPTIONAL,
#                 expected REJECT: weights alone 23.56 GiB).
#
#   CTX     context size                                   (arm default)
#   NMAX    --spec-draft-n-max; 0 = no MTP                 (default 2)
#   KVK/KVV --cache-type-k / -v                            (default q4_0 / q4_0)
#   KVD     MTP KV type, -ctkd/-ctvd                       (default q8_0)
#   TKW     --chat-template-kwargs JSON                    (arm default)
#   EFFORT  shorthand for '{"reasoning_effort":E}'         (overrides TKW)
#
# Usage: [CTX=.. NMAX=.. KVK=.. KVV=.. KVD=.. TKW=.. EFFORT=..] arm.sh <arm>
set -euo pipefail
ARM="${1:?usage: arm.sh <pi|pi_sampler08|pi_xhigh|pi_q5xl|pi_q6xl>}"
M="$HOME/bin/models/Qwen3.8-27B"
LORA="$HOME/bin/models/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf"
MTP="$M/mtp-Qwen3.8-27B-Q4_0.gguf"
BIN="${BIN:-$HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server}"
export CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1

OFF_KW='{"enable_thinking":false}'
XHIGH_KW='{"reasoning_effort":"xhigh"}'

case "$ARM" in
  pi)           W="$M/Qwen3.8-27B-UD-Q4_K_XL.gguf";  CTX="${CTX:-163840}"; TKW="${TKW:-$OFF_KW}" ;;
  pi_sampler08) W="$M/Qwen3.8-27B-UD-Q4_K_XL.gguf";  CTX="${CTX:-163840}"; TKW="${TKW:-$OFF_KW}" ;;
  pi_xhigh)     W="$M/Qwen3.8-27B-UD-Q4_K_XL.gguf";  CTX="${CTX:-163840}"; TKW="${TKW:-$XHIGH_KW}" ;;
  pi_q5xl)      W="$M/Qwen3.8-27B-UD-Q5_K_XL.gguf";  CTX="${CTX:?ctx climb sets CTX}"; TKW="${TKW:-$OFF_KW}" ;;
  pi_q6xl)      W="$M/Qwen3.8-27B-UD-Q6_K_XL.gguf";  CTX="${CTX:?ctx climb sets CTX}"; TKW="${TKW:-$OFF_KW}" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

NMAX="${NMAX:-2}"
ARGS=(--model "$W"
      --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 --presence-penalty 1.5
      --parallel "${PAR:-1}" --threads 16
      --cache-type-k "${KVK:-q4_0}" --cache-type-v "${KVV:-q4_0}"
      --flash-attn on
      --lora "$LORA")
if [ "$NMAX" != 0 ]; then  # MTP drafter; NMAX=0 drops it entirely
  ARGS+=(-md "$MTP" --n-gpu-layers-draft 999
         --spec-type draft-mtp --spec-draft-n-max "$NMAX")
fi
[ -n "${KVD:-}" ]    && ARGS+=(-ctkd "$KVD" -ctvd "$KVD")
[ -n "${TKW:-}" ]    && ARGS+=(--chat-template-kwargs "$TKW")

"$BIN" --version
exec "$BIN" --port 7199 --host 127.0.0.1 --ctx-size "$CTX" --n-gpu-layers 999 --jinja \
    "${ARGS[@]}"
