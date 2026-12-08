#!/usr/bin/env bash
# gpumod-ru5q pi options smoke ladder driver (copied from the gpumod-95i6 GSQ ladder and
# retargeted): runs one phase of probe.sh calls in order, one variable at a time.
# Run inside tmux session `bench`; probe.sh waits 60 s after each stop.
#
# Incumbent block (arms pi / pi_sampler08 / pi_xhigh): UD-Q4_K_XL base + pi LoRA F16 +
# MTP n2, ctx 163840, q4_0 K/V + q8_0 MTP KV — the adopted hs69.30 config, byte-equal
# to the prod preset qwen38-27b-pi-q4xl-mtp(-nb).yaml. Sampler recipes are client-side
# (sampler_config), so the server block is identical for all three.
#
# Phases (groom-locked 2026-12-08):
#   0   rung 0: first load of the incumbent block (ctx 163840, MTP n2). Verify the load
#       log offloads 66/66 target + draft layers, LoRA applied, 0 OOM lines.
#   X   MANDATORY FIRST (G-groom): xhigh template probe. Rung off (baseline,
#       enable_thinking:false) vs rung xhigh (reasoning_effort:xhigh), effort.py on
#       both (NON_THINKING sampler, L1-L5, 32768). S2 is feasible only if the xhigh
#       mean reasoning tokens EXCEED the off baseline (no silent fallback — the GSQ
#       screen lesson). If the template rejects xhigh, S2 becomes effort high and the
#       report says so.
#   A   S1/S2 adopt rows (preset-only arms, VRAM identical to rung 0): NEEDLE=1 at
#       163840 under each arm's id.
#   B   S3 ctx climb: CTXS env, pi_q5xl, NEEDLE=1 at each candidate ctx. The next step
#       above a rung with < 1000 MiB free is not attempted (E2 floor: 131072).
#   C   S3 adopted row: pi_q5xl at AD_CTX, NEEDLE=1.
#   S   S4 rungs (pre-registered OPTIONAL, expected REJECT): pi_q6xl at 131072 MTP n2;
#       if that fails, NMAX=0 at 131072.
#
# Usage: ladder.sh 0|X|A|B|C|S1|S2   (B: CTXS="131072 ...", C: AD_CTX=..)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$HERE/probe.sh"
OFF_KW='{"enable_thinking":false}'
XHIGH_KW='{"reasoning_effort":"xhigh"}'
say() { echo "=== $(date '+%F %T') $*"; }
S08=qwen38-27b-pi-q4xl-mtp-sampler08
XH=qwen38-27b-pi-q4xl-mtp-xhigh
Q5=qwen38-27b-pi-q4xl-mtp-q5xl
Q6=qwen38-27b-pi-q4xl-mtp-q6xl

case "${1:?phase}" in
  0)  say P0 rung0 load pi block;        CTX=163840 SMOKE=1 "$P" pi r0_load ;;
  X)  say P-X xhigh baseline off;        CTX=163840 EFFORT=off  TKW="$OFF_KW"  EFFORT_RUN=1 "$P" pi xhigh_off
      say P-X xhigh;                     CTX=163840 EFFORT=xhigh TKW="$XHIGH_KW" EFFORT_RUN=1 "$P" pi_xhigh xhigh_on ;;
  A)  say P-A adopt row S1;              CTX=163840 NEEDLE=1 ARM_ID="$S08" "$P" pi_sampler08 "adopt_sampler08_163840"
      say P-A adopt row S2;              CTX=163840 NEEDLE=1 ARM_ID="$XH"  "$P" pi_xhigh "adopt_xhigh_163840" ;;
  B)  for c in ${CTXS:?}; do
        say "P-B q5xl ctx $c"; CTX=$c NEEDLE=1 "$P" pi_q5xl "ctx_q5xl_$c"
      done ;;
  C)  say "P-C q5xl adopted ${AD_CTX:?}"; CTX="$AD_CTX" NEEDLE=1 ARM_ID="$Q5" "$P" pi_q5xl "adopt_q5xl_${AD_CTX}" ;;
  S1) say P-S q6xl mtp n2 @131072;        CTX=131072 NEEDLE=1 ARM_ID="$Q6" "$P" pi_q6xl "ctx_q6xl_131072" ;;
  S2) say P-S q6xl no-mtp @131072;        CTX=131072 NMAX=0 NEEDLE=1 ARM_ID="$Q6" "$P" pi_q6xl "ctx_q6xl_131072_nomtp" ;;
  *) echo "unknown phase" >&2; exit 2 ;;
esac
say "phase $1 done"
