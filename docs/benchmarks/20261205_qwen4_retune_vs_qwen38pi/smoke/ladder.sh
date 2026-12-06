#!/usr/bin/env bash
# gpumod-bqt2.1 llama.cpp smoke ladder driver: runs one phase of probe.sh calls in order,
# one variable at a time from the q545 thinking arm (IQ4_XS, 212992, q8_0 K/V, --parallel 1,
# no MTP, engram lazy). Run inside tmux session `bench`; probe.sh waits 60 s after each stop.
#
# Usage: ladder.sh A|B|C|D   (D needs NL_ENGRAM=q8|q5 and NL_CTXS="131072 147456 ...")
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$HERE/probe.sh"
E="$HOME/bin/models/Qwen4-35B-A3B/engram"
Q8="$E/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
Q5="$E/Qwen4-35B-A3B-engram-Q5_1.gguf_file"
say() { echo "=== $(date '+%F %T') $*"; }

case "${1:?phase}" in
  A)  # baseline (S2 row) + rung (a) effort off/low/high/xhigh (low row = S1 candidate)
    say P01 baseline; ARM_ID=qwen4-35b-a3b-iq4xs-t06 NEEDLE=1 "$P" qwen4 base_212992
    say P02 effort off;  EFFORT=off   EFFORT_RUN=1 "$P" qwen4 effort_off
    say P03 effort low;  ARM_ID=qwen4-35b-a3b-iq4xs-low EFFORT=low EFFORT_RUN=1 NEEDLE=1 \
                         "$P" qwen4 effort_low_212992
    say P04 effort high; EFFORT=high  EFFORT_RUN=1 "$P" qwen4 effort_high
    say P05 effort xhigh; EFFORT=xhigh EFFORT_RUN=1 "$P" qwen4 effort_xhigh
    ;;
  A2) # rung (a) off, re-run: reasoning_effort=off alone fails template init (P02), so pair it
      # with enable_thinking=false, the template's only accepted "off" combination
    say P02b effort off; EFFORT=off TKW='{"enable_thinking":false,"reasoning_effort":"off"}' \
                         EFFORT_RUN=1 "$P" qwen4 effort_off_nothink
    ;;
  B)  # rung (b) 262144 q8_0 and -ub 256; rung (c) MTP n=1 vs n=2 at 131072 (q8_0 MTP KV)
    say P06 262144;        CTX=262144 NEEDLE=1 "$P" qwen4 ctx_262144
    say P07 262144 ub256;  CTX=262144 UB=256 NEEDLE=1 "$P" qwen4 ctx_262144_ub256
    say P08 mtp n1;        CTX=131072 NMAX=1 KVD=q8_0 "$P" qwen4 mtp_131072_n1
    say P09 mtp n2;        CTX=131072 NMAX=2 KVD=q8_0 "$P" qwen4 mtp_131072_n2
    ;;
  C)  # rung (d) lazy off vs the P01 lazy-on baseline; rung (e) --ple on IQ4_XS
    say P10 lazy off;      LAZY=off NEEDLE=1 "$P" qwen4 lazy_off_212992
    say P11 ple q8 lazy;   ARM_ID=qwen4-35b-a3b-iq4xs-e8 PLE="$Q8" NEEDLE=1 "$P" qwen4 xs_q8_lazy_212992
    say P12 ple q5 lazy;   PLE="$Q5" NEEDLE=1 "$P" qwen4 xs_q5_lazy_212992
    say P13 ple q5 off;    PLE="$Q5" LAZY=off NEEDLE=1 "$P" qwen4 xs_q5_off_212992
    ;;
  D)  # rung (e) IQ4_NL ctx climb with the picked engram (smoke only; needles on the adopted ctx)
    case "${NL_ENGRAM:?q8|q5}" in q8) PF="$Q8" ;; q5) PF="$Q5" ;; *) exit 2 ;; esac
    for c in ${NL_CTXS:?}; do
      say "P-NL $NL_ENGRAM $c"; CTX=$c PLE="$PF" "$P" qwen4-nl "nl_${NL_ENGRAM}_lazy_$c"
    done
    ;;
  DN)  # needles at the adopted IQ4_NL ctx (S4 row)
    case "${NL_ENGRAM:?q8|q5}" in q8) PF="$Q8"; S=e8 ;; q5) PF="$Q5"; S=e5 ;; *) exit 2 ;; esac
    say "P-NL needles $NL_ENGRAM ${NL_CTX:?}"
    ARM_ID="qwen4-35b-a3b-iq4nl-$S" CTX="$NL_CTX" PLE="$PF" NEEDLE=1 \
      "$P" qwen4-nl "nl_${NL_ENGRAM}_lazy_${NL_CTX}_needles"
    ;;
  *) echo "unknown phase" >&2; exit 2 ;;
esac
say "phase $1 done"
