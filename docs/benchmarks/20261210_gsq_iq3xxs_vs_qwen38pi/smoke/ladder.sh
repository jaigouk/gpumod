#!/usr/bin/env bash
# gpumod-95i6 GSQ-RCO IQ3_XXS smoke ladder driver (copied from the bqt2 ladder and
# retargeted): runs one phase of probe.sh calls in order, one variable at a time from the
# adopted-block sketch (GSQ IQ3_XXS + --ple ngram Q8_0, ctx 262144, q8_0 K/V, --parallel 1,
# no MTP, lazy on, effort = template default high). Run inside tmux session `bench`;
# probe.sh waits 60 s after each stop.
#
# IMPORTANT: PLE is passed explicitly to every probe call so the row records the real
# --ple path (probe.sh only records the env, it does not know arm.sh's default).
#
# Phases:
#   0   rung 0: first load of the preset block (ctx 262144, ngram Q8_0). Verify the load
#       log names the --ple file, offloads 40/40 layers, keeps token embd + n-gram on CPU.
#   A   rung (a): effort low vs high on the GSQ model -> effort.jsonl (G2).
#   B   rung (b): ctx climb; CTXS="262144 327680 ..." NEEDLE=1 at each candidate ctx,
#       until the next step would leave vram_free < 1000 MiB.
#   C   rung (c): MTP n=1,2,3 at CTX=adopted_ctx-65536, KVD=q8_0 (vs the matching no-MTP
#       rung (b) row). Adoption: vram_free >= 1000 AND decode >= +5% AND prefill >= 0.8x.
#   D   adopted rows: exactly one per arm id (A1 default-high, A2 effort low, A3 effort
#       xhigh post-hoc gpumod-us6p), NEEDLE=1 at the adopted ctx; doubles as rung (d) RAM
#       evidence (rss/memavail/majflt on the row).
#
# Usage: ladder.sh 0|A|B|C|D1|D2|D3
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$HERE/probe.sh"
M="$HOME/bin/models/Qwen4-35B-A3B/GSQ-RCO"
NGRAM="$M/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
say() { echo "=== $(date '+%F %T') $*"; }

case "${1:?phase}" in
  0)  say P01 rung0 load; CTX=262144 PLE="$NGRAM" SMOKE=1 "$P" gsq r0_load ;;
  A)  say P02 effort low;  CTX=262144 PLE="$NGRAM" EFFORT=low  EFFORT_RUN=1 "$P" gsq effort_low
      say P03 effort high; CTX=262144 PLE="$NGRAM" EFFORT=high EFFORT_RUN=1 "$P" gsq effort_high ;;
  B)  for c in ${CTXS:?}; do
        say "P-B ctx $c"; CTX=$c PLE="$NGRAM" NEEDLE=1 "$P" gsq "ctx_$c"
      done ;;
  C)  for n in 1 2 3; do
        say "P-C mtp n$n"; CTX="${MTP_CTX:?}" NMAX=$n KVD=q8_0 PLE="$NGRAM" "$P" gsq "mtp_${MTP_CTX}_n$n"
      done ;;
  D1) say "P-D adopted A1 ${AD_CTX:?}"; ARM_ID=qwen4-35b-gsq-iq3xxs CTX=$AD_CTX \
        PLE="$NGRAM" NEEDLE=1 "$P" gsq "adopt_${AD_CTX}" ;;
  D2) say "P-D adopted A2 ${AD_CTX:?}"; ARM_ID=qwen4-35b-gsq-iq3xxs-low CTX=$AD_CTX \
        PLE="$NGRAM" EFFORT=low NEEDLE=1 "$P" gsq "adopt_low_${AD_CTX}" ;;
  D3) say "P-D adopted A3 ${AD_CTX:?}"; ARM_ID=qwen4-35b-gsq-iq3xxs-xhigh CTX=$AD_CTX \
        PLE="$NGRAM" EFFORT=xhigh EFFORT_RUN=1 NEEDLE=1 "$P" gsq "adopt_xhigh_${AD_CTX}" ;;
  *) echo "unknown phase" >&2; exit 2 ;;
esac
say "phase $1 done"
