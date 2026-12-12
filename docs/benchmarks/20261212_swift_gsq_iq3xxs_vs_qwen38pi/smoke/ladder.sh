#!/usr/bin/env bash
# gpumod-n34r Swift GSQ-RCO IQ3_XXS smoke driver (copied from the gpumod-95i6 ladder and
# retargeted). Runs one phase of probe.sh calls. Run inside tmux session `bench`, with a
# separate `monitor` session (journalctl -k -f | grep --line-buffered Xid). probe.sh waits
# 60 s after each stop.
#
# PLE is passed explicitly to every probe call so the row records the real --ple path.
# The Swift arm reuses the ISTA Q8_0 n-gram table byte-for-byte (no copy, no symlink).
#
# Phases (AD_CTX defaults to 524288; Edge case 1 sets AD_CTX=458752 for all three D rows):
#   0   Swift r0 load at AD_CTX, no ADOPTED. Check: offloaded 42/42 layers, the appended
#       extra GGUF shard ...ngram-Q8_0 line, 0 cudaMalloc failed, vram_free_mb >= 1000.
#   D1  S-h  swift, template default high      ARM_ID=swift-qwen4-35b-gsq-iq3xxs
#   D2  S-x  swift, EFFORT=xhigh, + RECALL=1   ARM_ID=swift-qwen4-35b-gsq-iq3xxs-xhigh
#   D3  K    gsq,   EFFORT=xhigh, + RECALL=1   ARM_ID=${K_ID:-qwen4-35b-gsq-iq3xxs-xhigh}
#       Every D phase: ADOPTED=1 NEEDLE=1 EFFORT_RUN=1 LONGGEN=1 (one adopted row per arm).
#   M   probe A (descriptive): MTP at 262144, n0 vs n1 (KVD=q8_0), EFFORT=xhigh, smoke
#       only, for S-x (swift) and K (gsq). A load_fail / guard row is a valid result.
#
# Usage: [AD_CTX=.. AD_NMAX=.. K_ID=..] ladder.sh 0|D1|D2|D3|M
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$HERE/probe.sh"
M="$HOME/bin/models/Qwen4-35B-A3B/GSQ-RCO"
NGRAM="$M/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
AD_CTX="${AD_CTX:-524288}"
K_ID="${K_ID:-qwen4-35b-gsq-iq3xxs-xhigh}"
say() { echo "=== $(date '+%F %T') $*"; }
AD_NMAX="${AD_NMAX:-0}"
# Adopted block: AD_NMAX=1 adds MTP n1 with q8_0 draft KV (operator 2026-12-12, after probe M).
D() { if [ "$AD_NMAX" != 0 ]; then export NMAX="$AD_NMAX" KVD=q8_0; fi
      ADOPTED=1 NEEDLE=1 EFFORT_RUN=1 LONGGEN=1 CTX="$AD_CTX" PLE="$NGRAM" "$@"; }
TAGX=""; [ "$AD_NMAX" != 0 ] && TAGX="mtp${AD_NMAX}_"

PH="${1:?phase}"
# Operator decision 2026-12-12 (mid-smoke): run probe M right after D1 so the adopted ctx
# (458752 no-MTP vs 262144 + MTP n1) is chosen from measured numbers. While the sentinel
# .order_m_first exists, the in-flight run_smoke.sh call for D2 runs M, and D3/M are no-ops.
if [ -f "$HERE/.order_m_first" ]; then
  case "$PH" in D2) PH=M ;; D3|M) say "phase $PH skipped (.order_m_first)"; exit 0 ;; esac
fi
case "$PH" in
  0)  say "P0 swift r0 load $AD_CTX"; CTX="$AD_CTX" PLE="$NGRAM" SMOKE=1 "$P" swift "r0_load_${AD_CTX}" ;;
  D1) say "D1 S-h $AD_CTX"; ARM_ID=swift-qwen4-35b-gsq-iq3xxs \
        D "$P" swift "adopt_${TAGX}${AD_CTX}" ;;
  D2) say "D2 S-x $AD_CTX"; ARM_ID=swift-qwen4-35b-gsq-iq3xxs-xhigh EFFORT=xhigh RECALL=1 \
        D "$P" swift "adopt_xhigh_${TAGX}${AD_CTX}" ;;
  D3) say "D3 K $AD_CTX"; ARM_ID="$K_ID" EFFORT=xhigh RECALL=1 \
        D "$P" gsq "adopt_xhigh_${TAGX}${AD_CTX}" ;;
  M)  for spec in "swift swift-qwen4-35b-gsq-iq3xxs-xhigh" "gsq $K_ID"; do
        read -r arm id <<<"$spec"
        say "M $arm mtp n0"; ARM_ID=$id CTX=262144 NMAX=0 EFFORT=xhigh PLE="$NGRAM" \
          "$P" "$arm" mtp_262144_n0
        say "M $arm mtp n1"; ARM_ID=$id CTX=262144 NMAX=1 KVD=q8_0 EFFORT=xhigh PLE="$NGRAM" \
          "$P" "$arm" mtp_262144_n1
      done ;;
  *) echo "unknown phase" >&2; exit 2 ;;
esac
say "phase $PH done"
