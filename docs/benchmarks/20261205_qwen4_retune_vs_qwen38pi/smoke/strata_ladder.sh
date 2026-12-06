#!/usr/bin/env bash
# gpumod-bqt2.2 Strata ladder driver (run inside tmux `bench`; strata_probe.sh waits 60 s after
# each stop). Balanced, --kv int8, effort high, loop off unless a phase says otherwise.
#
#   sweep   ctx 196608 -> 131072 -> 98304 -> 65536 at the engine's default VRAM reserve,
#           load-only (SMOKE=0): records VRAM free and pinned_experts_gib per ctx
#   rung    one probe from env (CTX, MTP, LOOP, EFFORT, RESERVE, ARM_ID, NEEDLE, EFFORT_RUN,
#           SMOKE) with label $2
#
# Usage: strata_ladder.sh sweep | strata_ladder.sh rung <label>
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
P="$HERE/strata_probe.sh"
say() { echo "=== $(date '+%F %T') $*"; }
case "${1:?phase}" in
  sweep)
    for c in ${SWEEP_CTXS:-196608 131072 98304 65536}; do
      say "sweep $c"; CTX=$c SMOKE=0 "$P" "strata_bal_${c}_sweep${PAR:+_p$PAR}${RESERVE:+_r$RESERVE}"
    done ;;
  rung)
    say "rung ${2:?label}"; "$P" "$2" ;;
  *) echo "unknown phase" >&2; exit 2 ;;
esac
say "phase $1 done"
