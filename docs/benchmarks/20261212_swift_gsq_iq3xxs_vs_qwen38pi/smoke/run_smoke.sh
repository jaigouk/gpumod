#!/usr/bin/env bash
# gpumod-n34r smoke session (throwaway): isolate the card the way
# 20261210/screen/run_screen.sh:152-179 and :301-325 do, run ladder.sh phases
# 0 -> (headroom check, Edge case 1) -> D1 D2 D3 -> M, then restore prod.
# Run inside `tmux new -s bench`; keep a separate `tmux new -s monitor` with
# `journalctl -k -f | grep --line-buffered Xid`.
#
# Edge case 1: if the phase-0 row shows vram_free_mb < 1000 at 524288 the script STOPS
# (and restores prod) before any adopted row exists, so presets/tests/gates can be re-pinned
# to 458752 first. Re-run with AD_CTX=458752 K_ID=qwen4-35b-gsq-iq3xxs-xhigh-458k SKIP0=1.
#
# Usage: bash run_smoke.sh 2>&1 | tee -a <RAW>/run_smoke.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$(git -C "$HERE" rev-parse --show-toplevel)" || exit 1
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR
PROD=qwen38-27b-pi-q4xl-mtp; PROD_PORT=7121; PROD_MODE=code
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
DROPIN_DIR="$XDG_RUNTIME_DIR/systemd/user/$PROD.service.d"; DROPIN="$DROPIN_DIR/99-bench-block.conf"
AD_CTX="${AD_CTX:-524288}"; export AD_CTX K_ID="${K_ID:-qwen4-35b-gsq-iq3xxs-xhigh}"
PHASES="${PHASES:-D1 D2 D3 M}"
say() { echo "=== $(date '+%F %T') $*"; }
BLOCKED=0
restore() {
  if [ "$BLOCKED" = 1 ]; then
    rm -f "$DROPIN"; rmdir --ignore-fail-on-non-empty "$DROPIN_DIR" 2>/dev/null
    systemctl --user daemon-reload; BLOCKED=0; say "UNBLOCK done"
  fi
  say "RESTORE mode switch $PROD_MODE"
  uv run gpumod mode switch "$PROD_MODE" || say "RESTORE mode switch exit $?"
  for _ in $(seq 1 120); do
    curl -fsS "http://127.0.0.1:$PROD_PORT/health" >/dev/null 2>&1 && { say "RESTORE $PROD :$PROD_PORT healthy"; return 0; }
    sleep 5
  done
  say "RESTORE FAIL: $PROD :$PROD_PORT not healthy"
}
die() { say "ABORT $*"; exit 1; }
trap restore EXIT

say "SMOKE_BEGIN ad_ctx=$AD_CTX k_id=$K_ID phases='${SKIP0:+(skip 0) }$PHASES' driver=$(head -1 /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1) nvidia_rs_mods=$(lsmod | grep -c nvidia_rs) xid_lines=$(journalctl -k -b --no-pager -q | grep -c Xid)"

# block prod before blanking, then verify the manual start is refused
printf '[Unit]\nRefuseManualStart=yes\n' | install -D -m 0644 /dev/stdin "$DROPIN" || die "block install"
BLOCKED=1; systemctl --user daemon-reload
[ "$(systemctl --user show -p RefuseManualStart --value "$PROD.service")" = yes ] || die "block not effective"

uv run gpumod mode switch blank || die "mode switch blank failed"
sleep 15
if systemctl --user start "$PROD.service" 2>/tmp/refuse.$$; then
  systemctl --user stop "$PROD.service"; die "prod start NOT refused"
fi
grep -qi refuse /tmp/refuse.$$ || die "refused-start check inconclusive: $(head -1 /tmp/refuse.$$)"; rm -f /tmp/refuse.$$
say "BLOCK OK (manual start refused)"
for sc in "${SIDECARS[@]}"; do
  st="$(systemctl --user is-active "$sc" 2>/dev/null)"; say "SIDECAR $sc=$st"
  case "$st" in inactive|failed) ;; *) die "sidecar $sc is $st" ;; esac
done
pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' ' | tr '\n' ' ')"
[ -z "${pids// /}" ] || die "compute apps still on the GPU: $pids"
[ -e "$EGPU_MARKER" ] && die "$EGPU_MARKER present"
"$INTEGRITY" 32 10 > /tmp/integrity.$$ 2>&1; rc=$?
say "EGPU_INTEGRITY rc=$rc $(grep -E 'passes corrupted|VERDICT' /tmp/integrity.$$ | tr -s ' ' | tr '\n' ' ')"
[ "$rc" = 0 ] && grep -q 'VERDICT: PASS' /tmp/integrity.$$ && grep -qE ' 0 bad bytes' /tmp/integrity.$$ \
  || die "eGPU integrity FAILED"
rm -f /tmp/integrity.$$
ma=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); say "MemAvailable=$ma MiB"
[ "$ma" -ge 2048 ] || die "MemAvailable < 2 GiB"

if [ -z "${SKIP0:-}" ]; then
  bash "$HERE/ladder.sh" 0
  row=$(tail -1 "$HERE/probes.jsonl")
  say "P0 row: $(jq -c '{status,ctx,vram_peak_mb,vram_free_mb,offloaded,oom_lines,ple_load_lines}' <<<"$row")"
  jq -e '.status=="ok" and .oom_lines==0 and .ple_load_lines==1 and (.offloaded|test("offloaded 42/42"))' <<<"$row" >/dev/null \
    || die "phase 0 load check failed"
  free=$(jq '.vram_free_mb' <<<"$row")
  [ "$free" -ge 1000 ] || die "EDGE CASE 1: vram_free_mb=$free < 1000 at $AD_CTX; re-pin to 458752 before any adopted row"
fi
for ph in $PHASES; do
  x0=$(journalctl -k -b --no-pager -q | grep -c Xid)
  bash "$HERE/ladder.sh" "$ph"
  x1=$(journalctl -k -b --no-pager -q | grep -c Xid)
  say "phase $ph xid_delta=$((x1 - x0)) last row: $(tail -1 "$HERE/probes.jsonl" | jq -c '{label,arm_id,status,ctx,vram_peak_mb,vram_free_mb}')"
  [ "$x1" = "$x0" ] || die "Xid during phase $ph (Edge case 4: comment on gpumod-fibk)"
done
say "SMOKE_END"
