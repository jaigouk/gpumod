#!/usr/bin/env bash
# window.sh — isolation window for one DeepSeek-V4.1-Flash spike probe (gpumod-jzmv).
# Usage: window.sh p1|p1b ; DRY_RUN=1 runs only the probe --preflight-only and
# touches nothing (no systemd, no GPU, no port).
# Mirrors docs/benchmarks/20261212_hard_suite_pilot/run_window.sh block/restore order:
# preflight + llama-swap-active check -> block_units (RefuseManualStart runtime
# drop-ins) -> stop llama-swap -> mode switch blank -> no compute PID -> integrity
# gate -> probe -> restore (drop-ins out, daemon-reload, mode switch code,
# restart llama-swap, RESTORE OK line in artifacts/isolation.log).
# shellcheck source=lib_probe.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib_probe.sh"
set -u

fail() { echo "FAIL: $*" >&2; exit 1; }
trap cleanup EXIT

BUNDLE_DIR=$(cd "$(dirname "$0")" && pwd) || fail "cannot resolve bundle dir"
ISOLATION_LOG="$BUNDLE_DIR/artifacts/isolation.log"
DRY_RUN=${DRY_RUN:-0}
PROBE_NAME=${1:-}
[ -n "$PROBE_NAME" ] || fail "usage: window.sh p1|p1b"

PROBE_SCRIPT="probe_1_llamacpp.sh"
case "$PROBE_NAME" in
  p1) : ;;
  p1b) export NO_OP_OFFLOAD=1 ;;
  *) fail "unknown probe: $PROBE_NAME (expected p1 or p1b)" ;;
esac
PROBE_PATH="$BUNDLE_DIR/$PROBE_SCRIPT"
[ -f "$PROBE_PATH" ] || fail "probe script not found: $PROBE_PATH"

XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
EGPU_INTEGRITY=${EGPU_INTEGRITY:-"/usr/local/sbin/egpu-link-integrity.sh 32 10"}
read -r -a EGPU_INTEGRITY_CMD <<< "$EGPU_INTEGRITY"
DROPIN_NAME="99-spike-block.conf"
UNITS=(
  "gpumod-llama-swap.service"
  "swift-qwen4-35b-gsq-iq3xxs-xhigh-code.service"
  "qwen38-27b-pi-q4xl-mtp.service"
)

WINDOW_ARMED=0
PROBE_PID=""

cleanup() {
  [ -n "$PROBE_PID" ] && kill "$PROBE_PID" 2>/dev/null
  if [ "$DRY_RUN" != "1" ] && [ "$WINDOW_ARMED" = "1" ]; then
    for unit in "${UNITS[@]}"; do
      rm -f "$XDG_RUNTIME_DIR/systemd/user/${unit}.d/$DROPIN_NAME"
    done
    systemctl --user daemon-reload
    uv run --directory "$BUNDLE_DIR/../.." gpumod mode switch code > /dev/null 2>&1 || true
    systemctl --user start gpumod-llama-swap.service 2>/dev/null || true
    printf '%s RESTORE OK %s\n' "$(date -Is)" "${UNITS[*]}" >> "$ISOLATION_LOG"
  fi
}

# Step 0: probe validation + preconditions, before any isolation action.
"$PROBE_PATH" --preflight-only || fail "probe preflight failed"

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY_RUN preflight OK ${PROBE_NAME}"
  exit 0
fi

# gpumod-llama-swap must be active so the restore path can always restart it.
systemctl --user is-active --quiet gpumod-llama-swap.service \
  || fail "gpumod-llama-swap.service is not active; refusing to start the window"

# Step 1: block_units via runtime RefuseManualStart drop-ins (cleared by reboot,
# which matters for the env_retry path).
for unit in "${UNITS[@]}"; do
  dropin_dir="$XDG_RUNTIME_DIR/systemd/user/${unit}.d"
  mkdir -p "$dropin_dir" || fail "cannot create drop-in dir for $unit"
  printf '[Unit]\nRefuseManualStart=yes\n' > "${dropin_dir}/$DROPIN_NAME" \
    || fail "cannot write drop-in for $unit"
done
systemctl --user daemon-reload || fail "daemon-reload failed"
for unit in "${UNITS[@]}"; do
  state=$(systemctl --user show -p RefuseManualStart --value "$unit")
  [ "$state" = "yes" ] || fail "drop-in not effective for $unit (RefuseManualStart=$state)"
done
WINDOW_ARMED=1

# Step 2-3: stop llama-swap, then blank mode.
systemctl --user stop gpumod-llama-swap.service || fail "cannot stop gpumod-llama-swap.service"
uv run --directory "$BUNDLE_DIR/../.." gpumod mode switch blank || fail "mode switch blank failed"

# Step 4: no compute PID left on the card. systemd reports the unit stopped
# before llama-server finishes tearing down (mmap model exit lag), so poll.
SETTLE_S=90
SETTLE_T0=$(date +%s)
# Only the CUDA llama-server (llama.cpp-v1.1.1, prod + spike engine) counts as a
# dGPU compute PID; the iGPU Vulkan sidecars under /opt/vulkan-llama and
# ~/bin/vulkan-llama keep running through mode blank by design.
until ! pgrep -f '[l]lama.cpp-v1.1.1.*llama-server' > /dev/null 2>&1; do
  if [ $(( $(date +%s) - SETTLE_T0 )) -ge "$SETTLE_S" ]; then
    fail "compute PID still present after ${SETTLE_S}s: $( pgrep -af '[l]lama.cpp-v1.1.1.*llama-server' | sed 's/^[0-9]* //' | cut -c1-80 | tr '\n' ';')"
  fi
  sleep 5
done
echo "compute teardown settled after $(( $(date +%s) - SETTLE_T0 ))s"

# Step 5: eGPU link integrity gate.
GATE_OUT=$("${EGPU_INTEGRITY_CMD[@]}" 2>&1)
if ! printf '%s\n' "$GATE_OUT" | grep -q 'VERDICT: PASS'; then
  # Diagnosable gate output: path-free verdict lines from the gate output.
  printf '%s\n' "$GATE_OUT" | grep -E 'VERDICT|passes|bad bytes|Xid|pass |fail|error' | grep -v '/' >&2
  fail "eGPU link integrity gate did not print VERDICT: PASS"
fi

# Step 6: run the probe.
bash "$PROBE_PATH" &
PROBE_PID=$!
wait "$PROBE_PID"
rc=$?
exit "$rc"
