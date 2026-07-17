#!/usr/bin/env bash
# 1 Hz telemetry sampler for the iGPU concurrency spike (gpumod-vkcc).
# Writes a CSV trace so each benchmark phase can be sliced by its epoch window
# and the 4090 MiB range checked (proving a ~0 MiB sidecar delta).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/gpu_trace.csv}"
echo "ts,igpu_vram_mib,igpu_gtt_mib,igpu_busy_pct,dgpu4090_mib,dgpu4090_util_pct,mem_avail_mib" > "$OUT"
while true; do
  bash "$HERE/telemetry.sh" >> "$OUT"
  sleep 1
done
