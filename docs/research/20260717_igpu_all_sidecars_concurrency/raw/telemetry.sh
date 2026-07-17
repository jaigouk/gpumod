#!/usr/bin/env bash
# One-line telemetry snapshot for the iGPU concurrency spike (gpumod-vkcc).
# Columns: ts,igpu_vram_mib,igpu_gtt_mib,igpu_busy_pct,dgpu4090_mib,dgpu4090_util_pct,mem_avail_mib
# The iGPU (Radeon 780M) is amdgpu card1; the 4090 is read via nvidia-smi.
set -euo pipefail
AMD=/sys/class/drm/card1/device
vram=$(( $(cat "$AMD/mem_info_vram_used") / 1048576 ))
gtt=$(( $(cat "$AMD/mem_info_gtt_used") / 1048576 ))
busy=$(cat "$AMD/gpu_busy_percent")
read -r dgpu util < <(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',' | head -1)
memavail=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1024 ))
echo "$(date +%s),${vram},${gtt},${busy},${dgpu},${util},${memavail}"
