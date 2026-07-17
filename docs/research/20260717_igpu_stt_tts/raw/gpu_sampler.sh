#!/usr/bin/env bash
LOG="$1"
echo "ts,igpu_busy_pct,nv4090_used_mib" > "$LOG"
while true; do
  b=$(cat /sys/class/drm/card1/device/gpu_busy_percent 2>/dev/null)
  n=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)
  echo "$(date +%s),$b,$n" >> "$LOG"
  sleep 1
done
