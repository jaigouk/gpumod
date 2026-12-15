# shellcheck shell=bash
# lib_probe.sh — measurement helpers for the DeepSeek-V4.1-Flash spike (gpumod-jzmv).
# Sourced functions only, per the probe gate's termination rule (the shell-terminating
# word is absent from this file): every function returns non-zero on failure and the
# caller decides to fail().
# Guard thresholds are pre-registered: MemAvailable < 2048 MiB; VRAM free < 500 MiB
# for ~30 s; OOM/Xid kernel lines since start (checked by the probe via
# guard_kernel_reason).

memavail_mib() { awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo; }

memtotal_mib() { awk '/^MemTotal:/ {print int($2 / 1024)}' /proc/meminfo; }

swap_used_mib() {
  awk '/^SwapTotal:/ {st = $2} /^SwapFree:/ {sf = $2} END {print int((st - sf) / 1024)}' \
    /proc/meminfo
}

vram_query() {
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | head -n 1
}

vram_used_mib() { vram_query | awk -F', ' '{print $1}'; }

vram_free_mib() { vram_query | awk -F', ' '{print $2 - $1}'; }

# Whole-disk nvme lines only (no partitions), sectors read since boot. Whole-disk
# names are nvme<id>n<part> (nvme0n1), so the old ^nvme[0-9]+$ regex never matched
# and produced 0.0 (the P1/P1b ssd_read_mbps meter artifact).
nvme_read_sectors() { awk '$3 ~ /^nvme[0-9]+n[0-9]+$/ {s += $6} END {print s + 0}' /proc/diskstats; } # $6 = sectors READ ($10 is sectors written)

# $1 = /proc/pressure/<io|memory|cpu>; prints the "full avg10" value.
psi_full_avg10() {
  awk '{for (i = 1; i < NF; i++) if ($i == "full") {print $(i + 2); break}}' "$1" 2>/dev/null
}

# $1 = deadline seconds; returns 0 once GET /health answers HTTP 200.
health_wait() {
  local deadline=$(( $(date +%s) + $1 ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    # fail fast if the server process died during load instead of waiting out the cap
    if [ -n "${SERVER_PID:-}" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      return 2
    fi
    local code
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${SPIKE_PORT}/health")
    [ "$code" = "200" ] && return 0
    sleep 5
  done
  return 1
}

# $1 = request body json file; response body on stdout, curl's rc is the rc.
post_completion() {
  curl -s -X POST "http://127.0.0.1:${SPIKE_PORT}/completion" \
    -H 'Content-Type: application/json' --data @"$1"
}

# $1 = tokenize text file; prints the token count, returns the curl rc.
tokenize_count() {
  local body
  body=$(python3 -I -c 'import json,sys; print(json.dumps({"content": open(sys.argv[1]).read()}))' "$1")
  curl -s -X POST "http://127.0.0.1:${SPIKE_PORT}/tokenize" \
    -H 'Content-Type: application/json' --data "$body" \
    | python3 -I -c 'import json,sys; print(len(json.load(sys.stdin)["tokens"]))'
}

sampler_loop() {
  # $1 tsv path, $2 pid to watch, $3 guard file. One row per 5 s until the pid dies.
  # Writes a guard reason line to the guard file when a threshold trips
  # (vram needs ~6 consecutive low samples = ~30 s).
  local tsv=$1 pid=$2 guard=$3
  local bad=0
  printf 'ts\tmemavail_mib\tvram_used_mib\tvram_free_mib\tpsi_io_full\tpsi_mem_full\tswap_used_mib\n' \
    > "$tsv"
  while kill -0 "$pid" 2>/dev/null; do
    local mem vused vfree pio pmem
    mem=$(memavail_mib)
    vused=$(vram_used_mib)
    vfree=$(vram_free_mib)
    pio=$(psi_full_avg10 /proc/pressure/io)
    pmem=$(psi_full_avg10 /proc/pressure/memory)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$(date +%s)" "${mem:-0}" "${vused:-0}" "${vfree:-0}" "${pio:-0}" "${pmem:-0}" \
      "$(swap_used_mib)" >> "$tsv"
    if [ "${mem:-0}" -lt 2048 ]; then
      echo "memavail ${mem} MiB < 2048" > "$guard"
    fi
    if [ "${vfree:-0}" -lt 500 ]; then bad=$((bad + 1)); else bad=0; fi
    if [ "$bad" -ge 6 ]; then
      echo "vram_free ${vfree} MiB < 500 for ~30 s" > "$guard"
    fi
    sleep 5
  done
}

# $1 = start time in ISO; prints an OOM/Xid reason if the kernel logged one since.
guard_kernel_reason() {
  journalctl -kq --since "$1" 2>/dev/null | grep -m1 -E 'Out of memory|NVRM: Xid'
}
