#!/usr/bin/env bash
# Post-wave standing-state checks (gpumod-erxi/6w04 close state, 2026-12-11).
# Sources the repo venv (survives fresh shells), prints expected vs actual per
# check, exits nonzero on any mismatch. Machine-local expectations are fine to
# commit: offsets numbers and ports are config, not PII.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1

# venv: fresh shells lose activation — re-source if present
[ -f .venv/bin/activate ] && . .venv/bin/activate

fail=0
check() {  # $1=name $2=expected $3=actual
  if [ "$2" = "$3" ]; then
    printf 'PASS %-22s %s\n' "$1" "$3"
  else
    printf 'FAIL %-22s expected [%s] got [%s]\n' "$1" "$2" "$3"
    fail=1
  fi
}

# 1. venv is the repo's and is the expected Python
py="$(command -v python)"
case "$py" in */gpumod/.venv/bin/python) venv=repo ;; *) venv=other ;; esac
check "venv-python" repo "$venv"
check "python-version" 3.14.4 "$(python --version 2>&1 | awk '{print $2}')"

# 2. gpumod CLI importable from the venv
check "gpumod-cli" 0 "$(uv run gpumod status >/dev/null 2>&1; echo $?)"

# 3. durable clock offsets (gpumod-6w04: gpc=180/mem=1500 from nvdriver.conf)
reg=/proc/driver/nvidia/gpus/0000:01:00.0/registry
check "offset-gpc" 180 "$(grep -oP '(?<=^GpcClkOffsetMhz=)\d+' "$reg")"
check "offset-mem" 1500 "$(grep -oP '(?<=^MemClkOffsetMhz=)\d+' "$reg")"

# 4. no boot-race marker (gpumod-phxs: cleared means the file is absent)
check "egpu-marker" absent "$([ -e /run/egpu-link-unsafe ] && echo present || echo absent)"

# 5. prod :7121 healthy
check "prod-health" '{"status":"ok"}' "$(curl -sf -m 5 http://127.0.0.1:7121/health || echo down)"

# 6. tracker + git synced (bd export committed & pushed)
check "git-dirty" 0 "$(git status --porcelain | grep -cv '^$' || true)"
check "git-synced" 0 "$(git rev-list --count origin/main..HEAD 2>/dev/null || echo NA)"

exit $fail
