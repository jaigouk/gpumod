#!/usr/bin/env bash
# gpumod-9gci smoke: verify the Muse-Glimmer-1.5-30B UD-Q4_K_XL arms actually serve
# on llama.cpp v1.1.1 BEFORE the screen, and turn the presets' provisional numbers
# into measured ones. Runs on the blank card (own isolation prelude, same block
# pattern as ../run_screen.sh).
#
# Per arm (mg15-q4xl-xhigh :7143, mg15-q4xl-low :7146 — same weights, effort kwarg
# differs; smoke runs BOTH because the chat template must accept each kwarg):
#   1. start via gpumod service start, /health, journal template check
#      (chat template init error or unknown-kwarg refusal = no-go, PREREG branch 3)
#   2. one chat completion; effort sanity: xhigh should produce reasoning tokens
#   3. needle at depth 0.1 / 0.5 / 0.9 @ served ctx (needle.py, the 20261205 probe)
#   4. VRAM peak sampled during the needles (idle + peak into vram_peak_smoke.tsv)
#   5. KV size from the journal ("KV self size") -> kv_cache_per_1k measured
# After both arms: print the measured numbers for the preset fixup (the fixup
# itself is a committed edit + preset sync + template install, done after this
# script exits and BEFORE the screen; the driver chains them).
#
# USAGE:
#   DRY_RUN=1 bash .../smoke/run_smoke.sh
#   ACK_ROUTER_OFF=1 bash .../smoke/run_smoke.sh 2>&1 | tee -a .../smoke/smoke.log
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1

DRY_RUN="${DRY_RUN:-0}"
HEALTH_TRIES="${HEALTH_TRIES:-120}"
BENCH=docs/benchmarks/20261219_muse_glimmer15_vs_qwen38pi
OUT="$BENCH/smoke"
SP="$(mktemp -d)"
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

PROD=swift-qwen4-35b-gsq-iq3xxs-xhigh-code
PROD_PORT=7145
PROD_MODE=code
PI=qwen38-27b-pi-q4xl-mtp
SIDECARS=(gguf-embedding-code-igpu bge-reranker-v2-m3)
INTEGRITY="${EGPU_INTEGRITY:-/usr/local/sbin/egpu-link-integrity.sh}"
EGPU_MARKER=/run/egpu-link-unsafe
LLAMA_SWAP=gpumod-llama-swap
BLOCKED_UNITS=("$LLAMA_SWAP" "$PROD" "$PI")
CTX=131072

if [ "$DRY_RUN" = "1" ]; then ISO="$SP/isolation.log"; else mkdir -p "$OUT"; ISO="$OUT/isolation_smoke.log"; fi

ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
run() { if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi; "$@"; }
quiet() { local log="$SP/$1.log"; shift
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  "$@" >> "$log" 2>&1 || { local rc=$?; echo "!! FAIL rc=$rc: $* (see $log)"; return "$rc"; }; }
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
main_pid() { systemctl --user show -p MainPID --value "$1.service" 2>/dev/null; }
is_descendant() { local p="$1"
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do [ "$p" = "$2" ] && return 0
    p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"; done; return 1; }

BLOCK_ACTIVE=0; WD_PID=""; CURRENT_SVC=""; LLAMA_SWAP_WAS_ACTIVE=0; CLEANED=0
dropin_dir() { echo "$XDG_RUNTIME_DIR/systemd/user/$1.service.d"; }
block_units() {
  printf '[Unit]\nRefuseManualStart=yes\n' > "$SP/99-bench-block.conf"; BLOCK_ACTIVE=1
  for u in "${BLOCKED_UNITS[@]}"; do
    run install -D -m 0644 "$SP/99-bench-block.conf" "$(dropin_dir "$u")/99-bench-block.conf" || die "BLOCK install failed for $u"
  done
  run systemctl --user daemon-reload
  [ "$DRY_RUN" = "1" ] && return 0
  for u in "${BLOCKED_UNITS[@]}"; do
    [ "$(systemctl --user show -p RefuseManualStart --value "$u.service")" = "yes" ] || die "BLOCK not effective on $u"
  done
  iso "BLOCK installed (RefuseManualStart=yes on ${BLOCKED_UNITS[*]})"
}
unblock_units() {
  [ "$BLOCK_ACTIVE" = "1" ] || return 0
  for u in "${BLOCKED_UNITS[@]}"; do
    run rm -f "$(dropin_dir "$u")/99-bench-block.conf"; run rmdir --ignore-fail-on-non-empty "$(dropin_dir "$u")"
  done
  run systemctl --user daemon-reload
  BLOCK_ACTIVE=0; iso "UNBLOCK removed the drop-ins on ${BLOCKED_UNITS[*]}"
}
stop_llama_swap() {
  systemctl --user is-active -q "$LLAMA_SWAP.service" && LLAMA_SWAP_WAS_ACTIVE=1
  run systemctl --user stop "$LLAMA_SWAP.service"
  iso "LLAMA_SWAP stopped (was_active=$LLAMA_SWAP_WAS_ACTIVE)"
}
watchdog() { local key="$1" svc="$2" peak=0 seen=" " used main pid
  while :; do
    used="$(gpu_used_mib)"
    if [ -n "$used" ] && [ "$used" -gt "$peak" ] 2>/dev/null; then peak="$used"; echo "$peak" > "$SP/peak_$key"; fi
    main="$(main_pid "$svc")"
    [ -n "$main" ] && [ "$main" != "0" ] || { iso "WATCHDOG $key MainPID=0"; sleep "$WATCH_INTERVAL"; continue; }
    for pid in $(compute_pids); do
      is_descendant "$pid" "$main" && continue
      case "$seen" in *" $pid "*) continue ;; esac
      seen="$seen$pid "; touch "$SP/contam_$key"
      iso "CONTAMINATION $key foreign_pid=$pid"
    done
    sleep 5
  done
}
cleanup() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null
  [ -n "$CURRENT_SVC" ] && quiet "stop_$CURRENT_SVC" uv run gpumod service stop "$CURRENT_SVC"
  unblock_units
  if [ "$DRY_RUN" != "1" ]; then
    echo "### restore: mode switch $PROD_MODE $(ts)"
    run uv run gpumod mode switch "$PROD_MODE" > "$SP/restore.log" 2>&1
    [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ] && run systemctl --user start "$LLAMA_SWAP.service"
    for _ in $(seq 1 60); do curl -sf "http://127.0.0.1:$PROD_PORT/health" >/dev/null && break; sleep 5; done
    iso "RESTORE $PROD /health=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PROD_PORT/health")"
  fi
  iso "RUN_END contamination_lines=$(grep -c CONTAMINATION "$ISO")"
  rm -rf "$SP"
}
trap cleanup EXIT
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig"; done

probe_arm() {  # $1=arm key  $2=service  $3=port  $4=effort
  local key="$1" svc="$2" port="$3" effort="$4"
  pids="$(compute_pids | tr '\n' ' ')"
  if [ -n "${pids// /}" ] && [ "$DRY_RUN" != "1" ]; then iso "CONTAMINATION $key pre-start compute_pids=[$pids]"; return 1; fi
  iso "SMOKE_BEGIN $key effort=$effort port=$port MemAvailable=$(awk '/^MemAvailable:/{printf "%d",$2/1024}' /proc/meminfo) MiB"
  CURRENT_SVC="$svc"
  quiet "start_$svc" uv run gpumod service start "$svc" \
    || { iso "SMOKE_START_FAIL $key"; CURRENT_SVC=""; sleep 30; return 1; }
  if [ "$DRY_RUN" != "1" ]; then
    for _ in $(seq 1 "$HEALTH_TRIES"); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 5; done
    curl -sf "http://127.0.0.1:$port/health" >/dev/null || { iso "SMOKE_HEALTH_TIMEOUT $key"; quiet "stop_$svc" uv run gpumod service stop "$svc"; CURRENT_SVC=""; sleep 30; return 1; }
  else
    echo "DRY-RUN: poll http://127.0.0.1:$port/health (${HEALTH_TRIES} x 5 s)"
  fi
  # (1) template / kwarg check: FAILURE lines only (v1.1.1 logs a benign
  # "chat template supports preserving reasoning" INFO line — never match it;
  # invalid chat-template kwargs refuse at init in v1.1.1, so a failed start is
  # itself the failure signal, and the chat probe below exercises the template).
  if [ "$DRY_RUN" != "1" ]; then
    if journalctl --user -u "$svc.service" --since "$(ts)" --no-pager -o cat 2>/dev/null \
       | grep -qiE '(failed|invalid|unknown|refused|error).*(template|kwarg)|(template|kwarg).*(failed|invalid|unknown|refused)'; then
      journalctl --user -u "$svc.service" --since "$(ts)" --no-pager -o cat 2>/dev/null \
        | grep -iE 'template|kwarg' | grep -viE 'preserving reasoning' | head -5 >> "$OUT/template_$key.err"
      iso "SMOKE_TEMPLATE_FAIL $key (see smoke/template_$key.err)"; quiet "stop_$svc" uv run gpumod service stop "$svc"; CURRENT_SVC=""; sleep 30; return 1
    fi
    iso "TEMPLATE_OK $key"
  fi
  # (2) effort sanity: one chat completion; xhigh should think (reasoning tokens > 0).
  if [ "$DRY_RUN" != "1" ]; then
    curl -fsS -m 900 "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"What is 17*23? Think briefly."}],"max_tokens":2048}' \
      > "$SP/chat_$key.json" || { iso "SMOKE_CHAT_FAIL $key"; quiet "stop_$svc" uv run gpumod service stop "$svc"; CURRENT_SVC=""; sleep 30; return 1; }
    uv run python -I - "$SP/chat_$key.json" "$key" "$effort" <<'PYEOF' >> "$OUT/probes.jsonl" || { iso "SMOKE_EFFORT_FAIL $key"; quiet "stop_$svc" uv run gpumod service stop "$svc"; CURRENT_SVC=""; return 1; }
import json, sys
d = json.load(open(sys.argv[1])); u = d["usage"]
reasoning = u.get("completion_tokens_details", {}).get("reasoning_tokens", 0) or 0
row = {"probe": f"chat_{sys.argv[3]}", "arm": sys.argv[2], "prompt_tokens": u["prompt_tokens"],
       "completion_tokens": u["completion_tokens"], "reasoning_tokens": reasoning,
       "content_head": d["choices"][0]["message"].get("content", "")[:80]}
print(json.dumps(row))
PYEOF
    iso "CHAT_OK $key"
  fi
  # (1b) start is up and the chat probe passed: the template + effort kwarg are live.
  # VRAM peak sampler in background for the needles.
  if [ "$DRY_RUN" != "1" ]; then
    ( local_peak=0
      while [ ! -f "$SP/stop_peak_$key" ]; do
        u="$(gpu_used_mib)"; [ -n "$u" ] && [ "$u" -gt "$local_peak" ] 2>/dev/null && local_peak="$u"
        sleep 2
      done
      echo "$local_peak" > "$SP/peak_$key" ) & PEAK_PID=$!
    for depth in 0.1 0.5 0.9; do
      uv run python -I "$OUT/needle.py" "$port" "$CTX" --depth "$depth" >> "$OUT/needles_$key.jsonl" \
        || { iso "SMOKE_NEEDLE_FAIL $key depth=$depth"; }
    done
    touch "$SP/stop_peak_$key"; wait $PEAK_PID 2>/dev/null
    idle="$(gpu_used_mib)"; peak="$(cat "$SP/peak_$key" 2>/dev/null || echo NA)"
    kv="$(journalctl --user -u "$svc.service" --no-pager -o cat 2>/dev/null | grep -oE 'KV self size[^=]*= *[0-9.]+' | tail -1)"
    iso "SMOKE_PEAK $key idle=${idle} peak=${peak} ${kv}"
    [ "$DRY_RUN" != "1" ] && printf '%s\t%s\t%s\t%s\n' "$(ts)" "$key" "$idle" "$peak" >> "$OUT/vram_peak_smoke.tsv"
  fi
  # (3) needles found check for the record.
  if [ "$DRY_RUN" != "1" ]; then
    found=$(grep -c '"found": true' "$OUT/needles_$key.jsonl" 2>/dev/null || echo 0)
    iso "NEEDLES $key found=$found/3 at ctx=$CTX"
  fi
  quiet "stop_$svc" uv run gpumod service stop "$svc"
  CURRENT_SVC=""
  iso "SMOKE_END $key"
  [ "$DRY_RUN" = "1" ] || sleep 30
}

# ---------------------------------------------------------------------------- prelude
echo "### gpumod-9gci smoke $(ts)  DRY_RUN=$DRY_RUN"
iso "RUN_BEGIN dry_run=$DRY_RUN arms=mg15-q4xl-xhigh,mg15-q4xl-low ctx=$CTX"
if [ "${ACK_ROUTER_OFF:-0}" != "1" ] && [ "$DRY_RUN" != "1" ]; then
  die "set ACK_ROUTER_OFF=1 after the LAN apps and daily GPU agents are stopped"
fi
block_units
stop_llama_swap
quiet mode_blank uv run gpumod mode switch blank || die "mode switch blank failed"
[ "$DRY_RUN" = "1" ] || sleep 15
for sc in "${SIDECARS[@]}"; do
  st="$(systemctl --user is-active "$sc" 2>/dev/null)"; iso "SIDECAR $sc=$st"
  case "$st" in inactive|failed) ;; *) [ "$DRY_RUN" = "1" ] || die "sidecar $sc is '$st'" ;; esac
done
pids="$(compute_pids | tr '\n' ' ')"
iso "GPU after blank: compute_pids=[${pids}] memory.used=$(gpu_used_mib) MiB"
[ -z "${pids// /}" ] || [ "$DRY_RUN" = "1" ] || die "compute apps still on the GPU: $pids"
[ -e "$EGPU_MARKER" ] && die "$EGPU_MARKER present"
if [ "$DRY_RUN" = "1" ]; then run "$INTEGRITY" 32 10
else
  "$INTEGRITY" 32 10 > "$SP/integrity.log" 2>&1; rc=$?
  iso "EGPU_INTEGRITY rc=$rc $(grep -E 'passes corrupted|VERDICT' "$SP/integrity.log" | tr -s ' ' | tr '\n' ' ')"
  [ "$rc" = "0" ] && grep -q 'VERDICT: PASS' "$SP/integrity.log" || die "link integrity FAILED"
fi

# model file check (size + sha256 into hashes.md, the 20261205 hashes.md pattern)
if [ "$DRY_RUN" != "1" ]; then
  f="$HOME/bin/models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
  if [ -s "$f" ]; then
    { echo "# gpumod-9gci model hashes $(ts)"; echo "sha256: $(sha256sum "$f" | cut -d' ' -f1)  $f"; echo "bytes: $(stat -c%s "$f")"; } > "$OUT/hashes.md"
    iso "MODEL_FILE $(stat -c%s "$f") bytes"
  else
    die "model file missing or empty: $f (download incomplete?)"
  fi
fi

probe_arm mg15-q4xl-xhigh mg15-q4xl-xhigh 7143 xhigh
probe_arm mg15-q4xl-low mg15-q4xl-low 7146 low
echo "### DONE $(ts)"
iso "RUN_END smoke complete"
