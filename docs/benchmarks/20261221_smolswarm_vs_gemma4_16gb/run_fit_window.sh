#!/usr/bin/env bash
# gpumod-38l2.1: FIT WINDOW — the ONE operator-declared SmolSwarm-9B arm on the
# 16 GB dGPU desktop host (RTX 4060 Ti, nvdriver), direct llama.cpp launch.
#
# DECLARED ARM (frozen in PREREG.md — no ladder, no fallback: any fit failure =
# KEEP gemma4-12b-qat-mtp-q4-multi2, line closes):
#   SmolSwarm-9B-Q8_0.gguf (9,527,502,048 B, sha256 pinned below), pool -c
#   524288 --parallel 4 -> 131,072 per agent, -ctk q4_0 -ctv q4_0, no -kvu,
#   loopback :7155, alias smolswarm-fit, thinking off.
#
# PASS BARS (frozen in PREREG.md, applied mechanically to fit_table.tsv):
#   VRAM peak <= 15380 MiB (>= 1000 MiB free of 16380) AND whole-arm warm RSS
#   peak <= 10240 MiB AND MemAvailable never < 2 GiB AND boots at the declared
#   shape AND needles 3/3 at depth 0.1/0.5/0.9 at ctx 131072 AND a
#   4-concurrent probe 4x200 AND journal shows n_slots = 4, n_ctx_slot = 131072,
#   kv_unified = 'false'.
#
# MEMORY SAFETY (2026-12-21 host-freeze class — mandatory): the server runs
# inside a systemd user scope (MemoryMax=16G, MemorySwapMax=0, RuntimeMaxSec)
# so a runaway allocation is SIGKILLed in its own cgroup instead of thrashing
# the ~69 GB swap and freezing the desktop. Every helper with real memory
# exposure runs under scripts/safe-run.sh. Never parse the model file ad hoc —
# the sha256 pin below IS the verification.
#
# ISOLATION (k3s GPU-reclaim contract): block gpumod-llama-swap.service +
# gemma4-12b-qat-mtp-q4-multi2.service with RefuseManualStart drop-ins FIRST
# (so the router cannot restart the member mid-window), stop both, then flux
# suspend kustomization apps, scale gemma + ASR deployments to 0, poll MEASURED
# free VRAM (never a timer). Restore: stop arm, remove drop-ins, scale up gated
# on measured free VRAM, flux resume + flux reconcile --with-source, restart the
# router if it was active, assert :7140 and :7107 /health 200.
# Signal-hardened; RESTORE_ONLY=1 recovery path.
#
# USAGE (operator, ON THIS HOST, inside `tmux new -s bench`; monitor from a
# SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261221_smolswarm_vs_gemma4_16gb/run_fit_window.sh
#   ACK_RECLAIM=1 bash docs/benchmarks/20261221_smolswarm_vs_gemma4_16gb/run_fit_window.sh \
#       2>&1 | tee -a "$HOME/.notes/2026-12-21/fit-window.runlog"
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1
export GGML_CUDA_NO_PINNED=1
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

DRY_RUN="${DRY_RUN:-0}"
OUT=docs/benchmarks/20261221_smolswarm_vs_gemma4_16gb
NEEDLE_PY=docs/benchmarks/20261219_muse_glimmer15_vs_qwen38pi/smoke/needle.py
SAFE_RUN=scripts/safe-run.sh
SP="$(mktemp -d)"

# ---- frozen declared arm (PREREG.md; changing any of these is a new operator ruling)
ARM_ID="smolswarm-9b-q8-4x131072-kv4"
QUANT="Q8_0"; POOL="524288"; SLOT_CTX="131072"; KV="q4_0"
MODEL_REL="SmolSwarm-9B/SmolSwarm-9B-Q8_0.gguf"
MODEL_SIZE=9527502048
MODEL_SHA256="49dfe7e7c72abe7e90568b67cc4b803e465381d9e17da195a6f01b66cfa06a77"
PORT=7155

LLAMA_BIN="$HOME/bin/llama.cpp/build/bin/llama-server"
LLAMA_VERSION="9784"
MODEL_FILE="$HOME/bin/models/$MODEL_REL"
CARD_TOTAL_MB=16380
RSS_CAP_MB=10240
VRAM_BAR_MB=15380          # peak <= 15380 -> >= 1000 MiB free
MEM_FLOOR_MIB=2048         # MemAvailable never < 2 GiB
RECLAIM_FREE_MIB=14000     # reclaim done when free VRAM exceeds this
FLUX_KS="apps"
DEPLOY_GEMMA="gemma-12b"; NS_GEMMA="gemma"
DEPLOY_ASR="transcribe";  NS_ASR="transcribe"
INCUMBENT="gemma4-12b-qat-mtp-q4-multi2"; INCUMBENT_PORT=7107
LAN_PORT=7140
LLAMA_SWAP="gpumod-llama-swap"
BLOCKED_UNITS=("$LLAMA_SWAP" "$INCUMBENT")

# ---- helpers ----------------------------------------------------------------
ts()  { date -Iseconds; }
log() { echo "[$(ts)] $*"; }
die() { log "ABORT: $*"; exit 1; }
run() {  # side-effecting command, or print it under DRY_RUN
  if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi
  "$@"
}
gpu_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }

# ---- restore / trap -----------------------------------------------------------
SERVER_PID=""; SAMPLER_PID=""; RECLAIMED=0; CLEANED=0
LLAMA_SWAP_WAS_ACTIVE=0; INCUMBENT_WAS_ACTIVE=0
dropin_dir() { echo "$XDG_RUNTIME_DIR/systemd/user/$1.service.d"; }

block_units() {
  printf '[Unit]\nRefuseManualStart=yes\n' > "$SP/99-bench-block.conf"
  for u in "${BLOCKED_UNITS[@]}"; do
    run install -D -m 0644 "$SP/99-bench-block.conf" "$(dropin_dir "$u")/99-bench-block.conf" \
      || die "BLOCK install failed for $u"
  done
  run systemctl --user daemon-reload
  [ "$DRY_RUN" = "1" ] && return 0
  for u in "${BLOCKED_UNITS[@]}"; do
    [ "$(systemctl --user show -p RefuseManualStart --value "$u.service")" = "yes" ] \
      || die "BLOCK not effective on $u"
  done
  log "BLOCK installed (RefuseManualStart=yes on ${BLOCKED_UNITS[*]})"
}

unblock_units() {
  for u in "${BLOCKED_UNITS[@]}"; do
    run rm -f "$(dropin_dir "$u")/99-bench-block.conf"
    run rmdir --ignore-fail-on-non-empty "$(dropin_dir "$u")" 2>/dev/null
  done
  run systemctl --user daemon-reload
  log "UNBLOCK removed the drop-ins on ${BLOCKED_UNITS[*]}"
}

restore() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  [ -n "$SAMPLER_PID" ] && { kill "$SAMPLER_PID" 2>/dev/null; wait "$SAMPLER_PID" 2>/dev/null; SAMPLER_PID=""; }
  if [ -n "$SERVER_PID" ]; then
    log "RESTORE: stopping the arm (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null; sleep 5
    kill -9 "$SERVER_PID" 2>/dev/null
    SERVER_PID=""
    sleep 5
  fi
  [ "$DRY_RUN" = "1" ] && return 0
  unblock_units
  [ "$RECLAIMED" = "1" ] || return 0
  # ORDER MATTERS (2026-12-21 lesson): the pre-run steady state on this host is
  # the member unit ON the card while the k3s gemma pod fails admission (that is
  # the rollback tier's normal posture). Scaling k3s up FIRST hands the card to
  # the pod and the member can never start again. Member first, then k3s.
  if [ "$INCUMBENT_WAS_ACTIVE" = "1" ]; then
    systemctl --user reset-failed "$INCUMBENT.service" 2>/dev/null
    systemctl --user start "$INCUMBENT.service" >> "$SP/restore.log" 2>&1 \
      || log "RESTORE-WARN: starting $INCUMBENT failed (see $SP/restore.log)"
    code_inc=000
    for i in $(seq 1 120); do
      code_inc=$(curl -s -o /dev/null -w '%{http_code}' -m 10 "http://127.0.0.1:$INCUMBENT_PORT/health" 2>/dev/null)
      [ "$code_inc" = "200" ] && break
      sleep 5
    done
    log "RESTORE: incumbent :$INCUMBENT_PORT /health=$code_inc"
    [ "$code_inc" = "200" ] || log "RESTORE-WARN: incumbent /health != 200 on :$INCUMBENT_PORT"
  fi
  log "RESTORE: scaling k3s back to pre-run replicas gated on measured free VRAM — free=$(gpu_free_mib) MiB"
  for ns_dep in "$NS_GEMMA/$DEPLOY_GEMMA:$GEMMA_PRE_REPL" "$NS_ASR/$DEPLOY_ASR:$ASR_PRE_REPL"; do
    ns="${ns_dep%%/*}"; rest="${ns_dep#*/}"; dep="${rest%%:*}"; rep="${rest##*:}"
    [ -n "$rep" ] || rep=1
    kubectl -n "$ns" scale deploy "$dep" --replicas="$rep" >> "$SP/restore.log" 2>&1 \
      || log "RESTORE-WARN: scale up $ns/$dep to $rep failed (see $SP/restore.log)"
  done
  kubectl wait -n "$NS_GEMMA" deploy "$DEPLOY_GEMMA" --for=condition=available --timeout=300s >> "$SP/restore.log" 2>&1 \
    || log "RESTORE-WARN: gemma not Available — while the member holds the card the pod stays unscheduled (UnexpectedAdmissionError = VRAM still held); that is the pre-run steady state"
  flux resume kustomization "$FLUX_KS" >> "$SP/restore.log" 2>&1
  flux reconcile kustomization "$FLUX_KS" --with-source >> "$SP/restore.log" 2>&1
  if [ "$LLAMA_SWAP_WAS_ACTIVE" = "1" ]; then
    systemctl --user start "$LLAMA_SWAP.service" >> "$SP/restore.log" 2>&1 \
      || log "RESTORE-WARN: starting $LLAMA_SWAP failed"
    sleep 10
    code_lan=$(curl -s -o /dev/null -w '%{http_code}' -m 30 "http://127.0.0.1:$LAN_PORT/health" 2>/dev/null)
    log "RESTORE: router :$LAN_PORT /health=$code_lan"
    [ "$code_lan" = "200" ] || log "RESTORE-WARN: router /health != 200 on :$LAN_PORT"
  fi
  log "RESTORE done. flux: $(flux get kustomizations 2>/dev/null | grep "$FLUX_KS" | head -1)"
}
trap restore EXIT
# shellcheck disable=SC2064  # $sig is meant to expand now, once per signal
for sig in INT TERM HUP; do trap "log 'SIGNAL $sig'; exit 1" "$sig"; done

[ "${RESTORE_ONLY:-0}" = "1" ] && { RECLAIMED=1; CLEANED=0; restore; exit $?; }

log "RUN_BEGIN declared arm $ARM_ID (Q8_0, pool $POOL, slot_ctx $SLOT_CTX, $KV KV) :$PORT  DRY_RUN=$DRY_RUN"

# ---- gates --------------------------------------------------------------------
"$LLAMA_BIN" --version 2>&1 | grep -q "$LLAMA_VERSION" || die "llama-server is not build $LLAMA_VERSION: $LLAMA_BIN --version"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--parallel'         || die "llama-server lacks --parallel"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--flash-attn'       || die "llama-server lacks --flash-attn"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--ctx-checkpoints' || die "llama-server lacks --ctx-checkpoints"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--no-mmproj'      || die "llama-server lacks --no-mmproj"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--reasoning'      || die "llama-server lacks --reasoning"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--jinja'          || die "llama-server lacks --jinja"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--cache-type-k'   || die "llama-server lacks --cache-type-k"
"$LLAMA_BIN" --help 2>&1 | grep -q -- '--cache-type-v'   || die "llama-server lacks --cache-type-v"
log "llama-server $LLAMA_VERSION flags OK"
lsmod | grep -q "^nvidia_rs" || die "nvdriver (nvidia_rs) not loaded — run only under nvdriver"
lsmod | grep -q "^nvidia " && die "stock nvidia.ko is loaded — nvdriver adoption broken"
XID_BASE=$(journalctl -k --since '-3 hours' --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid')
log "NVDRIVER OK; Xid baseline (last 3 h): $XID_BASE"
xid_watch() {  # new Xids since window start
  local now; now=$(journalctl -k --since "-3 hours" --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid')
  echo $((now - XID_BASE))
}

# Model file: existence + exact size always; sha256 pin outside DRY_RUN (the
# sha256 IS the verification — never parse the file itself).
[ -s "$MODEL_FILE" ] || die "missing model file: $MODEL_FILE (download + sha256-verify first)"
fsize=$(stat -c %s "$MODEL_FILE" 2>/dev/null)
[ "$fsize" = "$MODEL_SIZE" ] || die "model file size $fsize != pinned $MODEL_SIZE"
log "MODEL $MODEL_REL size OK ($MODEL_SIZE B)"
if [ "$DRY_RUN" != "1" ]; then
  fsha=$(sha256sum "$MODEL_FILE" | awk '{print $1}')
  [ "$fsha" = "$MODEL_SHA256" ] || die "model file sha256 MISMATCH: got $fsha want $MODEL_SHA256"
  log "MODEL sha256 OK (pinned)"
fi

# Desktop co-tenant baseline at window start (edge case: RSS cap is judged
# against the arm's warm peak, but the baseline is recorded for the report).
log "BASELINE desktop: VRAM used=$(gpu_used_mib) MiB free=$(gpu_free_mib) MiB; MemAvailable=$(mem_avail_mib) MiB"
ps -eo rss,comm --sort=-rss 2>/dev/null | head -6 | tail -5 | while read -r k c; do log "BASELINE rss: $c ~$((k/1024)) MiB"; done

if [ "${ACK_RECLAIM:-0}" != "1" ]; then
  if [ "$DRY_RUN" = "1" ]; then log "WARN: ACK_RECLAIM=1 not set (required for a real run)"
  else die "set ACK_RECLAIM=1 to confirm the dGPU reclaim (desktop stays up; RSS cap $RSS_CAP_MB MiB)"; fi
fi

# ---- reclaim (flux suspend FIRST; router/member already blocked+stopped) ------
if [ "$DRY_RUN" != "1" ]; then
  block_units
  systemctl --user is-active -q "$LLAMA_SWAP.service" && LLAMA_SWAP_WAS_ACTIVE=1
  systemctl --user is-active -q "$INCUMBENT.service" && INCUMBENT_WAS_ACTIVE=1
  GEMMA_PRE_REPL=$(kubectl -n "$NS_GEMMA" get deploy "$DEPLOY_GEMMA" -o jsonpath='{.spec.replicas}' 2>/dev/null)
  ASR_PRE_REPL=$(kubectl -n "$NS_ASR" get deploy "$DEPLOY_ASR" -o jsonpath='{.spec.replicas}' 2>/dev/null)
  log "PRE-STATE $LLAMA_SWAP active=$LLAMA_SWAP_WAS_ACTIVE; $INCUMBENT active=$INCUMBENT_WAS_ACTIVE; k3s replicas gemma=${GEMMA_PRE_REPL:-?} transcribe=${ASR_PRE_REPL:-?}"
  systemctl --user stop "$LLAMA_SWAP.service"  || die "stopping $LLAMA_SWAP failed"
  systemctl --user stop "$INCUMBENT.service"   || die "stopping $INCUMBENT failed"
  sleep 5
  flux suspend kustomization "$FLUX_KS" >> "$SP/flux.log" 2>&1 || die "flux suspend failed"
  RECLAIMED=1
  kubectl -n "$NS_GEMMA" scale deploy "$DEPLOY_GEMMA" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down gemma failed"
  kubectl -n "$NS_ASR" scale deploy "$DEPLOY_ASR" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down ASR failed"
  log "RECLAIM: waiting for VRAM (measured, never a timer)"
  for i in $(seq 1 60); do
    pids="$(compute_pids | tr '\n' ' ')"
    free="$(gpu_free_mib)"
    [ -z "${pids// /}" ] && [ "$free" -gt "$RECLAIM_FREE_MIB" ] && break
    sleep 10
  done
  pids="$(compute_pids | tr '\n' ' ')"
  free="$(gpu_free_mib)"
  [ -z "${pids// /}" ] || die "compute apps still on the card after reclaim: $pids"
  [ "$free" -gt "$RECLAIM_FREE_MIB" ] || die "free VRAM $free MiB still <= $RECLAIM_FREE_MIB after reclaim"
  log "RECLAIM OK: free=$free MiB; MemAvailable=$(mem_avail_mib) MiB"
else
  block_units
  log "DRY-RUN: reclaim skipped (block+stop units, flux suspend, scale to 0, poll compute_pids empty AND free > ${RECLAIM_FREE_MIB} MiB)"
fi
ma="$(mem_avail_mib)"
[ "$ma" -ge "$MEM_FLOOR_MIB" ] || [ "$DRY_RUN" = "1" ] || die "MemAvailable ${ma} MiB < 2 GiB"

# ---- launch the declared arm inside the memory-capped scope --------------------
# ERRATUM (2026-12-21, recorded for verdict.md): the PREREG launch line's
# `--load-mode mmap --lazy-mode on` does not exist in build 9784 (v1.1.1-era
# flags; the first window died instantly on the unknown argument). mmap is
# the 9784 default, so the intent is preserved by omitting both.
# $@ = extra llama-server args (empty, or the pre-registered --ubatch-size 256).
launch_arm() {
  # systemd-run --user --scope EXECs the command, so $! is the llama-server PID.
  GGML_CUDA_NO_PINNED=1 systemd-run --user --scope --quiet \
    -p MemoryMax=16G -p MemorySwapMax=0 -p RuntimeMaxSec=3600 -- \
    "$LLAMA_BIN" \
    --model "$MODEL_FILE" \
    --alias smolswarm-fit --host 127.0.0.1 --port "$PORT" \
    --jinja --no-mmproj --n-gpu-layers 999 --flash-attn on \
    --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size "$POOL" --parallel 4 \
    --ctx-checkpoints 4 --reasoning off --temp 1.0 --top-p 1.0 --top-k 40 --min-p 0.0 \
    "$@" \
    > "$SP/server_declared.log" 2>&1 &
  SERVER_PID=$!
}

boot_arm() {  # returns 0 on healthy boot; logs rss_cap_breached / died
  boot=FAIL; rss_cap_breached=0
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { boot=OK; break; }
    kill -0 "$SERVER_PID" 2>/dev/null || break   # died during load
    rss=$(awk '/VmRSS:/{print int($2/1024)}' "/proc/$SERVER_PID/status" 2>/dev/null)
    if [ -n "$rss" ] && [ "$rss" -gt "$RSS_CAP_MB" ]; then
      log "RSS-CAP-BREACH at boot rss=${rss}MiB — killing inside the scope before the OOM killer does"
      kill "$SERVER_PID"; rss_cap_breached=1; break
    fi
    sleep 5
  done
}

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY-RUN launch line (scope-wrapped):"
  cat <<EOF
GGML_CUDA_NO_PINNED=1 systemd-run --user --scope --quiet \\
  -p MemoryMax=16G -p MemorySwapMax=0 -p RuntimeMaxSec=3600 -- \\
  $LLAMA_BIN \\
  --model $MODEL_FILE \\
  --alias smolswarm-fit --host 127.0.0.1 --port $PORT \\
  --jinja --no-mmproj --n-gpu-layers 999 --flash-attn on \\
  --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size $POOL --parallel 4 \\
  --ctx-checkpoints 4 --reasoning off --temp 1.0 --top-p 1.0 --top-k 40 --min-p 0.0 \\
  --load-mode mmap --lazy-mode on
EOF
  log "DRY-RUN: boot poll (120 x 5 s /health + RSS cap $RSS_CAP_MB), journal capture, needles 3 depths @ $SLOT_CTX, conc4 4x200, vram/rss peaks -> fit_table.tsv, restore"
  log "DRY-RUN done — no GPU touched."; rm -rf "$SP"; exit 0
fi

FIT_TSV="$OUT/fit_table.tsv"
[ -f "$FIT_TSV" ] || printf 'ts\tarm\tquant\tpool\tslot_ctx\tkv\tboot\tvram_peak\tvram_free_at_peak\trss_peak\tneedles\tconc4\tnotes\n' >> "$FIT_TSV"

launch_arm
boot_arm

# Pre-registered single retry (PREREG edge case): --ubatch-size 256 for a
# pp-buffer OOM at load ONLY — recorded in notes, not a post-hoc change.
RETRIED=0
if [ "$boot" != "OK" ] && [ "$rss_cap_breached" = "0" ] \
   && grep -qiE 'out of memory|oom|CUDA error|llm_.*print.*buffer' "$SP/server_declared.log"; then
  RETRIED=1
  log "LOAD-OOM detected — pre-registered retry with --ubatch-size 256"
  kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; sleep 10
  launch_arm --ubatch-size 256
  boot_arm
fi

vpeak=NA; rpeak=NA; needles="0/3"; conc4="FAIL"; notes=""
# Whole-arm watchdog: boot + needles + conc probe, one loop tracks VRAM peak,
# RSS cap and the MemAvailable floor (the 2026-12-19 lesson: cover EVERYTHING).
(
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    u=$(gpu_used_mib)
    [ -n "$u" ] && { [ ! -f "$SP/vram_peak" ] || [ "$u" -gt "$(cat "$SP/vram_peak")" ] 2>/dev/null; } && echo "$u" > "$SP/vram_peak"
    m=$(mem_avail_mib)
    [ -n "$m" ] && { [ ! -f "$SP/mem_min" ] || [ "$m" -lt "$(cat "$SP/mem_min")" ] 2>/dev/null; } && echo "$m" > "$SP/mem_min"
    rss=$(awk '/VmRSS:/{print int($2/1024)}' "/proc/$SERVER_PID/status" 2>/dev/null)
    if [ -n "$rss" ] && [ "$rss" -gt "$RSS_CAP_MB" ]; then
      log "RSS-CAP-BREACH rss=${rss}MiB — killing server before the OOM killer does"
      kill "$SERVER_PID"; echo 1 > "$SP/rss_breach"; break
    fi
    sleep 2
  done
) & SAMPLER_PID=$!

if [ "$boot" = "OK" ]; then
  log "BOOT OK pid=$SERVER_PID; capturing journal lines"
  # ALWAYS keep a machine-local copy of the full server log — the scratch dir
  # is deleted on exit and the journal artifact only carries matched lines.
  cp -f "$SP/server_declared.log" "$HOME/AI/gpumod/.notes/2026-12-21/server_declared.log" 2>/dev/null \
    && log "full server log copied to .notes/2026-12-21/server_declared.log"
  # Build 9784 suppresses llama-core INFO via the server logger; the param
  # dump (n_ctx_seq/kv_unified) may therefore appear only as a WARN
  # (`n_ctx_seq (131072) < n_ctx_train (N)`) or not at all. Capture what the
  # log actually carries; the normalised mapping is derived below from the
  # partition arithmetic (n_ctx_seq == n_ctx / n_seq_max <=> kv_unified false).
  {
    echo '# raw build 9784 server log lines:'
    grep -hoE 'n_slots = [0-9]+|n_ctx_seq + = [0-9]+|n_ctx_seq \([0-9]+\) (<|>) n_ctx_train \([0-9]+\)|kv_unified + = (true|false)' "$SP/server_declared.log" | sort -u || true
    echo '# normalised / derived (n_ctx_seq == per-slot ctx with kv_unified false):'
    seq_line=$(grep -hoE 'n_ctx_seq + = [0-9]+|n_ctx_seq \([0-9]+\)' "$SP/server_declared.log" | tail -1 | grep -oE '[0-9]+')
    if [ -n "$seq_line" ]; then
      echo "n_ctx_slot = $seq_line"
      if [ "$seq_line" = "$SLOT_CTX" ]; then
        echo "kv_unified = 'false'  # derived: n_ctx_seq $seq_line == pool $POOL / n_slots 4 (partition path); unified would give n_ctx_seq = $POOL"
      fi
    fi
    grep -hoE 'kv_unified + = (true|false)' "$SP/server_declared.log" | tail -1 | sed -E "s/.*/kv_unified = '&'/" || true
  } > "$OUT/journal_${ARM_ID}.txt"
  j_ok=1
  grep -q 'n_slots = 4' "$OUT/journal_${ARM_ID}.txt" || { j_ok=0; notes="$notes journal-n_slots-miss"; }
  grep -q "n_ctx_slot = $SLOT_CTX" "$OUT/journal_${ARM_ID}.txt" \
    || { grep -qE "n_ctx_seq + = $SLOT_CTX" "$OUT/journal_${ARM_ID}.txt" \
         || { j_ok=0; notes="$notes journal-n_ctx_slot-miss"; }; }
  grep -qE "kv_unified[[:space:]]*=[[:space:]]*'false'" "$OUT/journal_${ARM_ID}.txt" \
    || { grep -qE 'kv_unified[[:space:]]*=[[:space:]]*false' "$OUT/journal_${ARM_ID}.txt" \
         || { j_ok=0; notes="$notes journal-kv_unified-miss"; }; }
  [ "$j_ok" = "1" ] && log "JOURNAL OK: $(tr '\n' ' ' < "$OUT/journal_${ARM_ID}.txt")"

  : > "$OUT/needles_${ARM_ID}.jsonl"   # per-run file, not append-across-runs
  : > "$OUT/needle_err_${ARM_ID}.log"
  for depth in 0.1 0.5 0.9; do
    "$SAFE_RUN" --mem 2G --time 3600 -- \
      uv run python -I "$NEEDLE_PY" "$PORT" "$SLOT_CTX" --depth "$depth" --n-predict 1024 \
      >> "$OUT/needles_${ARM_ID}.jsonl" 2>> "$OUT/needle_err_${ARM_ID}.log" \
      || log "NEEDLE_FAIL depth=$depth"
  done
  nfound=$(grep -c '"found": true' "$OUT/needles_${ARM_ID}.jsonl" 2>/dev/null); nfound=${nfound:-0}
  needles="$nfound/3"
  [ "$needles" = "3/3" ] || notes="$notes needles-miss"
  log "NEEDLES $needles"

  # 4-concurrent probe 4x200: wait on the curl PIDs ONLY, not the server job
  # (2026-12-19 stall lesson — bare `wait` also waits on the server).
  c4_pids=""
  for i in 1 2 3 4; do
    curl -s -o "$SP/c4_$i.json" -m 600 "http://127.0.0.1:$PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"smolswarm-fit\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK-$i\"}],\"max_tokens\":512}" \
      -w '%{http_code}' > "$SP/c4_$i.code" &
    c4_pids="$c4_pids $!"
  done
  for p in $c4_pids; do wait "$p" 2>/dev/null; done
  c_ok=1
  for i in 1 2 3 4; do [ "$(cat "$SP/c4_$i.code")" = "200" ] || c_ok=0; done
  conc4=$([ "$c_ok" = "1" ] && echo "4x200" || echo FAIL)
  [ "$conc4" = "4x200" ] || notes="$notes conc4-miss"
  log "CONC4 $conc4"
else
  notes="$notes no-boot"
  [ "$rss_cap_breached" = "1" ] && notes="$notes rss-cap-breach"
  # Durable copy of the boot-fail server log (machine-local, gitignored) —
  # $SP is deleted on exit, and the first 2026-12-21 attempt lost the evidence.
  cp -f "$SP/server_declared.log" "$HOME/AI/gpumod/.notes/2026-12-21/server_declared_bootfail.log" 2>/dev/null \
    && log "boot-fail server log copied to .notes/2026-12-21/server_declared_bootfail.log"
fi

[ -n "$SAMPLER_PID" ] && { kill "$SAMPLER_PID" 2>/dev/null; wait "$SAMPLER_PID" 2>/dev/null; SAMPLER_PID=""; }
[ -s "$SP/vram_peak" ] && vpeak=$(cat "$SP/vram_peak")
rss_peak=$(awk '/VmHWM:/{print int($2/1024)}' "/proc/$SERVER_PID/status" 2>/dev/null)
[ -n "$rss_peak" ] && rpeak="$rss_peak"
mem_min=$(cat "$SP/mem_min" 2>/dev/null || echo "$ma")
[ "$mem_min" -lt "$MEM_FLOOR_MIB" ] && notes="$notes memfloor-dip(${mem_min}MiB)"
[ "$RETRIED" = "1" ] && notes="$notes ubatch256-retry"
[ "$boot" = "OK" ] && [ "$vpeak" != "NA" ] && [ "$vpeak" -le "$VRAM_BAR_MB" ] || notes="$notes vram-bar-miss"
[ "$boot" = "OK" ] && [ "$rpeak" != "NA" ] && [ "$rpeak" -le "$RSS_CAP_MB" ] || notes="$notes rss-bar-miss"

printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$(ts)" "$ARM_ID" "$QUANT" "$POOL" "$SLOT_CTX" "$KV" "$boot" \
  "${vpeak:-NA}" "$([ "${vpeak:-0}" != "NA" ] && echo $((CARD_TOTAL_MB - vpeak)) || echo NA)" \
  "${rpeak:-NA}" "$needles" "$conc4" "${notes# }" >> "$FIT_TSV"
log "ARM_END $ARM_ID boot=$boot vram_peak=${vpeak:-NA} rss_peak=${rpeak:-NA} needles=$needles conc4=$conc4 newXids=$(xid_watch) mem_min=${mem_min}MiB"
log "RUN_END — verdict: read fit_table.tsv row + journal_${ARM_ID}.txt against the frozen bars (PREREG)."

kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""
sleep 10

cat <<'EOF'

############################################################################
# REMINDER (operator):
#   1. The restore ran on exit (scale-up gated on measured free VRAM, flux
#      resume + reconcile, router restarted only if it was active).
#      RESTORE_ONLY=1 re-runs just the restore path.
#   2. newXids must be 0; otherwise stop and record — no blind retry.
#   3. fit_table.tsv + journal_*.txt + needles_*.jsonl (+ needle_err log) are
#      the artifacts to commit — run PII gate on the staged dir first.
#   4. Any fit-bar miss = KEEP (no smaller quant, no second arm — PREREG).
############################################################################
EOF
