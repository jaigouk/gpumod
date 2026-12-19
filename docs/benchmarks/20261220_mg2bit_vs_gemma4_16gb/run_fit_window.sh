#!/usr/bin/env bash
# gpumod-ako5: fit window on the 16 GB dGPU desktop host (RTX 4060 Ti, nvdriver).
# For each Muse-Glimmer-1.5 2-bit-class quant, try the serving-shape ladder
# (A: -c 524288 --parallel 2 | B: -c 262144 --parallel 2 | C: -c 262144
# --parallel 1) with DIRECT llama-server launches; first boot per quant wins
# and gets: journal lines (n_slots/n_ctx_slot/kv_unified), needles 3/3
# (needle.py), a 2-concurrent probe (parallel-2 shapes), VRAM + RSS peaks.
# PASS bar (frozen in PREREG): VRAM peak leaves >= 1000 MiB free AND RSS peak
# <= 10240 MiB (desktop cap). The advancing arm = largest quant whose first
# fitting shape also passes the bars; it proceeds to the paired bake-off.
#
# ISOLATION (k3s GPU-reclaim contract, from the retired gpumod-fruz body +
# gpumod-w9of runbook notes): flux suspend kustomization apps FIRST, scale the
# gemma + ASR deployments to 0, poll MEASURED free VRAM (never a timer),
# restore to DECLARED replicas gated on measured free VRAM, flux resume +
# flux reconcile --with-source. Signal-hardened; RESTORE_ONLY=1 recovery path.
#
# PREREQUISITES (operator, ON THIS HOST):
#   - desktop stays UP (it runs on the amdgpu iGPU); this window takes only
#     the dGPU via flux reclaim and caps server RSS at 10240 MiB (watchdog)
#   - the three GGUFs downloaded to $HOME/bin/models/Muse-Glimmer-1.5-30B/
#     (sha256-verified against the repo SHA256SUMS) and the v1.1.1 llama-server
#     at $HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server (--version checked)
#   - run: ACK_RECLAIM=1 bash docs/benchmarks/20261220_mg2bit_vs_gemma4_16gb/run_fit_window.sh
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1
export GGML_CUDA_NO_PINNED=1

OUT=docs/benchmarks/20261220_mg2bit_vs_gemma4_16gb
NEEDLE_PY=docs/benchmarks/20261219_muse_glimmer15_vs_qwen38pi/smoke/needle.py
SP="$(mktemp -d)"
MODELS_DIR="$HOME/bin/models/Muse-Glimmer-1.5-30B"
LLAMA_BIN="$HOME/bin/llama.cpp-v1.1.1-src/build/bin/llama-server"
CARD_TOTAL_MB=16380
RSS_CAP_MB=10240
FLUX_KS="apps"
DEPLOY_GEMMA="gemma-12b"; NS_GEMMA="gemma"
DEPLOY_ASR="transcribe";  NS_ASR="transcribe"
GEMMA_PORT=8080

QUANTS=("UD-IQ2_XXS" "UD-Q2_K_XL" "UD-IQ3_XXS")
SHAPES=("A" "B" "C")
SHAPE_C=("524288" "262144" "262144")
SHAPE_P=("2" "2" "1")

ts() { date -Iseconds; }
log() { echo "[$(ts)] $*"; }
die() { log "ABORT: $*"; exit 1; }
gpu_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }

CLEANED=0
restore() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null && sleep 5
  [ "$RECLAIMED" = "1" ] || return 0
  log "RESTORE: scaling up (gated on measured free VRAM) — free=$(gpu_free_mib) MiB"
  for ns_dep in "$NS_GEMMA/$DEPLOY_GEMMA" "$NS_ASR/$DEPLOY_ASR"; do
    ns="${ns_dep%%/*}"; dep="${ns_dep##*/}"
    kubectl -n "$ns" scale deploy "$dep" --replicas=1 >> "$SP/restore.log" 2>&1 \
      || log "RESTORE-WARN: scale up $ns/$dep failed (see $SP/restore.log)"
  done
  kubectl wait -n "$NS_GEMMA" deploy "$DEPLOY_GEMMA" --for=condition=available --timeout=300s >> "$SP/restore.log" 2>&1 \
    || log "RESTORE-WARN: gemma not Available yet — check pod events before retrying (UnexpectedAdmissionError = VRAM still held)"
  flux resume kustomization "$FLUX_KS" >> "$SP/restore.log" 2>&1
  flux reconcile kustomization "$FLUX_KS" --with-source >> "$SP/restore.log" 2>&1
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 10 "http://127.0.0.1:$GEMMA_PORT/health" 2>/dev/null)
  log "RESTORE: gemma :$GEMMA_PORT /health=$code; flux state: $(flux get kustomizations 2>/dev/null | grep "$FLUX_KS" | head -1)"
}
trap restore EXIT
for sig in INT TERM HUP; do trap "restore; exit 1" "$sig"; done

[ "${RESTORE_ONLY:-0}" = "1" ] && { RECLAIMED=1; CLEANED=0; restore; exit $?; }

log "RUN_BEGIN quant ladder: ${QUANTS[*]}; shapes A/B/C"
# ---- gates -----------------------------------------------------------------
"$LLAMA_BIN" --version 2>&1 | grep -q "1.1.1" || die "llama-server is not v1.1.1: $LLAMA_BIN --version"
lsmod | grep -q "^nvidia_rs" || die "nvdriver (nvidia_rs) not loaded — run only under nvdriver"
lsmod | grep -q "^nvidia " && die "stock nvidia.ko is loaded — nvdriver adoption broken"
log "NVDRIVER OK; Xid baseline: $(journalctl -k --since '-1 hour' --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid') (last hour)"
for q in "${QUANTS[@]}"; do
  f="$MODELS_DIR/Muse-Glimmer-1.5-30B-$q.gguf"
  [ -s "$f" ] || die "missing quant file: $f (download + sha256-verify first)"
done
[ "${ACK_RECLAIM:-0}" = "1" ] || die "set ACK_RECLAIM=1 to confirm the dGPU reclaim (desktop stays up; RSS cap 10240 MiB)"

# ---- reclaim (flux suspend FIRST) ------------------------------------------
flux suspend kustomization "$FLUX_KS" >> "$SP/flux.log" 2>&1 || die "flux suspend failed"
RECLAIMED=1
kubectl -n "$NS_GEMMA" scale deploy "$DEPLOY_GEMMA" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down gemma failed"
kubectl -n "$NS_ASR" scale deploy "$DEPLOY_ASR" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down ASR failed"
log "RECLAIM: waiting for VRAM (gemma held ~11.4 GiB; ASR is a scheduler-invisible consumer)"
for i in $(seq 1 60); do
  pids="$(compute_pids | tr '\n' ' ')"
  free="$(gpu_free_mib)"
  [ -z "${pids// /}" ] && [ "$free" -gt 14000 ] && break
  sleep 10
done
pids="$(compute_pids | tr '\n' ' ')"
free="$(gpu_free_mib)"
[ -z "${pids// /}" ] || die "compute apps still on the card after reclaim: $pids"
log "RECLAIM OK: free=$free MiB; RAM available: $(awk '/^MemAvailable:/{printf "%d",$2/1024}' /proc/meminfo) MiB"

# ---- ladder ----------------------------------------------------------------
FIT_TSV="$OUT/fit_table.tsv"
[ -f "$FIT_TSV" ] || printf 'ts\tquant\tshape\tboot\tvram_peak\tvram_free_at_peak\trss_peak\tneedles\tconc2\tnotes\n' >> "$FIT_TSV"

xid_watch() {  # baseline Xid count; returns new Xids since window start
  local now; now=$(journalctl -k --since "-3 hours" --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid')
  echo $((now - XID_BASE))
}
XID_BASE=$(journalctl -k --since "-3 hours" --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid')

for q in "${QUANTS[@]}"; do
  model="$MODELS_DIR/Muse-Glimmer-1.5-30B-$q.gguf"
  for si in 0 1 2; do
    # gpumod-ako5 lesson (2026-12-19 hard reboot): the first window froze this host with
    # OOM because the RSS watchdog only ran during the boot-health poll — needles
    # prefill (touching the full mmap'd weights) and the conc probe ran unwatched.
    # The watchdog below covers the WHOLE arm: boot, needles and the conc probe.
    shape="${SHAPES[$si]}"; c="${SHAPE_C[$si]}"; p="${SHAPE_P[$si]}"
    log "ARM $q shape=$shape (-c $c --parallel $p)"
    ( while [ ! -f "$SP/stop_$q$shape" ]; do
        u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
        [ -n "$u" ] && echo "$u" >> "$SP/vram_$q$shape.samples"
        sleep 2
      done ) & PEAK_PID=$!
    PORT=$((7150 + si))
    GGML_CUDA_NO_PINNED=1 "$LLAMA_BIN" --model "$model" --port "$PORT" \
      -c "$c" --parallel "$p" -ngl 999 \
      --load-mode mmap --lazy-mode on --batch-size 2048 --ubatch-size 256 \
      --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0 \
      --cache-type-k q8_0 --cache-type-v q8_0 --no-mmproj \
      --chat-template-kwargs '{"reasoning_effort":"low"}' \
      --alias "mg15-fit" \
      > "$SP/server_$q$shape.log" 2>&1 &
    SERVER_PID=$!
    boot=FAIL
    rss_cap_breached=0
    for i in $(seq 1 60); do
      curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && { boot=OK; break; }
      kill -0 "$SERVER_PID" 2>/dev/null || break   # died during load
      rss=$(awk '/VmRSS:/{print int($2/1024)}' "/proc/$SERVER_PID/status" 2>/dev/null)
      [ -n "$rss" ] && [ "$rss" -gt "$RSS_CAP_MB" ] && { kill "$SERVER_PID"; rss_cap_breached=1; log "RSS-CAP-BREACH $q$shape rss=${rss}MiB"; break; }
      sleep 5
    done
    notes=""
    needles="n/a"; conc2="n/a"; vpeak=NA; rpeak=NA
    if [ "$boot" = "OK" ]; then
      # Whole-arm RSS watchdog (covers needles prefill + conc probe, not just boot).
      ( while kill -0 "$SERVER_PID" 2>/dev/null; do
          rss=$(awk '/VmRSS:/{print int($2/1024)}' "/proc/$SERVER_PID/status" 2>/dev/null)
          if [ -n "$rss" ] && [ "$rss" -gt "$RSS_CAP_MB" ]; then
            log "RSS-CAP-BREACH $q$shape rss=${rss}MiB — killing server before the OOM killer does"
            kill "$SERVER_PID"; rss_cap_breached=1; break
          fi
          sleep 2
        done ) & WATCH_PID=$!
      grep -oE 'n_slots = [0-9]+|n_ctx_slot = [0-9]+|kv_unified = .[a-z]+.' "$SP/server_$q$shape.log" | tail -3 > "$OUT/journal_${q}_${shape}.txt"
      for depth in 0.1 0.5 0.9; do
        slot_ctx=$(( c / p ))
        uv run python -I "$NEEDLE_PY" "$PORT" "$slot_ctx" --depth "$depth" --n-predict 1024 \
          >> "$OUT/needles_${q}_${shape}.jsonl" 2>> "$OUT/needle_err_${q}_${shape}.log" \
          || log "NEEDLE_FAIL $q$shape depth=$depth"
      done
      needles=$(grep -c '"found": true' "$OUT/needles_${q}_${shape}.jsonl" 2>/dev/null || echo 0)
      if [ "$p" = "2" ]; then
        cf=0
        c2_pids=""
        for i in 1 2; do
          curl -s -o "$SP/c2_$i.json" -w "%{http_code}" -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"mg15-fit\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK-$i\"}],\"max_tokens\":512}" > "$SP/c2_$i.code" &
          c2_pids="$c2_pids $!"
        done
        # gpumod-ako5 (2026-12-19 stall): bare `wait` also waits for the SERVER
        # background job — which never exits — so the arm never ends. Wait on the
        # curl PIDs only.
        for p in $c2_pids; do wait "$p" 2>/dev/null; done
        for i in 1 2; do [ "$(cat "$SP/c2_$i.code")" = "200" ] || cf=1; done
        conc2=$([ "$cf" = "0" ] && echo "2x200" || echo FAIL)
      fi
    fi
    touch "$SP/stop_$q$shape"; wait $PEAK_PID 2>/dev/null
    kill "$WATCH_PID" 2>/dev/null; wait "$WATCH_PID" 2>/dev/null
    if [ -s "$SP/vram_$q$shape.samples" ]; then
      vpeak=$(sort -n "$SP/vram_$q$shape.samples" | tail -1)
    fi
    rss_peak=$(awk '/VmHWM:/{print int($2/1024)}' "/proc/$SERVER_PID/status" 2>/dev/null)
    [ -n "$rss_peak" ] || rpeak=$rss_peak
    rpeak="${rss_peak:-NA}"
    [ "$boot" = "OK" ] || notes="no-boot (load fail or RSS cap)"
    [ "$boot" = "OK" ] && [ "$vpeak" != "NA" ] && [ "$vpeak" -lt $((CARD_TOTAL_MB - 1000)) ] || notes="${notes} vram-bar-miss"
    [ "$rss_cap_breached" = "1" ] && notes="${notes} rss-cap-breach"
    [ "$boot" = "OK" ] && [ "$rpeak" != "NA" ] && [ "$rpeak" -le "$RSS_CAP_MB" ] || notes="${notes} rss-bar-miss"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s/3\t%s\t%s\n' "$(ts)" "$q" "$shape" "$boot" "$vpeak" "$((CARD_TOTAL_MB - vpeak))" "$rpeak" "$needles" "$conc2" "$notes" >> "$FIT_TSV"
    log "ARM_END $q shape=$shape boot=$boot vram_peak=$vpeak rss_peak=$rpeak needles=$needles/3 conc2=$conc2 newXids=$(xid_watch)"
    kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""
    sleep 10
    [ "$boot" = "OK" ] && break    # first fitting shape wins this quant; next quant
  done
done

log "RUN_END — fit table: $(grep -c . "$FIT_TSV") lines. Advancing arm = read from $FIT_TSV"
