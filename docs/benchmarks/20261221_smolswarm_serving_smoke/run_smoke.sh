#!/usr/bin/env bash
# gpumod-38l2.2: SERVING SMOKE — the SmolSwarm-9B swarm member loaded through
# the REAL llama-swap router on the 16 GB dGPU desktop host (RTX 4060 Ti,
# nvdriver), plus swap-back / k3s-rollback / restore proof.
#
# What is under test (gpumod-38l2.2 acceptance):
#   1. the gpumod unit for presets/llm/smolswarm-9b-q8-4x131072-kv4.yaml loads
#      THROUGH its unit via the router (not a direct launch);
#   2. the swap path works: "model": "smolswarm-9b-q8-4x131072-kv4" to :7140
#      evicts the preloaded gemma member and starts the swarm unit;
#   3. 4 slots serve: journal slot lines, needles 3/3 @131072, 4-concurrent
#      through the ROUTER (4x200), whole-arm RSS <= 10240 MiB, VRAM peak bar;
#   4. "model": "code" swaps back to the gemma member (200);
#   5. k3s rollback tier still works (router+member down -> gemma pod serves
#      NodePort :31107), then the pre-run state is restored.
#
# ISOLATION / MEMORY SAFETY (2026-12-21 freeze rule, gpumod-38l2.1 lessons):
#   - reclaim BEFORE any install: flux suspend kustomization apps FIRST, scale
#     gemma + transcribe to 0, poll MEASURED free VRAM (the router preloads
#     the ~12.5 GB gemma member, so the k3s pod must be down first);
#   - probes and installers run inside the memory-capped swap-free scope
#     (scripts/safe-run.sh) — an unbounded allocation thrashes this host's
#     ~69 GB swap into a desktop freeze with no kernel log;
#   - RESTORE ORDER: member unit FIRST, then k3s scale-up to the recorded
#     PRE-STATE replicas (this host pre-run: gemma=0, transcribe=1) — scaling
#     k3s up first strands the member behind preflight;
#   - never parse the model file ad hoc: the sha256 pin IS the verification.
#
# USAGE (operator, ON THIS HOST, inside `tmux new -s bench`; monitor from a
# SEPARATE `tmux new -s monitor`):
#   DRY_RUN=1 bash docs/benchmarks/20261221_smolswarm_serving_smoke/run_smoke.sh
#   ACK_RECLAIM=1 bash docs/benchmarks/20261221_smolswarm_serving_smoke/run_smoke.sh \
#       2>&1 | tee -a "$HOME/AI/gpumod/.notes/2026-12-21/smoke.runlog"
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1
export GGML_CUDA_NO_PINNED=1
: "${XDG_RUNTIME_DIR:=/run/user/$(id -u)}"; export XDG_RUNTIME_DIR

DRY_RUN="${DRY_RUN:-0}"
OUT=docs/benchmarks/20261221_smolswarm_serving_smoke
NEEDLE_PY=docs/benchmarks/20261219_muse_glimmer15_vs_qwen38pi/smoke/needle.py
SAFE_RUN=scripts/safe-run.sh
SP="$(mktemp -d)"
if [ "$DRY_RUN" = "1" ]; then ISO="$SP/isolation.log"; else mkdir -p "$OUT"; ISO="$OUT/isolation.log"; fi

# ---- frozen shape (preset = PREREG arm; changing these is a new ruling) -------
PRESET_ID="smolswarm-9b-q8-4x131072-kv4"
PORT=7155; SLOT_CTX=131072; POOL=524288
MODEL_REL="SmolSwarm-9B/SmolSwarm-9B-Q8_0.gguf"
MODEL_SIZE=9527502048
MODEL_SHA256="49dfe7e7c72abe7e90568b67cc4b803e465381d9e17da195a6f01b66cfa06a77"
ROUTER="gpumod-llama-swap"; LAN_PORT=7140
INC="gemma4-12b-qat-mtp-q4-multi2"; INC_PORT=7107
RSS_CAP_MB=10240; VRAM_BAR_MB=15380; MEM_FLOOR_MIB=2048; RECLAIM_FREE_MIB=14000
FLUX_KS="apps"
DEPLOY_GEMMA="gemma-12b"; NS_GEMMA="gemma"
DEPLOY_ASR="transcribe";  NS_ASR="transcribe"
K3S_GEMMA_PORT=31107
HEALTH_TRIES=120

# ---- helpers ----------------------------------------------------------------
ts()  { date -Iseconds; }
iso() { echo "$(ts) $*" >> "$ISO"; echo "[isolation] $*"; }
log() { echo "[$(ts)] $*"; }
die() { iso "ABORT $*"; echo "!! ABORT: $*" >&2; exit 1; }
run() {
  if [ "$DRY_RUN" = "1" ]; then printf 'DRY-RUN:'; printf ' %q' "$@"; echo; return 0; fi
  "$@"
}
quiet() {
  local l="$SP/$1.log"; shift
  if [ "$DRY_RUN" = "1" ]; then run "$@"; return 0; fi
  "$@" >> "$l" 2>&1 || { local rc=$?; echo "!! FAIL rc=$rc: $* (see $l)"; return "$rc"; }
}
gpu_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
compute_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$'; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
main_pid() { systemctl --user show -p MainPID --value "$1.service" 2>/dev/null; }

is_descendant() {
  local p="$1"
  while [ -n "$p" ] && [ "$p" -gt 1 ] 2>/dev/null; do
    [ "$p" = "$2" ] && return 0
    p="$(awk '{print $4}' "/proc/$p/stat" 2>/dev/null)"
  done
  return 1
}

wait_health() {  # $1=label $2=port
  if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN: poll http://127.0.0.1:$2/health (${HEALTH_TRIES} x 5 s)"; return 0; fi
  for i in $(seq 1 "$HEALTH_TRIES"); do
    curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i*5))s"; return 0; }
    sleep 5
  done
  echo "!! HEALTH TIMEOUT $1"; return 1
}

# ---- restore / trap -----------------------------------------------------------
WD_PID=""; CLEANED=0; RECLAIMED=0; ROUTER_WAS_ACTIVE=0
K3S_GEMMA_PRE=""; K3S_ASR_PRE=""; ROLLBACK_PROVEN=0; SWAPPED_BACK=0
member_up() { systemctl --user is-active -q "$PRESET_ID.service" 2>/dev/null; }

restore() {
  [ "$CLEANED" = "1" ] && return 0; CLEANED=1
  [ -n "$WD_PID" ] && { kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null; WD_PID=""; }
  [ "$DRY_RUN" = "1" ] && { echo "(dry-run scratch dir: $SP)"; return 0; }
  # Member first (gpumod-38l2.1 lesson): a member on the card blocks the k3s
  # pod, never the reverse.
  if member_up; then
    iso "RESTORE stopping the swarm member unit"
    systemctl --user stop "$PRESET_ID.service" 2>/dev/null
    sleep 5
  fi
  # k3s back to PRE-STATE replicas, gated on measured free VRAM.
  if [ "$RECLAIMED" = "1" ]; then
    iso "RESTORE scaling k3s to PRE-STATE replicas gated on measured free VRAM — free=$(gpu_free_mib) MiB (pre-run gemma=$K3S_GEMMA_PRE transcribe=$K3S_ASR_PRE)"
    for ns_dep in "$NS_GEMMA/$DEPLOY_GEMMA:$K3S_GEMMA_PRE" "$NS_ASR/$DEPLOY_ASR:$K3S_ASR_PRE"; do
      ns="${ns_dep%%/*}"; rest="${ns_dep#*/}"; dep="${rest%%:*}"; rep="${rest##*:}"
      [ -n "$rep" ] || rep=0
      kubectl -n "$ns" scale deploy "$dep" --replicas="$rep" >> "$SP/restore.log" 2>&1 \
        || iso "RESTORE-WARN: scale $ns/$dep to $rep failed (see $SP/restore.log)"
    done
    flux resume kustomization "$FLUX_KS" >> "$SP/restore.log" 2>&1
    flux reconcile kustomization "$FLUX_KS" --with-source >> "$SP/restore.log" 2>&1
    iso "RESTORE-WARN expected if pre-run gemma=0: while a member holds the card the gemma pod stays admission-failed (pre-run steady state)"
  fi
  # Router back only if it was active when we started.
  if [ "$ROUTER_WAS_ACTIVE" = "1" ] && ! systemctl --user is-active -q "$ROUTER.service"; then
    systemctl --user start "$ROUTER.service" >> "$SP/restore.log" 2>&1 \
      || iso "RESTORE-WARN: starting $ROUTER failed"
    # The bind takes a few seconds — the first smoke's restore probed too
    # early and logged a false 000 (the router came up moments later).
    sleep 10
  fi
  code_lan=000
  for i in 1 2 3 4 5 6; do
    code_lan=$(curl -s -o /dev/null -w '%{http_code}' -m 10 "http://127.0.0.1:$LAN_PORT/health" 2>/dev/null)
    [ "$code_lan" = "200" ] && break
    sleep 10
  done
  iso "RESTORE router :$LAN_PORT /health=$code_lan"
  [ "$code_lan" = "200" ] || iso "RESTORE-WARN: router /health != 200"
  code_inc=$(curl -s -o /dev/null -w '%{http_code}' -m 300 "http://127.0.0.1:$INC_PORT/health" 2>/dev/null)
  iso "RESTORE incumbent :$INC_PORT /health=$code_inc"
  [ "$code_inc" = "200" ] || iso "RESTORE-WARN: incumbent /health != 200 (preloaded member may still be loading)"
  iso "RESTORE done. swap_back=$SWAPPED_BACK rollback_proven=$ROLLBACK_PROVEN"
}
trap restore EXIT
# shellcheck disable=SC2064  # $sig is meant to expand now, once per signal
for sig in INT TERM HUP; do trap "iso 'SIGNAL $sig'; exit 1" "$sig"; done
[ "${RESTORE_ONLY:-0}" = "1" ] && { RECLAIMED=1; CLEANED=0; ROUTER_WAS_ACTIVE=1; restore; exit $?; }

echo "### gpumod-38l2.2 serving smoke $(ts)  DRY_RUN=$DRY_RUN  member=$PRESET_ID :$PORT"

# ---- gates --------------------------------------------------------------------
lsmod | grep -q "^nvidia_rs" || die "nvdriver (nvidia_rs) not loaded — run only under nvdriver"
lsmod | grep -q "^nvidia " && die "stock nvidia.ko is loaded — nvdriver adoption broken"
XID_BASE=$(journalctl -k --since '-3 hours' --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid')
iso "RUN_BEGIN dry_run=$DRY_RUN member=$PRESET_ID router=$ROUTER Xid_base=$XID_BASE"
[ -f "presets/llm/$PRESET_ID.yaml" ] || die "preset missing: presets/llm/$PRESET_ID.yaml"
[ -f "routing/llama-swap-16gb.yaml" ] || die "routing file missing"
MODEL_FILE="$HOME/bin/models/$MODEL_REL"
[ -s "$MODEL_FILE" ] || die "missing model file: $MODEL_FILE"
fsize=$(stat -c %s "$MODEL_FILE" 2>/dev/null)
[ "$fsize" = "$MODEL_SIZE" ] || die "model file size $fsize != pinned $MODEL_SIZE"
if [ "$DRY_RUN" != "1" ]; then
  fsha=$(sha256sum "$MODEL_FILE" | awk '{print $1}')
  [ "$fsha" = "$MODEL_SHA256" ] || die "model file sha256 MISMATCH: got $fsha want $MODEL_SHA256"
  iso "MODEL sha256 OK (pinned)"
fi
if [ "${ACK_RECLAIM:-0}" != "1" ]; then
  if [ "$DRY_RUN" = "1" ]; then log "WARN: ACK_RECLAIM=1 not set (required for a real run)"
  else die "set ACK_RECLAIM=1 to confirm the dGPU reclaim (desktop stays up; RSS cap $RSS_CAP_MB MiB)"; fi
fi

# ---- reclaim (flux suspend FIRST; the router preload needs the card) -----------
if [ "$DRY_RUN" != "1" ]; then
  ROUTER_WAS_ACTIVE=1; systemctl --user is-active -q "$ROUTER.service" || ROUTER_WAS_ACTIVE=0
  K3S_GEMMA_PRE=$(kubectl -n "$NS_GEMMA" get deploy "$DEPLOY_GEMMA" -o jsonpath='{.spec.replicas}' 2>/dev/null)
  K3S_ASR_PRE=$(kubectl -n "$NS_ASR" get deploy "$DEPLOY_ASR" -o jsonpath='{.spec.replicas}' 2>/dev/null)
  iso "PRE-STATE router_active=$ROUTER_WAS_ACTIVE k3s replicas gemma=${K3S_GEMMA_PRE:-?} transcribe=${K3S_ASR_PRE:-?}"
  iso "RECLAIM: stopping router + incumbent member (their preload path is under test, not exempt from reclaim)"
  systemctl --user stop "$ROUTER.service" 2>/dev/null
  systemctl --user stop "$INC.service" 2>/dev/null
  sleep 5
  flux suspend kustomization "$FLUX_KS" >> "$SP/flux.log" 2>&1 || die "flux suspend failed"
  RECLAIMED=1
  kubectl -n "$NS_GEMMA" scale deploy "$DEPLOY_GEMMA" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down gemma failed"
  kubectl -n "$NS_ASR" scale deploy "$DEPLOY_ASR" --replicas=0 >> "$SP/flux.log" 2>&1 || die "scale down ASR failed"
  for i in $(seq 1 60); do
    pids="$(compute_pids | tr '\n' ' ')"; free="$(gpu_free_mib)"
    [ -z "${pids// /}" ] && [ "$free" -gt "$RECLAIM_FREE_MIB" ] && break
    sleep 10
  done
  pids="$(compute_pids | tr '\n' ' ')"; free="$(gpu_free_mib)"
  [ -z "${pids// /}" ] || die "compute apps still on the card after reclaim: $pids"
  [ "$free" -gt "$RECLAIM_FREE_MIB" ] || die "free VRAM $free MiB <= $RECLAIM_FREE_MIB after reclaim"
  iso "RECLAIM OK: free=$free MiB; MemAvailable=$(mem_avail_mib) MiB"
else
  iso "DRY-RUN reclaim skipped (stop router+member, flux suspend, scale to 0, poll compute_pids empty AND free > ${RECLAIM_FREE_MIB} MiB)"
fi
ma="$(mem_avail_mib)"
[ "$ma" -ge "$MEM_FLOOR_MIB" ] || [ "$DRY_RUN" = "1" ] || die "MemAvailable ${ma} MiB < 2 GiB"

# ---- install: unit + routing, then start the router (preloads the incumbent) ---
iso "INSTALL template install $PRESET_ID (new unit, not started)"
run "$SAFE_RUN" --mem 2G --time 300 -- uv run gpumod template install "$PRESET_ID" --yes \
  || die "template install $PRESET_ID failed"
iso "INSTALL llama-swap install --routing routing/llama-swap-16gb.yaml (rewrites config, restarts router, preloads the incumbent)"
run "$SAFE_RUN" --mem 2G --time 600 -- \
  uv run gpumod llama-swap install --routing routing/llama-swap-16gb.yaml --yes \
  || die "llama-swap install failed"
[ "$DRY_RUN" = "1" ] && { iso "DRY-RUN done — no GPU touched."; rm -rf "$SP"; exit 0; }
wait_health "router:$LAN_PORT" "$LAN_PORT" || die "router /health timeout after install"
code_inc=$(curl -s -o /dev/null -w '%{http_code}' -m 300 "http://127.0.0.1:$INC_PORT/health" 2>/dev/null)
iso "INSTALL incumbent preloaded :$INC_PORT /health=$code_inc"
[ "$code_inc" = "200" ] || die "preloaded incumbent not healthy after install"

# ---- swap probe: request the swarm by model id through the router ---------------
iso "SWAP_BEGIN requesting model=$PRESET_ID through the router (evicts the incumbent)"
t0=$(date +%s)
code=$(curl -s -o "$SP/swap_resp.json" -w '%{http_code}' -m 900 \
  "http://127.0.0.1:$LAN_PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$PRESET_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK\"}],\"max_tokens\":32}" 2>/dev/null)
t1=$(date +%s)
iso "SWAP response code=$code took=$((t1 - t0))s"
[ "$code" = "200" ] || { iso "SWAP_FAIL code=$code"; die "swap to $PRESET_ID failed"; }
wait_health "$PRESET_ID:$PORT" "$PORT" || die "swarm member health timeout after swap"
MPID="$(main_pid "$PRESET_ID")"
iso "SWAP_OK member MainPID=$MPID VRAM_after_load=$(gpu_used_mib) MiB MemAvailable=$(mem_avail_mib) MiB"

# Scope guard: the member must sit in a systemd user cgroup (the unit's own).
[ -n "$MPID" ] && [ "$MPID" != "0" ] || die "member MainPID unreadable"
cg=$(awk '/^0::/{print $3}' "/proc/$MPID/cgroup" 2>/dev/null)
iso "MEMBER_CGROUP $cg"

# Whole-arm watchdog: VRAM peak + RSS cap + MemAvailable floor + contamination.
(
  seen=" "
  while kill -0 "$MPID" 2>/dev/null; do
    u=$(gpu_used_mib)
    [ -n "$u" ] && { [ ! -f "$SP/vram_peak" ] || [ "$u" -gt "$(cat "$SP/vram_peak")" ] 2>/dev/null; } && echo "$u" > "$SP/vram_peak"
    m=$(mem_avail_mib)
    [ -n "$m" ] && { [ ! -f "$SP/mem_min" ] || [ "$m" -lt "$(cat "$SP/mem_min")" ] 2>/dev/null; } && echo "$m" > "$SP/mem_min"
    rss=$(awk '/VmRSS:/{print int($2/1024)}' "/proc/$MPID/status" 2>/dev/null)
    if [ -n "$rss" ] && [ "$rss" -gt "$RSS_CAP_MB" ]; then
      iso "RSS-CAP-BREACH rss=${rss}MiB — stopping the unit inside its own cgroup"
      systemctl --user stop "$PRESET_ID.service"; echo 1 > "$SP/rss_breach"; break
    fi
    for pid in $(compute_pids); do
      is_descendant "$pid" "$MPID" && continue
      case "$seen" in *" $pid "*) continue ;; esac
      seen="$seen$pid "
      touch "$SP/contam"
      iso "CONTAMINATION foreign_pid=$pid comm=$(cat "/proc/$pid/comm" 2>/dev/null || echo '?') main_pid=$MPID"
    done
    sleep 5
  done
) & WD_PID=$!

# Journal slot lines (build 9784 pattern: raw slot/WARN lines + derived mapping).
{
  echo '# raw build 9784 server log lines (systemd journal):'
  journalctl --user -u "$PRESET_ID.service" --no-pager -o cat 2>/dev/null \
    | grep -hoE 'initializing slots, n_slots = [0-9]+|new slot, n_ctx = [0-9]+|n_ctx_seq \([0-9]+\) (<|>) n_ctx_train \([0-9]+\)|kv_unified + = (true|false)' | sort -u || true
  echo '# normalised / derived (n_ctx_seq == per-slot ctx with kv_unified false):'
  seq_line=$(journalctl --user -u "$PRESET_ID.service" --no-pager -o cat 2>/dev/null \
    | grep -hoE 'n_ctx_seq \([0-9]+\)' | tail -1 | grep -oE '[0-9]+')
  if [ -n "$seq_line" ]; then
    echo "n_ctx_slot = $seq_line"
    [ "$seq_line" = "$SLOT_CTX" ] && echo "kv_unified = 'false'  # derived: n_ctx_seq $seq_line == pool $POOL / n_slots 4 (partition path)"
  fi
} > "$OUT/journal_${PRESET_ID}.txt"
iso "JOURNAL $PRESET_ID: $(tr '\n' ' ' < "$OUT/journal_${PRESET_ID}.txt" | cut -c1-200)"

# Needles 3/3 at depth 0.1/0.5/0.9 at the slot ctx, against the member directly.
: > "$OUT/needles_${PRESET_ID}.jsonl"; : > "$OUT/needle_err_${PRESET_ID}.log"
for depth in 0.1 0.5 0.9; do
  "$SAFE_RUN" --mem 2G --time 3600 -- \
    uv run python -I "$NEEDLE_PY" "$PORT" "$SLOT_CTX" --depth "$depth" --n-predict 1024 \
    >> "$OUT/needles_${PRESET_ID}.jsonl" 2>> "$OUT/needle_err_${PRESET_ID}.log" \
    || iso "NEEDLE_FAIL depth=$depth"
done
nfound=$(grep -c '"found": true' "$OUT/needles_${PRESET_ID}.jsonl" 2>/dev/null); nfound=${nfound:-0}
iso "NEEDLES $nfound/3"

# 4-concurrent THROUGH THE ROUTER (model=<preset-id>): wait on curl PIDs only.
c4_pids=""
for i in 1 2 3 4; do
  curl -s -o "$SP/c4_$i.json" -m 600 "http://127.0.0.1:$LAN_PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$PRESET_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK-$i\"}],\"max_tokens\":256}" \
    -w '%{http_code}' > "$SP/c4_$i.code" &
  c4_pids="$c4_pids $!"
done
for p in $c4_pids; do wait "$p" 2>/dev/null; done
{
  echo "{\"ts\": \"$(ts)\", \"model\": \"$PRESET_ID\", \"via\": \"router:$LAN_PORT\", \"results\": ["
  first=1
  for i in 1 2 3 4; do
    c=$(cat "$SP/c4_$i.code" 2>/dev/null)
    [ "$first" = "1" ] || echo ","
    first=0
    printf ' {"req": %s, "status": %s}' "$i" "${c:-0}"
  done
  echo ""
  echo "]}"
} > "$OUT/concurrency_router.json"
iso "CONC4 through router: $(tr -d '\n ' < "$OUT/concurrency_router.json" | cut -c1-120)"

[ -n "$WD_PID" ] && { kill "$WD_PID" 2>/dev/null; wait "$WD_PID" 2>/dev/null; WD_PID=""; }
vpeak=$(cat "$SP/vram_peak" 2>/dev/null || echo NA)
mem_min=$(cat "$SP/mem_min" 2>/dev/null || echo "$ma")
iso "VRAM member idle=$(gpu_used_mib) MiB peak=${vpeak} MiB; MemAvailable min=${mem_min} MiB"
[ "$vpeak" != "NA" ] && [ "$vpeak" -le "$VRAM_BAR_MB" ] || iso "VRAM-BAR-MISS peak=${vpeak} > $VRAM_BAR_MB (frozen: >= 1000 MiB free of 16380)"
[ "$mem_min" -ge "$MEM_FLOOR_MIB" ] || iso "MEMFLOOR-DIP min=${mem_min} < $MEM_FLOOR_MIB MiB"
[ "$DRY_RUN" = "1" ] || printf '%s\t%s\t%s\t%s\n' "$(ts)" "$PRESET_ID" "$(gpu_used_mib)" "$vpeak" >> "$OUT/vram_peak.tsv"
[ -f "$SP/rss_breach" ] && iso "RSS-CAP-BREACH recorded (fit bar miss)"
[ -f "$SP/contam" ] && iso "CONTAMINATION recorded — re-run after removing the consumer"

# ---- swap back: "model": "code" returns the incumbent --------------------------
iso "SWAP_BACK requesting model=code through the router"
code_back=$(curl -s -o "$SP/swap_back.json" -w '%{http_code}' -m 900 \
  "http://127.0.0.1:$LAN_PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"code","messages":[{"role":"user","content":"Reply OK"}],"max_tokens":32}' 2>/dev/null)
iso "SWAP_BACK code=$code_back"
[ "$code_back" = "200" ] || iso "SWAP_BACK-WARN code=$code_back"
code_inc2=$(curl -s -o /dev/null -w '%{http_code}' -m 300 "http://127.0.0.1:$INC_PORT/health" 2>/dev/null)
iso "SWAP_BACK incumbent :$INC_PORT /health=$code_inc2"
[ "$code_inc2" = "200" ] && SWAPPED_BACK=1
[ "$SWAPPED_BACK" = "1" ] || die "swap back to the incumbent failed"

# ---- k3s rollback proof: router + member down -> the gemma pod serves ---------
iso "ROLLBACK stopping router + member; scaling the k3s gemma pod up"
systemctl --user stop "$ROUTER.service" 2>/dev/null
systemctl --user stop "$PRESET_ID.service" 2>/dev/null
systemctl --user stop "$INC.service" 2>/dev/null
sleep 5
kubectl -n "$NS_GEMMA" scale deploy "$DEPLOY_GEMMA" --replicas=1 >> "$SP/rollback.log" 2>&1 || die "scale up gemma for rollback failed"
code_k3s=000
for i in $(seq 1 60); do
  code_k3s=$(curl -s -o /dev/null -w '%{http_code}' -m 10 "http://127.0.0.1:$K3S_GEMMA_PORT/health" 2>/dev/null)
  [ "$code_k3s" = "200" ] && break
  sleep 5
done
iso "ROLLBACK k3s gemma NodePort :$K3S_GEMMA_PORT /health=$code_k3s"
[ "$code_k3s" = "200" ] && ROLLBACK_PROVEN=1
[ "$ROLLBACK_PROVEN" = "1" ] || iso "ROLLBACK-WARN: pod not healthy — check pod events (UnexpectedAdmissionError = VRAM still held)"
kubectl -n "$NS_GEMMA" scale deploy "$DEPLOY_GEMMA" --replicas="${K3S_GEMMA_PRE:-0}" >> "$SP/rollback.log" 2>&1

iso "RUN_END newXids=$(journalctl -k --since '-3 hours' --no-pager 2>/dev/null | grep -cE 'NVRM: Xid|GSP-RM error log: Xid' | awk -v b="$XID_BASE" '{print $1-b}') contamination=$(grep -c CONTAMINATION "$ISO")"
restore

cat <<'EOF'

############################################################################
# REMINDER (operator):
#   1. Restore ran on exit; RESTORE_ONLY=1 re-runs it.
#   2. Artifacts for G5: journal_<preset>.txt, needles_<preset>.jsonl,
#      concurrency_router.json, isolation.log, vram_peak.tsv.
#   3. newXids must be 0; contamination lines must be 0.
#   4. PII gate on the staged dir before committing.
############################################################################
EOF
