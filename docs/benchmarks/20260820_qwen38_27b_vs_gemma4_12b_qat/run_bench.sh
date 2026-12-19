#!/usr/bin/env bash
# gpumod-w9of — 2026-08-20 — Qwen3.8-27B (~3-bit) vs Gemma 4 12B QAT (~4-bit) on the
# benchmark host's 16 GB dGPU (NVIDIA GeForce RTX 4060 Ti, 16380 MiB).
#
# QUESTION: does a 27B dense model squeezed to ~3 bits beat a 12B QAT model at ~4 bits
# on the same card, on coding (L1-L5) and on world-modeling (AgentWorldBench)?
#
# ARMS (order matters — see "STATE MUTATION"):
#   1. gemma4-12b-qat-mtp-q4   QAT UD-Q4_K_XL + MTP.  NOT a gpumod service on this host:
#      it is a k3s pod (ns gemma, deploy/gemma-12b) exposed on NodePort 31107 -> pod 8080.
#      Reached purely via --base-url; run FIRST while it is already resident.
#   2. qwen38-27b-iq3xxs       UD-IQ3_XXS + MTP, NO vision, ctx 49152.  A gpumod
#      service (presets/llm/qwen38-27b-iq3xxs.yaml, port 7120) started here.
#
# The /v1 asymmetry below is REAL, not cosmetic: the coding runner's LlamaCppClient
# appends /v1/chat/completions itself, while run_agentworld_benchmark.py hands
# --base-url straight to OpenAI(base_url=...) and therefore needs the /v1 suffix.
#
# ============================ REQUIRES CONFIRM=1 =============================
# This script MUTATES CLUSTER STATE and refuses to do so unless invoked as
#   CONFIRM=1 ./run_bench.sh
# BLAST RADIUS while the Qwen arm runs (hours):
#   * Flux reconciliation is SUSPENDED CLUSTER-WIDE (Kustomization `apps`) — no drift
#     correction and no new deploys for ANY app in it until this script resumes it.
#   * The Gemma endpoint 127.0.0.1:31107 is DOWN (deploy/gemma-12b scaled to 0).
#   * The transcribe ASR service is DOWN (deploy/transcribe scaled to 0).
# Without CONFIRM=1 the script prints this plan and exits without touching anything.
# (Exception: if BOTH arms' result JSONs already exist there is nothing to free, so the
# report is regenerated with no confirmation and no mutation.)
#
# WHY FLUX MUST BE SUSPENDED FIRST — "the Flux drift-revert trap":
#   deploy/gemma-12b, deploy/gemma-26b and deploy/transcribe are FluxCD-managed
#   (Kustomization `apps`, prune enabled, ~10m reconcile). `spec.replicas` is a
#   Flux-owned field, so a bare `kubectl scale --replicas=0` is REVERTED within ~10
#   minutes and the pod grabs the card back MID-BENCHMARK. The sanctioned sequence is
#   suspend -> scale -> benchmark -> scale back -> resume -> reconcile. See the
#   cluster-setup repo's GPU-scheduling runbook.
#   `flux resume` alone only replays the LAST-FETCHED revision, so anything committed
#   during a multi-hour run would be silently skipped — hence the MANDATORY
#   `flux reconcile kustomization apps --with-source` after the resume.
#
# WHY `gpumod mode switch blank` TOO — it is about RAM, not VRAM. gpumod owns only the
# iGPU/Vulkan sidecars here (embedding 8211 + reranker 8212), so switching to blank frees
# ~0 MiB of NVIDIA VRAM. It still matters, because the binding constraint on this arm is
# HOST RAM, not VRAM: preflight RAMCheck refuses the start unless MemAvailable clears
# model_size x 0.9 + 1024 MB = 10428 x 0.9 + 1024 = 10409 MiB. (The factor is 0.9, not
# 1.1, because llamacpp.service.j2 sets GGML_CUDA_NO_PINNED=1 — see gpumod-ki89.)
# UPDATE 2026-08-21: the two gpumod iGPU sidecar units on this host (embedding 8211 +
# reranker 8212) were STOPPED AND DISABLED, because they were an exact duplicate of the
# in-cluster vulkan-sidecars Deployments (same models, quant, ports, binary, iGPU;
# measured cosine 0.9998 parity) which are scheduled on the OTHER host. Nothing consumed
# the local copies: zero ESTABLISHED connections, zero HTTP requests in 7 days of journal,
# and the only real consumer reaches the cluster Service by DNS. MEASURED effect of
# retiring them: MemAvailable 10.02 -> 11.51 GiB (+1.49 GiB), which by itself clears the
# RAMCheck floor. So `gpumod mode switch blank` should now be a NO-OP on this host, and it
# is kept purely as a determinism guard for the case where some gpumod service is left
# resident. Do not re-enable those units to "restore" anything.
#
# Contributions to MemAvailable, measured. Note the distinction: a unit's cgroup
# MemoryCurrent includes its PAGE CACHE, which is already reclaimable, so it overstates
# what stopping the unit returns. Budget on the anonymous share:
#   iGPU sidecars   MemoryCurrent 1517 MiB   anon (PSS) ~728 MiB   -> now retired
#   gemma-12b pod   host RSS      1704 MiB   (weights live in VRAM; host RSS is modest)
#   transcribe pod  host RSS       326 MiB
# Switch to blank, then switch BACK to whatever mode was active (captured before the
# mutation and recorded in the breadcrumb; the default is now `blank`, not a sidecar mode).
#
# THE BIGGEST CONSUMER ON THIS HOST IS NOT THE MODELS — it is the operator's own dev
# tooling. Measured by PSS: code-server + Claude extensions 3.34 GiB across 40 processes,
# MCP servers 2.16 GiB across 52, Claude CLI sessions 0.70 GiB, desktop GUI 0.85 GiB
# (gnome-software alone 506 MiB on a headless box). That is ~6 GiB, an order of magnitude
# more than the sidecars. If MemAvailable will not clear the RAMCheck floor after the
# three isolation steps, closing code-server browser tabs and stray MCP servers frees far
# more than anything this script can do — and those are ALSO the GPU-endpoint clients the
# benchmark-isolation rule says to shut down anyway.
#
# WHY BOTH DEPLOYMENTS: transcribe is a SCHEDULER-INVISIBLE GPU consumer — it requests
# no nvidia.com/gpu, it gets the card via runtimeClassName + NVIDIA_VISIBLE_DEVICES=all.
# Scaling gemma alone therefore never frees the whole card. `kill` on its process is
# WRONG: kubelet restarts it mid-run. Only `kubectl scale` (after suspend) works.
#
# WHY THE SCALE-UP IS GATED ON REAL FREE VRAM, NOT A TIMER: scaling a GPU deployment up
# while the card is still held yields UnexpectedAdmissionError and, with strategy
# Recreate, an UNBOUNDED failed-pod cascade (a real incident reached 3,953 dead pods).
# Suspending Flux does NOT prevent it — the deployment controller retries admission on
# its own. Manual cleanup if it ever happens:
#   kubectl delete pods -n <ns> --field-selector=status.phase=Failed --force --grace-period=0
#
# LEAVE ALONE (deliberately not touched by this script):
#   * deploy/gemma-26b — DECLARED 0. Exactly one of 12b/26b may run; never "restore" it
#     to 1. gpt-sovits is declared 0 and is not Flux-managed either.
#   * dcgm-exporter (ns monitoring, DaemonSet) — negligible read-only telemetry, and it
#     is what feeds the VRAM dashboard the operator watches this run on.
#   * the vulkan-embedding / vulkan-reranker sidecars and the host's iGPU/Vulkan user
#     units — they run on the AMD iGPU and consume ZERO NVIDIA VRAM.
#   * gemma-pod-gc CronJob — only deletes Failed-phase pods in ns gemma; cannot fight
#     the restore. NEVER add a `kubectl --request-timeout` flag to anything here: that
#     flag silently broke that CronJob for six days.
#   * NEVER pass `--compact-memory` to nvidia-smi on this host: kernel 6.8 + NVIDIA hits
#     a kernel BUG in mm/migrate.c.
#
# RESUMABLE: each suite is skipped when its result JSON already exists AND VALIDATES.
# Existence alone is NOT enough: both runners catch every per-level/per-sample exception
# and still write a complete, well-formed JSON. A run where llama-server died mid-way
# (this host's documented cudaHostAlloc-freeze / OOM failure mode) therefore leaves a
# file full of `ERROR:` responses and all-zero scores, which a bare -f test would treat
# as a finished arm — publishing ~0/100 against Gemma's 100/100 as if it were real. So
# every result file is payload-checked with jq before it is allowed to skip an arm:
#   $OUT/result_<arm>.json                 coding      (needs iterations, mean>0, sane TPS)
#   $OUT/result_agentworld_<arm>.json      AgentWorld  (needs n_scored>0, summary.overall.n>0)
# An invalid file is reported by name with the reason, and the arm is re-run.
# The SAME check gates the REPORT, not just the skip. If an arm is still invalid after
# being re-run, its file is passed to the generator anyway — silently dropping an arm is
# its own kind of lie, and `coding_valid` also rejects a genuine 0/100 — but it earns a
# DATA INTEGRITY caveat naming the file, so the flaw travels with the README instead of
# living only as one `!!` line buried in a multi-hour run log.
#
# HOW TO ABORT: send `kill -TERM <pid>`, do NOT press Ctrl-C. Ctrl-C sends SIGINT to the
# whole process group, and a SECOND Ctrl-C arriving while the restore epilogue is running
# kills the shell mid-restore — leaving Flux suspended cluster-wide and both deployments
# at 0 replicas. The restore blocks INT/TERM once it starts, but it cannot survive being
# killed twice before it gets going. If that ever happens (or on SIGKILL / a reboot),
# recover with:  RESTORE_ONLY=1 ./run_bench.sh
# A breadcrumb under ${XDG_STATE_HOME:-$HOME/.local/state}/gpumod/ records the
# Kustomization and both pre-run replica counts, so the restore does not depend on this
# shell still being alive. It is deliberately OUTSIDE the repo (this remote is public, and
# a committed breadcrumb would make every future run refuse to start). A stale breadcrumb
# makes a fresh run refuse to start until RESTORE_ONLY=1 has cleared it.
#
# SMOKE TEST FIRST — strongly recommended before committing hours:
#   CONFIRM=1 SMOKE=1 ./run_bench.sh
# 1 iteration, 1 AgentWorld sample per domain, results written to $BENCH_DIR/smoke/ so
# they can never satisfy the resumability check for the real run, and no report is
# generated. One smoke run resolves four things a static review cannot: the MEASURED
# vram_mb, whether the Qwen preflight actually passes at the projected 14350, whether
# llama-server accepts max_tokens at ctx 49152, and Qwen3.8's real <think> output shape
# (inspect $BENCH_DIR/smoke/artifacts/**/L*_response.txt for unterminated <think>).
#
# CONTAMINATION DEFENCES (bounded and loud, never sleep-and-hope):
#   - free_card blocks until the card is genuinely empty AND free VRAM clears the floor
#     the Qwen preflight needs; it ABORTS the arm otherwise.
#   - assert_gpu_apps_at_most re-verifies exclusivity immediately BEFORE each arm's
#     suites, not just once in the preamble.
#   - wait_zfs_quiet blocks (bounded, 900s) before each arm if a ZFS snapshot run is in
#     flight: sanoid fires HOURLY here and was measured running >11 minutes, and a
#     snapshot run coinciding with GPU work is the documented trigger for this host's
#     SILENT freeze class. The timer is deliberately NOT masked — masking the background
#     task is the wrong fix; the watchdog logs ZFS-OVERLAP so a TPS dip can be correlated.
#   - a background watchdog re-checks every 60s during each arm and prints a loud
#     CONTAMINATION warning. It does NOT abort — a spurious kill of a multi-hour run is
#     worse than a flagged number. Grep the run log for "WATCHDOG" before trusting TPS.
#
# COMPARABILITY (do not "improve" any of these without re-baselining — they are the
# caveats the generated README carries):
#   - NOT iso-config. Gemma runs the pod's live operating point (--spec-draft-n-max 4,
#     --parallel 2, --cont-batching, ctx 262144, --flash-attn on, q8_0 KV, --no-mmap);
#     Qwen runs the minimal Unsloth recipe (ctx 49152, f16 KV, no FA flag,
#     --spec-draft-n-max 2, --parallel 1, GGML_CUDA_NO_PINNED=1 from the gpumod template).
#     That Gemma operating point is NOT presets/llm/gemma4-12b-qat-mtp-q4.yaml — the pod
#     is configured outside gpumod.
#   - NOT iso-build. Qwen: host llama.cpp b9784 (8be759e6f), built 2026-06-24.
#     Gemma: the pod's own build b9994-14d3ba45f (from GET /props -> build_info).
#     The report generator's auto-detected Setup row probes ~/bin/llama-server and will
#     therefore show only the Qwen arm's build.
#   - NOT iso-quant: UD-IQ3_XXS (~3-bit) vs QAT UD-Q4_K_XL (near-bf16). That IS the
#     research question, but it means a Qwen loss says nothing about Qwen3.8 as a model.
#   - NOT iso-sampler, by design: Qwen THINKING_CODING (temp 0.6) client-side for
#     cross-benchmark comparability with every prior Qwen arm; Gemma GEMMA_CODING
#     (temp 1.0 + rep-pen 1.05).
#   - The coding suite is SATURATED for Gemma (100/100 across 15 iters on the 20260626
#     run), so it cannot show Qwen3.8 as better — only equal or worse. The real
#     separator is AgentWorldBench.
#   - MAXTOK=16384 for BOTH arms. llama.cpp b9784 has --context-shift DISABLED by
#     default, so prompt + generation must fit inside ctx. Both arms share one value
#     because giving Gemma 32768 and Qwen 16384 would let Qwen lose on truncation — a
#     harness artefact, not a model property. Kept at 16384 rather than raised with the
#     new ctx so this run stays one variable away from the previous attempt.
#   - ITERS=3 (TPS-focused, wide CI — not a quality verdict) and SAMPLE=4 for BOTH arms.
#     SAMPLE=4 differs from the --sample 2 of the 20260625/20260729 runs, so AgentWorld
#     numbers here are NOT comparable to those.
#   - Gemma TPS from the 20260626 run (159.5) is 4090-era and must NOT be reused; both
#     TPS numbers here are 4060 Ti numbers.
#
# OPEN ASSUMPTION (gpumod-w9of §F.1): the Qwen arm uses normalizer=None, i.e. the suite
# default CodeAnswerNormalizer. Qwen3.8 enables thinking via its own chat template rather
# than --chat-template-kwargs, so if the artifacts show empty or <think>-polluted answers
# the fix is a NEW normalizer in src/gpumod/benchmarks/normalizers.py — not a runner edit.
# Also: the generated "Models tested" sampler column is known-buggy for LAGUNA_CODING
# (gpumod-b402, cosmetic); THINKING_CODING resolves correctly, so this run is unaffected.
#
# set -euo pipefail is DELIBERATELY NOT USED: a failing arm must not abort the others,
# and the restore epilogue must run every statement even after an earlier one fails.
set +e
cd "$(git rev-parse --show-toplevel)" || exit 1
export PYTHONUNBUFFERED=1

# REQUIRED for the Qwen arm to start at all. The preset declares an honest vram_mb 14350
# plus an honest mtp_overhead_mb 993 (the drafter's real size, gpumod-aqap); at gpumod's
# default 512 MB margin that totals 15855 against ~15806 MiB free and ExecStartPre REFUSES.
# 256 still leaves a genuine cushion — it is not the 0 the old flat-1500 constant would have
# forced.
#
# CAREFUL: exporting it here is NOT sufficient, and that is not obvious. `gpumod service
# start` shells out to `systemctl --user start`, and the unit's `ExecStartPre=gpumod
# preflight all` therefore runs under the SYSTEMD USER MANAGER's environment, which does not
# inherit this shell's. The export below only covers gpumod invocations made directly by this
# script; the unit needs `systemctl --user set-environment`, done in preflight_env_set()
# below and undone in cleanup() so no global state outlives the run.
VRAM_MARGIN_MB=${GPUMOD_VRAM_SAFETY_MARGIN_MB:-256}
export GPUMOD_VRAM_SAFETY_MARGIN_MB="$VRAM_MARGIN_MB"

BENCH_DIR=docs/benchmarks/20260820_qwen38_27b_vs_gemma4_12b_qat

# Breadcrumb lives in the XDG state dir, NOT in the repo. It must survive a reboot (so
# $TMPDIR is out) but must never be committable: this repo's remote is PUBLIC, and a
# committed breadcrumb would make every future run of this script refuse to start for
# everyone. Outside the tree it needs no .gitignore entry and cannot be staged by accident.
BREADCRUMB_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/gpumod"
BREADCRUMB="$BREADCRUMB_DIR/bench-w9of.mutated"
mkdir -p "$BREADCRUMB_DIR"

ITERS=${ITERS:-3}       # both arms, same count or the coding comparison is not apples-to-apples
SAMPLE=${SAMPLE:-4}     # AgentWorldBench samples per domain
MAXTOK=${MAXTOK:-16384} # both arms; see the MAXTOK note under COMPARABILITY above
FLUX_KS=${FLUX_KS:-apps}                # the Kustomization that owns the GPU deployments

# SMOKE: 1 iteration into a throwaway subdir, so a smoke result can never be mistaken for
# a real one by the resumability check, and no report is generated.
if [ "${SMOKE:-0}" = "1" ]; then
  OUT="${OUT:-$BENCH_DIR/smoke}"; ITERS=1; SAMPLE=1
  echo "### SMOKE MODE: ITERS=1 SAMPLE=1 OUT=$OUT — no report will be generated"
else
  OUT="$BENCH_DIR"
fi
mkdir -p "$OUT"

# These two are the anti-cascade guards. They are CLAMPED because the obvious operator
# reaction to a restore that looks stuck is to raise IDLE_USED_MB — and IDLE_USED_MB
# large enough makes wait_card_empty return instantly, so restore_card scales a GPU
# deployment up onto a still-held card and triggers the unbounded failed-pod cascade
# described above. Refusing the override is strictly safer than honouring it.
# 15599 is not a cushion, it is EXACTLY what VRAMCheck computes for this preset:
# vram_mb 14350 + the preset's mtp_overhead_mb 993 + GPUMOD_VRAM_SAFETY_MARGIN_MB 256,
# compared against nvidia-smi memory.FREE (vram_check.py: required_with_margin <= free_mb).
# A lower floor here does not make the arm more likely to run — it just moves the identical
# refusal from this fail-fast gate (seconds, clear message) to ExecStartPre minutes later.
FREE_FLOOR_MB=${FREE_FLOOR_MB:-15599}   # = 14350 declared + 993 MTP + 256 margin
IDLE_USED_MB=${IDLE_USED_MB:-300}       # "card is genuinely empty" ceiling, per the runbook
case "$FREE_FLOOR_MB" in ''|*[!0-9]*) echo "!! FREE_FLOOR_MB must be an integer"; exit 1 ;; esac
case "$IDLE_USED_MB"  in ''|*[!0-9]*) echo "!! IDLE_USED_MB must be an integer";  exit 1 ;; esac
if [ "$IDLE_USED_MB" -gt 2000 ]; then
  echo "!! REFUSING IDLE_USED_MB=$IDLE_USED_MB (>2000): that defeats the scale-up guard"
  echo "!! and risks the unbounded failed-pod cascade. Free the card instead."; exit 1
fi
if [ "$FREE_FLOOR_MB" -lt 14000 ]; then
  echo "!! REFUSING FREE_FLOOR_MB=$FREE_FLOOR_MB (<14000): the Qwen preflight needs 15599"
  echo "!! MiB free, so a lower floor just moves the failure from here to preflight."; exit 1
fi

# Watchdog floor for MemAvailable during an arm. Not a hard gate (preflight already ran);
# this only flags that the run's conditions changed underneath it. Set a little under the
# RAMCheck floor so it fires on a real regression, not on normal page-cache breathing.
RAM_WATCH_FLOOR_MB=${RAM_WATCH_FLOOR_MB:-9000}
case "$RAM_WATCH_FLOOR_MB" in ''|*[!0-9]*) echo "!! RAM_WATCH_FLOOR_MB must be an integer"; exit 1 ;; esac

# Time-bound every cluster call: an unreachable API server must not hang the script
# WHILE IT HOLDS THE SUSPEND. External `timeout`, deliberately NOT kubectl's own
# --request-timeout — that flag silently broke the gemma-pod-gc CronJob for six days.
KC() { timeout 120 kubectl "$@"; }
FX() { timeout 120 flux "$@"; }

GEMMA_KEY=gemma4-12b-qat-mtp-q4
GEMMA_URL=http://127.0.0.1:31107          # coding runner appends /v1/chat/completions
GEMMA_URL_V1=http://127.0.0.1:31107/v1    # agentworld passes this straight to OpenAI()

QWEN_KEY=qwen38-27b-iq3xxs
QWEN_PORT=7120
QWEN_URL=http://localhost:7120
QWEN_URL_V1=http://localhost:7120/v1

# ------------------------------------------------- preflight environment (unit-scoped)
# The unit's ExecStartPre runs under the systemd user manager, so the margin override has to
# be put THERE, not just in this shell. Set as late as possible (only once we are actually
# about to start the service) and always cleared in cleanup(), because `set-environment`
# mutates the user manager for every later unit too — leaking it would silently relax the
# VRAM safeguard for unrelated services long after this benchmark finished.
preflight_env_set() {
  systemctl --user set-environment "GPUMOD_VRAM_SAFETY_MARGIN_MB=$VRAM_MARGIN_MB" 2>/dev/null &&
    echo "preflight env: GPUMOD_VRAM_SAFETY_MARGIN_MB=$VRAM_MARGIN_MB set in the user manager" ||
    echo "!! could not set GPUMOD_VRAM_SAFETY_MARGIN_MB in the user manager — preflight will"
  return 0
}
preflight_env_clear() {
  systemctl --user unset-environment GPUMOD_VRAM_SAFETY_MARGIN_MB 2>/dev/null
  return 0
}

# ---------------------------------------------------------------- GPU state helpers
gpu_app_count() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | awk 'END{print NR}'; }
# process_name is a full path, so mask $HOME: run logs get pasted into beads and READMEs,
# and this repo's remote is PUBLIC. (.gitignore covers *.log, nothing covers a paste.)
gpu_apps_detail() { nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader | sed "s|$HOME|\$HOME|g"; }
gpu_used_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

log_card() {  # $1=label — this is how the operator gets the MEASURED vram_mb
  echo "--- VRAM after load $1 ---"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  echo "--- GPU compute apps ---"; gpu_apps_detail
  echo "--- free RAM ---"; free -g | awk '/Mem/{print "available:", $7, "GiB"}'
}

# Bounded poll for "the card is genuinely empty". $1=label. Returns 1 on timeout.
wait_card_empty() {
  local used i
  # Progress on EVERY poll. A silent 300s wait here is what makes an operator think the
  # script has hung and press Ctrl-C a second time — which is the one thing that can
  # kill the restore epilogue mid-flight.
  echo "waiting for the card to empty ($1) — up to 300s. This is NORMAL; do NOT Ctrl-C."
  for i in $(seq 1 60); do
    used="$(gpu_used_mb)"
    if [ "${used:-99999}" -le "$IDLE_USED_MB" ]; then
      echo "card empty ($1) at $(date +%T): used=${used} MiB <= $IDLE_USED_MB"
      return 0
    fi
    echo "  ... $((i * 5))s ($1): used=${used:-?} MiB, waiting for <= $IDLE_USED_MB"
    sleep 5
  done
  echo "!! card still held after 300s ($1): used=${used:-?} MiB > $IDLE_USED_MB"
  gpu_apps_detail
  return 1
}

# ZFS snapshot guard. CLAUDE.md's host-stability section names a scheduled background task
# (ZFS snapshots, cron) coinciding with GPU work as the trigger for SILENT host freezes —
# no kernel log, no OOM, hard reboot required — because it fragments physical pages out
# from under the NVIDIA driver. On this host sanoid.timer fires HOURLY and a run was
# measured taking >11 minutes with a child `zfs get` at 1.28 GiB RSS, so a multi-hour
# benchmark will overlap it repeatedly.
#
# We deliberately do NOT mask or disable the timer: CLAUDE.md is explicit that masking the
# background task is the wrong fix ("it will be different next time"). Instead: wait for a
# snapshot run to finish before starting an arm, and log overlaps so a TPS anomaly can be
# correlated after the fact rather than silently believed.
zfs_snapshot_busy() { pgrep -x sanoid >/dev/null 2>&1 || pgrep -f 'zfs (get|snapshot|destroy)' >/dev/null 2>&1; }

wait_zfs_quiet() {  # $1=label. Bounded; warns and proceeds rather than aborting the run.
  local i
  zfs_snapshot_busy || return 0
  echo "ZFS snapshot activity in progress ($1) — waiting up to 900s before starting the arm."
  echo "  (hourly sanoid.timer; overlapping it risks the documented silent-freeze class)"
  for i in $(seq 1 180); do
    sleep 5
    if ! zfs_snapshot_busy; then
      echo "ZFS quiet after $((i * 5))s ($1)"; return 0
    fi
  done
  echo "!! ZFS STILL BUSY after 900s ($1) — proceeding anyway, but this arm overlaps a"
  echo "!! snapshot run. Treat its TPS with suspicion and grep the log for ZFS-OVERLAP."
  return 1
}

assert_gpu_apps_at_most() {  # $1=max expected apps  $2=label. Re-checked per arm.
  local n
  n="$(gpu_app_count)"
  if [ "${n:-99}" -gt "$1" ]; then
    echo "!! EXCLUSIVITY FAIL ($2): $n GPU compute apps, expected <= $1. Something took"
    echo "!! the card back (Flux drift-revert? another agent?). Numbers would be"
    echo "!! contaminated — skipping this arm."
    gpu_apps_detail
    return 1
  fi
  echo "exclusivity OK ($2): $n GPU compute app(s), <= $1"
  return 0
}

WATCHDOG_PID=""
watchdog() {  # $1=max expected apps — WARNS ONLY, never aborts a multi-hour run
  while :; do
    sleep 60
    local n
    n="$(gpu_app_count)"
    if [ "${n:-0}" -gt "$1" ]; then
      echo "!! WATCHDOG $(date +%T): $n GPU compute apps (expected <= $1) — RESULTS MAY BE CONTAMINATED"
      gpu_apps_detail
    fi
    # RAM, not VRAM, is the binding constraint on this host, and the things that can eat it
    # mid-run are INVISIBLE to the GPU-app count: the in-cluster vulkan sidecars use a
    # `preferred` node affinity with IgnoredDuringExecution, so if one of them restarts
    # (they have been OOMKilled before) it can land HERE and stay, adding ~1.5 GiB and
    # iGPU contention without ever touching NVIDIA VRAM. Dev tooling (code-server tabs,
    # MCP servers) can do the same. Watch MemAvailable directly.
    local avail
    avail="$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
    if [ "${avail:-99999}" -lt "$RAM_WATCH_FLOOR_MB" ]; then
      echo "!! RAM-PRESSURE $(date +%T): MemAvailable ${avail} MiB < $RAM_WATCH_FLOOR_MB MiB."
      echo "!! Something took RAM mid-run. Top anonymous consumers (PSS is the honest metric,"
      echo "!! RSS double-counts shared pages):"
      ps -eo rss=,pid=,args= --sort=-rss 2>/dev/null | head -5 | sed "s|$HOME|\$HOME|g" | sed 's/^/!!   /'
      echo "!! Also check whether an in-cluster vulkan sidecar was rescheduled onto this host."
    fi
    # Not a contamination abort, but the single most likely explanation for a TPS dip or a
    # silent freeze on this host. Recorded so it can be correlated afterwards.
    if zfs_snapshot_busy; then
      echo "!! ZFS-OVERLAP $(date +%T): a ZFS snapshot run is active during this arm —"
      echo "!! expect a TPS dip around this timestamp, and see the host-stability notes."
    fi
  done
}
watchdog_start() { watchdog "$1" & WATCHDOG_PID=$!; }
watchdog_stop() { [ -n "$WATCHDOG_PID" ] && kill "$WATCHDOG_PID" 2>/dev/null; WATCHDOG_PID=""; }

# ------------------------------------------------------------ result validation
# Existence is NOT completion. Both runners swallow every per-item exception and still
# write a well-formed JSON, so a run whose server died yields a file of `ERROR:`
# responses with all-zero scores (verified: pointing the coding runner at a dead port
# produces exactly that, plus a nonsense four-digit TPS). Treating that as a finished
# arm would publish it as a real measurement, so validate the payload.
coding_valid() {  # $1=path
  [ -f "$1" ] || return 1
  jq -e '(.iterations | length) > 0
         and ((.summary.stats.mean // 0) > 0)
         and (([.iterations[].metrics.mean_tps // 0] | max) > 0)
         and (([.iterations[].metrics.mean_tps // 0] | max) < 1000)' "$1" >/dev/null 2>&1
}
aw_valid() {  # $1=path
  [ -f "$1" ] || return 1
  jq -e '((.n_scored // 0) > 0) and ((.summary.overall.n // 0) > 0)' "$1" >/dev/null 2>&1
}
# Explain, by name, why a present file is not being honoured — otherwise the operator
# sees a silent re-run of an arm they believe already finished.
report_invalid() {  # $1=path $2=kind
  [ -f "$1" ] || return 0
  echo "!! $1 EXISTS but FAILED the $2 payload check — treating this arm as unfinished."
  echo "!! Most likely the server died mid-run (cudaHostAlloc freeze / OOM) and the"
  echo "!! runner wrote a file of ERROR responses. Delete it to re-run cleanly:  rm $1"
  echo "!! (If the model genuinely scored zero, that file must be accepted by hand.)"
}

# `command -v` is free and side-effect-free, so it may run before the confirmation gate;
# the actual `claude -p` network probe costs a judge call and up to 60s and therefore
# must not fire for someone who is only reading the plan. Real probe is after the gate.
JUDGE_CLI=0
command -v claude >/dev/null 2>&1 && JUDGE_CLI=1
JUDGE_OK=0

arm_done() {  # $1=arm key — true when nothing is left to run for this arm
  coding_valid "$OUT/result_$1.json" || return 1
  [ "$JUDGE_OK" = "1" ] || return 0
  aw_valid "$OUT/result_agentworld_$1.json"
}
# Pre-gate variant: JUDGE_OK is not known yet, so assume the AgentWorld suite is wanted
# whenever the CLI exists. Erring this way can only ask for confirmation that turns out
# to be unnecessary — it can never skip a needed confirmation, and the arm guards below
# still prevent any mutation when there is genuinely nothing to run.
arm_done_conservative() {  # $1=arm key
  coding_valid "$OUT/result_$1.json" || return 1
  [ "$JUDGE_CLI" = "1" ] || return 0
  aw_valid "$OUT/result_agentworld_$1.json"
}

# ------------------------------------------------------- confirmation gate (rule 5)
# Suspending `apps` and scaling two deployments to 0 is the OPERATOR's call, not a side
# effect of running a benchmark. Only the Qwen arm needs the card, so a pure report
# regeneration (both arms already done) needs no confirmation and mutates nothing.
NEEDS_CARD=0
arm_done_conservative "$QWEN_KEY" || NEEDS_CARD=1
if [ "$NEEDS_CARD" = "1" ] && [ "${CONFIRM:-0}" != "1" ]; then
  cat <<EOF

REFUSING TO RUN — this would mutate cluster state. Re-run as:  CONFIRM=1 $0

It would:
  1. flux suspend kustomization $FLUX_KS      (pauses reconciliation CLUSTER-WIDE)
  2. kubectl -n gemma      scale deploy/gemma-12b  --replicas=0   (:31107 goes DOWN)
  3. kubectl -n transcribe scale deploy/transcribe --replicas=0   (ASR goes DOWN)
  4. wait for the card to be genuinely empty, then run the $QWEN_KEY arm (hours)
  5. restore both replica counts, then flux resume + flux reconcile --with-source

deploy/gemma-26b (declared 0) is never touched. Set CONFIRM=1 only if you are willing
to have the Gemma endpoint and transcribe down for the duration.
EOF
  exit 1
fi

# ------------------------------------------ post-gate setup (nothing above mutates)
if [ "$JUDGE_CLI" = "1" ] && echo ping | timeout 60 claude -p >/dev/null 2>&1; then
  JUDGE_OK=1; echo "judge: claude -p reachable -> full agentworld arm"
else
  echo "judge: claude -p NOT reachable -> coding-only, agentworld descoped"
fi

# ------------------------------------------------- breadcrumb / RESTORE_ONLY path
# The breadcrumb is the only thing that makes the cluster recoverable after SIGKILL, a
# reboot, or a Ctrl-C that lands twice: the replica counts live in a FILE, not just in
# this shell's variables.
read_breadcrumb() {
  [ -f "$BREADCRUMB" ] || return 1
  # shellcheck disable=SC1090
  . "$BREADCRUMB" 2>/dev/null || return 1
  [ -n "${BC_FLUX_KS:-}" ] || return 1
  FLUX_KS="$BC_FLUX_KS"
  GEMMA_REPLICAS="${BC_GEMMA_REPLICAS:-1}"
  TRANSCRIBE_REPLICAS="${BC_TRANSCRIBE_REPLICAS:-1}"
  MODE_BEFORE="${BC_MODE_BEFORE:-}"
  return 0
}

# RESTORE_ONLY is handled further down, immediately after restore_card is defined —
# a function cannot be called before its definition is reached.
if [ "${RESTORE_ONLY:-0}" != "1" ] && [ -f "$BREADCRUMB" ]; then
  # read_breadcrumb can fail (unsourceable file, empty BC_FLUX_KS) having assigned nothing,
  # and the pre-run snapshot that normally sets these runs LATER — so seed them here or the
  # banner below prints "gemma-12b     =  (probably still 0)" and tells the operator
  # nothing. An unparseable breadcrumb is exactly when the banner matters most.
  GEMMA_REPLICAS="<unreadable breadcrumb>"
  TRANSCRIBE_REPLICAS="<unreadable breadcrumb>"
  read_breadcrumb
  cat <<EOF

REFUSING TO RUN — a previous run left cluster state mutated and did not restore it.
Breadcrumb: $BREADCRUMB (written ${BC_WHEN:-unknown})
  kustomization = ${FLUX_KS} (probably still SUSPENDED)
  gemma-12b     = ${GEMMA_REPLICAS} (probably still 0)
  transcribe    = ${TRANSCRIBE_REPLICAS} (probably still 0)

Recover first, then re-run this script:
  RESTORE_ONLY=1 $0
EOF
  exit 1
fi

# --------------------------------------- pre-run declared replica snapshot (rule 3)
# Read the DECLARED counts BEFORE suspending Flux so the restore puts the cluster back
# the way it actually was. Fallback 1 is a hardcode and is flagged as such below.
declared_replicas() {  # $1=namespace $2=deployment
  local n
  # KC, not bare kubectl: the "time-bound every cluster call" rule applies here too. These
  # two calls run BEFORE any mutation, so an unreachable API server would otherwise hang
  # the run at startup with no output and nothing to recover.
  n="$(KC -n "$1" get deploy "$2" -o jsonpath='{.spec.replicas}' 2>/dev/null)"
  case "$n" in
    ''|*[!0-9]*) echo "1" ;;
    *) echo "$n" ;;
  esac
}
# Under RESTORE_ONLY the breadcrumb is the source of truth and read_breadcrumb overwrites
# every value computed here, so the three probes below would be pure latency (two kubectl
# round-trips plus a `uv run` startup) against a cluster we are trying to repair.
GEMMA_REPLICAS=1
TRANSCRIBE_REPLICAS=1
MODE_BEFORE=""
if [ "${RESTORE_ONLY:-0}" != "1" ]; then
  GEMMA_REPLICAS="$(declared_replicas gemma gemma-12b)"
  TRANSCRIBE_REPLICAS="$(declared_replicas transcribe transcribe)"
  # Capture the active gpumod mode BEFORE anything is switched, so the restore puts the
  # operator's own mode back rather than guessing. Empty means "could not determine" and
  # the restore says so loudly instead of switching to something invented.
  MODE_BEFORE="$(timeout 120 uv run gpumod mode status 2>/dev/null | sed -n 's/.*Active Mode:[[:space:]]*\([A-Za-z0-9_-]*\).*/\1/p' | head -1)"
  echo "pre-run gpumod mode: ${MODE_BEFORE:-<undetermined>}"
  echo "pre-run declared replicas: gemma-12b=$GEMMA_REPLICAS transcribe=$TRANSCRIBE_REPLICAS"
  echo "(a value of 1 may be the kubectl-unreachable fallback — verify at the end)"
fi

MUTATED=0     # set to 1 the instant we touch Flux; gates the whole restore epilogue
SUSPENDED=0   # set to 1 ONLY after `flux suspend` actually succeeds.
              # MUTATED is deliberately pre-set before the suspend (fail-safe: if the
              # suspend dies half-done we still want the epilogue to run), but that made
              # the epilogue claim "apps IS STILL SUSPENDED" after a suspend that never
              # succeeded — a false alarm that also printed scale-up commands for
              # deployments never scaled down, which combined with the hardcoded replica
              # fallback could talk an operator into a scale-DOWN. Hence two flags:
              # MUTATED = "run the epilogue", SUSPENDED = "there is a suspend to undo".

# Put the operator's gpumod mode back. Factored out of restore_card so the ORDER of the
# restore steps is visible at one glance, and so the "blank" and "undetermined" cases stop
# sharing one misleading message ("blank" IS a determined mode; there is just nothing to do).
restore_mode() {
  if [ -z "$MODE_BEFORE" ]; then
    echo "!! pre-run gpumod mode was NOT DETERMINED — restore it by hand if some gpumod"
    echo "!! service (e.g. an iGPU embedding/reranker sidecar) should be running."
    return 0
  fi
  if [ "$MODE_BEFORE" = "blank" ]; then
    echo "### pre-run gpumod mode was already 'blank' — nothing to restore"
    return 0
  fi
  echo "### restoring gpumod mode: $MODE_BEFORE"
  uv run gpumod mode switch "$MODE_BEFORE" ||
    echo "!! FAILED to restore mode $MODE_BEFORE — run: gpumod mode switch $MODE_BEFORE"
}

restore_card() {  # idempotent: safe to run twice, and a no-op if we never mutated
  # Once the restore starts it must FINISH. A second Ctrl-C arriving here would kill the
  # shell mid-sequence and leave Flux suspended with both deployments at 0 — worse than
  # losing the benchmark. Ignoring INT/TERM for the duration is what makes "safe to run
  # twice" actually true.
  trap '' INT TERM
  if [ "$MUTATED" != "1" ]; then
    echo "### restore_card: nothing was mutated, nothing to restore"
    return 0
  fi
  echo "### restore_card $(date +%T) — returning the host to its pre-run state"
  echo "### THIS CAN TAKE SEVERAL MINUTES AND MUST NOT BE INTERRUPTED."
  # 1. stop OUR consumer first, or the scale-up races us for the card.
  uv run gpumod service stop "$QWEN_KEY" >/dev/null 2>&1
  # 2. gate the scale-up on the card actually being free (unbounded-cascade guard).
  if wait_card_empty "before scale-up"; then
    # 3. Only NOW put the operator's mode back — never before the gate above. Modes are not
    # all iGPU-only (five of them still list NVIDIA-backed services), so a mode switch
    # ahead of wait_card_empty could take the card itself and make the gate it is supposed
    # to pass unsatisfiable — the restore would defeat its own safety check and hand the
    # operator a MANUAL ACTION REQUIRED banner it caused. Still ahead of the k8s scale-up,
    # so any sidecar RAM is already being reclaimed while the pods roll out.
    restore_mode
    # 4./5. restore the counts captured before the suspend. gemma-26b: NEVER touched.
    KC -n gemma      scale deploy/gemma-12b  --replicas="$GEMMA_REPLICAS"
    KC -n gemma      rollout status deploy/gemma-12b  --timeout=15m
    KC -n transcribe scale deploy/transcribe --replicas="$TRANSCRIBE_REPLICAS"
    KC -n transcribe rollout status deploy/transcribe --timeout=10m
    # 6./7. resume, then RECONCILE --with-source: `resume` alone replays only the
    # last-fetched revision, silently skipping anything committed during the run.
    if [ "$SUSPENDED" = "1" ]; then
      FX resume    kustomization "$FLUX_KS"
      FX reconcile kustomization "$FLUX_KS" --with-source
    else
      echo "(flux was never successfully suspended — nothing to resume)"
    fi
    # 8. verify
    echo "post-restore replicas: gemma-12b=$(KC -n gemma get deploy gemma-12b -o jsonpath='{.spec.replicas}' 2>/dev/null) transcribe=$(KC -n transcribe get deploy transcribe -o jsonpath='{.spec.replicas}' 2>/dev/null)"
    # The cluster is back: retire the breadcrumb so the next run is not refused.
    rm -f "$BREADCRUMB"
    for _ in $(seq 1 60); do
      curl -fsS "$GEMMA_URL/health" >/dev/null 2>&1 && { echo "gemma endpoint back up"; break; }
      sleep 5
    done
  else
    # Deliberate trade-off: scaling up onto a held card can cascade into thousands of
    # dead pods, which is far harder to clean up than a suspended Kustomization the
    # operator is told about right here. So we do NOT scale up and we do NOT resume
    # (a resume would make Flux perform the same unsafe scale-up itself).
    local susp_line
    if [ "$SUSPENDED" = "1" ]; then
      susp_line="Kustomization $FLUX_KS IS STILL SUSPENDED — no drift correction until resumed."
    else
      susp_line="Kustomization $FLUX_KS was never successfully suspended; nothing to resume."
    fi
    cat <<EOF
!! ============================ MANUAL ACTION REQUIRED ============================
!! The card is STILL HELD, so the scale-up was skipped to avoid an unbounded
!! failed-pod cascade. $susp_line
!! The breadcrumb $BREADCRUMB is deliberately LEFT IN PLACE so this script refuses to
!! start a new run until the cluster is back. Recover with:  RESTORE_ONLY=1 $0
!! Or by hand — free the card, then run:
!!   gpumod mode switch ${MODE_BEFORE:-blank}
!!   kubectl -n gemma      scale deploy/gemma-12b  --replicas=$GEMMA_REPLICAS
!!   kubectl -n gemma      rollout status deploy/gemma-12b  --timeout=15m
!!   kubectl -n transcribe scale deploy/transcribe --replicas=$TRANSCRIBE_REPLICAS
!!   kubectl -n transcribe rollout status deploy/transcribe --timeout=10m
!!   flux resume    kustomization $FLUX_KS
!!   flux reconcile kustomization $FLUX_KS --with-source
!! If pods already cascaded:
!!   kubectl delete pods -n gemma --field-selector=status.phase=Failed --force --grace-period=0
!! ================================================================================
EOF
  fi
  MUTATED=0   # idempotency: a second invocation of the trap is a no-op
  echo "### restore_card done $(date +%T)"
}

# ------------------------------------------------- RESTORE_ONLY entry point
# Placed here because it CALLS restore_card. Recovers a cluster left mutated by a run
# that was killed hard (double Ctrl-C, SIGKILL, reboot) — the breadcrumb, not this
# shell's variables, is the source of truth for what to put back.
if [ "${RESTORE_ONLY:-0}" = "1" ]; then
  if read_breadcrumb; then
    echo "### RESTORE_ONLY: recovering from breadcrumb written ${BC_WHEN:-unknown}"
    echo "### kustomization=$FLUX_KS gemma-12b=$GEMMA_REPLICAS transcribe=$TRANSCRIBE_REPLICAS"
    MUTATED=1
    SUSPENDED="${BC_SUSPENDED:-1}"
    restore_card
    exit $?
  fi
  echo "### RESTORE_ONLY: no breadcrumb at $BREADCRUMB — nothing to recover."
  echo "### Current state, for you to judge:"
  KC -n gemma      get deploy gemma-12b
  KC -n transcribe get deploy transcribe
  FX get kustomization "$FLUX_KS"
  exit 0
fi

cleanup() {
  watchdog_stop
  preflight_env_clear
  restore_card
  rm -rf "$SP"
  echo "### DONE $(date +%T)"
  ls "$OUT"/result_*.json "$OUT"/README.md 2>/dev/null
}
# $SP is created HERE, immediately before the trap that removes it, so there is no window
# in which a temp dir exists with nothing registered to clean it up. It used to be created
# right after the confirmation gate, which leaked an empty dir on each of the three exit
# paths in between (stale-breadcrumb refusal, and both RESTORE_ONLY exits). Do NOT add a
# second EXIT trap for it — this `trap cleanup EXIT` would silently replace it.
SP="$(mktemp -d)"
# Installed BEFORE the first mutation and before the first watchdog, so any exit path —
# Ctrl-C, a failing arm, a kubectl error — still runs the restore epilogue.
trap cleanup EXIT

free_card() {
  echo "### free_card $(date +%T) — suspending Flux, then scaling both GPU consumers to 0"
  MUTATED=1   # set BEFORE the first mutating command so the trap always cleans up
  # Suspend FIRST: spec.replicas is a Flux-owned field, so scaling without suspending is
  # drift-reverted within ~10 minutes, mid-benchmark.
  FX suspend kustomization "$FLUX_KS" || {
    echo "!! flux suspend failed — refusing to scale (a bare scale would be reverted)"; return 1; }
  SUSPENDED=1   # only now is there a suspend to undo

  # Durable breadcrumb BEFORE the scale-downs: if this shell dies between here and the
  # restore, RESTORE_ONLY=1 reads these values back. Shell variables do not survive
  # SIGKILL or a reboot; a file does.
  cat > "$BREADCRUMB" <<BC
# written by run_bench.sh — the cluster is MUTATED while this file exists.
# Recover with:  RESTORE_ONLY=1 $0
BC_WHEN='$(date -Is)'
BC_FLUX_KS='$FLUX_KS'
BC_GEMMA_REPLICAS='$GEMMA_REPLICAS'
BC_TRANSCRIBE_REPLICAS='$TRANSCRIBE_REPLICAS'
BC_SUSPENDED='1'
BC_MODE_BEFORE='$MODE_BEFORE'
BC

  # Echo the undo sequence into the run log, so it survives even if every banner is lost.
  cat <<UNDO
### CLUSTER MUTATED. If this run dies without restoring, either:
###   RESTORE_ONLY=1 $0
### or by hand:
###   kubectl -n gemma      scale deploy/gemma-12b  --replicas=$GEMMA_REPLICAS
###   kubectl -n transcribe scale deploy/transcribe --replicas=$TRANSCRIBE_REPLICAS
###   flux resume    kustomization $FLUX_KS
###   flux reconcile kustomization $FLUX_KS --with-source
### Abort this run with  kill -TERM $$  — NOT Ctrl-C.
UNDO

  KC -n gemma      scale deploy/gemma-12b  --replicas=0
  KC -n transcribe scale deploy/transcribe --replicas=0

  # Stop gpumod's own services (the iGPU sidecars). This is a RAM move, not a VRAM move —
  # see "WHY `gpumod mode switch blank` TOO" in the header. It also makes the gpumod side
  # deterministic: if an NVIDIA-backed gpumod service is ever left resident, this is what
  # clears it instead of the run aborting at the exclusivity assert hours later.
  preflight_env_set
  echo "### mode switch blank (frees ~1517 MiB of host RAM; ~0 MiB of NVIDIA VRAM)"
  uv run gpumod mode switch blank || echo "!! mode switch blank failed — continuing; RAMCheck may now refuse the start"
  # Optional idempotent reap of stale Failed pods (the gemma-pod-gc CronJob also does
  # this every 15m and cannot fight us). Must never fail the script when nothing matches.
  KC -n gemma delete pod --field-selector status.phase=Failed --ignore-not-found >/dev/null 2>&1 || true
  # Block until the card is genuinely empty AND has room for the Qwen preflight.
  wait_card_empty "after scale-down" || {
    echo "!! aborting Qwen arm — the card was never released"; return 1; }
  local free
  free="$(gpu_free_mb)"
  if [ "${free:-0}" -lt "$FREE_FLOOR_MB" ]; then
    echo "!! free VRAM ${free:-?} MiB < floor $FREE_FLOOR_MB — Qwen preflight would refuse"
    echo "!! (14350 declared + 993 MTP overhead + 256 margin = 15599). Aborting Qwen arm."
    return 1
  fi
  echo "card ready: free=${free} MiB >= $FREE_FLOOR_MB"
  return 0
}

# --------------------------------------------------------------------------- suites
start_wait() {  # $1=service $2=port. Preset startup_timeout is 240s; poll up to 450s for
  # the cold load of 10.4 GB weights + 1.3 GB drafter (vision/mmproj is no longer loaded).
  uv run gpumod service start "$1" > "$SP/start_$1.log" 2>&1 || {
    echo "!! START FAIL $1 (preflight? see the log — vram_mb 14350 + 993 MTP + 256 margin;"
    echo "!!  is GPUMOD_VRAM_SAFETY_MARGIN_MB=256 exported? at the 512 default this REFUSES)"
    tail -20 "$SP/start_$1.log" | sed "s|$HOME|\$HOME|g"; return 1; }
  local i
  for i in $(seq 1 90); do
    curl -fsS "http://127.0.0.1:$2/health" >/dev/null 2>&1 && { echo "health OK $1 ~$((i * 5))s"; return 0; }
    sleep 5
  done
  echo "!! HEALTH TIMEOUT $1"; tail -20 "$SP/start_$1.log" | sed "s|$HOME|\$HOME|g"; return 1
}

run_suites() {  # $1=arm key  $2=coding base-url  $3=agentworld base-url (with /v1)
  local key="$1" coding_url="$2" aw_url="$3"
  if coding_valid "$OUT/result_$key.json"; then
    echo "--- skip coding $key (valid result exists) ---"
  else
    report_invalid "$OUT/result_$key.json" coding
    echo "--- coding $key $(date +%T) — streams per level/iteration ---"
    uv run python -u scripts/run_qwen36_benchmark.py --model "$key" --base-url "$coding_url" \
      --iterations "$ITERS" --max-tokens "$MAXTOK" --output-dir "$OUT"
    coding_valid "$OUT/result_$key.json" || echo "!! coding $key still INVALID after running — see above"
  fi
  if [ "$JUDGE_OK" = "1" ]; then
    if aw_valid "$OUT/result_agentworld_$key.json"; then
      echo "--- skip agentworld $key (valid result exists) ---"
    else
      report_invalid "$OUT/result_agentworld_$key.json" agentworld
      echo "--- agentworld $key $(date +%T) — streams [i/N] per sample ---"
      uv run python -u scripts/run_agentworld_benchmark.py --model-name "$key" \
        --base-url "$aw_url" --sample "$SAMPLE" --output-dir "$OUT"
      aw_valid "$OUT/result_agentworld_$key.json" || echo "!! agentworld $key still INVALID after running"
    fi
  fi
}

# ---------------------------------------------------------------- arm 1: Gemma (pod)
# Run first, while the pod is still resident — saves a load/unload cycle and needs no
# cluster mutation at all.
echo "### arm 1/2 $GEMMA_KEY $(date +%T) — k3s pod, already resident, no start needed"
if arm_done "$GEMMA_KEY"; then
  echo "### skip $GEMMA_KEY — results already present"
elif ! curl -fsS "$GEMMA_URL/health" >/dev/null 2>&1; then
  echo "!! $GEMMA_URL/health not answering — skipping Gemma arm (is deploy/gemma-12b up?)"
# Baseline on this host is 2 compute apps (the gemma-12b pod + the transcribe pod). A
# third means an unrelated GPU consumer appeared and the TPS number would be junk.
elif assert_gpu_apps_at_most 2 "$GEMMA_KEY"; then
  wait_zfs_quiet "$GEMMA_KEY"
  log_card "$GEMMA_KEY"
  watchdog_start 2
  run_suites "$GEMMA_KEY" "$GEMMA_URL" "$GEMMA_URL_V1"
  watchdog_stop
fi

# ------------------------------------------------------------- arm 2: Qwen (gpumod)
echo "### arm 2/2 $QWEN_KEY $(date +%T)"
if arm_done "$QWEN_KEY"; then
  echo "### skip $QWEN_KEY — results already present"
elif free_card && start_wait "$QWEN_KEY" "$QWEN_PORT"; then
  log_card "$QWEN_KEY"
  echo "!! ^ that memory.used is the MEASURED footprint: replace the PROJECTED"
  echo "!! vram_mb: 14350 in presets/llm/$QWEN_KEY.yaml with it (minus the idle baseline)."
  echo "!! Expect ~15343 MiB total: 10428 weights + 993 drafter + 3072 KV + 150 SSM + ~700"
  echo "!! compute. A number far BELOW that means layers went to CPU again (gpumod-cq3p) —"
  echo "!! check the log for 'fitting params to device memory' and STOP: TPS would be junk."
  # Exactly one compute app expected now: our own llama-server. Anything else means a
  # pod came back after free_card had already succeeded (i.e. the suspend did not hold).
  if assert_gpu_apps_at_most 1 "$QWEN_KEY"; then
    wait_zfs_quiet "$QWEN_KEY"
    watchdog_start 1
    run_suites "$QWEN_KEY" "$QWEN_URL" "$QWEN_URL_V1"
    watchdog_stop
  fi
else
  echo "!! $QWEN_KEY arm skipped (card not freed, or service failed to start)"
fi

# ------------------------------------------------------------------------ report
if [ "${SMOKE:-0}" = "1" ]; then
  echo "### SMOKE: no report generated. Inspect $OUT and then, BEFORE the real run:"
  echo "###  1. correct vram_mb in presets/llm/$QWEN_KEY.yaml from the MEASURED value above"
  echo "###  2. check for truncated thinking (an unterminated <think> is NOT stripped by"
  echo "###     the default normalizer, so a draft answer inside it would be scored):"
  echo "###       grep -rl '<think>' $OUT/artifacts 2>/dev/null | head"
  exit 0
fi

echo "### unified report $(date +%T)"
# The payload check gates SKIPPING an arm (above) — it must also gate what the README and
# the charts are allowed to present as a measurement. Without this, an arm whose server died
# mid-run wrote a well-formed file of `ERROR:` responses (mean 0, four-digit nonsense TPS),
# earned a single `!!` line buried in a multi-hour log, and was then published in the
# comparison table and plotted on the charts as if it were data. The log warning is not
# enough: the README is the artefact that gets read, linked and quoted.
#
# The file is still PASSED to the generator rather than dropped, because `coding_valid`
# also rejects a genuine 0/100 result and silently omitting an arm is its own kind of lie.
# Instead every failing file earns a caveat that names it, so the flaw travels WITH the
# report instead of living only in the run log.
SUSPECT_ARGS=()
flag_suspect() {  # $1=path  $2=kind
  SUSPECT_ARGS+=(--caveat "DATA INTEGRITY — \`$(basename "$1")\` FAILED the $2 payload check and is shown here ANYWAY: treat every number derived from it as unverified. The usual cause is the server dying mid-run (this host's cudaHostAlloc-freeze / OOM class), which leaves a complete, well-formed JSON full of ERROR responses, all-zero scores and an implausible TPS. Re-run that arm, or accept the file deliberately if the model genuinely scored zero.")
}
CODING_ARGS=(--coding)
for k in "$GEMMA_KEY" "$QWEN_KEY"; do
  rfile="$OUT/result_$k.json"
  [ -f "$rfile" ] || continue
  CODING_ARGS+=("$rfile")
  coding_valid "$rfile" || flag_suspect "$rfile" coding
done
# Symmetry with AW_ARGS below: a bare `--coding` is harmless (nargs="*" yields an empty
# list and run_benchmarks.py exits 1 with a message) but leaving it in makes the two
# branches read as if they had different contracts.
[ "${#CODING_ARGS[@]}" -eq 1 ] && CODING_ARGS=()
AW_ARGS=()
if [ "$JUDGE_OK" = "1" ]; then
  AW_ARGS=(--agentworld)
  for k in "$GEMMA_KEY" "$QWEN_KEY"; do
    rfile="$OUT/result_agentworld_$k.json"
    [ -f "$rfile" ] || continue
    AW_ARGS+=("$rfile")
    aw_valid "$rfile" || flag_suspect "$rfile" agentworld
  done
  [ "${#AW_ARGS[@]}" -eq 1 ] && AW_ARGS=()
fi

# --verdict is intentionally OMITTED: the operator fills it in after reading the numbers,
# then re-runs this script (both arms skip, no confirmation needed, nothing mutated) to
# regenerate README + charts.
uv run python -u scripts/run_benchmarks.py \
  "${CODING_ARGS[@]}" "${AW_ARGS[@]}" "${SUSPECT_ARGS[@]}" \
  --output-dir "$OUT" \
  --title "Qwen3.8-27B UD-IQ3_XXS + MTP vs Gemma 4 12B QAT + MTP — coding (L1-L5) + AgentWorldBench (RTX 4060 Ti, 16 GB)" \
  --caveat "NOT iso-build: Qwen arm on host llama.cpp b9784 (8be759e6f, built 2026-06-24); Gemma arm on the k3s pod's own build b9994-14d3ba45f (GET /props -> build_info). The auto-detected Setup row probes ~/bin/llama-server and therefore reports ONLY the Qwen arm's build." \
  --caveat "NOT iso-config. Gemma measures the pod's live operating point: --spec-draft-n-max 4 --parallel 2 --cont-batching --ctx-size 262144 --flash-attn on --cache-type-k/v q8_0 --no-mmap --jinja --mmproj --image-max-tokens 768. Qwen runs the minimal Unsloth recipe: ctx 49152, f16 KV, NO --flash-attn flag, --spec-draft-n-max 2, --parallel 1, --fit off with layers pinned on GPU, and NO vision head, plus GGML_CUDA_NO_PINNED=1 from the gpumod template. Note the vision asymmetry is deliberate: the Gemma pod carries an mmproj, the Qwen arm does not, because neither suite sends an image and the 1161 MiB it costs is what pays for Qwen's context. The Gemma operating point is NOT presets/llm/gemma4-12b-qat-mtp-q4.yaml — that pod is configured outside gpumod." \
  --caveat "NOT iso-quant: UD-IQ3_XXS (~3-bit, 27B dense) vs QAT UD-Q4_K_XL (near-bf16, 12B dense). This asymmetry IS the research question, but it also means a Qwen loss is not evidence about Qwen3.8 as a model — only about Qwen3.8 at ~3 bits on a 16 GB card." \
  --caveat "The coding suite is SATURATED for Gemma 4 12B QAT (100/100 across 15 iterations on the 20260626 run), so it cannot show Qwen3.8 as better — only equal or worse. The real separator here is AgentWorldBench." \
  --caveat "--iterations 3 (both arms): TPS-focused. Confidence intervals are wide; this is not a quality verdict." \
  --caveat "--sample 4 (both arms) differs from the --sample 2 used by the 20260625 and 20260729 runs, so the AgentWorld numbers here are NOT directly comparable to those." \
  --caveat "NOT iso-sampler, by design: each model at its own recommended sampler, sent per-request by the runner (Qwen THINKING_CODING temp 0.6 for cross-benchmark comparability with prior Qwen arms; Gemma GEMMA_CODING temp 1.0 + rep-pen 1.05)." \
  --caveat "Both TPS numbers are RTX 4060 Ti numbers. The Gemma TPS of 159.5 from the 20260626 run is 4090-era and must NOT be carried over into this comparison." \
  --caveat "Qwen arm ctx is 49152 (64 MiB of KV per 1k tokens: the native 262144 would need ~16 GB of KV alone). Chosen from MEASURED prompt sizes: at ctx 24576 the mcp (44517 tokens) and swe (41938 tokens) domains were rejected outright by the server, and with AgentWorldBench asking up to 2048 tokens of output, 49152 is the smallest size that fits both prompt and answer. AgentWorld web/os prompts reaching ~81K tokens remain out of scope for this arm at any setting that also fits the weights — treat such a failure as a context limit, not a capability limit." \
  --caveat "BOTH arms ran with --max-tokens $MAXTOK, not the 32768 used by the 20260625/20260729 runs. llama.cpp b9784 defaults --context-shift to disabled, so prompt + generation must fit inside ctx; one shared value avoids letting either arm lose on truncation rather than on capability. Consequence: neither arm here is truncation-comparable to those earlier runs." \
  --caveat "The Qwen arm ran with the card exclusively freed (GitOps reconciliation suspended, the co-resident Gemma and ASR pods scaled to 0); the Gemma arm ran with the ASR pod still resident. Exclusivity was asserted before each arm and re-checked every 60s during it — grep the run log for 'WATCHDOG' before trusting any TPS number."

# "### DONE" is printed by cleanup(), AFTER the restore epilogue. Printing it here would
# be followed by minutes of silent restore work — the strongest possible invitation to
# press Ctrl-C at the one moment it does real damage.
