# PREREG — Muse-Glimmer-1.5 (2-bit class) vs gemma4-12b-qat-mtp-q4 on the 16 GB dGPU desktop host

Ticket: **gpumod-ako5** (spike). This file is committed BEFORE the first result
artifact (commit order provable). The decision rule below is frozen: no
threshold may move after numbers are seen; anything learned mid-run is filed,
not patched in.

## Host under test

RTX 4060 Ti 16 GB, 30 GB system RAM, desktop co-tenancy (hard serving/bench
RAM cap **<= 10240 MiB RSS**, desktop baseline re-measured at window start).
Kernel module: nvdriver (nvidia_rs), stock nvidia.ko blacklisted/stubbed —
every window starts with the module gate (lsmod) and a Xid journal watch
(0 new Xid during windows). The OCuLink link-integrity script does NOT apply
on this internal-slot host.

## Candidate quants (unsloth/Muse-Glimmer-1.5-30B-GGUF, text-only --no-mmproj)

| Quant | File size | KLD code top-1 (unsloth GGUF table) |
|---|---:|---:|
| UD-IQ2_XXS | 10.74 GB | 92.78% |
| UD-Q2_K_XL | 12.44 GB | 94.32% |
| UD-IQ3_XXS | 13.12 GB | 95.23% |

UD-Q4_K_XL (15.69 GB) is EXCLUDED up front: weights alone leave no KV/compute
room on 16 GB. KV geometry (same arch measured on the 24 GB host, q8_0 K/V):
~6.6-7 MiB/1k tokens (13 of 52 layers full attention; 39 sliding-window at
2048 fixed) => shape A pool ~3.46 GiB, shape B/C ~1.73 GiB.

## Serving-shape ladder (operator direction: 256k context AND 2 concurrent, via llama-swap at cutover)

First shape that fits (VRAM peak leaves >= 1000 MiB free) wins, tried in order:

- **A**: `--parallel 2 -c 524288` -> two 262144-token slots (preferred)
- **B**: `--parallel 2 -c 262144` -> two 131072-token slots
- **C**: `--parallel 1 -c 262144` -> one slot, second request queues
  (fails the concurrency wish; recorded only as fit evidence)

The screen serves arms directly on loopback ports (7150-7152); llama-swap on
this host is CUTOVER scope, not screen scope.

## Paired bake-off (after the fit window names ONE advancing arm)

Both arms served in-window, never stored baselines: the advancing MG quant x
shape, and gemma4-12b-qat-mtp-q4 from its preset (its production config).
Coding suite L1-L5 x 5 iterations per arm, fence-v2 grader, max_tokens 16384,
muse_default sampler (temp 1.0 / top_p 0.95 / top_k 64) with reasoning effort
LOW (server-side chat-template-kwargs) for the MG arm. AgentWorldBench n=14
per arm, judge claude -p opus, SAME domain set asserted for both arms
(domain-set equality — the 20260820 failure mode). Truncation checked per
response (finish_reason), annotated if seen — gpumod-dkvl stays open as a
known limitation, bounded here by the effort-low budget.

## Decision rule (frozen)

The advancing MG arm is **ADOPT-candidate** iff ALL of:

- **R1 (serve)**: boots under nvdriver at the declared shape; journal shows
  n_slots, n_ctx_slot, kv_unified 'false'; needles 3/3 found at depth
  0.1/0.5/0.9; 2-concurrent probe 2x200 for parallel-2 shapes.
- **R2 (fit)**: VRAM peak leaves >= 1000 MiB free AND llama-server RSS peak
  <= 10240 MiB (operator desktop cap).
- **R3 (quality)**: coding mean > gemma4-12b-qat-mtp-q4's in-window mean.
  Parity is not enough — coding quality is the reason MG is being tried at
  2-bit; if parity is the best it does, the faster incumbent stays.
- **R4 (latency)**: AgentWorld score >= gemma in-window score - 10 AND coding
  Ta <= 2x gemma's coding Ta.

0 R1-R4 passes -> **KEEP gemma4-12b-qat-mtp-q4**, the line closes for good and
docs/coding_model.md gains a "rejected for this host" row. >= 1 pass ->
ADOPT-candidate; a separate cutover ticket owns the llama-swap install and
operator sign-off. Production (k3s gemma arm) is NOT changed by a screen.

Pre-registered retry: if the fit winner fails R3, the next arm down the
quality ladder that still fits a shape (e.g. Q2_K_XL shape B, IQ3_XXS shape
C) replaces it, one retry only; R1-R4 apply to whichever arm is declared the
fallback before its run.

## Isolation (one owner at a time; the k3s gemma arm is the resident owner)

Window scripts follow the k3s GPU-reclaim contract (captured in the retired
gpumod-fruz body and the runbook notes of gpumod-w9of): `flux suspend
kustomization apps` FIRST (scaling without it is drift-reverted), scale down
the gemma and ASR deployments, poll measured free VRAM (never a timer),
restore to DECLARED replica counts gated on measured free VRAM (never raise
a threshold to unstick a restore), `flux resume` + `flux reconcile
--with-source` (resume replays the last-fetched revision). Signal-hardened
restore with a RESTORE_ONLY=1 recovery path. Contamination check: compute
pids on the card must be 0 before each arm (Xid/cancel mid-arm aborts to
restore).

## Measurement discipline

- Every number in the final verdict re-measured at report time from committed
  JSONs/logs.
- vram_mb in the new presets is a PROJECTION until the fit window measures it;
  the presets carry the measure-and-correct instruction and are corrected in
  the same commit as the bake-off report.
- RAM: llama-server VmRSS sampled during load and generation; mmap+lazy +
  GGML_CUDA_NO_PINNED keep pinned allocations out; RSS, not theory, is the
  cap metric.
- No private-infra strings anywhere (blocklist applies; generic host naming
  only).
