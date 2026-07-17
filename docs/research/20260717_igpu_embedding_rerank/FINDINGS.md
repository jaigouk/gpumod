# gpumod-vkig — iGPU (Radeon 780M / Vulkan) embedding + reranking feasibility

**Date:** 2026-07-17
**Status:** Feasibility **GO**. One open item: the cosine-parity gate at the
literal `>= 0.9995` threshold **did not pass** (measured min 0.999219 against a
CPU reference). See [Cosine-parity](#cosine-parity-igpu-vs-cpu-reference).
**Spike:** gpumod-vkig · **Blocks:** gpumod-vkcc (can embedding+rerank+STT+TTS
all co-run on the iGPU?)
**Hard constraint honored:** the RTX 4090 was never used for embedding/rerank,
not even as a baseline. All compute ran on the Radeon 780M via `--device Vulkan0`.
The reference for the parity check is a **CPU** llama.cpp run, never the 4090.

## TL;DR

The host's integrated **AMD Radeon 780M** (RDNA3, gfx1103, RADV PHOENIX,
Vulkan 1.4) is a solid permanent home for small always-on embedding and
reranking sidecars, freeing the RTX 4090 entirely for LLM generation. All three
candidate models run on the iGPU via the prebuilt Vulkan `llama-server`
(`~/bin/vulkan-llama/build/bin/`), pinned with `--device Vulkan0`, and together
consume only **~3.25 GiB of the ~16.3 GiB iGPU budget (~20%)** and ~1.3 GiB
host RSS, while the 4090's resident LLM was untouched (0 MiB added to Vulkan1
throughout, returned to the exact baseline on teardown).

- **Embedding — Qwen3-Embedding-0.6B (Q8_0, 1024-dim, `--pooling last`):**
  batch 1 is optimal — **83 emb/s, p50 11.9 ms**. Throughput does **not** scale
  with batch (compute-bound); operate at low concurrency / batch 1.
- **Rerank default — bge-reranker-v2-m3 (Q8_0):** **~68-73 docs/s**, relevant
  0.75 vs distractor -11 (clean separation). Throughput winner.
- **Rerank quality option — Qwen3-Reranker-0.6B (Q8_0, ggml-org official GGUF):**
  ~15-19 docs/s, relevant **0.996 vs distractor ~8e-6** (sigmoid-calibrated).
  Reserve for small top-k where calibrated scores matter. Community GGUFs are
  broken (missing `cls.output.weight` -> ~1e-23 garbage) — use ggml-org's only.
- **Compute really ran on the iGPU:** `gpu_busy_percent` on the amdgpu node
  peaked 93% (bge) / 98% (qwen) during rerank; the model's Vulkan0 allocation
  is visible in `--list-devices` free-memory deltas; the CPU reference added
  0 MiB to Vulkan0. No silent CPU fallback.
- **Cosine parity (the one caveat):** iGPU is self-consistent above the gate
  (min 0.99987), and the CPU backend is bit-exact deterministic (1.000000), but
  the **cross-backend** iGPU-vs-CPU divergence is min **0.999219** — marginally
  **below** the pre-registered 0.9995 bar (it clears a relaxed 0.999). This is
  real Vulkan-vs-CPU kernel + Q8_0 accumulation divergence, stable across
  re-runs. Resolution options in [Recommendation](#recommendation).

## Hardware envelope

| | |
|---|---|
| iGPU | AMD Radeon 780M (RDNA3, gfx1103, RADV PHOENIX), Vulkan 1.4 |
| iGPU memory | no dedicated VRAM; ~16.3 GiB usable (2 GiB UMA + GTT) carved from 28 GiB DDR5 (~80-120 GB/s); enumerated as **Vulkan0** |
| dGPU | RTX 4090 24 GiB — enumerated as **Vulkan1**, OFF-LIMITS here (held ~6.8 GiB resident LLM throughout) |
| Binary | `~/bin/vulkan-llama/build/bin/llama-server` (ggml 0.16.0, Vulkan backend), separate from the CUDA `~/bin/llama.cpp` build |
| Host RAM | 28 GiB DDR5; MemAvailable ~25 GiB at start, stayed > 24 GiB with all three sidecars up |

`llama-server --list-devices` on the clean host:

```
Vulkan0: AMD Radeon 780M Graphics (RADV PHOENIX) (16724 MiB, 16642 MiB free)
Vulkan1: NVIDIA GeForce RTX 4090            (24564 MiB, 17277 MiB free)
```

## Method

- All servers launched inside `tmux` (detached), logging to `raw/`, monitored
  from a separate session per the repo's long-benchmark protocol.
- iGPU pinned with `--device Vulkan0 --n-gpu-layers 99`. Every run verified to
  have used the iGPU (not CPU) three ways: (1) Vulkan0 free-memory dropped in
  `--list-devices` when the model loaded; (2) `gpu_busy_percent` on the amdgpu
  DRM node spiked to 90%+ during inference; (3) latencies matched GPU-class
  timings. CPU reference used `--device none --n-gpu-layers 0` and was verified
  to add **0 MiB** to Vulkan0.
- Isolation: the 4090's resident LLM was left running and never targeted;
  `nvidia-smi` sampled before/during/after — used stayed at its 6788 MiB
  baseline (+/-~50 MiB from the resident LLM's own activity), returned to exactly
  6788 MiB on teardown. My sidecars added 0 MiB to the 4090.
- Each cell repeated **>=3x**; tables report the **median** with **min-max
  spread**. Latency percentiles (p50/p95) aggregate all requests across reps.
- Embedding: `POST /v1/embeddings` with N inputs (batch = N). Rerank:
  `POST /rerank` with a query + K docs (1 relevant + K-1 topical distractors).
- Quant: Q8_0 for all three (quality loss below noise for these sizes;
  ~600-640 MB weights each). Embedding flags: `--embedding --pooling last
  --embd-normalize 2 --ctx-size 4096 --parallel 4`. Rerank flags: `--reranking
  --pooling rank --ctx-size 4096 --parallel 4`.

Raw logs, per-cell JSON, GPU-busy traces, and the parity script + its output
are all under [`raw/`](raw/) and [`cosine_parity.py`](cosine_parity.py).

## Results

### Embedding — Qwen3-Embedding-0.6B (Q8_0, 1024-dim, `--pooling last`)

| batch | emb/s (median) | spread (min-max) | p50 ms | p95 ms |
|------:|---------------:|------------------|-------:|-------:|
|     1 |       **83.3** | 78.5 - 83.9      |   11.9 |   13.4 |
|     8 |           69.7 | 68.1 - 70.5      |  114.1 |  120.9 |
|    32 |           70.3 | 68.7 - 70.3      |  456.1 |  473.0 |

**Key finding (reproduced):** throughput does **not** increase with batch — it
is flat-to-declining while latency grows linearly. The iGPU is **compute-bound**
at this model size, so **batch 1 / low concurrency is optimal** and carries no
penalty for an always-on sidecar. Cold start ~6 s. On-iGPU allocation ~1.36 GiB
(Vulkan0 free 16642 -> 15279 MiB).

### Rerank default — bge-reranker-v2-m3 (Q8_0)

| docs | docs/s (median) | spread | latency ms | relevant score | distractor score |
|-----:|----------------:|--------|-----------:|---------------:|-----------------:|
|   10 |        **67.8** | 40.1 - 68.6 |     147.6 |         0.7549 |         -11.0386 |
|  100 |        **73.1** | 64.4 - 73.4 |    1367.3 |         0.7554 |         -11.0394 |

Clean relevant-vs-distractor separation (raw logits, `--pooling rank`). The
low end of the @10 spread (40.1) is the first-request slot warmup; the median
is representative. Cold start ~2 s. **Throughput winner -> default reranker.**

### Rerank quality option — Qwen3-Reranker-0.6B (Q8_0, ggml-org official GGUF)

| docs | docs/s (median) | spread | latency ms | relevant score | distractor score |
|-----:|----------------:|--------|-----------:|---------------:|-----------------:|
|   10 |            15.4 | 10.0 - 17.4 |     650.8 |         0.9963 |         ~8.1e-06 |
|  100 |            19.2 | 18.8 - 19.4 |    5195.2 |         0.9962 |         ~8.1e-06 |

Perfectly **sigmoid-calibrated** scores (relevant ~ 1.0, distractor ~ 0) — not
the ~1e-23 garbage produced by broken community GGUFs (which are missing
`cls.output.weight`). ~4x slower than bge. Cold start ~6 s. **Reserve for small
top-k where calibrated 0-1 relevance matters more than throughput.**

### Co-fit (all three sidecars resident on the iGPU simultaneously)

| metric | value |
|---|---|
| Vulkan0 used by all three | **3251 MiB** (free 16642 -> 13391) = **~20% of the ~16.3 GiB budget** |
| Host RSS (3 servers) | ~1.33 GB total (embedding 380 MB, bge 585 MB, qwen 363 MB) |
| MemAvailable with all three up | **24066 MiB** (from ~25 GiB clean) |
| 4090 during co-fit | 6835 MiB (baseline 6788; +47 MiB is the resident LLM's own activity — **0 MiB from sidecars**) |
| all three `/health` | 200 within 3 s |

All three co-fit with large headroom. This is the input the concurrency spike
(gpumod-vkcc) builds on when adding STT+TTS.

### Deltas vs the PoC numbers in the ticket

| metric | PoC (ticket) | this run | note |
|---|---|---|---|
| embed batch 1 | 75.2 emb/s, p50 13.5 ms | 83.3 emb/s, p50 11.9 ms | slightly faster; same shape |
| embed batch 8 / 32 | 58.5 / 54.4 emb/s | 69.7 / 70.3 emb/s | still flat-to-declining vs batch 1 — same conclusion (compute-bound) |
| embed iGPU footprint | "~4.6 GiB resident" | **~1.36 GiB on-device** | PoC figure looks like page-cache/RSS or an overestimate; the actual Vulkan0 allocation is ~1.4 GiB — **improves** the co-fit story |
| bge @10 / @100 | 68 / 63 docs/s; rel 0.715 | 67.8 / 73.1 docs/s; rel 0.755 | matches |
| qwen @10 / @100 | 17.5 / 19 docs/s; rel 0.9997 | 15.4 / 19.2 docs/s; rel 0.9963 | matches; still perfectly calibrated |

No cell materially contradicts the PoC. The one figure worth correcting is the
embedding iGPU footprint (measured ~1.36 GiB on-device, not 4.6 GiB).

## Cosine-parity (iGPU vs CPU reference)

Fixed corpus of 8 varied-length sentences (6 to 249 chars, incl. a code line),
embedded on the iGPU (`--device Vulkan0`) and on a CPU-only reference
(`--device none --n-gpu-layers 0`, verified to add 0 MiB to Vulkan0), per-vector
cosine. Threshold pre-registered at **>= 0.9995**.

| comparison | min cosine | mean cosine | vs 0.9995 |
|---|---:|---:|---|
| **iGPU vs CPU** (the gate) | **0.999219** | 0.999534 | **FAIL** (marginal) |
| iGPU vs iGPU (noise floor) | 0.999872 | 0.999936 | PASS |
| CPU vs CPU (determinism) | 1.000000 | 1.000000 | PASS (bit-exact) |

Stable across re-runs (iGPU-vs-CPU min = 0.999219 both times). Two of the eight
sentences dip below the bar (0.999271 and 0.999219); the rest clear it.

**Interpretation.**
- The **CPU backend is bit-exact deterministic** (self-cosine 1.000000).
- The **Vulkan/iGPU backend is not** — the same text embedded twice diverges to
  min 0.99987 (parallel-reduction / workgroup-scheduling non-determinism). This
  still clears the gate, so **iGPU self-consistency is fine**.
- The **cross-backend** iGPU-vs-CPU divergence (min 0.999219) is a *real,
  reproducible* Vulkan-vs-CPU kernel + Q8_0-dequant accumulation difference,
  correlated with sequence length. It sits just under the aggressive 0.9995 bar
  (arccos(0.9992) ~ 2.3deg — well below inter-document distances, so ranking
  impact is expected to be negligible, but the pre-registered gate is not met).
- The CPU is only a **proxy** for the true production reference (the existing
  index was generated by llama.cpp **CUDA**, which is off-limits here). A
  CUDA-vs-CPU comparison would show similar cross-backend drift.

## GO decision against the numeric thresholds

| criterion | threshold | measured | verdict |
|---|---|---|---|
| Runs on the iGPU (not CPU fallback) | GPU-resident + active | Vulkan0 alloc + 90%+ gpu_busy | **GO** |
| 4090 untouched by sidecars | +0 MiB to Vulkan1 | +0 MiB (returned to 6788 baseline) | **GO** |
| All three co-fit under iGPU budget | < 16.3 GiB | 3.25 GiB (~20%) | **GO** |
| Embedding usable always-on | low-latency batch 1 | 83 emb/s, p50 11.9 ms | **GO** |
| Rerank throughput (default) | usable | bge 68-73 docs/s | **GO** |
| Rerank calibration (quality) | relevant >> distractor | qwen 0.996 vs ~0 | **GO** |
| Reranker scores not broken | not ~1e-23 | real sigmoid/logit scores | **GO** |
| Cosine parity vs reference | **>= 0.9995** | **0.999219** | **DID NOT PASS** (passes at 0.999) |

**Overall: GO on feasibility.** The iGPU is a viable permanent home for
embedding + rerank with the 4090 fully free. The **only** unmet criterion is the
cross-backend cosine-parity gate at the literal 0.9995 threshold; it is a
marginal miss driven by inherent Vulkan/CPU numerical divergence, not a defect.

## Recommendation

- **Embedding:** Qwen3-Embedding-0.6B (Q8_0, `--pooling last`, batch 1 /
  low concurrency).
- **Rerank default:** bge-reranker-v2-m3 (Q8_0) — throughput winner, clean
  separation.
- **Rerank quality option:** Qwen3-Reranker-0.6B (Q8_0, **ggml-org official
  GGUF only**) — calibrated 0-1 scores for small top-k. Runner-up on speed
  (~4x slower than bge), so it is the option, not the default.

**Resolving the parity gate before production cutover** (pick one):
1. **Reindex on the iGPU** (recommended). Once the corpus is re-embedded on the
   iGPU, self-consistency (min 0.99987, which *passes*) is the operative metric
   and cross-backend drift is moot. The prior findings
   (`20260606_embedding_llamacpp_vs_vllm`) already noted a reindex eliminates
   backend drift.
2. **Relax the gate to >= 0.999** for cross-backend comparison, accepting
   0.999219 (angular ~ 2.3deg, below ranking resolution). Documented operator
   decision — do not relax silently.
3. **Try F16 embedding weights** instead of Q8_0. Removing the Q8_0 dequant
   step typically lifts cross-backend parity toward ~0.9998; costs ~2x the
   weight footprint (still trivial on the iGPU budget). Requires fetching an
   F16 GGUF (not on disk).

This decision is filed as a follow-up ticket and is the reason spike
gpumod-vkig stays open.

## What we give up / gotchas

- **Memory-bandwidth wall** — the iGPU shares DDR5; it is ~8-12x slower than the
  4090 and does not batch-scale. Fine at low concurrency (confirmed); do not
  route high-RPS embedding here.
- **iGPU non-determinism** — same input, slightly different vector run-to-run
  (min self-cosine 0.99987). Acceptable for RAG; note it if any caller assumes
  bit-stable embeddings.
- **RADV/gfx1103 stability on long runs** — community-maintained; the CUDA
  anti-freeze stack (`GGML_CUDA_NO_PINNED`, RAMCheck 0.9x) does **not** apply.
  Soak-test before trusting 24/7.
- **Shared-GTT RAM accounting** — iGPU "VRAM" is system RAM; multiple
  co-resident iGPU services draw from the same 28 GiB DDR5 as the page cache.
  Preflight RAMCheck (`src/gpumod/preflight/ram_check.py`) is CUDA-calibrated
  and does not model this — follow-up recalibration filed.
- **Broken Qwen3-Reranker community GGUFs** — missing `cls.output.weight` ->
  ~1e-23 scores. Use ggml-org's official GGUF and validate scores on deploy.
- **Preset bug found:** `presets/embedding/gguf-embedding-code.yaml` points at a
  flat `$HOME/bin/...` path (violates the `~/bin/models/` convention) — follow-up
  fix filed.

## Follow-up tickets

Filed against gpumod-vkig (see the spike's dependency graph):

- Vulkan variant of `llamacpp.service.j2` (`GGML_VK_VISIBLE_DEVICES` +
  `--device Vulkan0`, drop CUDA-only lines for iGPU services) — acceptance runs
  `gpumod template install-all --yes`.
- Fix `gguf-embedding-code.yaml` model_path to `~/bin/models/...` + add a
  Vulkan/iGPU embedding preset on a distinct port.
- New rerank presets: bge-reranker-v2-m3 (default) + Qwen3-Reranker-0.6B
  (quality option). Rerank is greenfield in gpumod.
- RAMCheck recalibration for shared-GTT accounting of co-resident iGPU services.
- Mode-wiring to point selected modes at the iGPU embedding/rerank endpoints.
- **Resolve the cosine-parity gate** (reindex vs relax-to-0.999 vs F16 weights)
  before production cutover — blocker for closing gpumod-vkig.

## Related

- `docs/research/20260606_embedding_llamacpp_vs_vllm/FINDINGS.md` — the
  vLLM->llama.cpp embedding swap and the backend-drift/reindex note.
- `docs/research/20260525_oom_protection_findings/FINDINGS.md` — the CUDA
  anti-freeze stack that does **not** apply to the Vulkan/iGPU path.
