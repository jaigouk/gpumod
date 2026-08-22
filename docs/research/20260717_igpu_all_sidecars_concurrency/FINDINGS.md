# gpumod-vkcc — All sidecars concurrently on the Radeon 780M iGPU

**Date:** 2026-07-17
**Status:** **GO** — embedding + reranker + STT can co-reside on the iGPU
(Vulkan0) with TTS on the CPU, all real-time, **RTX 4090 delta 0 MiB**.
**Spike:** gpumod-vkcc · **Depends on (both CLOSED-GO):** gpumod-vkig
(embedding/rerank), gpumod-vkst (STT/TTS).
**Hard constraint honored:** the RTX 4090 was **never** used for any sidecar. It
held its live LLM (~9.9 GiB, ~100% util) throughout; my sidecars added **0 MiB**
to it across the entire 370 s run (measured range: 9937→9937 MiB). All Vulkan
work was pinned to `--device Vulkan0` with `GGML_VK_VISIBLE_DEVICES=0` so the
4090 was not even *visible* to the sidecar processes.

## TL;DR

All four always-on sidecars run **simultaneously off the 4090** — three on the
integrated **Radeon 780M** (Vulkan0), one on the CPU — inside the shared-DDR5
budget and staying real-time even under adversarial back-to-back concurrent load.

- **Capacity is a non-issue.** The three iGPU services (embedding + rerank +
  whisper STT) peak at **3.06 GiB of the ~16.3 GiB iGPU budget (~18%)**
  co-resident; host RSS for the whole stack (3 servers + Kokoro) is **~1.65 GiB**;
  MemAvailable never fell below **19.9 GiB** (of ~28.6 GiB) even with the 4090's
  LLM host-process live. No GTT OOM, no silent CPU fallback.
- **STT is usable *on the iGPU* and stays real-time under load.** whisper
  large-v3-turbo Q8_0 on Vulkan0: RTF **0.696** isolated → **0.86** with
  embed+rerank → **0.924** with all four sidecars hammered at once — never
  crossing the RTF ≤ 1 real-time bar.
- **TTS is usable and real-time, but on the *CPU* (Kokoro-82M), not the iGPU** —
  there is no real-time Vulkan TTS on this llama.cpp build (vkst: OuteTTS 0.2
  RTF>1, 0.3 parser-blocked, 1.0 no DAC). Kokoro RTF **0.236** isolated →
  **0.335** under full concurrency.
- **The single Vulkan compute queue serialises, as predicted** — under maximal
  concurrency embedding throughput halves (57.6→28.9 emb/s) and rerank drops to
  ~⅓ (50→16.7 docs/s) — but **tail latency stays bounded** (embed p95 ~56 ms,
  rerank p95 ~724 ms) and both audio services stay real-time. Real always-on use
  is far lighter than this closed-loop stress.
- **Placement (measured trade-off):** moving STT off the iGPU to Moonshine-CPU
  frees the Vulkan queue (embed +27%, rerank **+2.2×**, Moonshine RTF 0.129) but
  then STT+TTS both saturate the CPU and Kokoro's worst case blows up to RTF
  ~1.4. In a real voice turn STT and TTS never overlap, so both work — but the
  **recommended default keeps STT on the iGPU** so the CPU carries only TTS.
- **Verdict: GO.** Recommended placement: **embedding + rerank + whisper STT on
  Vulkan0, Kokoro TTS on CPU**, max co-resident count 4, no cap needed for
  always-on use.

## Hardware envelope

| | |
|---|---|
| iGPU | AMD Radeon 780M (RDNA3, gfx1103, RADV PHOENIX), Vulkan 1.4 — **Vulkan0** |
| iGPU memory | no dedicated VRAM; ~16.3 GiB usable (2 GiB UMA VRAM + ~14.3 GiB GTT) carved from 28 GiB DDR5 (~80–120 GB/s); `--list-devices` reports 16724 MiB, 16642 MiB free clean |
| dGPU | RTX 4090 24 GiB — **Vulkan1, OFF-LIMITS**; held a live ~9.9 GiB LLM at ~100% util throughout |
| Host RAM | ~28.6 GiB DDR5; MemAvailable ~23 GiB at start, floor 19.9 GiB under full load |
| iGPU LLM binary | `~/bin/vulkan-llama/build/bin/llama-server` (ggml 0.16.0, Vulkan) |
| STT binary | `~/bin/whisper.cpp/build/bin/whisper-server` (`-DGGML_VULKAN=1`, ggml 0.16.0, commit 080bbbe) |
| CPU audio | `~/bin/audio-venv` — onnxruntime 1.27.0 (`CPUExecutionProvider`), kokoro-onnx, moonshine-onnx |

Clean `llama-server --list-devices`:

```
Vulkan0: AMD Radeon 780M Graphics (RADV PHOENIX) (16724 MiB, 16642 MiB free)
Vulkan1: NVIDIA GeForce RTX 4090            (24564 MiB, ~14 GiB free)  <- untouched
```

## Method

- **Placement under test** (the recommended stack from the two sibling FINDINGS):
  embedding (Qwen3-Embedding-0.6B Q8_0) on `llama-server :8210`; rerank
  (bge-reranker-v2-m3 Q8_0) on `llama-server :8211`; STT (whisper large-v3-turbo
  Q8_0) on `whisper-server :8212` — **all three pinned to Vulkan0**; TTS
  (Kokoro-82M ONNX) in-process on the **CPU**.
- **Isolation of the 4090:** every Vulkan launch used `GGML_VK_VISIBLE_DEVICES=0
  --device Vulkan0`, so the 4090 was invisible to the sidecar processes. A 1 Hz
  telemetry sampler ([`raw/gpu_sampler.sh`](raw/gpu_sampler.sh) →
  [`raw/gpu_trace.csv`](raw/gpu_trace.csv)) recorded iGPU VRAM/GTT/busy, 4090
  MiB+util, and MemAvailable for the whole run; per-phase windows sliced by
  epoch ([`raw/analyze_trace.py`](raw/analyze_trace.py)).
- **CPU-fallback detection:** iGPU allocation confirmed by Vulkan0 free-memory
  drop (16642→13667 MiB co-resident) **and** `gpu_busy_percent` on the amdgpu
  DRM node (median 68% isolation → **97%** under full concurrency). No service
  ran silently on the CPU.
- **Load generator** ([`raw/concurrency_bench.py`](raw/concurrency_bench.py),
  run under `~/bin/audio-venv/bin/python`): closed-loop, one client per service
  firing back-to-back for **3 reps × 12 s** windows per phase (≥3 per the repo
  benchmark protocol). Throughput = median across reps; p50/p95 aggregate all
  requests. RTF = processing / audio (≤ 1.0 real-time).
- **The 4090 LLM was left live throughout** (not stopped — the hard constraint
  forbids disturbing it), which is also the *realistic* backdrop for this spike:
  sidecars on the iGPU/CPU while the 4090 generates. It is why the isolation
  baselines here sit below vkig/vkst's clean-host numbers — the shared host was
  never idle.

Raw data: [`raw/concurrency_results.json`](raw/concurrency_results.json),
`raw/run.log` (kept local; raw stderr is not published), [`raw/gpu_trace.csv`](raw/gpu_trace.csv).

## Results — capacity (static, co-resident)

| Service | Device | Model on disk | iGPU (Vulkan0) | Host RSS | Real-time? |
|---|---|---|---:|---:|:--:|
| embedding — Qwen3-Embedding-0.6B Q8_0 | Vulkan0 | 639 MB | ~1363 MiB | 355 MiB | ✅ |
| rerank — bge-reranker-v2-m3 Q8_0 | Vulkan0 | 636 MB | ┐ | 570 MiB | ✅ |
| STT — whisper large-v3-turbo Q8_0 | Vulkan0 | 874 MB | ┘ ~1612 MiB | 171 MiB | ✅ |
| TTS — Kokoro-82M ONNX | **CPU** | 325 MB | 0 | ~550 MiB | ✅ |
| **Totals (co-resident)** | | | **3056 MiB / 16724 (18%)** | **~1.65 GiB** | |

- Peak iGPU occupancy: VRAM 2006 MiB + GTT 1050 MiB = **3.06 GiB of 16.3 GiB**.
- MemAvailable floor **19.9 GiB** (of ~28.6 GiB) with all sidecars + the 4090's
  LLM host-process live. Capacity is **not** the binding constraint — contention is.

## Results — contention (throughput + tail latency under concurrency)

Isolation baselines are measured **in this run** (4090 LLM live), so the ratios
are apples-to-apples. `full` = all four sidecars driven back-to-back at once.

| Service | metric | isolation | triad (3 on iGPU) | full (all 4) | full ÷ iso |
|---|---|---:|---:|---:|---:|
| embedding | emb/s | 57.6 | 32.9 | 28.9 | 0.50× |
| embedding | p95 ms | 56.6 | 72.2 | 56.3 | 1.00× |
| rerank | docs/s | 50.0 | 18.9 | 16.7 | 0.33× |
| rerank | p95 ms | 429 | 609 | 724 | 1.69× |
| whisper STT | **RTF** | **0.696** | **0.86** | **0.924** | 1.33× |
| whisper STT | p95 ms | 1554 | 1924 | 2012 | 1.30× |
| Kokoro TTS | **RTF** | **0.236** | — (idle) | **0.335** | 1.42× |
| Kokoro TTS | p95 ms | 2601 | — | 3996 | 1.54× |

**Reading it:** the single Radeon 780M compute queue serialises Vulkan work, so
embedding/rerank throughput drops under concurrency (0.50× / 0.33×) — but this is
the *worst case* of every service firing continuously. **Both audio services stay
real-time even so** (STT RTF 0.924, TTS RTF 0.335). Tail latency degrades
modestly (embed p95 unchanged, rerank/STT/TTS p95 ~1.3–1.7×) — well within the
pre-registered "p95 no worse than ~2× isolation" GO bound.

### Embedding concurrency sweep (isolation, `--parallel 4`)

| clients | emb/s | p50 ms | p95 ms |
|--------:|------:|-------:|-------:|
| 1 | 71.3 | 12.6 | 16.2 |
| 2 | 90.8 | 20.1 | 38.3 |
| 4 | 171.1 | 21.2 | 36.9 |

Independent concurrent **requests** *do* scale (server `--parallel 4` overlaps
them, 1→4 clients ≈ 2.4× throughput) — which refines vkig's "no batch scaling"
finding: batching inputs *within one request* is compute-bound and flat, but the
server pipelines *separate* requests. Low-concurrency always-on use has headroom.

## Results — placement variant (all-iGPU vs iGPU+CPU split)

Moving STT off Vulkan0 to Moonshine-CPU, so only embed+rerank use the Vulkan
queue and the CPU carries STT+TTS:

| Service | full (STT on iGPU) | split (STT on CPU) | effect of the split |
|---|---:|---:|---|
| embedding | 28.9 emb/s | **36.7** emb/s | +27% (queue freed) |
| rerank | 16.7 docs/s | **36.4** docs/s | **+2.2×** (queue freed) |
| STT | whisper RTF 0.924 | Moonshine RTF **0.129** | faster, but now CPU-bound |
| TTS (Kokoro) | p50 3326 ms | p50 **6310 ms** (RTF ~1.4) | **breaks real-time** under concurrent CPU load |

The split is a real trade: it relieves the Vulkan queue (big embed/rerank win)
but concentrates STT+TTS on the CPU, where — driven back-to-back simultaneously —
Kokoro loses real-time. In a genuine voice turn STT and TTS never overlap, so the
split is safe there; but for the general co-resident case the **default keeps STT
on the iGPU** so the CPU only ever carries one audio model at a time.

## Results — end-to-end voice-RAG turn (STT → embed → rerank → TTS)

One sequential turn (transcribe a spoken query → embed it → rerank a doc set →
synthesise the answer), median of 3, idle vs under full-stack background load:

| stage | idle (ms) | under load (ms) |
|---|---:|---:|
| STT (whisper, iGPU) | 1395 | 1926 |
| embed (iGPU) | 14 | 22 |
| rerank (iGPU) | 115 | 318 |
| TTS (Kokoro, CPU) | 2718 | 4295 |
| **total** | **4044** | **6468** |

A full turn is ~4 s idle, ~6.5 s under heavy background contention (+60%). STT and
TTS dominate; embed+rerank are negligible (14+115 ms idle). This is comfortably
usable for a local voice assistant, with the 4090 free the whole time.

## RTX 4090 isolation (the whole point)

| | value |
|---|---|
| 4090 MiB over the full 370 s run | **min 9937 / max 9937 → range 0 MiB** |
| Per-phase 4090 range (isolation/triad/full/split) | **0 MiB each** |
| Sidecar processes on Vulkan1 | **none** (GGML_VK_VISIBLE_DEVICES=0 hid it) |

The sidecars added **exactly 0 MiB** to the 4090 while it ran its own LLM at
~100% util. True iGPU/CPU-only operation, proven.

## Go / No-Go

| Question | Threshold | Result | Verdict |
|---|---|---|---|
| All 4 sidecars co-reside within the iGPU budget | ≤ 16.3 GiB | 3.06 GiB (18%) | **GO** |
| Host RAM survives co-residency + live 4090 LLM | MemAvail > 2 GiB | floor 19.9 GiB | **GO** |
| STT real-time under full concurrency | RTF ≤ 1 | 0.924 | **GO** |
| TTS real-time under full concurrency | RTF ≤ 1 | 0.335 | **GO** |
| Tail latency under concurrency | p95 ≤ ~2× isolation | ≤ 1.69× | **GO** |
| 4090 stays free | ~0 MiB delta | **0 MiB** | **GO** |

**Overall: GO.** The full voice + RAG sidecar stack lives off the 4090.

## Recommendation

- **Default placement:** embedding + rerank + **whisper STT on the iGPU
  (Vulkan0)**, **Kokoro-82M TTS on the CPU**. Max co-resident count **4**; no
  per-service cap needed for always-on / low-concurrency use.
- **Runner-up / alternative:** the **iGPU+CPU split** (Moonshine-CPU STT) is
  worth it only when embedding/rerank throughput under sustained concurrent load
  matters more than TTS worst-case latency — e.g. a heavy batch-RAG indexing job
  with no simultaneous speech output. Not the default.
- **Operate at low concurrency.** The single Vulkan queue serialises; throughput
  halves only under adversarial back-to-back load, which real always-on traffic
  is not. Keep `--parallel 4`; independent requests pipeline.
- **RAMCheck** does not model N co-resident shared-GTT services, but with a 19.9
  GiB floor the current per-service formula is not a blocker here (follow-up).

## Follow-ups filed

See gpumod-vkcc close notes. GO-gated implementation work (voice mode bundle,
whisper-Vulkan + Kokoro presets/templates, RAMCheck recalibration) is tracked in
the existing epic gpumod-g8py children (gpumod-3tzc, gpumod-nugg, gpumod-3bh5,
gpumod-s9lm, gpumod-paso); this spike adds a co-scheduling / placement note to
the voice-mode bundle.
