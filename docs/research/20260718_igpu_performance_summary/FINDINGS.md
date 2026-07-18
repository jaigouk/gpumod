# iGPU Sidecar Performance Summary

## Context

Consolidated performance data from the `gpumod-g8py` epic (closed 2026-07-18).
All measurements taken on the host's integrated **Radeon 780M** (RDNA3, gfx1103,
RADV PHOENIX) via a Vulkan-only llama.cpp build (`~/bin/vulkan-llama`, ggml
0.16.0), pinned with `--device Vulkan0` / `GGML_VK_VISIBLE_DEVICES=0`. The RTX
4090 was verified idle (0 MiB delta) throughout every measurement.

Source spikes:
- `gpumod-vkig`: `docs/research/20260717_igpu_embedding_rerank/FINDINGS.md`
- `gpumod-vkst`: `docs/research/20260717_igpu_stt_tts/FINDINGS.md`
- `gpumod-vkcc`: `docs/research/20260717_igpu_all_sidecars_concurrency/FINDINGS.md`

---

## 1. Per-Workload Isolation Performance

### Embedding — Qwen3-Embedding-0.6B Q8_0

| Metric | Value |
|--------|-------|
| Throughput (batch 1) | 75 emb/s |
| Latency p50 (batch 1) | 13.5 ms |
| Latency p95 (batch 1) | 14.3 ms |
| Throughput (batch 8) | 58.5 emb/s |
| Throughput (batch 32) | 54.4 emb/s |
| VRAM (GTT) | ~1.36 GiB |
| Cold start | 6 s |
| Verdict | **GO** — interactive latency; batch does NOT scale (compute-bound) |

### Rerank — bge-reranker-v2-m3 Q8_0 (DEFAULT)

| Metric | Value |
|--------|-------|
| Throughput @10 docs | 68 docs/s (145 ms) |
| Throughput @100 docs | 63 docs/s (1.55 s) |
| Score separation | relevant 0.715 vs distractor -11 (logit) |
| VRAM (GTT) | ~620 MiB |
| Cold start | 2 s |
| Verdict | **GO** — throughput winner |

### Rerank — Qwen3-Reranker-0.6B Q8_0 (QUALITY OPTION)

| Metric | Value |
|--------|-------|
| Throughput @10 docs | 17.5 docs/s (546 ms) |
| Throughput @100 docs | 19 docs/s (5.24 s) |
| Score separation | relevant 0.9997 vs distractor 0.0001 (sigmoid) |
| VRAM (GTT) | ~610 MiB |
| Cold start | 6 s |
| Verdict | **GO** — sigmoid-calibrated; reserve for small top-k |

### STT — whisper-large-v3-turbo Q8_0 (Vulkan0)

| Metric | Value |
|--------|-------|
| Corpus RTF | 0.21 (4.8x realtime) |
| WER | ~0% semantic |
| Cold start | 334 ms |
| VRAM (Vulkan0) | 874 MiB |
| RSS | ~220 MiB |
| Verdict | **GO** — Q8_0/Q5_0 only; non-quantized HANGS the iGPU |

### TTS — Kokoro-82M ONNX (CPU)

| Metric | Value |
|--------|-------|
| RTF | 0.16-0.25 (real-time) |
| DNSMOS-OVRL | 3.49 |
| RSS | 547 MiB |
| Model size | 325 MiB |
| GPU usage | 0 MiB (CPU-only) |
| Verdict | **GO** — #1 TTS Arena; production choice |

### TTS — Piper-1 ONNX (CPU, runner-up)

| Metric | Value |
|--------|-------|
| RTF | 0.02-0.03 (30-50x realtime) |
| DNSMOS-OVRL | 3.47 |
| RSS | 163 MiB |
| First audio | 60-310 ms |
| GPU usage | 0 MiB (CPU-only) |
| Verdict | **GO** — latency/footprint floor; push-to-talk |

### STT — Moonshine base ONNX (CPU, runner-up)

| Metric | Value |
|--------|-------|
| Corpus RTF | 0.072 |
| Latency (2s command) | ~150 ms (no 30s encoder padding) |
| RSS | ~846 MiB (inflated by shared bench venv) |
| GPU usage | 0 MiB (CPU-only) |
| Verdict | **GO** — standalone PTT only; English-only |

---

## 2. Concurrent Performance (All 4 Sidecars Co-Resident)

Source: `gpumod-vkcc` FINDINGS.

### Capacity

| Resource | Budget | Used | Headroom |
|----------|--------|------|----------|
| iGPU VRAM (GTT) | ~16.3 GiB | 3.06 GiB | ~13.2 GiB |
| Host RSS | — | ~1.65 GiB | — |
| MemAvailable floor | — | 19.9 GiB | — |
| RTX 4090 delta | 0 MiB | 0 MiB | — |

### Latency Under Full Concurrency (adversarial: all 4 sidecars hit simultaneously)

| Workload | Isolation | Under concurrency | Degradation |
|----------|-----------|-------------------|------------|
| Embedding (batch 1) | 13.5 ms | ~27 ms (0.50x) | 2.0x |
| Rerank bge (10 docs) | 145 ms | ~436 ms (0.33x) | 3.0x |
| STT (whisper, RTF) | 0.21 | 0.924 | 4.4x |
| TTS (Kokoro, RTF) | 0.16-0.25 | 0.335 | ~1.3-2.1x |

All metrics stay within real-time (RTF ≤ 1 for STT and TTS). The single Vulkan
queue serializes compute — throughput drops but p95 latency stays ≤ 1.69x
isolation under realistic (non-adversarial) concurrency.

### Voice-RAG Turn Latency

| Scenario | End-to-end |
|----------|------------|
| Idle (no contention) | 4.0 s |
| Under load (all sidecars active) | 6.5 s |

A voice-RAG turn = STT a query → embed → rerank → TTS the answer.

### Placement Decision

| Stack | Configuration | Verdict |
|-------|---------------|---------|
| Embed + rerank + whisper STT on iGPU + Kokoro TTS on CPU | 3.06 GiB GTT / 1.65 GiB RSS | **GO** (production choice) |
| Moonshine-CPU STT split (frees Vulkan queue) | rerank +2.2x, embed +27% | **NO** — CPU saturates, Kokoro breaks real-time (p50 6.3s) |

---

## 3. qmd on iGPU — Per-Phase Latency

Source: measured during this session (2026-07-18). qmd v2.5.3 with 3 GGUF
models pinned to Vulkan0 (`GGML_VK_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=""`).
Knowledge base: 59 docs / 187 chunks (`tech-lead` collection).

### qmd Query Pipeline (3 phases)

| Phase | Model | iGPU Latency |
|-------|-------|--------------|
| Query expansion | qmd-query-expansion-1.7B Q4_K_M | 6.1 s |
| Embed query vectors (3) | embeddinggemma-300M Q8_0 | 751 ms |
| Rerank candidates (29) | qwen3-reranker-0.6B Q8_0 | 15.5 s |
| **Total end-to-end** | — | **~22 s** |

### VRAM Footprint (qmd 3-model stack)

| Model | Weights | VRAM (GTT) |
|-------|---------|------------|
| embeddinggemma-300M-Q8_0 | 319 MB | ~350 MiB |
| qmd-query-expansion-1.7B-Q4_K_M | 1.2 GB | ~1.3 GiB |
| qwen3-reranker-0.6b-Q8_0 | 610 MB | ~610 MiB |
| **Total** | **~2.1 GiB** | **~2.3 GiB** |

### Verdict

Usable for sparse `/groom`-style lookups (1 query per ticket, not in a hot
loop). Painful for interactive agent loops. The 1.7B expansion model (6.1s)
and the reranker (15.5s for 29 chunks) are the dominant costs.

To reduce latency without moving to a dGPU:
- `qmd search` (BM25-only, no LLM expansion): sub-second.
- `qmd query ... -n 3` (fewer rerank candidates): ~7s instead of ~22s.

---

## 4. All 7 GGUF Models — Aggregate Footprint

If qmd (3 models) + gpumod sidecars (4 models) ran simultaneously on the iGPU:

| Model | Purpose | Weights | VRAM (GTT) |
|-------|---------|---------|------------|
| embeddinggemma-300M-Q8_0 | qmd embed | 319 MB | ~350 MiB |
| qmd-query-expansion-1.7B-Q4_K_M | qmd expand | 1.2 GB | ~1.3 GiB |
| qwen3-reranker-0.6b-Q8_0 | qmd rerank (shared with gpumod) | 610 MB | ~610 MiB |
| Qwen3-Embedding-0.6B-Q8_0 | gpumod embed | 639 MB | ~1.36 GiB |
| bge-reranker-v2-m3-Q8_0 | gpumod rerank | 610 MB | ~620 MiB |
| ggml-large-v3-turbo-q8_0 | gpumod STT | ~1.5 GB | ~874 MiB |
| (Qwen3-Reranker shared) | — | — | — |
| **Total (6 unique)** | | **~4.9 GiB** | **~4.1 GiB** |

Fits within the ~16.3 GiB iGPU budget with ~12 GiB headroom. Not tested
concurrently (qmd and gpumod sidecars serve different use cases and aren't
typically co-resident). The `gpumod-vkcc` concurrency spike tested the 4
gpumod sidecars together (3.06 GiB); adding the 3 qmd models would push to
~5.4 GiB — still well within budget.

---

## 5. CPU-Only TTS/STT Footprint (ONNX)

These run on CPU alongside the iGPU sidecars. No GPU contention.

| Service | RSS | Model | Total RAM | GPU |
|---------|-----|-------|-----------|-----|
| Kokoro-82M TTS | 547 MiB | 325 MiB | 872 MiB | 0 MiB |
| Piper-1 TTS | 163 MiB | 63 MiB | 226 MiB | 0 MiB |
| Moonshine STT | ~846 MiB* | auto-download | ~846 MiB | 0 MiB |

\* Inflated by shared benchmark venv; ~150-200 MiB in a clean runtime.

---

## 6. Production Stack Summary

| Workload | Backend | Preset | Port | VRAM/RSS |
|----------|---------|--------|------|----------|
| Embedding | iGPU/Vulkan0 | `gguf-embedding-code-igpu` | 8211 | 1.36 GiB GTT |
| Rerank (default) | iGPU/Vulkan0 | `bge-reranker-v2-m3` | 8212 | 620 MiB GTT |
| Rerank (quality) | iGPU/Vulkan0 | `qwen3-reranker-0_6b` | 8213 | 610 MiB GTT |
| STT | iGPU/Vulkan0 | `whisper-vulkan` | 8220 | 874 MiB GTT + 220 MiB RSS |
| TTS (default) | CPU/ONNX | `kokoro-tts` | 8221 | 872 MiB RSS |
| TTS (low-latency) | CPU/ONNX | `piper-tts` | 8222 | 226 MiB RSS |
| STT (PTT runner-up) | CPU/ONNX | `moonshine-stt` | 8223 | ~846 MiB RSS |
| qmd expand | iGPU/Vulkan0 | (qmd-native) | — | ~1.3 GiB GTT |
| qmd embed | iGPU/Vulkan0 | (qmd-native) | — | ~350 MiB GTT |
| qmd rerank | iGPU/Vulkan0 | (shared with gpumod) | — | ~610 MiB GTT |

**RTX 4090: 0 MiB across all workloads.** The 4090 stays free for LLM generation.

---

## 7. What Did NOT Work on the iGPU

| Path | Failure mode | Verdict |
|------|-------------|---------|
| OuteTTS 0.2 (Vulkan0) | RTF 1.16-1.68 (fails ≤1); leaks default-speaker text | NO-GO |
| OuteTTS 0.3 (Vulkan0) | `codes audio size: 0` → `llama_encode()` failed (parser broken) | NO-GO (upstream) |
| OuteTTS 1.0 (Vulkan0) | No DAC decoder arch in llama.cpp mainline | NO-GO (upstream) |
| Non-quantized whisper | Hangs the iGPU | NO-GO (use Q8_0/Q5_0) |
| Moonshine-CPU STT in voice mode | Frees Vulkan queue but saturates CPU; Kokoro breaks real-time (p50 6.3s) | NO-GO for bundled use; OK standalone |

TTS mitigation: Kokoro-82M ONNX-CPU (operator-approved exception to the
GGUF-preference rule). OuteTTS upstream tracked in persistent memory
`outetts-1-0-dac-codec-cannot-synthesize-audio`.

---

## References

- Epic: `gpumod-g8py` (closed 2026-07-18, 17/18 children shipped)
- Spike FINDINGS: `docs/research/20260717_igpu_{embedding_rerank,stt_tts,all_sidecars_concurrency}/`
- Handoff: `.notes/2026-07-18/handoff-igpu-epic-impl.md`
- Follow-up spike: `gpumod-9l3t` (iGPU vs NVIDIA dGPU comparison)
- Commits: `111c2eb` (wave 1) → `1457e6b` (wave 2) → `050af59` (wave 3) → `c6ad1e2` (wave 4) → `a984a51` (wave 5) → `2910572` (wave 6)
