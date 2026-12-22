---
title: Pick a Mode for Your Workload
description: Decision guide for the bundled gpumod modes — by use case and by how much VRAM your GPU has.
last_reviewed: 2026-12-22
---

# Pick a Mode for Your Workload

*Learn which bundled mode fits your use case and your GPU, before you
switch into it.*

A mode is a named bundle of services that gpumod starts and stops together
(see [Modes deep dive](../user-guide/modes-deep-dive.md) for how switching
works). The bundled modes were sized for a 24 GB card; this page helps you
pick one — or decide to build your own.

## Prerequisites

- gpumod initialized (`gpumod init`) — see [Getting Started](index.md)
- Know your VRAM: `gpumod status` prints it on the first line

## Decision tree

Start with your **primary task**:

- **Coding agent(s)** (Claude Code, aider, Hermes driving tools)
    - One coding agent on a 24 GB card → **`code`** — Qwen3.8-27B with the
      pi LoRA, MTP, single slot, 160K ctx, thinking off (~23.4 GB on the
      GPU), plus embedding and reranker sidecars on the iGPU. Needs a 24 GB
      card; on a smaller one, pick a mode from the table below that fits.
    - One coding agent + local speech-to-text on a **16 GB card** →
      **`code-16gb`** — Gemma 4 12B IT QAT + MTP, single slot, 131072 ctx
      (under the model's 262144 native max, so the ASR sidecar fits), plus
      the `transcribe-cohere-2.0` ASR sidecar on :8205 that bursts
      ~2.9 GB per request and releases it (13 200 MB declared total). See
      [One LAN port: the code model through llama-swap](../user-guide/llama-swap.md).
    - Need 2–3 *concurrent* agents → no bundled mode any more; start the
      multi-slot `gemma4-26b-a4b-q4-multi` service directly. See
      [Multi-agent with cont-batching](../user-guide/multi-agent.md).
    - Need 5 cheap parallel sessions, smaller model → **`multi-agent-gpt-oss`**
      (GPT-OSS 20B, 14 GB).
- **Research / long-form reasoning** → **`hermes-agent`** (Gemma 4
  26B-A4B QAT + MTP, single slot, multimodal, 256K ctx) or **`nemotron`**
  for a single reasoning model.
- **RAG / semantic search only** (no local chat LLM) → **`rag`** — two
  embedding models, 7.5 GB total, leaves the rest of the GPU free.
- **Voice** (ASR + TTS + chat) → **`speak`**.
- **Vision (image inputs)** → no bundled mode; the multi-slot Gemma preset
  is text-only. Start the single-slot `gemma4-26b-a4b-q4` service directly,
  or [create a mode](cli.md#mode-create) around it.
- **Benchmarking / measuring a model in isolation** → **`blank`** first
  (stops everything, 0 MB), then start only the service under test.
- **Finetuning on the same GPU** → **`finetuning`** — keeps only the small
  embedding service, on the iGPU, so the training job gets the whole
  discrete GPU.

## VRAM-fit table

Discrete-GPU VRAM per bundled mode (from `gpumod mode list`; iGPU sidecars
use system RAM and are not counted) against common GPU
sizes. ✓ = fits with headroom, ⚠ = fits but tight, ✗ = does not fit.

| Mode | Total VRAM | 12 GB | 16 GB | 24 GB |
|---|---:|:-:|:-:|:-:|
| `blank` | 0 MB | ✓ | ✓ | ✓ |
| `finetuning` | 0 MB (iGPU embedding) | ✓ | ✓ | ✓ |
| `rag` | 7,500 MB | ✓ | ✓ | ✓ |
| `multi-agent-gpt-oss` | 14,000 MB | ✗ | ⚠ | ✓ |
| `multi-agent-qwen3-coder` | 20,000 MB | ✗ | ✗ | ✓ |
| `speak` | 22,000 MB | ✗ | ✗ | ⚠ |
| `multi-agent-qwen3-next` | 22,000 MB | ✗ | ✗ | ⚠ |
| `hermes-agent` | 22,000 MB | ✗ | ✗ | ⚠ |
| `code` | 23,400 MB | ✗ | ✗ | ⚠ |
| `code-16gb` | 13,200 MB | ✗ | ✓ | ✓ |
| `nemotron` | 22,500 MB | ✗ | ✗ | ⚠ |
| `hacker` | 22,500 MB | ✗ | ✗ | ⚠ |

"Tight" means under ~2 GB of headroom on a 24 GB card — fine for the
designed workload, but don't co-run anything else on the GPU. Always
confirm with a simulation, which accounts for *your* GPU and any context
overrides:

```bash
gpumod simulate mode hermes-agent
```

Expected output:

```
Fits: 22500 / 24564 MB (headroom: 2064 MB)
```

## Which model does a mode load?

Three places to look, in increasing detail:

1. `gpumod mode status` (after switching) or `gpumod mode list` — names and
   VRAM totals.
2. The mode YAML in
   [`modes/`](https://github.com/jaigouk/gpumod/tree/main/modes) — the
   service ID list, often with extensive design-rationale comments
   (e.g. `code.yaml` records why it trades multi-slot for the pi model).
3. The service preset in
   [`presets/`](https://github.com/jaigouk/gpumod/tree/main/presets) — the
   exact model file, quantization, context size, and launch flags.

## What happened

Mode VRAM totals are additive: each member preset declares an empirically
measured `vram_mb`, and gpumod refuses switches whose sum exceeds your GPU.
The bundled catalog therefore encodes the host's tested configurations —
picking a mode is picking a *validated* VRAM budget, not just a model.

## Next steps

- [Run your first service](first-service.md) — if you haven't started
  anything yet
- [Modes deep dive](../user-guide/modes-deep-dive.md) — lifecycle, sleep,
  and drift recovery
- [OpenAI-compatible clients](../user-guide/openai-clients.md) — connect a
  client once your mode is up
- [CLI Reference](cli.md#gpumod-mode) — `mode create` for your own bundles
- [Create or change a preset or mode](../internal/presets-workflow.md#9-create-a-mode)
  — build your own mode or preset when no bundled one fits
