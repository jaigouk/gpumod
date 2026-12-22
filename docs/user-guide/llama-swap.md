---
title: One LAN port — the code model through llama-swap
last_reviewed: 2026-12-22
description: How the deployed "code" endpoint works — one LAN port routing to gpumod-managed members, the current single- and two-slot configurations, and the ASR sidecar that co-serves on the 16 GB card.
---

# One LAN port — the code model through llama-swap

*How clients reach the coding model on one port, what the two deployed hosts
currently run, and why the smaller card serves one slot plus an ASR sidecar.*

## The setup in one paragraph

Every client — IDE extensions, coding agents, curl — sends OpenAI-style
requests (`POST /v1/chat/completions`) to **one LAN port, 7140**, with
`"model": "code"`. [llama-swap](https://github.com/mostlygeek/llama-swap)
(v282, pinned) runs as the infrastructure unit `gpumod-llama-swap.service`
and routes by that model name to the gpumod-managed member unit. The member
is **preloaded** (already resident, no first-request load delay) and runs
`swap_group: true` semantics: at most one chat member resident at a time.
Every load still goes through the member unit's own preflight. The CLI
mechanics (render, install, routing-file contract) are in
[CLI Reference — gpumod llama-swap](../getting-started/cli.md#gpumod-llama-swap);
this page is the client- and operator-facing view.

## Current deployed choices

Two managed hosts, documented by hardware, not by name. Both serve the
`code` model name on :7140; what differs is the member and the sidecars.

### The 16 GB dGPU host (RTX 4060, 30 GiB RAM)

Mode **`code-16gb`** (`modes/code-16gb.yaml`, routing
`routing/llama-swap-16gb.yaml`) — the current configuration since
2026-12-22:

- **Member: `gemma4-12b-qat-mtp-q4`** — Gemma 4 12B IT QAT UD-Q4_K_XL + MTP
  draft model, **one slot** (`--parallel 1`), context **131072 tokens**
  (deliberately under the model's 262144 native max — the doubled q8_0 KV
  would drop free VRAM to ~2.1 GB, below the ASR burst's ~2.9 GB need;
  operator decision 2026-12-22: co-serving over window size),
  `--spec-draft-n-max 2`, declared 10000 MB VRAM (measured ~11.3 GB in use).
- **ASR sidecar: `transcribe-cohere-2.0`** on loopback **:8205** — Cohere
  Transcribe 2.0 (Q8_0 GGUF) served by a FastAPI wrapper
  (`gpumod.audio_apps.transcribe_asr`) that runs the transcribe.cpp CUDA
  CLI **per request**. The wrapper holds ≈0 VRAM at rest; each transcription
  bursts ~2.9 GB and releases **all** of it at exit. Measured on this host:
  61–62× realtime over HTTP (~1–5 s per request including the per-request
  model load), co-resident with the coding member without displacing it.
- **Why one slot:** the 16 GB card fits either two coding slots *or* one
  slot plus headroom for the ASR burst — not both. One slot keeps full
  native context (131072) for a single coding agent and leaves ~4.4 GB free
  at rest, which the ASR burst fits inside. The two-slot deep-agent
  configuration still exists on this host as mode `hermes-vibe-2x` (which
  uses the `--parallel 2` member preset and does **not** co-serve ASR).

Transcribe from anywhere on the LAN:

```bash
curl -X POST http://<host>:8205/transcribe \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "/path/to/audio.wav", "language": "en"}'
# -> {"text": "...", "language": "en", "duration_s": 11.0, "realtime_x": 61.0}
```

Input contract: 16 kHz mono WAV (the wrapper also accepts base64 WAV bytes
via `audio_bytes_b64`). Not streaming; word timestamps available
(`--timestamps word` on the CLI; the wrapper's response includes
`duration_s` / `realtime_x`).

### The eGPU host (RTX 4090, 24 GB VRAM)

Mode **`code`** (`modes/code.yaml`, routing `routing/llama-swap.yaml`) —
the two-slot configuration documented in
[Several clients on one port](concurrent-requests.md):

- **Member: `qwen38-27b-pi-q4xl-mtp`** (alias `pi`) and a second coding
  preset, preloaded, `--parallel 2`, **262144-token unified KV pool**
  shared by the two slots, 4 GiB RAM slot cache (`--cache-ram 4096`) so a
  paused conversation resumes in ~4 s.
- Embedding + reranking sidecars run on the host's iGPU (Vulkan), which
  shares system RAM with the LLM — the reason this host's usable RAM is
  ~28.6 GB, not 32 GB.

## Using it from a client

```bash
curl http://<host>:7140/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "code",
    "messages": [{"role": "user", "content": "Write a haiku about VRAM"}],
    "max_tokens": 64
  }'
```

Point any OpenAI-compatible tool at `http://<host>:7140/v1` with model
name `code`. Client-side recipes (Claude Code, aider, generic OpenAI SDK)
are in [OpenAI-compatible clients](openai-clients.md); the concurrency
behavior (what happens with 3+ simultaneous requests, queueing, 429s, the
shared-pool caution) is in
[Several clients on one port](concurrent-requests.md).

## Operator: verify the deployment

```bash
gpumod mode status                       # which mode is live, which services
gpumod llama-swap render                 # print the routing config it would install
gpumod llama-swap install --routing routing/llama-swap-16gb.yaml --yes
gpumod llama-swap check-concurrency      # measured slot/queue behavior (CPU-safe probe)
gpumod preflight all --service-id transcribe-cohere-2.0 --verbose
```

Changing the member preset or slots is a routing-file + mode-file edit
followed by `gpumod llama-swap install --yes` in a GPU window — the full
procedure (sizing → preset → routing) is
[Create or change a preset or mode](../internal/presets-workflow.md).

## Notes and limits

- **One owner of the member at a time.** llama-swap starts/stops the
  member's systemd unit itself; don't stop it by hand while llama-swap is
  routing (it restarts on the next request).
- **The ASR wrapper serializes requests** (one transcription at a time);
  concurrent transcriptions queue behind an asyncio lock.
- **Word timestamps prefer higher quantizations** — the deployed Q8_0 is
  the timing-safe choice; the Q6_K fallback (pre-registered in the preset
  comment) trades a little timing precision for ~0.5 GB VRAM.
- **Auto language detection returns no language label** — the wrapper
  passes an explicit `-l` (default `en`); pass `language` explicitly for
  the other 13 supported languages.
