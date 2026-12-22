---
title: Audio models (ASR + TTS)
last_reviewed: 2026-12-22
description: Run speech-to-text and text-to-speech as gpumod services — the seven bundled speech presets, the two serving patterns, their HTTP APIs, and the two bundled voice modes.
---

# Audio models (ASR + TTS)

*Everything gpumod ships for speech: which presets exist, how each serving
pattern holds (or does not hold) VRAM, and the HTTP API of each endpoint.*

## What is deployed today

One ASR endpoint across both hosts — not all seven presets are in use:

- **16 GB dGPU host** (`code-16gb` mode): `transcribe-cohere-2.0` (:8205,
  per-request burst) co-served beside the coding member — the deployed ASR
  endpoint.
- **eGPU host**: **no audio model in action.** The iGPU (Vulkan0) carries
  only the embedding + rerank sidecars; `whisper-vulkan` + `kokoro-tts`
  (the `voice` mode) and `qwen3-asr` + `vllm-tts` (the `speak` mode) are
  designed stacks, not deployed.
- `moonshine-stt` and `piper-tts` are registered presets only — not part of
  any deployed mode.

## The two serving patterns

Every audio preset is one of two shapes, and the shape decides where it
fits:

- **Resident sidecar** — the model loads when the unit starts and holds
  its VRAM/RAM until it stops. Right when the card is otherwise free
  (a dedicated voice mode).: `qwen3-asr`, `moonshine-stt`,
  `whisper-vulkan`, `kokoro-tts`, `piper-tts`, `vllm-tts`.
- **Per-request burst** — the unit starts with ≈0 VRAM held; each request
  spawns a CLI process that takes ~2.9 GB, transcribes, and releases
  **everything** at exit. Right for co-serving ASR beside a chat/coding
  member on one GPU: `transcribe-cohere-2.0` (measured 61–62× realtime
  over HTTP with the coding member resident; see
  [One LAN port: the code model through llama-swap](llama-swap.md)).

## The speech presets

All seven live in [`presets/speech/`](https://github.com/jaigouk/gpumod/tree/main/presets/speech).
Ports 8203–8223 are the reserved speech block.

| Preset | Kind | Engine | Port | VRAM / RAM | Pattern |
|---|---|---|---|---|---|
| `transcribe-cohere-2.0` | STT | transcribe.cpp (CUDA), Cohere Transcribe 2.0 Q8_0 GGUF | 8205 | burst ~2.9 GB, 0 at rest | burst |
| `qwen3-asr` | STT | Qwen3-ASR-1.7B (FastAPI, lazy load) | 8203 | 5000 MB | resident |
| `moonshine-stt` | STT | Moonshine base (FastAPI) | 8223 | ~550 MB RAM | resident |
| `whisper-vulkan` | STT | whisper.cpp large-v3-turbo Q8_0 (iGPU/Vulkan) | 8220 | ~875 MiB iGPU + 220 MB RSS | resident |
| `kokoro-tts` | TTS | Kokoro v1.0 ONNX (FastAPI) | 8221 | ~550 MB RAM | resident |
| `piper-tts` | TTS | Piper ONNX (FastAPI) | 8222 | ~160 MB RAM | resident |
| `vllm-tts` | TTS | Qwen3-TTS-0.6B custom voice (vLLM) | 8204 | vLLM-managed | resident |

Driver types: the FastAPI presets ride the standard fastapi driver (same
lifecycle, preflight, and health contract as any other service);
`whisper-vulkan` uses the dedicated `whisper` driver with the Vulkan
branch of the systemd template; `vllm-tts` is a plain vLLM service.

## STT HTTP APIs

### transcribe-cohere-2.0 (:8205) — `gpumod.audio_apps.transcribe_asr`

14-language offline ASR with word timestamps; **not** streaming; no
diarization; input is 16 kHz mono WAV.

```bash
# by path (the service reads the file where it lives)
curl -X POST http://localhost:8205/transcribe \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "/path/to/audio.wav", "language": "en"}'
# by bytes (no shared filesystem needed)
#   {"audio_bytes_b64": "<base64 WAV>", "language": "en"}

# -> {"text": "...", "language": "en", "duration_s": 11.0, "realtime_x": 61.0}
```

Semantics: `400` no audio given or malformed `language` (BCP-47 shape);
`503` config missing (CLI binary or model file not resolvable); `502` the
CLI failed (CUDA OOM, bad audio — stderr tail in the detail); `504` over
the timeout (`TRANSCRIBE_TIMEOUT_S` env, default 600 s). Requests are
**serialized** — one transcription at a time, the rest queue. Language
must be explicit: auto-detect returns no language label
(`en, de, es, fr, it, pt, nl, pl, el, ja, ko, zh, vi, ar`).

The CLI itself (word timestamps, transcript styles, batching) is
documented upstream in transcribe.cpp; the wrapper always passes
`--timestamps word` and never forces a backend.

### moonshine-stt (:8223) — `gpumod.audio_apps.moonshine_stt`

```bash
curl -X POST http://localhost:8223/transcribe \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "/path/to/audio.wav"}'
```

Same body shape as the transcribe wrapper (`audio_path` or
`audio_bytes_b64`); `/health` reports 503 until the model has loaded.

### qwen3-asr (:8203) and whisper-vulkan (:8220)

- `qwen3-asr` lazy-loads on first request (`unit_vars.lazy_load: true`);
  the unit starts in seconds, the model loads on the first transcription.
- `whisper-vulkan` runs whisper.cpp on the iGPU (Vulkan): ~875 MiB of
  iGPU VRAM, ~0 discrete VRAM, so it can sit beside any discrete-GPU LLM.
  Q8_0/Q5_0 models only — non-quantized whisper weights hang the iGPU
  (measured in the vkst spike).

## TTS HTTP APIs

### kokoro-tts (:8221) — `gpumod.audio_apps.kokoro_tts`

```bash
curl -X POST http://localhost:8221/synthesize \
  -H 'Content-Type: application/json' \
  -d '{"text": "Hello from the local stack", "voice": null, "speed": 1.0}'
# -> {"audio_base64": "...", ...}
```

### piper-tts (:8222) — `gpumod.audio_apps.piper_tts`

Same `/synthesize` shape (`text`, optional `voice`, `speed`); lighter
(~160 MB RSS), lower quality ceiling than Kokoro.

### vllm-tts (:8204)

Qwen3-TTS-0.6B served by vLLM's audio API — the heavyweight option, only
worth it when the card is otherwise free (that is what `speak` mode does).

## Voice modes

| Mode | Services | Design |
|---|---|---|
| `speak` | vLLM TTS + chat + embedding, all on the discrete GPU | the vLLM-only voice stack |
| `voice` | gguf embedding + bge reranker + whisper STT on the **iGPU** (Vulkan), Kokoro TTS on **CPU** | keeps the discrete GPU completely free for LLM generation — the measured split (iGPU STT, CPU TTS) from the vkcc/vkst spikes |

```bash
gpumod simulate mode voice     # check the fit first — always
gpumod mode switch voice
```

`voice` is the pattern for "chat LLM on the GPU, speech on everything
else"; `speak` is the pattern for "the GPU has nothing else to do".

## Running one audio service standalone

```bash
uv run gpumod template install transcribe-cohere-2.0 --yes   # render + install the unit
uv run gpumod preflight all --service-id transcribe-cohere-2.0 --verbose
uv run gpumod service start transcribe-cohere-2.0
curl http://localhost:8205/health
```

Preflight runs inside the unit too (`preflight_required: true`), so a
missing model file fails the start with a readable reason instead of a
half-up service. `gpumod service status transcribe-cohere-2.0` shows the
unit, port, and health.

## Building your own combination

1. Pick presets (or add one — see
   [Create or change a preset or mode](../internal/presets-workflow.md));
   the speech block is ports 8203–8223, keep new speech services inside
   it.
2. Write a mode YAML under `modes/` listing the service ids. The mode
   switch starts non-GPU (Vulkan/CPU) sidecars first and discrete-GPU
   services after — so an iGPU whisper and a discrete-GPU LLM compose
   without ordering surprises.
3. `gpumod simulate mode <id>` before switching; the simulator counts
   iGPU/RAM sidecars separately from discrete VRAM.

## Notes and limits

- **Burst ASR + coding member co-residency is measured**, not assumed:
  member ~11.3 GB + burst peak, ≥4.4 GB free at rest on a 16 GB card;
  the pre-registered fallback (smaller quant) is recorded in the preset
  comment if the fit degrades.
- **The burst wrapper's host RAM** is bounded (~3 GB RSS measured under a
  10G cgroup scope; the residency verification script
  `scripts/verify_transcribe_coresidency.py` always runs it through
  `scripts/safe-run.sh`). A resident sidecar instead pays RAM once at
  start — check `unit_vars.host_ram_mb` on each preset.
- **Concurrent speech requests**: resident FastAPI sidecars queue at the
  framework level; the transcribe wrapper serializes explicitly (one CLI
  at a time). For parallel ASR at scale, run the CLI's `--batch` mode
  directly.
- **iGPU whisper**: Q8_0/Q5_0 quants only, `--beam-size -1 --audio-ctx 0`
  already baked into the preset.
