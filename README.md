# gpumod

GPU Service Manager for ML workloads on Linux/NVIDIA systems.

gpumod manages vLLM, llama.cpp, FastAPI, and Docker-based inference services on
NVIDIA GPUs. It tracks VRAM allocation, supports mode-based service switching,
provides VRAM simulation before deployment, and exposes an MCP server for AI
assistant integration.

## Features

- **Service Management** -- Register, start, stop, and monitor GPU services
  with support for vLLM, llama.cpp, FastAPI, and Docker drivers
- **Mode Switching** -- Define named modes (e.g., "chat", "coding") that
  bundle services together and switch between them
- **VRAM Simulation** -- Simulate VRAM for any configuration before
  deployment, with alternative suggestions when capacity is exceeded
- **Model Registry** -- Track ML models with metadata from HuggingFace Hub
  or GGUF files, with automatic VRAM estimation
- **MCP Server** -- Expose GPU management as an MCP server for Claude Code,
  Cursor, Claude Desktop, and other MCP-compatible AI assistants
- **Template Engine** -- Generate and install systemd unit files from Jinja2
  templates, customized per driver type
- **AI Planning** -- LLM-assisted VRAM allocation suggestions (advisory only)
- **Interactive TUI** -- Terminal dashboard with live GPU status
- **Rich CLI** -- Beautiful output with tables, VRAM bar charts, and JSON mode
- **Several clients, one port** -- llama-swap serves an OpenAI-compatible API
  on one LAN port; the two-slot code mode answers 2 requests at once and
  queues up to 32, the one-slot 16 GB-card variant co-serves a local ASR
  endpoint (see
  [One LAN port: the code model through llama-swap](docs/user-guide/llama-swap.md)
  and [Several clients on one port](docs/user-guide/concurrent-requests.md))
- **Host-Stability Doctor** -- Preflight checks (`gpumod doctor sysctl`,
  `gpumod doctor oom-protection`, `gpumod doctor venv`) that catch
  fragmentation-class freezes and operator-disconnect failures BEFORE
  they happen. Installable systemd drop-ins in
  [scripts/oom-protection/](scripts/oom-protection/) protect critical
  services (code-server, SSH) from being killed under memory pressure.

## Installation

Requires [uv](https://docs.astral.sh/uv/), Python >= 3.12, Linux with
NVIDIA GPU, and `nvidia-smi` in PATH.

```bash
git clone https://github.com/jaigouk/gpumod.git
cd gpumod
uv sync

# Install globally so `gpumod` is always on your PATH
uv tool install -e .
```

## Quick Start

```bash
# Initialize database and load presets
gpumod init

# Check GPU status
gpumod status

# List services
gpumod service list
```

## Deploying a Service

gpumod auto-generates systemd unit files from presets — no manual unit files needed.

```bash
# Enable user-level systemd lingering (one-time setup)
sudo loginctl enable-linger $USER

# Preview the generated unit file
gpumod template generate vllm-chat

# Install it to ~/.config/systemd/user/
gpumod template install vllm-chat --yes

# Start the service (uses systemctl --user, no sudo needed)
gpumod service start vllm-chat
```

See the [Getting Started](https://jaigouk.com/gpumod/getting-started/) guide
for full setup instructions.

## Modes: Maintaining Combinations of Models

A **mode** is a named YAML file under [`modes/`](modes/) that declares a
combination of models — chat members, embedding/reranking sidecars, ASR —
to be started, stopped, and VRAM-fitted **as one unit**. `gpumod mode
switch` computes the diff against what is running and settles the card
into exactly that combination; the fit check refuses combinations that
don't fit your GPU.

```yaml
# modes/code-16gb.yaml — two models co-serving on one 16 GB card:
services:
  - gemma4-12b-qat-mtp-q4      # coding member (--parallel 1, :7107)
  - transcribe-cohere-2.0      # ASR sidecar (:8205, burst VRAM)
```

```bash
gpumod mode list                          # what combinations exist

# Simulate VRAM usage before switching
gpumod simulate mode code-16gb

# Switch modes (starts/stops services automatically)
gpumod mode switch code-16gb

gpumod mode status                       # what is live right now

# Launch interactive TUI
gpumod tui
```

Bundled examples: `code-16gb` (one coding agent + local speech-to-text on
a 16 GB card), `code` (two coding slots + iGPU sidecars on a 24 GB card),
`voice` (speech on iGPU/CPU, GPU left free), `rag`, `hermes-agent`,
`blank` — the full decision guide is
[Pick a mode](docs/getting-started/pick-a-mode.md); lifecycle, sleep
states, and drift recovery are in the
[Modes deep dive](docs/user-guide/modes-deep-dive.md). To build your own
combination, copy a mode YAML, edit the service list, and switch — see
[Create or change a preset or mode](docs/internal/presets-workflow.md).

## MCP Integration

gpumod exposes 16 tools and 8 resources via the
[Model Context Protocol](https://modelcontextprotocol.io/). Add it to your
IDE to let AI assistants query GPU status, simulate VRAM, switch modes,
discover models on HuggingFace, and consult an RLM-based reasoning engine
for complex questions like "Can I run Qwen3-235B on 24GB?".

```json
{
  "mcpServers": {
    "gpumod": {
      "command": "uv",
      "args": ["--directory", "/path/to/gpumod", "run", "python", "-m", "gpumod.mcp_main"],
      "env": {
        "OTEL_SDK_DISABLED": "true"
      }
    }
  }
}
```

> **Important:** gpumod depends on opentelemetry. Without `OTEL_SDK_DISABLED=true`,
> the SDK may print a startup message to stdout, which corrupts the JSON-RPC
> stream and causes MCP clients (Hermes, Claude Code, etc.) to fail with
> `Failed to parse JSONRPC message from server`.

See [MCP Integration](docs/user-guide/mcp.md) for setup instructions for Claude Code,
Cursor, Claude Desktop, and Antigravity.

## Configuration

All settings are configurable via environment variables with the `GPUMOD_`
prefix. A `.env.example` file is included in the repository root — copy it to
`.env` and uncomment the variables you want to override.

Key settings include preflight thresholds (RAM/VRAM), LLM backend
configuration, database path, and MCP rate limits. See
[Configuration](docs/getting-started/configuration.md) for the full list.

## Documented Hosts (deployment choices)

The bundled modes and routing files encode two reference deployments,
described by hardware rather than host name:

- **The 16 GB dGPU host** (RTX 4060, 30 GiB RAM) — mode `code-16gb`:
  one coding agent (Gemma 4 12B IT QAT + MTP, `--parallel 1`, full 131072
  ctx) **plus** a local speech-to-text endpoint (`transcribe-cohere-2.0`,
  Cohere Transcribe 2.0 Q8_0, :8205) whose per-request VRAM burst (~2.9 GB,
  61–62× realtime measured) releases completely at exit. 13 200 MB declared
  total on a 16 GB card.
- **The eGPU host** (RTX 4090, 24 GB VRAM over an external link) — mode
  `code`: two coding slots (Qwen3.8-27B with the pi LoRA, `--parallel 2`,
  262144-token unified KV pool, 4 GiB RAM slot cache), embedding + reranking
  sidecars on the iGPU. ~23.4 GB declared total.

Both expose the `code` model on one LAN port (:7140) via llama-swap.
Details: [One LAN port: the code model through llama-swap](docs/user-guide/llama-swap.md).

## Audio Models

Speech presets live in [`presets/speech/`](presets/speech/) and can run
standalone or bundled into voice modes. **What is actually in action today**
— one ASR endpoint across both hosts, not all seven presets:

- **16 GB dGPU host (`code-16gb` mode)** — `transcribe-cohere-2.0` (:8205,
  per-request burst) co-served beside the coding member. This is the only
  deployed ASR endpoint.
- **eGPU host** — **no audio model in action.** The iGPU (Vulkan0) carries
  only the embedding + rerank sidecars; `whisper-vulkan` + `kokoro-tts`
  (the `voice` mode) and `qwen3-asr` + `vllm-tts` (the `speak` mode) are
  designed stacks, not deployed.
- `moonshine-stt` and `piper-tts` are registered presets only — not part of
  any deployed mode.

| Kind | Preset | Engine / port | In action today |
|---|---|---|---|
| STT | `transcribe-cohere-2.0` | transcribe.cpp CUDA, :8205 | **16 GB dGPU host** — deployed, co-serves with the coding member |
| STT | `whisper-vulkan` | FastAPI, :8220 | eGPU host — designed for `voice` mode, not deployed |
| TTS | `kokoro-tts` | FastAPI, :8221 | eGPU host — designed for `voice` mode, not deployed |
| STT | `qwen3-asr` | FastAPI, :8203 | eGPU host — `speak` mode, not deployed |
| TTS | `vllm-tts` | vLLM, :8204 | eGPU host — `speak` mode, not deployed |
| STT | `moonshine-stt` | FastAPI, :8223 | registered, unused |
| TTS | `piper-tts` | FastAPI, :8222 | registered, unused |

The two serving patterns:

- **Resident sidecar** — the model loads at unit start and holds its VRAM
  (whisper, kokoro, qwen3-asr, moonshine, piper); right for a dedicated
  voice mode where the card is otherwise free (whisper's home is the iGPU,
  so the 4090 stays free for LLM generation).
- **Per-request burst** — the transcribe.cpp wrapper (`transcribe-asr`)
  holds ≈0 VRAM at rest and runs the CLI per request; right for
  co-serving ASR beside a coding member on one GPU.

```bash
# start the deployed ASR endpoint and transcribe a file
uv run gpumod service start transcribe-cohere-2.0
curl -X POST http://localhost:8205/transcribe \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "/path/to/audio.wav", "language": "en"}'
# -> {"text": "...", "duration_s": 11.0, "realtime_x": 61.0}
```

Prefer a bundled mode when you want the whole voice stack: `gpumod simulate
mode voice`, then `gpumod mode switch voice`.

## Several Clients, One Port

Apps and agents all send OpenAI-style requests (`/v1/chat/completions`) to **one
port**, 7140, where llama-swap routes them by `model` name to the right
llama.cpp server. In the two-slot code mode (eGPU host):

- **2 requests run at the same time** (`--parallel 2`); requests 3-32 queue,
  and request 33+ gets HTTP 429.
- **Each slot owns exactly 524,288 tokens** of the 1,048,576-token KV pool
  (`kv_unified false`: the slots preallocate the whole pool and are
  partitions, not a shared pool). One request cannot use more than its slot's
  per-request ceiling — a bigger prompt must name the `mg15-q4xl-low-1m`
  on-demand lane explicitly, which swaps the code member out first
  (`swap_group`) so it never fails the member's VRAM preflight.
- **Prompt caches are per-slot** (`kv_unified false`): no cross-slot sharing.
- Only one model is loaded at a time; asking for another model swaps it in
  (~60 s).

On the 16 GB dGPU host the `code` name serves **one slot** (131072 ctx,
under the model's 262144 native max so the ASR sidecar fits) — same port,
same model name, same queueing/429 behavior, half the concurrency.

Worked curl example (both endpoints of the 16 GB dGPU host co-serving): the
coding model through llama-swap, then the ASR sidecar:

```bash
# 1. Chat through llama-swap :7140 (model name "code" -> the gemma member)
curl http://localhost:7140/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "code",
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    "max_tokens": 200,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
# -> choices[0].message.content == "OK"
# (with thinking ON — the member's server-side default — a terse prompt
# spends its tokens in the reasoning phase; disable it per-request as above
# when you want short direct answers)

# 2. Speech-to-text on the co-resident ASR sidecar (:8205)
curl -X POST http://localhost:8205/transcribe \
  -H 'Content-Type: application/json' \
  -d '{"audio_path": "/path/to/audio.wav", "language": "en"}'
# -> {"text": "...", "language": "en", "duration_s": 11.0, "realtime_x": 55.0}
# (audio_bytes_b64 accepted as an alternative to audio_path)
```

Prove the port's concurrency on demand with `gpumod llama-swap
check-concurrency` (16 clients by default). The plain-language guide, with
the measured numbers, is
[docs/user-guide/concurrent-requests.md](docs/user-guide/concurrent-requests.md);
the deployed host choices and the ASR design are in
[docs/user-guide/llama-swap.md](docs/user-guide/llama-swap.md).

## Host Stability

On hosts where GPU services compete with desktop apps, browsers, and CI
runners, the dominant failure mode is `cudaHostAlloc` hanging the NVIDIA
driver when contiguous high-order pages are exhausted. gpumod ships four
layers of defense:

1. **Preflight RAMCheck** — refuses to start services when MemAvailable is
   below a safe floor (`model_size × factor + 1024 MB`; the factor is 0.9
   for CUDA services, 1.0 for Vulkan/iGPU ones, and a preset can override it
   with `unit_vars.mmap_overhead_factor`; a split GGUF counts all its shards).
2. **`vm.min_free_kbytes=1 GiB`** — installer at
   [scripts/install-gpumod-sysctl.sh](scripts/install-gpumod-sysctl.sh)
   tells the kernel to keep more contiguous pages free at all times.
3. **`GGML_CUDA_NO_PINNED=1`** is set by default in the llamacpp systemd
   template — `cudaMallocHost` is bypassed, eliminating the freeze class
   entirely with ~0.3% TPS cost (measured 2026-05-26).
4. **Cgroup memory protection for code-server / SSH** — installer at
   [scripts/oom-protection/install.sh](scripts/oom-protection/install.sh)
   keeps the operator connected during heavy GPU loads.

After installation, run `gpumod doctor sysctl` and
`gpumod doctor oom-protection` to verify the protections are in place.

## Security

Input validation at every boundary, error sanitization, rate limiting,
parameterized queries, sandboxed templates, and no `shell=True`. See
[Security](docs/architecture/SECURITY.md) for the full threat model.

## Documentation

| Document | Description |
|----------|-------------|
| [CLI Reference](docs/getting-started/cli.md) | All commands: status, service, mode, simulate, model, template, plan, tui |
| [MCP Integration](docs/user-guide/mcp.md) | MCP server setup for Claude Code, Cursor, Claude Desktop, Antigravity |
| [Configuration](docs/getting-started/configuration.md) | Environment variables, LLM backends, settings |
| [AI Planning](docs/user-guide/ai-planning.md) | LLM-assisted VRAM allocation planning |
| [Architecture](docs/architecture/index.md) | System design and component overview |
| [Security](docs/architecture/SECURITY.md) | Threat model, input validation, security controls |
| [Benchmarks](docs/benchmarks/README.md) | LLM benchmark framework and results |
| [Contributing](docs/contributing.md) | Development setup, tests, code quality, PR process |

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.

Copyright 2026 Jaigouk Kim
