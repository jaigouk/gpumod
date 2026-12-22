---
title: Presets Reference
description: gpumod preset YAML schema, defense flags, MTP accounting and preflight factors.
last_reviewed: 2026-12-12
---

# Presets Reference

Presets are YAML files that define service configurations for repeatable
deployments. They are loaded into the database via `gpumod init` or
`gpumod preset sync`, and rendered into systemd unit files by
`gpumod template install`.

This page is the reference. To create or change a preset or mode (sizing
`vram_mb` from a measured peak, the fit test, llama-swap routing, going live),
follow [Create or change a preset or mode](presets-workflow.md).

## Preset directory structure

```
presets/
  llm/                         # 40+ LLM presets (Gemma 4, Qwen 3.5/3.6, GLM, Llama, etc.)
    gemma4-26b-a4b-q4.yaml         # single-slot vision-enabled
    gemma4-26b-a4b-q4-multi.yaml   # 3-slot text-only (gpumod-8xaq)
    qwen35-27b-q4-multi.yaml
    qwen3-coder-multi.yaml
    ...
  vllm/                        # vLLM servers (chat, embed, ASR, TTS, etc.)
  fastapi/                     # FastAPI servers (embeddings, custom backends)
```

## Preset YAML schema

Each preset file must conform to the `PresetConfig` Pydantic schema in
`src/gpumod/models.py`:

```yaml
# Required fields
id: gemma4-26b-a4b-q4-multi           # unique service id (rule below)
name: Gemma 4 26B-A4B Multi-Agent     # human-readable name
driver: llamacpp                       # vllm | llamacpp | fastapi | docker
vram_mb: 20000                         # additive VRAM budget in MB

# Optional fields
port: 7109                             # service port
context_size: 131072                   # context window (tokens)
kv_cache_per_1k: 8                     # KV memory per 1K tokens (informational)
model_id: unsloth/gemma-4-26B-A4B-it-GGUF
model_path: $HOME/bin/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf   # $HOME expanded at install
health_endpoint: /health
startup_timeout: 240
supports_sleep: false                  # gpumod's sleep/wake support
sleep_mode: none                       # none | l1 | l2 | router
preflight_required: true               # run gpumod preflight before ExecStart
unit_template: custom.j2               # override the default driver template
unit_vars:                             # variables passed to the Jinja2 template
  model_path: $HOME/bin/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf
  context_size: 393216                 # multi-slot: per_slot × parallel
  n_gpu_layers: 999
  jinja: true
  flash_attn: true
  extra_args: "--parallel 3 --cont-batching ..."   # raw driver-specific flags
```

`id` must be a valid service id: 1-64 characters from letters, digits, `-`,
`_` and `.`, starting with a letter or digit, with no leading/trailing or
doubled dot (so `laguna-s-2.1-q2kxl` is fine). It becomes the unit file name
`<id>.service` and the `--service-id` argument of `ExecStartPre`, so a preset
file with an invalid id is skipped with a warning when presets are loaded.
The id must also not match a unit that already exists in another systemd user
unit directory (for example `pipewire` while `/usr/lib/systemd/user/pipewire.service`
exists): gpumod refuses to install such a unit, and `gpumod discover` refuses to
generate the preset, because the user unit would shadow the system one.

`unit_vars.extra_args` is the most flexible field — it's appended verbatim to
the driver's `ExecStart` so any driver-specific flag works without changing
the template. See the [Multi-slot patterns](#multi-slot-patterns) section.

## Driver types

| Driver | Use Case | Template | Notes |
|--------|----------|----------|-------|
| `vllm` | vLLM inference server | `vllm.service.j2` | OpenAI-compatible, sleep_mode l1/l2 supported |
| `llamacpp` | llama.cpp server | `llamacpp.service.j2` | Sets `GGML_CUDA_NO_PINNED=1` by default (see [Defense flags](#defense-flags)) |
| `fastapi` | Custom FastAPI server | `fastapi.service.j2` | For embedding / custom backends |
| `docker` | Docker container | N/A — uses Docker SDK | Sandboxed; no `--privileged`, no host network |

## Built-in presets

gpumod ships 90+ presets in `presets/llm/`, `presets/embedding/`, and
`presets/speech/`. The set below is representative; run
`gpumod service list` for the full current catalog.

### LLM single-slot (one agent, full per-request bandwidth)

| Preset | Driver | Model | VRAM | Notes |
|--------|--------|-------|------|-------|
| `gemma4-26b-a4b-q4` | llama.cpp | Gemma 4 26B-A4B UD-IQ4_XS | 20 GB | Multimodal (vision via `--mmproj`) |
| `gemma4-12b-q4` / `-q5` / `-q8` | llama.cpp | Gemma 4 12B IT | 14-17 GB | Quality ladder |
| `qwen35-27b-q4` / `-q3` | llama.cpp | Qwen 3.5 27B dense | 18-20 GB | Dense (all params active) |
| `qwen35-35b-a3b-*` | llama.cpp | Qwen 3.5 35B-A3B MoE | 18-22 GB | Several imatrix variants |
| `qwen4-35b-a3b-iq4xs-low` / `-iq4xs-e8` / `-iq4nl-e8` | llama.cpp | Qwen4-35B-A3B MoE (UD-IQ4_XS / UD-IQ4_NL) | 23 GB | Retune bench arms S1/S3/S4 (gpumod-bqt2), not production: effort low; `--ple` Q8_0 engram; IQ4_NL + `--ple` Q8_0 at 147456 ctx |
| `qwen4-35b-gsq-iq3xxs` / `-low` | llama.cpp | Qwen4-35B-A3B MoE GSQ-RCO IQ3_XXS (3.25 bpw non-uniform) | 23 GB | 3-bit-class bench arms (gpumod-95i6), not production: `--ple` Q8_0 n-gram table (21.76 GB, PLE-only — no backbone shard 2); 524288 ctx q8_0 K/V; no MTP (rejected by the ladder); `-low` adds reasoning_effort low |
| `llama-3.1-8b` | vLLM | Llama 3.1 8B Instruct | 8 GB | Small reference |
| `mistral-7b` | vLLM | Mistral 7B v0.3 | 6 GB | Small reference |

### LLM multi-slot (cont-batching, multi-agent)

| Preset | Driver | Backbone | Slots × Ctx | VRAM | Notes |
|--------|--------|----------|-------------|------|-------|
| `gemma4-26b-a4b-q4-multi` | llama.cpp | Gemma 4 26B-A4B | 3 × 128K | 20 GB | **Production hermes-agent mode** (gpumod-8xaq; code mode moved to `qwen38-27b-pi-q4xl-mtp` in gpumod-4us0). 132 TPS aggregate. |
| `qwen35-27b-q4-multi` | llama.cpp | Qwen 3.5 27B dense | 3 × 40K | 18 GB | |
| `qwen35-35b-a3b-q4-multi` | llama.cpp | Qwen 3.5 35B-A3B MoE | 3 × 32K | 22 GB | |
| `qwen3-coder-multi` / `-multi-p3` | llama.cpp | Qwen 3 Coder | varies | 18 GB | |
| `gpt-oss-20b-multi` | llama.cpp | GPT-OSS 20B | 3 × varies | 18 GB | |

### Embedding / utility

| Preset | Driver | Model | VRAM |
|--------|--------|-------|------|
| `vllm-embedding-code` | vLLM | Qwen3-Embedding-0.6B | 2.5 GB |
| `vllm-embedding` | vLLM | Qwen3-VL-Embedding | 5 GB |
| `bge-large` | FastAPI | BGE Large EN v1.5 | 1 GB |
| `vllm-reranker` | vLLM | Qwen3-VL-Reranker | 6 GB |

## Creating custom presets

The full procedure is [Create or change a preset or mode](presets-workflow.md).
In short:

1. Create a YAML file following the schema above.
2. Put it in `presets/llm/`, or in your own directory (for example
   `~/gpumod-presets/llm/my-model.yaml`) listed in `GPUMOD_EXTRA_PRESET_DIRS`
   (`:`-separated). Every gpumod process (CLI, `gpumod watch`, TUI, MCP server)
   must see that variable; a directory that is not listed is dropped by the
   next sync. `gpumod init --preset-dir <dir>` only checks that the directory
   is already listed. Do not use `GPUMOD_PRESETS_DIR` for this: it replaces
   the built-in presets directory instead of adding to it.
3. Sync it into the database and render the unit:

```bash
gpumod preset sync
gpumod template install <id> --yes    # re-render the systemd unit
```

## Multi-slot patterns

llama.cpp supports concurrent generation via `--parallel N --cont-batching`
— N independent KV cache slots, scheduler packs incoming requests across
them. From the operator's perspective each multi-slot preset is still **one
service / one systemd unit**; the multi-agent fan-out happens inside
llama-server.

**Shared or split context (`-kvu`).** Without `-kvu`, `context_size` is split
evenly: each slot gets `context_size / N`, fixed. With `-kvu` the slots share
one pool of `context_size`, so a single request can use all of it, but two
requests both still generating that together exceed the pool are **both**
failed by llama.cpp. Choose `-kvu` when one request must reach the full context
and long sessions rarely overlap (code mode, gpumod-7ggy.2; the split layout was
declined in gpumod-l25a). Choose split when every request must be guaranteed its
share. Either way, pin `--cache-ram` explicitly (gpumod-m8gu). User-facing
explanation: [Several clients on one port](../user-guide/concurrent-requests.md).

Naming convention: append `-multi` (or `-multi-pN` for an explicit slot
count) to the preset id.

### Example — `presets/llm/gemma4-26b-a4b-q4-multi.yaml`

```yaml
id: gemma4-26b-a4b-q4-multi
name: Gemma 4 26B-A4B IT UD-IQ4_XS Multi-Agent (N=3, 128K per slot)
driver: llamacpp
port: 7109
vram_mb: 20000
context_size: 131072            # per-slot ctx (informational; the unit uses total)
kv_cache_per_1k: 8
model_id: unsloth/gemma-4-26B-A4B-it-GGUF
model_path: $HOME/bin/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf
health_endpoint: /health
startup_timeout: 240
supports_sleep: false
sleep_mode: none
preflight_required: true
unit_vars:
  model_path: $HOME/bin/gemma-4-26B-A4B-it-UD-IQ4_XS.gguf
  context_size: 393216         # total context (per_slot × parallel)
  n_gpu_layers: 999
  jinja: true
  flash_attn: true
  extra_args: >-
    --parallel 3 --cont-batching --threads 16
    --cache-type-k q8_0 --cache-type-v q8_0
    --slot-save-path $HOME/.cache/llama-slots
    --temp 1.0 --top-p 0.95 --top-k 64
    --chat-template-kwargs '{"enable_thinking":true}'
```

Key knobs:

- `--parallel N` — number of slots (N=3 is the throughput knee on Gemma 4 26B-A4B; see [research](../research/20260604_multi_agent_hermes_capacity/README.md))
- `--cont-batching` — interleave decode steps across slots
- `--cache-type-k/v q8_0` — quantize KV cache (~8 MiB/1K per slot on Gemma 4 sliding-window layers)
- `--slot-save-path <dir>` — persist per-slot KV to disk for "agent disconnect/reconnect with memory" (see [Defense flags](#defense-flags))
- `--chat-template-kwargs '{"enable_thinking":true}'` — required for Gemma 4 / Qwen 3.5+ reasoning mode

**Empirical throughput curve** for Gemma 4 26B-A4B at N=3 (text-only, vllm-embedding-code co-tenant; full table in the [gpumod-8xaq research README](../research/20260604_multi_agent_hermes_capacity/README.md)):

| per-slot ctx | aggregate TPS | per-call TPS | verdict |
|---:|---:|---:|---|
| 64K | 142 | 70 | narrow throughput max |
| **128K** | **132** | **69** | **sweet spot — production target** |
| 200K | 79 | 29 | -45% TPS, 3× Dev latency |
| 256K | 10 | — | **collapsed** — attention compute scales with allocated slot ctx |

The cliff between 200K and 256K is the reason `gemma4-26b-a4b-q4-multi` ships
at 128K per slot, not the model's native 256K. Do not raise ctx above 128K
per slot without re-benching.

## Defense flags

### `GGML_CUDA_NO_PINNED=1` (default for all `llamacpp` services)

Set unconditionally in `src/gpumod/templates/systemd/llamacpp.service.j2`.
Bypasses `cudaMallocHost`, eliminating the page-fragmentation freeze class
where NVIDIA's driver hangs waiting for contiguous high-order pages and no
OOM signal fires (gpumod-x7rv root-cause; gpumod-56md fix).

Cost: ~0.3% TPS regression measured 2026-05-26. **Do not remove without a
fresh benchmark on the lower RAM floor.**

### `unit_vars.slot_watchdog` (decode-wedge watchdog, gpumod-4vcz)

Opt a llamacpp preset into the slot-progress watchdog
(`gpumod-slot-watchdog.timer`, see `gpumod watchdog` in the
[CLI reference](../getting-started/cli.md)):

```yaml
unit_vars:
  slot_watchdog: restart              # off (default) | alert | restart
  slot_watchdog_stall_seconds: 120    # optional, min 60
```

- `alert`: one WARNING + one evidence record per wedge;
  `restart`: the same, then `systemctl --user try-restart` (900 s cooldown).
- Absent or `off` = not watched. Any other value (`true`, typos) is a config
  error: the service is skipped and the tick exits 1.
- `slot_watchdog_stall_seconds` must exceed one prompt batch at the preset's
  slowest prefill (`n_batch / t/s`); default 120 s.
- An opted-in preset's `startup_timeout` must cover a cold load: a `/slots`
  5xx streak (load/warmup) longer than `startup_timeout` + 300 s is flagged
  `not_ready_timeout` and, with `restart`, restarted (gpumod-xljs).
- Only single-model llamacpp presets with `/slots` enabled may opt in: no
  `models_dir` (router mode) and no `--no-slots`. A unit test enforces this.
  Do not opt in bench presets: a restart mid-run corrupts the benchmark.
- After editing the preset, run any syncing gpumod command so the DB gets the
  new `unit_vars` (the tick reads the DB without syncing).

Every llamacpp unit also gets `TimeoutStopSec=20` + `SendSIGKILL=yes`
(opt-in or not), so a wedged server is killed within gpumod's 30 s stop wait.

### `--slot-save-path <dir>` (multi-slot persistence)

Enables the REST endpoints `POST /slots/{id}?action=save` and
`?action=restore` so clients can persist per-slot KV cache to disk between
disconnects. Validated on Gemma 4 26B-A4B in gpumod-8viu: save 3.8 ms /
restore 2.3 ms for 41 tokens of state; ~120 KB/token on disk (bf16
full-precision). Zero VRAM cost from enabling the flag.

Requires the target directory to exist before service start:

```bash
mkdir -p ~/.cache/llama-slots
```

### `--swa-full` — **DO NOT add to multi-slot Gemma 4 presets**

The llama.cpp [persistent-KV tutorial](https://github.com/ggml-org/llama.cpp/discussions/20572)
recommends `--swa-full` for sliding-window-attention models. On Gemma 4 at
ctx=393216 (3 × 128K) this forces every layer to allocate full-ctx KV
instead of the 1024-token sliding window, blowing past the 24 GiB VRAM
ceiling and triggering the cudaHostAlloc-class host freeze (gpumod-8viu
v1 incident, 2026-06-05 — hard reboot required).

Slot save/restore on Gemma 4 works correctly **without** `--swa-full`.

### Preflight RAMCheck

When `preflight_required: true`, gpumod's `ExecStartPre` runs
`gpumod preflight all` which refuses to boot if MemAvailable is below
`model_size × factor + 1024 MB`. The factor is 0.9 for CUDA services
(gpumod-ki89, safe because of `GGML_CUDA_NO_PINNED=1`) and 1.0 for
`backend: vulkan`. Empirically calibrated; don't relax without a fresh
`GGML_CUDA_NO_PINNED` benchmark on the new floor.

**Split GGUFs** (`<prefix>-00001-of-0000N.gguf`, gpumod-ixs1): `model_size` is
the **sum of all shards** present on disk, not shard 1 alone — an ordinary
split GGUF's later shards pass through the page cache like shard 1. The
`model_file` check also verifies that **all N shards exist** and fails with
the missing paths plus an `hf download <model_id> --include
'<prefix>-*-of-0000N.gguf' --local-dir <dir>` remediation, instead of letting
llama-server fail at `ExecStart`. Non-split `model_path`-only presets are
still skipped by `model_file`.

**`--ple` / `--shard` files** (gpumod-8dk2): llama.cpp attaches extra GGUF
files named by `--ple FILE[,FILE...]` (alias `--shard`, repeatable) in
`unit_vars.extra_args`. If any of them is **PLE-only** (its header holds exactly
one tensor, `per_layer_token_embd.weight`), llama.cpp skips each backbone shard
k ≥ 2 that is absent or itself PLE-only, and maps the `--ple` file instead.
Preflight mirrors that rule: RAMCheck's `model_size` is the sum over the files
llama.cpp actually maps (shard 1 + the `--ple` file, not shard 1 + the quant's
own shard 2), and `model_file` fails when a `--ple`/`--shard` file is missing,
but passes with shard 2 absent when a PLE-only `--ple` file covers it. For
Qwen4-35B-A3B UD-IQ4_XS that moves `model_size` from 30552 MiB (plain split) to
40318 MiB (+ engram Q8_0) or 34214 MiB (+ engram Q5_1). The `--ple` table is a
lazy CPU mmap, so recalibrate `mmap_overhead_factor` for a `--ple` preset
against this **corrected** denominator (peak ΔMemAvailable ÷ (shard 1 + `--ple`
file)); a factor carried over from the plain split over-requires (at 0.6, XS +
Q8_0 needs 25214 MiB).

**`unit_vars.mmap_overhead_factor`** (gpumod-3kf7) overrides the factor per
preset (valid range 0–1.1; invalid values are ignored). Use it when part of
the model is a **permanent, lazily-mmapped CPU-resident split** that is
demand-paged and reclaimable, so the 0.9 full-residency premise does not hold:

- `laguna-s-2.1-q2kxl`: `0.5` (CPU/GPU-split MoE via `--fit`).
- `qwen4-35b-a3b-iq4xs` (+ `-nothink`): `0.6`. Shard 1 (19566 MiB) is
  GPU-resident; shard 2 (10986 MiB) is the engram kept on the CPU as a lazy
  mmap, paged in only by long prompts (−5 to −6 GB MemAvailable measured in
  q545.2). Required = 30552 × 0.6 + 1024 = 19355 MiB, against ~21223 MiB idle
  MemAvailable on the eGPU host (the 0.9 default would require 28520 MiB).
- `qwen4-35b-a3b-iq4xs-low` (bench arm S1, gpumod-bqt2.3): `0.6`, the q545
  preset's value. No `--ple`, so RAMCheck still sizes 30552 MiB → 19355 MiB
  required; the C1 ladder's measured peak drop (8698 MiB) gives
  max(0.6, 0.35) = 0.6.
- `qwen4-35b-a3b-iq4xs-e8` and `qwen4-35b-a3b-iq4nl-e8` (bench arms S3/S4):
  `0.3`. **`--ple` caveat:** these presets map the 20752 MiB Q8_0 engram via
  `--ple`, so RAMCheck sizes them at 40318 / 41334 MiB (gpumod-8dk2). The q545
  value 0.6 would then require 25214 / 25824 MiB, more than the 20978–22574 MiB
  idle MemAvailable on the blank eGPU host, and preflight would refuse the
  start. The C1 ladder (2026-12-06, rung d) measured peak drops of only 5504 /
  5226 MiB, and showed they are mostly llama-server's anonymous host prompt
  cache (capped by `--cache-ram`, default 8192 MiB), not engram paging (the
  table is file-backed, reclaimable page cache). The factor therefore covers a
  full prompt cache: ceil₀.₀₅((8192 + 8K RSS + 1024) ÷ size) = 0.30 for both,
  i.e. 13119 / 13424 MiB required. The value and its derivation are in each
  preset header and pinned by `tests/unit/test_preset_bench_qwen4_retune.py`.
- `qwen4-35b-gsq-iq3xxs` and `qwen4-35b-gsq-iq3xxs-low` (bench arms A1/A2,
  gpumod-95i6): `0.35`. **`--ple` caveat, same shape as the e8 arms:** these
  presets map the 20756 MiB Q8_0 n-gram table via `--ple` (PLE-only — the GSQ
  GGUF has no backbone shard 2; llama.cpp skips it, gpumod-8dk2), so RAMCheck
  sizes them at 35570 MiB (shard 1 14825 + table 20756). Factor
  ceil₀.₀₅((8192 + 2205 MiB 8K RSS + 1024) ÷ 35570) = 0.35 → 13473 MiB required,
  against 20978–22574 MiB idle MemAvailable; covers the measured peak
  ΔMemAvailable of 8968 / 7897 MiB (0.252 / 0.222 of the size). Derivation in
  each preset header and `docs/benchmarks/20261210_gsq_iq3xxs_vs_qwen38pi/smoke/ladder.md`,
  pinned by `tests/unit/test_preset_bench_gsq_iq3xxs.py`.

### Preflight VRAMCheck and MTP accounting

The same `gpumod preflight all` also runs a VRAM check. It compares
`vram_mb + MTP overhead + safety margin` (`GPUMOD_VRAM_SAFETY_MARGIN_MB`, code default
512 MB; production on the eGPU host uses 256, set in `~/.config/environment.d/` so the
unit's `ExecStartPre` sees it; the mode-switch VRAM wait uses the same value) against
**free** VRAM (not the card total). iGPU/Vulkan presets (`unit_vars.backend: vulkan`) skip it, because they use
GTT, not discrete VRAM. The MTP overhead (default 1500 MB, for the draft head and draft KV
cache) is charged only when a preset uses MTP and its `vram_mb` cannot already
include the drafter.

**Contract: a declared draft file means `vram_mb` includes the drafter.**

| Preset shape | MTP overhead |
|---|---|
| No `--spec-type draft-mtp` (including `draft-dspark` and other spec types) | 0 |
| `draft-mtp` and `model_path` contains `MTP` (MTP checkpoint, e.g. Qwen3.6-27B-MTP) | 0 |
| `draft-mtp` and a separate draft file via `--spec-draft-model` (llama.cpp v1.1.0 name) or its aliases `-md` / `--model-draft`, including the `--flag=path` form | 0 |
| `draft-mtp` with an embedded MTP head, no draft file, and `unit_vars.mtp_vram_included: true` | 0 |
| `draft-mtp` with an embedded MTP head and no draft file | 1500 MB |

So when you add a preset with `-md` / `--model-draft`, budget the drafter, its
KV cache and any draft scratch inside `vram_mb` yourself. Both the flag and
the drafter are detected as shell tokens in `unit_vars.extra_args`, so line
breaks from YAML block scalars, double spaces and `--flag=value` forms all
work. If `extra_args` cannot be shell-parsed (for example, unbalanced
quotes), the check stays conservative: it falls back to a raw
`--spec-type draft-mtp` text match and does not recognize a draft file, so
the overhead is charged.

**`unit_vars.mtp_vram_included: true`** (gpumod-q545.1) is the opt-out for a
model whose MTP head is embedded in the GGUF (no separate draft file, no `MTP`
in the path). It declares that `vram_mb` is a measured peak that already
includes the MTP head and its KV cache, so the 1500 MB overhead is not added
again. Only set it after a measured peak, and cite the measurement date in the
`vram_mb` comment. On an estimated `vram_mb` it under-budgets the start. The
value must be a YAML boolean `true`; strings (`"true"`, `"yes"`) and integers
(`1`) are ignored and the overhead stays charged. The key has no effect
without `--spec-type draft-mtp`.

```yaml
vram_mb: 22800  # measured peak 2026-MM-DD incl. embedded MTP head + KV
unit_vars:
  extra_args: --spec-type draft-mtp --spec-draft-n-max 2
  mtp_vram_included: true
```

The logic lives in
[`src/gpumod/preflight/vram_check.py`](https://github.com/jaigouk/gpumod/blob/main/src/gpumod/preflight/vram_check.py)
(`VRAMCheck._compute_mtp_overhead`).

## Vision-enabled vs text-only

llama.cpp's `--mmproj <path>` loads a vision encoder GGUF alongside the
language model so image inputs work through the OpenAI-compatible chat
endpoint.

| Variant | `--mmproj` | per-slot ctx ceiling | When to pick |
|---|---|---|---|
| `gemma4-26b-a4b-q4` (single-slot) | yes | 128K | Image review, chart reading, single-user vision tasks |
| `gemma4-26b-a4b-q4-multi` (3-slot) | **no** | 128K | Multi-agent text workflows; ~1.1 GiB VRAM headroom budgeted to per-slot KV instead of mmproj |

Swap modes by editing the relevant `modes/*.yaml` to reference the other
preset, run `gpumod mode sync`, then `gpumod mode switch`.

## Example: vLLM preset

```yaml
id: vllm-embedding-code
name: Qwen3-Embedding-0.6B (Code)
driver: vllm
port: 8210
vram_mb: 2500
model_id: Qwen/Qwen3-Embedding-0.6B
health_endpoint: /health
startup_timeout: 120
supports_sleep: true
sleep_mode: l1
unit_vars:
  gpu_memory_utilization: 0.10
  max_model_len: 4096
  enforce_eager: true
  served_model_name: Qwen/Qwen3-Embedding-0.6B
```

## Vulkan / iGPU binary

Presets with `unit_vars.backend: vulkan` render via the Vulkan branch of
`llamacpp.service.j2` (gpumod-u4u0): they emit
`Environment="GGML_VK_VISIBLE_DEVICES=<n>"` and pass `--device Vulkan<N>` to
`llama-server`, dropping the CUDA-only `CUDA_VISIBLE_DEVICES` /
`GGML_CUDA_NO_PINNED` lines.

The Vulkan `llama-server` build lives at a host-specific path that **must not**
be committed to public presets. Set it via the env var (or DB setting):

```bash
export GPUMOD_LLAMACPP_VULKAN_BIN=$HOME/bin/vulkan-llama/build/bin/llama-server
```

Precedence (highest first): env `GPUMOD_LLAMACPP_VULKAN_BIN` → DB setting
`llamacpp_vulkan_bin` → fallback to generic `llamacpp_bin` (single-build
hosts serving both backends).

Device pinning defaults to `Vulkan0` / index `0`; both are overridable per
preset via `unit_vars.vulkan_device` and `unit_vars.vulkan_visible_devices`
because Vulkan enumeration order is host/driver-specific and not guaranteed.
On the reference host: `Vulkan0` = Radeon 780M iGPU, `Vulkan1` = RTX 4090.

See also: `presets/embedding/gguf-embedding-code-igpu.yaml` (first consumer).

## FastAPI audio sidecar apps

`fastapi`-driver presets that wrap audio model servers (TTS, STT) ship an ASGI
app under `src/gpumod/audio_apps/`. Their runtime deps (onnxruntime,
kokoro_onnx, espeakng_loader, etc.) are NOT declared in `pyproject.toml` —
they live in a separate operator-managed venv. The app module uses conditional
imports + lifespan-load-error handling so `gpumod template install-all` renders
the unit cleanly even when the venv mismatches; `systemctl start` then fails
fast with a clear /health=503 error rather than a binary crash.

Operator setup (one-time):
```bash
python -m venv ~/bin/audio-venv
~/bin/audio-venv/bin/pip install kokoro_onnx onnxruntime espeakng_loader fastapi uvicorn
# Tell gpumod to use this venv's uvicorn (env > DB):
export GPUMOD_UVICORN_BIN=$HOME/bin/audio-venv/bin/uvicorn
```

See presets/speech/kokoro-tts.yaml for the first consumer.

### `unit_vars.env` (fastapi driver, gpumod-njtb)

`fastapi` presets may declare an optional `env` map inside `unit_vars`; every
key/value pair renders as one `Environment="KEY=VALUE"` line in the systemd
unit, placed after the static env block and before the compat/preflight
`ExecStartPre` hooks. This is the only channel a preset has into the unit
body today (the auto-installer never passes `extra_env`), so wrapper apps
that read host-specific config from the environment wire it here:

```yaml
unit_vars:
  app_module: gpumod.audio_apps.transcribe_asr:app
  model_path: $HOME/bin/models/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf
  env:
    TRANSCRIBE_BIN: $HOME/bin/transcribe.cpp/build/bin/transcribe-cli
    TRANSCRIBE_MODEL: $HOME/bin/models/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf
```

Expansion semantics (pinned by tests/unit/test_preset_transcribe_cohere.py):

- The preset loader (`PresetLoader.load_file`) expands `$HOME`/`$VAR` only in
  TOP-LEVEL `unit_vars` string values (`model_path`, `app_module`, ...).
- Nested `unit_vars.env` dict values stay **literal** `$HOME/...` strings in
  the rendered unit — systemd's `$` expansion inside `Environment=` values is
  version-dependent, so the consuming app applies `os.path.expandvars` at
  read time instead. The app's resolver is the single deterministic,
  unit-tested expansion point (see `gpumod.audio_apps.transcribe_asr`).
- Rendered values must be systemd-safe: no embedded quotes, no newlines, and
  no surviving literal `$` EXCEPT a leading literal `$HOME/` prefix, which
  the consuming app's resolvers expand at read time (the transcribe-asr
  convention; the unit-test regex enforces the shape).

FastAPI presets WITHOUT an `env` key render byte-identically to before this
branch existed (QG5 whole-matrix re-render proves it per template ticket).

## Example: FastAPI embedding preset

```yaml
id: bge-large
name: BGE Large EN v1.5
driver: fastapi
port: 9200
vram_mb: 1024
model_id: BAAI/bge-large-en-v1.5
health_endpoint: /health
startup_timeout: 60
supports_sleep: false
sleep_mode: none
unit_vars:
  app_module: embedding_server:app
  working_dir: /opt/embedding
```

## Example: Docker container preset

```yaml
id: ollama
name: Ollama LLM Server
driver: docker
port: 11434
vram_mb: 8192
health_endpoint: /api/tags
startup_timeout: 120
extra_config:
  image: ollama/ollama:latest
  ports:
    - "11434:11434"
  runtime: nvidia
  volumes:
    ~/ollama-models: /root/.ollama
  environment:
    OLLAMA_MODELS: /root/.ollama
    OLLAMA_NUM_PARALLEL: "2"
```

Docker presets use `extra_config` for container settings (image, ports,
environment variables, volumes). The Docker driver enforces security
controls: no `--privileged`, no host network, no unsafe volume mounts,
and environment variable sanitization.

## See Also

- [Create or change a preset or mode](presets-workflow.md) — the canonical how-to
- [Architecture](../architecture/index.md) — system overview
- [gpumod-8xaq research](../research/20260604_multi_agent_hermes_capacity/README.md) — multi-slot capacity findings
- [gpumod-8viu research](../research/20260605_slot_persistence/README.md) — slot save/restore validation
- [gpumod-x7rv findings](../research/20260525_oom_protection_findings/FINDINGS.md) — cudaHostAlloc freeze root cause
