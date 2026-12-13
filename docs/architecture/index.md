---
title: Architecture Overview
description: System architecture for gpumod — a GPU service manager for ML workloads on single-GPU Linux systems.
last_reviewed: 2026-12-12
---

# gpumod Architecture

## 1. Introduction and Goals

### What is gpumod?

**gpumod** orchestrates ML inference services (vLLM, llama.cpp, FastAPI, Docker) on single-GPU Linux systems. It solves the problem of efficiently sharing limited GPU VRAM across multiple services that cannot all run simultaneously.

### Key Requirements

| Requirement           | Description                                                   |
| --------------------- | ------------------------------------------------------------- |
| **VRAM Safety**       | Never start services that would exceed GPU capacity           |
| **Fast Switching**    | Switch between service configurations in seconds, not minutes |
| **Zero Downtime**     | Simulate before deploy — catch OOM before it happens          |
| **Unified Interface** | Single abstraction for vLLM, llama.cpp, FastAPI, Docker       |
| **AI Integration**    | Expose GPU management to AI assistants via MCP                |

### Stakeholders

| Role              | Concerns                                              |
| ----------------- | ----------------------------------------------------- |
| **ML Engineers**  | Quick mode switching, VRAM visibility, service health |
| **AI Assistants** | Programmatic GPU control via MCP tools                |
| **DevOps**        | Systemd integration, monitoring, automation           |

---

## 2. Constraints

### Technical Constraints

| Constraint       | Rationale                                                 |
| ---------------- | --------------------------------------------------------- |
| **Linux only**   | Requires systemd for service management                   |
| **Single GPU**   | Multi-GPU adds complexity; most local setups have one GPU |
| **NVIDIA only**  | Relies on nvidia-smi for VRAM queries                     |
| **Python 3.12+** | Modern async, type hints, pattern matching                |

### Organizational Constraints

| Constraint                | Rationale                                    |
| ------------------------- | -------------------------------------------- |
| **No root required**      | Uses `systemctl --user` for service control  |
| **Offline-capable**       | Core functionality works without network     |
| **Configuration as code** | YAML presets, Jinja2 templates, SQLite state |

---

## 3. Context and Scope

### System Context

```
┌─────────────────────────────────────────────────────────────────┐
│                        External Systems                         │
├─────────────────────────────────────────────────────────────────┤
│  AI Assistants        systemd           nvidia-smi              │
│  (Claude Code,        (service          (GPU queries)           │
│   Cursor, etc.)       lifecycle)                                │
└────────┬───────────────────┬─────────────────────┬──────────────┘
         │                   │                     │
         ▼                   ▼                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                          gpumod                                 │
│                                                                 │
│  Orchestrates GPU services, tracks VRAM, manages modes          │
│                                                                 │
└────────┬───────────────────┬─────────────────────┬──────────────┘
         │                   │                     │
         ▼                   ▼                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                       ML Services                               │
├─────────────────────────────────────────────────────────────────┤
│  vLLM servers      llama.cpp servers      FastAPI/Docker        │
│  (embedding,       (code completion,      (ASR, TTS,            │
│   chat, hyde)       reasoning)             custom)              │
└─────────────────────────────────────────────────────────────────┘
```

### Scope

**In Scope:**

- Service lifecycle (start, stop, health check)
- VRAM tracking and simulation
- Mode-based service grouping
- Sleep/wake for VRAM optimization
- MCP server for AI integration

**Out of Scope:**

- Model training
- Model serving (delegated to vLLM/llama.cpp)
- Multi-node orchestration (use Kubernetes)

---

## 4. Solution Strategy

### Core Decisions

| Decision                | Approach                        | Rationale                                                        |
| ----------------------- | ------------------------------- | ---------------------------------------------------------------- |
| **Service Abstraction** | Driver pattern                  | Hide vLLM/llama.cpp/FastAPI differences behind unified interface |
| **State Management**    | SQLite                          | Embedded, transactional, zero-setup, portable                    |
| **Configuration**       | YAML presets + Jinja2 templates | Human-readable, version-controllable, flexible                   |
| **Process Control**     | systemd user services           | Standard Linux, no daemon, survives crashes                      |
| **VRAM Tracking**       | nvidia-smi polling              | Universal NVIDIA support, no driver dependencies                 |
| **AI Integration**      | MCP protocol                    | Standard interface for Claude, Cursor, etc.                      |

### Key Quality Goals

| Goal                | Approach                                                               |
| ------------------- | ---------------------------------------------------------------------- |
| **Reliability**     | Pre-flight VRAM simulation prevents OOM; health checks detect failures |
| **Performance**     | Sleep states preserve VRAM; wake time <1s for L1, <2s for L2           |
| **Maintainability** | Driver pattern isolates runtime-specific code; 1300+ unit tests        |
| **Usability**       | Rich CLI, interactive TUI, AI-friendly MCP tools                       |

---

## 5. Building Block View

### Level 1: System Decomposition

```
┌─────────────────────────────────────────────────────────────┐
│                     User Interfaces                         │
│           CLI · Interactive TUI · MCP Server                │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                   SERVICE LAYER                              │
├──────────────────────────────────────────────────────────────┤
│  ServiceManager    ← Orchestrates all operations             │
│  ├── ServiceRegistry    ← Discovers & tracks services        │
│  ├── LifecycleManager   ← Start/stop with dependencies       │
│  ├── HealthMonitor      ← Continuous health checking         │
│  ├── VRAMTracker        ← GPU memory tracking                │
│  └── SleepController    ← Sleep/wake management              │
│                                                              │
│  Service Drivers:                                            │
│  ├── VLLMDriver         ← vLLM serve processes               │
│  ├── LlamaCppDriver     ← llama.cpp server                   │
│  ├── FastAPIDriver      ← Custom FastAPI servers             │
│  └── DockerDriver       ← Containerized services             │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   CONFIGURATION LAYER                       │
├─────────────────────────────────────────────────────────────┤
│  SQLite DB: services, modes, settings                       │
│  Templates: Jinja2 for systemd units                        │
│  Presets: YAML service definitions                          │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   SYSTEM LAYER                              │
├─────────────────────────────────────────────────────────────┤
│  systemd: unit management                                   │
│  nvidia-smi: GPU info, VRAM usage                           │
│  HTTP: health endpoints, sleep/wake APIs                    │
└─────────────────────────────────────────────────────────────┘
```

### Level 2: Discovery Layer

The discovery layer provides read-only access to external knowledge sources
(HuggingFace, GitHub) without LLM calls. These components back the Tier 2
MCP tools.

```
┌──────────────────────────────────────────────────────────────┐
│                     DISCOVERY LAYER                          │
├──────────────────────────────────────────────────────────────┤
│  HuggingFaceSearcher   ← Search HF models by query           │
│  GGUFMetadataFetcher   ← GGUF file listing + VRAM estimates  │
│  ConfigFetcher         ← Model config.json (architecture)    │
│  DriverDocsFetcher     ← Official llama.cpp/vLLM docs        │
│  PresetGenerator       ← YAML service configs                │
│  SystemInfoCollector   ← GPU, RAM, driver info               │
└──────────────────────────────────────────────────────────────┘
```

**Data flow:** MCP tools -> Discovery components -> HuggingFace API / GitHub raw

### Level 2: Consulting Layer

The consulting layer provides multi-step reasoning for complex queries using
RLM (Recursive Language Models). It is optional and read-only — returns
recommendations but never executes mutating operations.

```
┌──────────────────────────────────────────────────────────────┐
│                    CONSULTING LAYER                          │
├──────────────────────────────────────────────────────────────┤
│  GpumodConsultEnv      ← Custom RLM environment              │
│  ├── Whitelisted read-only MCP tools                         │
│  ├── AST-validated code execution                            │
│  └── Timeout enforcement (5s per block, 60s total)           │
│  RLMOrchestrator       ← Manages RLM lifecycle               │
│  └── ConsultResult     ← Structured recommendation output    │
└──────────────────────────────────────────────────────────────┘
```

**Data flow:** `consult` MCP tool -> RLMOrchestrator -> GpumodConsultEnv ->
whitelisted read-only tools (gpu_status, list_gguf_files, etc.)

### Level 2: Service Layer Components

#### ServiceManager

The top-level orchestrator coordinating mode switches and status queries.

**Responsibilities:**

- Validate mode switches against VRAM capacity
- Coordinate service start/stop ordering
- Detect and clean up orphan services
- Wait for VRAM release between transitions
- **Reconcile drift between DB current_mode and the actual running set** —
  if the DB says "you're already in mode X" but a target service isn't
  actively running (host reboot, manual stop, prior failed boot), the
  service is restarted. Sleeping target services are routed to
  `lifecycle.wake()` via `_handle_incoming_services` rather than re-launched.
  See `switch_mode` in `services/manager.py` and the `TestSwitchWhenDbCurrentMatchesTargetButRunningDrifted`
  test class for the partition contract (gpumod-hrgg).

#### ServiceRegistry

Maintains the catalog of registered services and their drivers.

**Responsibilities:**

- Load services from database
- Match services to appropriate drivers
- Track running/sleeping service state

#### LifecycleManager

Handles individual service lifecycle with dependency ordering.

**Responsibilities:**

- Start services in topological order (dependencies first)
- Stop services in reverse order (dependents first)
- Wait for health endpoints after start
- Tail logs on startup failures

#### VRAMTracker

Monitors GPU memory and estimates service requirements.

**Responsibilities:**

- Query nvidia-smi for current usage
- Estimate VRAM for stopped services
- Wait for VRAM release after service stops
- Calculate KV cache requirements

#### SleepController

Manages GPU memory optimization via sleep states.

**Responsibilities:**

- Send sleep/wake commands to drivers
- Track sleep state per service
- Handle wake-on-demand for sleeping services

#### HealthMonitor

Provides continuous health checking for running services.

**Responsibilities:**

- Poll health endpoints at configurable intervals
- Debounce state transitions
- Apply exponential backoff on failures

#### SlotWatchdog

Detects llama.cpp decode wedges that `/health` cannot see (gpumod-4vcz). It is
not a long-running process: the systemd user timer `gpumod-slot-watchdog.timer`
starts the oneshot `gpumod-slot-watchdog.service` every 30 s, which runs one
`gpumod watchdog slots` tick over every **opted-in** (`unit_vars.slot_watchdog`),
**active** llamacpp service. No new listening port: the tick is an HTTP client to
each service's existing loopback port.

| Module | Job |
| ------ | --- |
| `services/slot_progress.py` | Pure: `/slots` parsing (whitelisted fields), `WedgeDetector`, `ActionPolicy` |
| `LlamaCppDriver.probe_slots` | GET `/slots`, mapped to a `ProbeOutcome` (timeout = `unresponsive`) |
| `services/slot_watchdog.py` | One tick: state per service, evidence records, `try-restart` |
| `services/watchdog_installer.py` | Renders/installs the timer + oneshot (`gpumod watchdog install`) |

**Responsibilities:**

- Track progress per processing slot (`n_prompt_tokens_processed + n_decoded`),
  so a long prefill advances every batch and is never flagged
- Flag `stalled` when **no** processing slot advanced for `stall_seconds`
  (120 s) **and** `min_stalled_polls` (3) polls; flag `unresponsive` when
  `/slots` times out the same way while `/health` may still be 200
- Flag `not_ready_timeout` when `/slots` keeps answering 5xx (a hang during
  model load or warmup) for longer than the preset's `startup_timeout` + 300 s
  **and** for `min_stalled_polls` polls. Below that the tick stays `skipped`
  (`not_ready`). The same restart, 900 s cooldown and deferred restart apply,
  and a watchdog restart starts a fresh streak (gpumod-xljs)
- Write one evidence record per wedge to
  `~/.local/state/gpumod/slot-watchdog/wedges.jsonl` (slot snapshot, durations,
  `/health` result, kernel Xid count since the task began; `null`, never 0, if
  the kernel log is unreadable)
- Per preset: `alert` (log + record) or `restart` (`systemctl --user
  try-restart` after a fresh active check). The 900 s cooldown defers a
  restart, it does not cancel it: a wedge seen during the cooldown is alerted
  once and restarted when the cooldown ends if it is still frozen, so there is
  at most one restart per 900 s.

**Known limitation:** a wedge means the *whole server* froze. With
`--parallel 2`, llama.cpp batches prompts in slot order, so one slot can sit
at zero progress while another prefills a long prompt; any advancing slot
therefore resets every slot's stall. The consequence: a single slot stuck
while another keeps progressing is **not** detected. The watchdog catches a
frozen server, not a stuck request (accepted, operator ruling R0). A restart
kills every in-flight request on the service (both slots with `--parallel 2`).

**Context per slot (`-kvu`).** The code member runs `--parallel 2 -kvu`: both
slots share one 262144-token KV pool instead of a fixed 131072 each. A single
request can use the whole pool; the cost is that two requests both still
processing whose live contexts together exceed 262144 are both failed by
llama.cpp ("Context size has been exceeded.", `server-context.cpp:4678-4728`).
An idle slot is cleared when the other needs room and survives in the RAM
prompt cache (`--cache-ram 4096`, gpumod-m8gu). The split layout (2 × 131072)
was measured (gpumod-r1av arm a) and declined by the operator on 2026-12-13
(gpumod-l25a). Plain-language guide:
[Several clients on one port](../user-guide/concurrent-requests.md).

#### llama-swap router

One LAN port that routes by the request's `model` name (gpumod-no7z, design
(b) of spike gpumod-7ggy.1, see
[FINDINGS](../research/20261212_router_mode_spike/FINDINGS.md) Q1, Q5 and Q6).
A pinned [llama-swap](https://github.com/mostlygeek/llama-swap) (v282) runs as
the infrastructure unit `gpumod-llama-swap.service` **in front of** the
existing gpumod units, which move to loopback ports:

```
LAN client ──model=X──► llama-swap :7140 (0.0.0.0)
                            │ cmd:     sh -c 'is-failed <X unit> && reset-failed <X unit>;
                            │                  exec systemctl --user start --wait <X unit>'
                            │ cmdStop: systemctl --user stop <X unit>
                            └─proxy──► gpumod unit X on 127.0.0.1:<port>
                                       (ExecStartPre preflight, GGML_CUDA_NO_PINNED=1)
```

| Module | Job |
| ------ | --- |
| `services/llama_swap.py` | Routing model (`extra="forbid"`), config renderer, unit render + installer |
| `cli_llama_swap.py` | `gpumod llama-swap render / install / uninstall` |
| `templates/systemd/llama-swap.service.j2` | The infrastructure unit |

- **Members are gpumod units.** `start --wait` on an already-active unit is a
  no-op that blocks until the unit stops, and survives a `systemctl restart`,
  so a slot-watchdog `try-restart` does not look like a crash to llama-swap. A
  refused start (preflight, a bench block) makes `start --wait` exit non-zero
  at once.
- **Refused start** (gpumod-l3i4). The llamacpp unit uses `Restart=on-abnormal`:
  a preflight refusal (`ExecStartPre` exits 1) is one attempt that ends the unit
  `failed`, with no auto-restart, while a crash by an unclean signal (SIGABRT,
  SIGKILL, SIGSEGV) is still restarted. A unit that tripped its start limit
  would refuse starts for up to `StartLimitIntervalSec`, so both explicit start
  paths clear it first, and only when it is `failed`: `LifecycleManager.start`
  runs `systemctl --user reset-failed` after the preflight and quiesce gates,
  right before the driver start, and each member `cmd` is
  `/bin/sh -c 'systemctl --user is-failed --quiet <unit> && systemctl --user
  reset-failed <unit>; exec systemctl --user start --wait <unit>'`. An
  `activating` unit (auto-restart in progress) keeps its crash-loop limit.
- **One swap group** holds every member (at most one resident on the one
  card). `hooks.on_startup.preload` names the default member, so a member
  gpumod already started is owned by llama-swap and is stopped before another
  member loads (otherwise the second member's preflight would refuse on VRAM).
- **Loopback only.** The renderer refuses a member not bound to loopback, so
  members are reachable only through llama-swap.
- **No literal API key.** The routing file can only name an env var
  (`api_keys_env`), rendered as llama-swap's `${env.NAME}` macro.
- **Explicit concurrency cap.** Every member renders `concurrencyLimit`
  (routing `concurrency_limit`, default 32). v282's default of 10 would turn
  the 11th in-flight request into an immediate 429, where the bare llama-server
  queued it.
- **No member `ttl` (gpumod-4hr0).** A request whose client leaves while it is
  queued is dropped before any swap. Once its swap has started, v282 finishes
  it with no waiter (upstream design), so that member stays resident until a
  request for another member swaps it out. The config sets no `ttl` or
  `globalTTL`. v282 has no hook that reloads the preload member after a TTL
  unload (`on_startup` is the only hook), so a pi ttl would save only the pi
  stop (window D: pi->code swap 61.6 s, cold code load 54.6 s). It would also
  make every pi request after an idle gap pay a cold load. And TTL only counts
  requests proxied by llama-swap, so it would stop pi under a client that calls
  pi's loopback port directly.

**Why not llama.cpp router mode** (`llama-server --models-preset`): its
children are started by the router itself, so they skip gpumod's preflight
(Defence 2 of the `cudaHostAlloc` freeze stack), and the router also offered
models from the local download cache that no preset lists (FINDINGS F14).
llama-swap serves only the configured models and leaves process start to
systemd.

### Level 3: Service Drivers

Drivers implement the `ServiceDriver` ABC, abstracting runtime differences:

| Driver             | Process Control | Sleep Support              | Health Check |
| ------------------ | --------------- | -------------------------- | ------------ |
| **VLLMDriver**     | systemd         | L1, L2 (via API)           | `/health`    |
| **LlamaCppDriver** | systemd         | Router (model load/unload) | `/health`    |
| **FastAPIDriver**  | systemd         | Custom (if implemented)    | Configurable |
| **DockerDriver**   | Docker API      | Container stop/start       | Configurable |

**LlamaCppDriver — multi-slot and persistence (added 2026-06-05):**
presets ending in `-multi` configure llama-server with `--parallel N
--cont-batching` so a single service hosts N independent KV cache slots.
The scheduler routes incoming HTTP requests across slots first-come-first-served;
clients can pin via the undocumented `id_slot` passthrough on
`/v1/chat/completions`. Capacity-frontier findings for Gemma 4 26B-A4B
are in [docs/research/20260604_multi_agent_hermes_capacity/](../research/20260604_multi_agent_hermes_capacity/README.md).
Slot KV cache can be persisted to disk via `--slot-save-path <dir>` and
the `POST /slots/{id}?action=save|restore` endpoints (gpumod-8viu); the
template engine renders this from the preset's `unit_vars.extra_args`.

**LlamaCppDriver — host-stability defaults:** every llamacpp unit sets
`GGML_CUDA_NO_PINNED=1` unconditionally in the template
(`llamacpp.service.j2`), bypassing `cudaMallocHost` to eliminate the
NVIDIA-driver page-fragmentation freeze class (gpumod-x7rv root cause,
gpumod-56md fix; ~0.3% TPS regression).

---

## 6. Runtime View

### Mode Switch Sequence

The most important runtime scenario — switching from one GPU configuration to another.

```
User                    ServiceManager          LifecycleManager        VRAMTracker
  │                           │                        │                     │
  │  switch_mode("rag")       │                        │                     │
  │──────────────────────────>│                        │                     │
  │                           │                        │                     │
  │                           │  validate mode exists  │                     │
  │                           │─────────────┐          │                     │
  │                           │             │          │                     │
  │                           │<────────────┘          │                     │
  │                           │                        │                     │
  │                           │  get running services  │                     │
  │                           │────────────────────────────────────────────> │
  │                           │                        │                     │
  │                           │  compute to_stop, to_start, orphans          │
  │                           │─────────────┐          │                     │
  │                           │             │          │                     │
  │                           │<────────────┘          │                     │
  │                           │                        │                     │
  │                           │  check VRAM capacity   │                     │
  │                           │────────────────────────────────────────────> │
  │                           │                        │                     │
  │                           │  stop outgoing         │                     │
  │                           │───────────────────────>│                     │
  │                           │                        │  systemctl stop     │
  │                           │                        │                     │
  │                           │  wait for VRAM release │                     │
  │                           │────────────────────────────────────────────> │
  │                           │                        │  poll nvidia-smi    │
  │                           │                        │                     │
  │                           │  start incoming        │                     │
  │                           │───────────────────────>│                     │
  │                           │                        │  systemctl start    │
  │                           │                        │  wait for health    │
  │                           │                        │                     │
  │  ModeResult(success=True) │                        │                     │
  │<──────────────────────────│                        │                     │
```

### Service State Machine

```
                    ┌─────────┐
                    │ STOPPED │
                    └────┬────┘
                         │ start()
                         ▼
                    ┌─────────┐
                    │STARTING │
                    └────┬────┘
                         │ health OK
                         ▼
    ┌───────────────┬─────────┬───────────────┐
    │               │ RUNNING │               │
    │               └────┬────┘               │
    │                    │                    │
    │ sleep()            │ stop()             │ health fail
    ▼                    ▼                    ▼
┌─────────┐        ┌─────────┐         ┌───────────┐
│SLEEPING │        │STOPPING │         │ UNHEALTHY │
└────┬────┘        └────┬────┘         └─────┬─────┘
     │                  │                    │
     │ wake()           │                    │ recover
     │                  ▼                    │
     │             ┌─────────┐               │
     └────────────>│ STOPPED │<──────────────┘
                   └─────────┘
```

---

## 7. Deployment View

### Single-User Deployment

```
┌──────────────────────────────────────────────────────────────────┐
│                        User Machine                              │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ~/.config/gpumod/                                               │
│  ├── gpumod.db              ← SQLite state                       │
│  └── systemd/user/          ← Generated unit files               │
│      ├── gpumod-vllm-chat.service                                │
│      ├── gpumod-glm-code.service                                 │
│      └── ...                                                     │
│                                                                  │
│  User processes:                                                 │
│  ├── gpumod CLI/TUI         ← Interactive user                   │
│  ├── gpumod MCP server      ← AI assistant integration           │
│  └── systemd user services  ← ML inference processes             │
│                                                                  │
│  System:                                                         │
│  ├── nvidia-smi             ← GPU queries                        │
│  └── systemd --user         ← Service lifecycle                  │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

### MCP Integration

gpumod exposes 16 tools and 8 resources via MCP, organized into three tiers:

```
┌──────────────────────────────────────────────────────────────────┐
│                   AI Assistant (Claude Code)                     │
└───────────────────────────────┬──────────────────────────────────┘
                                │ stdio (JSON-RPC)
                                ▼
┌──────────────────────────────────────────────────────────────────┐
│                      gpumod MCP Server                           │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Tier 1 - Direct (0 LLM calls):                                  │
│    gpu_status, list_services, list_modes, service_info,          │
│    model_info, simulate_mode, switch_mode, start_service,        │
│    stop_service                                                  │
│                                                                  │
│  Tier 2 - Discovery (0 LLM calls):                               │
│    search_hf_models, list_gguf_files, list_model_files,          │
│    fetch_model_config, generate_preset, fetch_driver_docs        │
│                                                                  │
│  Tier 3 - Consulting (N LLM calls):                              │
│    consult (RLM-based multi-step reasoning)                      │
│                                                                  │
│  Resources:                                                      │
│    gpumod://modes, gpumod://services, gpumod://models,           │
│    gpumod://help, ...                                            │
└───────────────────────────────┬──────────────────────────────────┘
                                │
           ┌────────────────────┼────────────────────┐
           │                    │                    │
           ▼                    ▼                    ▼
┌────────────────┐   ┌──────────────────┐   ┌─────────────────┐
│ ServiceManager │   │ Discovery Layer  │   │ Consulting Layer│
│ (Tier 1 ops)   │   │ (Tier 2 fetches) │   │ (Tier 3 RLM)    │
└────────────────┘   └──────────────────┘   └─────────────────┘
```

#### Tool Tiers

| Tier | Tools | LLM Calls | Use Case |
| ---- | ----- | --------- | -------- |
| **1 - Direct** | gpu_status, list_services, list_modes, service_info, model_info, simulate_mode, switch_mode, start_service, stop_service | 0 | Routine operations |
| **2 - Discovery** | search_hf_models, list_gguf_files, list_model_files, fetch_model_config, generate_preset, fetch_driver_docs | 0 | External data lookup |
| **3 - Consulting** | consult | N | Complex multi-step reasoning |

#### RLM Consult Tool

The `consult` tool uses RLM to answer questions like "Can I run Qwen3-235B on
24GB?" by programmatically exploring model metadata, driver docs, and VRAM
constraints across multiple turns.

```
┌──────────────────────────────────────────────────────────────────┐
│                  consult MCP tool                                │
├──────────────────────────────────────────────────────────────────┤
│  RLMOrchestrator                                                 │
│  └── GpumodConsultEnv (NonIsolatedEnv)                           │
│      │                                                           │
│      │  Whitelisted (read-only):        Blocked (NameError):     │
│      │    gpu_status                      switch_mode            │
│      │    list_gguf_files                 start_service          │
│      │    fetch_model_config              stop_service           │
│      │    fetch_driver_docs                                      │
│      │    search_hf_models                                       │
│      │    simulate_mode                                          │
│      │    generate_preset                                        │
│      │    json, re (stdlib)                                      │
└──────────────────────────────────────────────────────────────────┘
```

---

## 8. Cross-cutting Concepts

### VRAM Management

GPU VRAM is the central constraint. gpumod addresses this through:

1. **Pre-flight simulation** — Calculate VRAM before starting services
2. **Wait-for-release** — Poll nvidia-smi after stops until VRAM freed
3. **Sleep states** — L1/L2/Router reduce VRAM while keeping services warm
4. **Orphan detection** — Clean up services not in current mode definition

#### VRAM Protection Mechanism (Defense-in-Depth)

The system crash risk from VRAM exhaustion is mitigated at multiple layers:

```
Mode Switch Flow with VRAM Protection
======================================

User: gpumod mode switch rag
         │
         ▼
┌────────────────────────────────────┐
│  1. Pre-flight VRAM Simulation     │ ◄── Layer 1: Block if target mode > total VRAM
│     (ServiceManager.switch_mode)   │
└────────────────┬───────────────────┘
                 │ ✓ Total VRAM fits
                 ▼
┌────────────────────────────────────┐
│  2. Stop Outgoing Services         │
│     (LifecycleManager.stop)        │
└────────────────┬───────────────────┘
                 │
                 ▼
┌────────────────────────────────────┐
│  3. Wait for VRAM Release          │ ◄── Layer 2: Timeout = FATAL ERROR (not warning)
│     (VRAMTracker.wait_for_vram)    │     Prevents: CUDA async release race condition
│                                    │     On timeout: Returns ModeResult(success=False)
└────────────────┬───────────────────┘
                 │ ✓ VRAM released
                 ▼
┌────────────────────────────────────┐
│  4. Start Incoming Services        │
│     (LifecycleManager.start)       │
│         │                          │
│         └──► wake() ───────────────│◄── Layer 3: Driver VRAM preflight
│             (LlamaCppDriver)       │     Checks: free_mb >= vram_mb + safety margin
│                                    │     Raises: InsufficientVRAMError if insufficient
└────────────────────────────────────┘
```

**Race Condition Explanation:**

CUDA memory release is asynchronous. When `systemctl stop` returns, the GPU memory
may still be held by the kernel driver for milliseconds to seconds. Without waiting,
a subsequent model load can see "30GB needed vs 714MB free" and crash the system.

**Layer Details:**

| Layer | Component | Check | Failure Mode |
| ----- | --------- | ----- | ------------ |
| **1** | ServiceManager pre-flight | Target mode total < GPU capacity | `ModeResult(success=False)` |
| **2** | VRAM wait timeout | free_mb >= largest incoming discrete-GPU vram_mb + safety margin within 120s | `ModeResult(success=False)` |
| **3** | Driver preflight (llama.cpp) | free_mb >= service.vram_mb + safety margin | `InsufficientVRAMError` |

**Safety margin and iGPU sidecars (gpumod-k3mu, gpumod-bf7g):** layers 2 and 3 use one
margin, `GPUMOD_VRAM_SAFETY_MARGIN_MB` (code default 512; production on the eGPU host uses
256, set in `~/.config/environment.d/` so the units' `ExecStartPre` sees it), so a service
that preflight admits can also be reached by `gpumod mode switch`. iGPU/Vulkan sidecars (`unit_vars.backend:
vulkan`, `Service.uses_discrete_gpu` false) use GTT from system RAM, so none of the three
layers charges them against discrete VRAM; RAMCheck budgets them instead. Incoming
services start discrete-GPU first, then sidecars (ties by id): a Vulkan sidecar takes a few
MiB of the discrete card when it starts, which can tip a near-full LLM's preflight.

**MTP accounting (systemd `ExecStartPre` VRAMCheck):** `gpumod preflight all`
adds a 1500 MB MTP overhead only for `--spec-type draft-mtp` services whose
`vram_mb` cannot already include the drafter. A declared draft file (`-md` /
`--model-draft`) or an MTP checkpoint (`model_path` contains `MTP`) means
`vram_mb` includes it. See
[Presets Reference: Preflight VRAMCheck and MTP accounting](https://github.com/jaigouk/gpumod/blob/main/docs/internal/presets.md#preflight-vramcheck-and-mtp-accounting).

**Manual curl Attack Vector:**

Direct `curl POST /models/load` bypasses gpumod's ServiceManager. Mitigation:
- Layer 3 (driver preflight) catches this when `VRAMTracker` is injected
- llama-router services bind to `127.0.0.1` (configurable), reducing external attack surface
- Future: HTTP proxy layer for comprehensive protection (tracked in backlog)

### Sleep Levels

| Level      | Wake Time | VRAM Saved | Mechanism                     |
| ---------- | --------- | ---------- | ----------------------------- |
| **L1**     | ~9ms      | Partial    | CUDA context preserved        |
| **L2**     | ~1-2s     | Full       | Everything discarded          |
| **Router** | ~500ms    | Full       | Model unloaded from llama.cpp |

### Health Checking

All services expose HTTP health endpoints. gpumod:

- Polls at configurable intervals
- Requires consecutive failures before marking unhealthy
- Uses exponential backoff with jitter
- Tails journalctl logs on startup timeout

**`/health` cannot see decode wedges.** llama-server answers `/health` from its
HTTP handler, while `/slots` and all inference go through the main loop. A GPU
fault that blocks the main loop mid-decode (2026-12-11: 47 minutes) leaves
`/health` at 200 while every request queues. The [SlotWatchdog](#slotwatchdog)
watches `/slots` progress for opted-in llama.cpp services instead. Every
llamacpp unit also bounds its stop with `TimeoutStopSec=20` + `SendSIGKILL=yes`,
so a wedged process that ignores SIGTERM is killed within gpumod's own 30 s
stop wait.

### Knowledge Sources

The discovery and consulting layers draw from a 4-tier source hierarchy.
See `docs/internal/research/knowledge_sources.md` in the repository for the full catalog.

| Tier | Source Type | TTL | Examples |
| ---- | ----------- | --- | -------- |
| **1 - Core** | Official tool docs | 24h | llama.cpp server README, vLLM engine args |
| **2 - Curated** | Trusted guides | 7 days | MoE offload guide, Unsloth docs |
| **3 - Dynamic** | API data | 1h | HF config.json, GGUF file listings |
| **4 - Community** | Manual curation | Manual | VRAM rules, model quirks |

Caching uses TTL-based expiry per tier. Tier 1-2 sources fall back to cached
copies on fetch failure. Tier 3 data is always fresh from APIs.

### Function Whitelisting

RLM code execution uses function whitelisting as the primary security control.
Only explicitly exposed functions are callable from LLM-generated code.

**Whitelisted (read-only):**
- `gpu_status`, `list_gguf_files`, `fetch_model_config`, `fetch_driver_docs`,
  `search_hf_models`, `simulate_mode`, `generate_preset`
- Standard library: `json`, `re`

**Blocked (raise `NameError`):**
- `switch_mode`, `start_service`, `stop_service` (mutating operations)
- `import`, `exec`, `eval`, `open` (blocked via AST validation)

**AST validation:** Before executing LLM-generated code, an AST check rejects
`import` statements, `exec`/`eval` calls, and file I/O. This provides defense
in depth alongside the restricted namespace.

**Timeouts:** 5 seconds per code block, 60 seconds total per consult call.

### Security

| Area            | Control                                                               |
| --------------- | --------------------------------------------------------------------- |
| **Docker**      | Privileged mode blocked, host network blocked, unsafe mounts rejected |
| **TUI**         | Untrusted text sanitized to prevent markup injection                  |
| **AI Planning** | LLM suggestions are advisory only, never auto-executed                |
| **RLM Consult** | Function whitelisting, AST validation, read-only tools only           |

---

## 9. Architecture Decisions

### ADR-1: SQLite for State

**Context:** Need persistent storage for services, modes, settings.

**Decision:** Embedded SQLite database.

**Consequences:**

- (+) Zero setup, no daemon
- (+) ACID guarantees for mode switches
- (+) Single-file backup
- (-) No concurrent write access (acceptable for single-user)

### ADR-2: Driver Pattern for Services

**Context:** vLLM, llama.cpp, FastAPI, Docker have different APIs.

**Decision:** Abstract behind `ServiceDriver` interface.

**Consequences:**

- (+) Unified start/stop/health interface
- (+) Easy to add new runtimes
- (+) Mockable for testing
- (-) Some runtime-specific features harder to expose

### ADR-3: systemd User Services

**Context:** Need process supervision without root.

**Decision:** Use `systemctl --user` for service lifecycle.

**Consequences:**

- (+) Standard Linux, well-documented
- (+) Automatic restart on crash
- (+) No root required
- (-) Linux-only (no macOS/Windows)

### ADR-4: VRAM Simulation Before Deploy

**Context:** OOM crashes disrupt running services.

**Decision:** Simulate VRAM requirements before `systemctl start`.

**Consequences:**

- (+) Zero-downtime experimentation
- (+) Suggests alternatives when over capacity
- (-) Estimates can be inaccurate (KV cache varies)

### ADR-5: RLM for Complex Queries

**Context:** Users ask multi-step questions like "Can I run Qwen3-235B on 24GB?"
that require chaining model metadata, quantization options, driver flags, and
live VRAM data. No single MCP tool can answer these.

**Decision:** Use RLM (Recursive Language Models) with a custom `NonIsolatedEnv`
environment. The LLM explores data programmatically via a REPL, calling
whitelisted read-only MCP tools.

**Consequences:**

- (+) Programmatic exploration — LLM decides what to look up based on findings
- (+) Source citations — every recommendation traces to specific data
- (+) Read-only — returns advice, never executes mutations
- (-) Multiple LLM calls per query (cost, latency)
- (-) Requires LLM API access (not offline-capable)

**Reference:** See `docs/internal/research/rlm_langextract.md` in the repository.

### ADR-6: Function Whitelisting over Full Sandboxing

**Context:** RLM executes LLM-generated Python code. This is a security risk
requiring mitigation.

**Decision:** For v1, use function whitelisting (restricted namespace) plus AST
validation. Defer full sandbox-runtime (`srt`) isolation to a future release.

**Consequences:**

- (+) Simple to implement and reason about
- (+) No network/filesystem sandbox complications (fetchers need network)
- (+) Functions not in namespace raise `NameError` — clean failure mode
- (-) Less isolation than OS-level sandboxing
- (-) Relies on AST validation catching all dangerous patterns

**Future:** Evaluate sandbox-runtime (`srt`) with tool-based fetch pattern
for stronger isolation (tracked in gpumod-b9x).

---

## 10. Glossary

| Term            | Definition                                                   |
| --------------- | ------------------------------------------------------------ |
| **Mode**        | Named collection of services (e.g., "code", "rag", "blank")  |
| **Service**     | Managed ML process (e.g., vllm-chat, glm-code)               |
| **Driver**      | Runtime adapter implementing ServiceDriver ABC               |
| **Sleep Level** | VRAM optimization: L1 (fast wake), L2 (full release), Router |
| **Preset**      | YAML definition for a service configuration                  |
| **Simulation**  | Pre-flight VRAM calculation before deployment                |
| **VRAM**        | Video RAM on GPU (e.g., 24GB on RTX 4090)                    |
| **KV Cache**    | Key-Value cache for transformers (grows with context length) |
| **Orphan**      | Running service not in current mode's definition             |
| **MCP**         | Model Context Protocol for AI assistant integration          |
| **Discovery Layer** | Components that fetch external data (HF, GitHub) without LLM calls |
| **Consulting Layer** | RLM-based reasoning layer for complex multi-step queries    |
| **RLM**         | Recursive Language Model — treats context as a REPL variable |
| **NonIsolatedEnv** | RLM base class for custom environments with shared namespace |
| **Function Whitelisting** | Security pattern: only explicitly exposed functions are callable |
| **Knowledge Source Tier** | Trust/freshness classification (Core, Curated, Dynamic, Community) |

---

## References

- [arc42 Template](https://arc42.org/) — Architecture documentation structure
- [C4 Model](https://c4model.com/) — Software architecture visualization
- [MCP Specification](https://modelcontextprotocol.io/) — AI assistant integration

---

## See Also

- [Configuration Guide](../getting-started/configuration.md) — Environment variables and settings
- [CLI Reference](../getting-started/cli.md) — Command documentation
- [MCP Integration](../user-guide/mcp.md) — AI assistant setup
