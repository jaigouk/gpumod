---
title: Host Stability and gpumod doctor
description: Understand the cudaHostAlloc freeze class, what GGML_CUDA_NO_PINNED prevents, and how to verify host protection with gpumod doctor.
last_reviewed: 2026-12-13
---

# Host Stability and `gpumod doctor`

*Learn why loading a large model can freeze an entire Linux host without
any OOM message — and how to verify your machine is protected against it.*

## The failure mode: a freeze that isn't OOM

The most dangerous failure on a shared GPU host is **not** running out of
memory. It's `cudaHostAlloc` — the CUDA pinned-memory allocator — hanging
the NVIDIA driver when contiguous physical RAM pages are unavailable.

Symptoms:

- The host becomes unresponsive **during a model load** (SSH stalls,
  editors freeze).
- There is **no OOM log** — `dmesg` is silent, `systemd-oomd` never
  triggers, memory-pressure metrics show nothing. The kernel is stuck in
  uninterruptible I/O wait inside the NVIDIA allocator.
- In the worst case the only way out is a **power cycle**.

Because there is no OOM signal, the usual defenses (cgroup `memory.high`,
`systemd-oomd`, PSI thresholds) **cannot catch it**. Swap doesn't help
either: pinned memory is non-swappable, and swap cannot make contiguous
pages appear in fragmented RAM. The full root-cause investigation is in the
[cudaHostAlloc research findings](../research/20260525_oom_protection_findings/FINDINGS.md)
(gpumod-x7rv).

## The defense stack

gpumod layers four protections, in priority order:

### 1. `GGML_CUDA_NO_PINNED=1` (default for all llama.cpp services)

Every gpumod-rendered llama.cpp unit sets `GGML_CUDA_NO_PINNED=1`
unconditionally. This makes llama.cpp skip `cudaMallocHost` entirely —
no pinned allocation, no contiguous-page requirement, **the freeze class is
eliminated**. The measured cost was a 0.28% throughput regression.

**When not to override:** essentially never. Do not remove this variable
from a unit unless you have re-benchmarked pinned memory on your exact
host and accept the freeze risk.

### 2. Preflight RAM check (runs before every service start)

The systemd unit's `ExecStartPre` runs gpumod's preflight, which refuses to
start a service when `MemAvailable` is below `model_size × factor + 1024 MB`.
The factor is 0.9 for CUDA services (safe because `GGML_CUDA_NO_PINNED=1`
is set) and 1.0 for Vulkan/iGPU services, whose GTT comes out of the same
RAM. A preset can override it with `unit_vars.mmap_overhead_factor`. A split GGUF is sized as the sum of all
its shards.
This threshold is empirically calibrated: in testing, loads at 18 GiB
available succeeded, while 12 GiB reproduced the hard-reboot freeze. See
[Configuration](../getting-started/configuration.md) for tuning knobs.

**What the RAM check does not count: the prompt cache.** A running
llama-server also keeps a host-RAM prompt cache of up to `--cache-ram N` MiB
(default 8192). It grows after start, as conversations are served, and is
anonymous memory, so it is not in the start-time check. Under multi-client
use the code member's cache fills to its cap: about 8 GiB on a host with
about 28 GiB of usable RAM. Serving presets therefore pin `--cache-ram`
explicitly. The code member uses `--cache-ram 4096`; see the
[cache-ram measurement](../benchmarks/20261213_code_cache_ram/README.md).
`--cache-ram 0` disables the cache, at the cost of re-reading the whole
prompt each time a conversation resumes on another slot.

### 3. Kernel reserve: `vm.min_free_kbytes`

Keeping a 1 GiB kernel page reserve reduces fragmentation pressure.
Installer: `scripts/install-gpumod-sysctl.sh` (in the repository).

### 4. Editor protection during load spikes

A systemd drop-in gives code-server a guaranteed memory floor so your
editor stays responsive while a model load pushes the host into expected
memory pressure. Installer: `scripts/oom-protection/install.sh`.

## Slot watchdog (frozen llama.cpp servers)

`/health` cannot see a decode wedge: a llama-server whose decode loop is
frozen (GPU fault, hung allocator) can still answer `/health` with 200. The
slot watchdog polls `/slots` instead and flags three kinds of wedge:

- `stalled` — no processing slot advanced for 120 s and 3 consecutive polls;
- `unresponsive` — `/slots` timed out the same way, while `/health` may
  still be 200;
- `not_ready_timeout` — `/slots` kept answering 5xx during model load or
  warmup for longer than the preset's `startup_timeout` + 300 s.

The watchdog is opt-in per preset: set `unit_vars.slot_watchdog: restart` on
a serving preset (or `alert` for log-and-record only; never on a bench
preset), then run `gpumod watchdog install` to install the systemd user
timer that runs one tick every 30 s. `gpumod watchdog slots` runs a single
tick by hand. See [Architecture: SlotWatchdog](../architecture/index.md#slotwatchdog)
for the design, and [Several clients on one port](concurrent-requests.md)
for what a wedge looks like from a client's side.

With `restart`, the tick runs `systemctl --user try-restart`. The stop is
bounded: the rendered unit sets `TimeoutStopSec=20`, so a wedged
llama-server that ignores SIGTERM gets SIGKILL after 20 s. There is at most
one restart per 900 s (cooldown), and a restart kills every in-flight
request on the service.

**Known limitation:** the watchdog catches a frozen server, not a stuck request
— one slot stuck at zero progress while another slot keeps advancing is not
detected. llama-swap is also unaffected: a watchdog
`try-restart` does not make llama-swap mark the member unloaded (the
member's `cmd` treats the already-active unit as a no-op).

**Reading the records.** Each wedge writes one `wedge` line to
`~/.local/state/gpumod/slot-watchdog/wedges.jsonl`; a restart appends an
`action_outcome` line with the same `record_id`. Pair them with `jq`:

```bash
jq -s '
  [ .[] | select(.record_type == "wedge") ] as $wedges
  | [ .[] | select(.record_type == "action_outcome") ] as $outcomes
  | $wedges[]
  | . as $r
  | . + { result: ($outcomes[] | select(.record_id == $r.record_id) | .result) }
' ~/.local/state/gpumod/slot-watchdog/wedges.jsonl
```

In the `wedge` line, read first: `kind` (which wedge fired), `health_ok`,
`in_flight_requests` (the requests a restart killed), and `xid` (kernel Xid
events since the task began; `null`, never 0, when the kernel log is
unreadable).

## Prerequisites

- gpumod installed — [Getting Started](../getting-started/index.md)
- `sudo` access for the two installers (one-time)

## Steps: verify your host with `gpumod doctor`

### 1. Check the kernel reserve

```bash
gpumod doctor sysctl
```

Expected output:

```
sysctl OK: vm.min_free_kbytes=1048576 kB (>= recommended 1048576 kB)
```

If it fails, install the sysctl drop-in and re-check:

```bash
sudo scripts/install-gpumod-sysctl.sh
gpumod doctor sysctl
```

### 2. Check OOM-protection drop-ins

```bash
gpumod doctor oom-protection
```

Expected output:

```
oom-protection OK: drop-ins installed and directives correct
```

If it fails:

```bash
sudo scripts/oom-protection/install.sh
gpumod doctor oom-protection
```

### 3. Check a service's driver venv

Driver/library version drift (e.g. a vLLM upgrade that breaks a pinned
model) is caught by the venv compatibility check:

```bash
gpumod doctor venv --service-id vllm-embedding-code
```

Expected output: **nothing** — the command is silent and exits `0` when
every package in the service's venv satisfies its `compat:` constraints.
On a mismatch it reports the offending package and exits `1`. See
[Venv Isolation](venv-isolation.md) for how per-service venvs work.

All three checks use exit codes (`0` = OK), so they slot directly into
shell scripts and CI.

## What happened

`gpumod doctor` verifies the *host-level* half of the defense stack — the
parts that live outside gpumod's own process (kernel sysctl, systemd
drop-ins, driver venvs). The *service-level* half (pinned-memory bypass and
RAM preflight) is baked into every rendered unit automatically, so a
correctly installed host plus default presets means the known freeze class
cannot trigger.

!!! warning "One way to reintroduce the freeze"
    Flags that massively inflate VRAM allocation can still wedge the host
    even with all protections installed. The known case: `--swa-full` on a
    Gemma 4 multi-slot preset, which caused a hard-reboot freeze during KV
    allocation. See the warning in
    [Multi-agent with cont-batching](multi-agent.md#when-to-use-the-multi-slot-preset).

## Next steps

- [Configuration](../getting-started/configuration.md) — preflight
  thresholds and environment variables
- [Venv Isolation](venv-isolation.md) — per-service driver venvs
- [Research: cudaHostAlloc freeze findings](../research/20260525_oom_protection_findings/FINDINGS.md)
  — the empirical MemAvailable test matrix behind the thresholds
