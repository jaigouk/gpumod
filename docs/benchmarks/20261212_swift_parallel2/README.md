# Code mode, two clients on one port: `--parallel 2` spike (gpumod-r1av)

> **Status: pre-registration.** The method, arms and decision rule below were written
> before any GPU arm ran, and they do not change after numbers are seen. Results
> and the recommendation are appended under [Results](#results) after the window.

## Question

Code mode (`swift-qwen4-35b-gsq-iq3xxs-xhigh-code`, port 7140, LAN-facing) serves several
apps on the LAN with one slot (`--parallel 1`), so requests queue in arrival order. A long
xhigh-reasoning request delays every other client, and one wedged decode (gpumod-fibk)
blocks all of them. Can the same service, on the **same port and the same model name**,
serve two requests at once without losing what code mode is for: 262144-token context,
MTP speed, and VRAM headroom?

## Operator ruling: one port, one model name

The operator ruled (2026-12-12): do not change the model name or the port. Clients send
to one port, and the backend (llama.cpp) must handle several requests on it. Every new
port means another firewall rule and more client config. So this spike adds **no preset
and no port**. Every arm, the 1-slot reference included, launches the installed production
unit's own `ExecStart` (port 7140, `--alias swift-qwen4-35b-gsq-iq3xxs-xhigh-code`, same
model, sampler, K/V types, MTP head and `--ple`). Only the flags under test change. For
the window the arm also binds `127.0.0.1` instead of `0.0.0.0`, so no LAN client can reach
an arm; prod is stopped for the window anyway.

The mechanism comes from llama.cpp v1.1.1 (`tools/server/README.md`, tag `v1.1.1`,
commit `1579b02`). `--parallel N` creates N slots, and continuous batching (on by
default) decodes them together. A request without `id_slot` takes any idle slot; when
every slot is busy, it queues. Serving several models by **name** on one port is a
separate question (llama-server router mode). It was split into its own design ticket,
gpumod-7ggy.1.

## Arms

`P` is the production argv. The exact argv per arm is written to `artifacts/cmd_<arm>.txt`
by [`arms.py`](arms.py), which is pinned by `tests/unit/test_bench_swift_parallel2_arms.py`.

| Arm | Flags vs `P` | KV layout (from source, to be measured) |
|---|---|---|
| 0 | none (1-slot reference) | one slot, 262144 |
| a | `--parallel 2` | split: 131072 per slot (`llama-context.cpp:397-401`) |
| b | `--parallel 2 -kvu` | one shared 262144 pool; any slot may use all of it |
| c | `--parallel 2 -kvu --kv-unified-per-slot 196608` | shared 262144 pool, each slot capped at 196608 |

Settled from source, not re-derived here. In unified mode, a full pool sends "Context
size has been exceeded." to **every** in-flight request (`server-context.cpp:4678-4728`).
Arm b provokes this on purpose (the pool-full test).

## Method

One exclusive GPU window, run by [`run_window.sh`](run_window.sh) in tmux with a separate
monitor session:

1. **Isolation:** LAN apps and daily GPU agents are stopped by the operator. The prod unit
   is blocked (a `RefuseManualStart` drop-in) before `gpumod mode switch blank`. The script
   asserts no compute apps remain on the card. The eGPU link-integrity check must PASS
   (0 bad bytes), and `/run/egpu-link-unsafe` must be absent.
2. **Per arm, in the order 0, a, b, c:**
   - a page-cold load (the operator drops caches);
   - `gpumod preflight all` for the prod service;
   - launch as the transient unit `r1av-arm-<x>`, with a 60 s stop timeout and then SIGKILL;
   - `engine_argv` proves that the port, the alias and the flags under test reached the
     process;
   - load-log lines are kept: `n_ctx_seq`, `n_seq_max`, layer offload, MTP/draft context,
     KV buffers.
3. **Measurements per arm** ([`measure.py`](measure.py); every request goes to
   `127.0.0.1:7140` with `model` = the prod alias):
   - `/slots` snapshot before and after (`n_ctx` per slot).
   - **Single-client decode:** 3 sequential requests (fixed coding prompt, 1024 max
     tokens), median `timings.predicted_per_second`.
   - **MTP acceptance:** `sum(draft_n_accepted) / sum(draft_n)` over the single-client
     requests.
   - **Two clients:** two requests at once. Recorded: per-client t/s, aggregate t/s =
     total predicted tokens / wall span, and the overlap (> 0 proves they ran together;
     on arm 0 they queue).
   - **Needle:** filler sized to the slot's `n_ctx` minus 8192 tokens, needle at depth 0.5,
     found or not.
   - **Pool-full (arm b only):** two concurrent prompts of about 140000 tokens each
     (280000 > 262144). Both clients' HTTP status and body are recorded verbatim.
   - **Peak VRAM:** `nvidia-smi` `memory.used`, sampled every 15 s by the watchdog.
   - **Host events:** `python -m gpumod.benchmarks.host_events` from arm start
     (gpumod-64zl: counts nvidia_rs `GSP-RM error log: Xid` lines).
4. **Abort rules:** a foreign compute PID means CONTAMINATION, and the arm is re-run. Any
   kernel Xid line stops the arm, keeps its rows as `*.xid.<arm>`, ends the window, and is
   commented on gpumod-fibk, with no blind retry.
5. **Restore:** the drop-in is removed, `gpumod mode switch code` runs, and `/health` on
   :7140 returns 200 (also checked from a LAN client). The operator restarts the LAN apps
   and agents.

## Decision rule (pre-registered, R4)

Confirmed by the operator on 2026-12-12, before any GPU arm ran.

An arm (a, b or c) is a **candidate** for code mode if and only if all of these hold:

- **(a)** free VRAM ≥ 500 MiB at peak;
- **(b)** single-client decode ≥ 95% of arm 0's, measured in the same window;
- **(c)** a needle at the arm's full per-slot ctx is found;
- **(d)** MTP loads, and its acceptance rate is ≥ 90% of arm 0's;
- **(e)** for unified arms (b, c), the pool-full test's client-visible behaviour is
  recorded.

Among candidates, prefer the one that keeps a single request at ≥ 196608 ctx. On a tie,
prefer the simpler flags. The spike only *recommends*: changing code mode is a follow-up
ticket with its own GPU acceptance, and it keeps port 7140 and the prod model name.

## Results

*Pending the GPU window.*
