# Code mode, two clients on one port: `--parallel 2` spike (gpumod-r1av)

> **Status: done (2026-12-12).** The method, arms and decision rule were pre-registered
> (commit 45b281b) before any GPU arm ran, and were not changed after the numbers. Results and the
> recommendation are under [Results](#results).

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

**Recommendation:** move code mode to arm b, `--parallel 2 -kvu`, keeping port 7140 and the model name `swift-qwen4-35b-gsq-iq3xxs-xhigh-code`. Do it as a follow-up ticket with its own GPU acceptance, and keep the pool-full caveat below in front of the clients.

Window: 2026-12-12 05:27–05:40 CET. Hardware: RTX 4090 24 GB on PCIe Gen1. Software: nvidia_rs 580.196.07, llama.cpp v1.1.1. The raw rows are in [`artifacts/`](https://github.com/jaigouk/gpumod/tree/main/docs/benchmarks/20261212_swift_parallel2/artifacts). The run log and isolation log are committed as `artifacts/run_log.txt` and `artifacts/isolation_log.txt` (`*.log` is gitignored). The journal excerpts behind the load, MTP and pool-full claims are in `artifacts/journal_load_and_draft.txt` and `artifacts/journal_arm_b_poolfull.txt`.

### Isolation

- **Prod and sidecars:** the prod unit was blocked and the mode set to blank. Both sidecars were confirmed inactive and the GPU had 0 compute apps.
- **Link integrity:** the eGPU check passed with 0 bad bytes.
- **Watchdogs:** `CONTAMINATION` lines: 0. Kernel Xid lines: 2 before the window and 2 after (the 2026-12-11 pair), so none new.
- **Host events:** every arm shows 0 Xid, 0 OOM and 0 hung tasks.
- **Flags:** `engine_argv` confirmed port 7140, the prod alias, loopback and the flags under test in every arm's process.
- **Restore:** prod `/health` returned 200 after the restore.

### Numbers

Arm 0 is the 1-slot reference; "% of arm 0" compares against it. Free VRAM = 24564 MiB total minus peak.

| | 0 (1 slot) | a: split | b: `-kvu` | c: `-kvu` + cap 196608 |
|---|---|---|---|---|
| slots × per-slot ctx (from `/slots`) | 1 × 262144 | 2 × 131072 | 2 × 262144, shared pool | 2 × 196608, shared pool |
| load log | `kv_unified = 'false'` | `'false'` | `'true'` | `'true'` |
| peak VRAM used / free | 20420 / 4144 MiB | 20218 / 4346 | 20942 / 3622 | 20934 / 3630 |
| 1-client decode, median of 3 | 162.6 t/s | 164.3 (101%) | 162.6 (100%) | 164.0 (101%) |
| MTP acceptance, 1 client | 0.805 | 0.838 (104%) | 0.830 (103%) | 0.840 (104%) |
| 2 clients: per-client t/s | 164.1 / 167.0, queued | 117.3 / 112.8 | 108.7 / 111.9 | 110.3 / 113.7 |
| 2 clients: aggregate t/s | 155.6 | 210.8 | 208.1 | 206.7 |
| 2 clients: wall time, up to 1024 tokens each (one arm c reply stopped at 980) | 6.6 s and 13.2 s | 9.5 s and 9.7 s | 9.8 s and 9.8 s | 9.2 s and 9.7 s |
| needle (prompt tokens) | found (251473) | found (121553) | found (251473) | found (186513) |
| load time, warm | 53 s | 53 s | 52 s | 53 s |

The two-client rows show the point of the spike. On arm 0 the second client waits for the first, so its request takes 13.2 s. With two slots, both finish in about 9.7 s, and the aggregate rises by about a third (+34% on b, +35% on a). Each client then decodes at about 110 t/s instead of about 163 t/s. MTP loads and drafts on both slots in every 2-slot arm (per-slot `draft acceptance` lines in the journal).

### Pool-full test (arm b)

Two prompts of 138577 tokens were sent at the same moment, 277154 tokens in total against a 262144-token pool. **Both clients got HTTP 200 and the right answer**, after 57.7 s and 93.6 s. The server did not send "Context size has been exceeded." to either. The journal shows why:

1. llama.cpp prefills concurrent long prompts nearly one after the other. Slot 1's first prefill progress line comes only after slot 0's prefill reached 100% (journal lines 260–263).
2. Slot 0 finished its short reply (34 tokens) and went idle, keeping its 138633 tokens as prompt cache.
3. When slot 1's prefill reached about 122000 tokens, the pool was full. The server logged `purging slot 0 with 138633 tokens` (`try_clear_idle_slots`), retried, and finished.

So the documented failure, where every in-flight request is killed (`server-context.cpp:4678-4728`), was **not** reproduced, because the first request was no longer running when the pool filled. It is still reachable when both slots are *processing* and their live contexts together exceed 262144. Example: client A holds a 140000-token context and is still reasoning, while client B's long prompt fills the pool. Code mode runs xhigh reasoning with long generations, so this overlap is realistic for two long agent sessions. An idle long session is not killed; it loses its prompt cache and re-prefills on its next turn, at about 2500–3300 t/s here.

### MTP draft KV per slot

At the default log verbosity the server does not print per-slot draft KV sizes, so this window does not settle the question. Indirect evidence: unified arms b and c peak about 520 MiB above arm 0, and split arm a peaks 200 MiB below it. Settle it in the follow-up with `-lv 4` or a source read.

### Applying R4 (mechanically, as pre-registered)

| Criterion | a | b | c |
|---|---|---|---|
| (a) free VRAM ≥ 500 MiB | ✓ 4346 | ✓ 3622 | ✓ 3630 |
| (b) 1-client decode ≥ 95% of arm 0 | ✓ 101% | ✓ 100% | ✓ 101% |
| (c) needle at full per-slot ctx | ✓ | ✓ | ✓ |
| (d) MTP acceptance ≥ 90% of arm 0 (≥ 0.725) | ✓ 0.838 | ✓ 0.830 | ✓ 0.840 |
| (e) unified arms: pool-full behaviour recorded | n/a | ✓ (above) | ✗ not run: the pre-registered method ran it on arm b only |
| **candidate** | yes | **yes** | no |

The preference for a single request at ≥ 196608 ctx eliminates a (131072) and leaves **b** (262144).

Arm c is excluded on (e), a gap in the pre-registered method, not a measured failure. The recommendation does not depend on that exclusion: if c were a candidate, b and c would both clear ≥ 196608, and the tie goes to the simpler flags, which is b. Its numbers match b's, and its per-slot cap does not prevent pool overflow either (2 × 196608 > 262144). It would only make sense if a smaller per-request ceiling were wanted.

### Deviations from the pre-registered method

- **Warm loads, not page-cold.** The agent has no sudo, and the operator chose warm loads. This affects only load time, which no R4 criterion uses.
- **The k3s router's on-demand leg was not turned off,** and LAN apps on other hosts were not stopped. Neither could interfere:
  - the prod unit could not start (`RefuseManualStart`);
  - the arms ran as transient units outside gpumod's registry, so a router-triggered `gpumod mode switch` could not stop them;
  - the arms bound 127.0.0.1 only;
  - 0 contamination lines.
- **Peak VRAM** is from 15 s `nvidia-smi` samples, so short transients between samples may be missed. Arm b's lowest free figure, 3622 MiB, is about 7× the 500 MiB bar.
- **The pool-full test** used two simultaneous long prompts with short answers rather than two growing sessions, which is why it did not hit the kill-both path (see above).

### Fallback (question 5)

Not needed: arm b serves two clients on the same port within every threshold. If the kill-both risk is unacceptable in production, arm a (`--parallel 2`, split) has no shared pool, and so no kill-both path, but caps every request at 131072 tokens.
