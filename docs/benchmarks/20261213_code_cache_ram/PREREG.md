# Pre-registration: explicit `--cache-ram` for the code member (gpumod-m8gu)

> Written and committed **before** the GPU window (gate G3). The arms, the workload, the
> metrics and the decision rule below are fixed. Results go in [README.md](README.md); any
> deviation during the window is recorded there as a deviation, not as an edit to this file.

## Question

The code member (`swift-qwen4-35b-gsq-iq3xxs-xhigh-code`, loopback `:7145`, `--parallel 2
-kvu`, 262144 ctx, llama.cpp v1.1.1) sets no `--cache-ram`, so its host-RAM prompt cache runs
at the 8192 MiB default. On 2026-12-13 its journal showed the cache at that cap under
multi-client use (`making room for prompt cache entry, removing oldest entry`, 1208-2219 MiB
per entry). The entries are anonymous memory that RAMCheck does not count. The eGPU host has
29353 MiB of RAM and about 16 GB MemAvailable with the code member resident, and swap is
already in use.

Under `-kvu`, `--cache-idle-slots` (on by default, and it requires cache-ram) saves an idle
slot's state into this cache when a new task needs the slot. So the cache is what makes a 3rd
or 4th LAN conversation cheap to resume. Which explicit `--cache-ram` should the code member
pin?

## Arms

Run in this order, in one window: **8192** (the current default, made explicit), **4096**,
**0** (cache disabled).

Each arm is the installed prod unit's own `ExecStart` with only `--cache-ram N` set
(`measure.py arm`, pinned by `tests/unit/test_bench_code_cache_ram.py`), run as the transient
user unit `m8gu-arm-<N>` on loopback `:7145` with the prod `--alias`. The committed preset is
not edited during the window.

## Isolation

From [run_window.sh](run_window.sh), copied from `20261212_swift_parallel2`:

- LAN apps and daily GPU agents are stopped by the operator (`ACK_CLIENTS_OFF=1`).
- `RefuseManualStart` drop-ins on llama-swap, the code member and the pi member, then
  llama-swap is stopped, then `gpumod mode switch blank`.
- No compute app may remain on the card, and the eGPU link-integrity check must PASS.
- The two iGPU sidecars of code mode (embedding and reranker, Vulkan on the iGPU, not on the
  NVIDIA card) are started again after the blank. Their GTT is carved from the same DDR5, so
  without them MemAvailable would read higher than in production.
- `gpumod preflight all` runs before every arm.
- A per-arm watchdog runs every 5 s:
  - a foreign compute PID marks the arm `CONTAMINATED`;
  - a kernel Xid delta stops the arm and aborts the window (a gpumod-fibk recurrence);
  - MemAvailable < 2048 MiB stops the arm (`.claude/CLAUDE.md`).

## Workload (identical in every arm)

- **4 conversations, A-D.** Each has its own deterministic synthetic Python module of about
  35000 tokens (`code_context`, seeded per conversation, sized with `/tokenize`).
  - The contexts are **distinct per conversation**, so one slot's KV never serves another
    conversation's prefix.
  - The ticket's "shared code context" means shared across the turns of one conversation.
    Across conversations a shared prefix would let the slot's own KV answer every resume,
    and the cache would never be exercised.
- **3 turns per conversation.** Every turn sends the conversation's context plus a new
  question, as one user message, with `max_tokens` 32, streamed.
- **Fixed order of concurrent pairs** on the 2 slots: (A,B), (C,D), (A,B), (C,D), (A,B),
  (C,D).
  - Turn 1 is a cold prefill.
  - Turns 2-3 are **resumed turns**. Between them the other pair took both slots, so the
    conversation's prefix comes back only from the prompt cache, or is re-prefilled.
- **Closing check:** 16 concurrent clients, judged by `gpumod.services.concurrency_check`
  (the code behind `gpumod llama-swap check-concurrency`, with the same plan: limit 32,
  2 expected slots, the arm's `/slots`).
  - It is called through `measure.py cc16`, because llama-swap is stopped for the window and
    the CLI refuses a bare llama-server (its `/v1/models` carries no load status).

## Metrics (per arm)

| Metric | Source |
|---|---|
| resumed-turn TTFT p50 / p90 (s) | client: time to the first streamed content or reasoning delta (8 resumed turns) |
| resumed-turn `prompt_n` p50 | response `timings.prompt_n` (tokens re-prefilled); `cache_n` also kept |
| cold-turn TTFT p50 | turn 1 of each conversation (reference only) |
| server RssAnon peak (MiB) | `/proc/<MainPID>/status`, sampled every 1 s during the workload |
| host MemAvailable minimum (MiB) | `/proc/meminfo`, every 1 s during the workload |
| swap delta (MiB) | `/proc/meminfo` SwapTotal-SwapFree, end minus start of the workload |
| Xid delta | `journalctl -k` count of `NVRM: Xid` / `GSP-RM error log: Xid`, before and after the arm |
| closing 16-client check | PASS/FAIL and the summary line |

The prompt-cache log lines (`cache state`, `making room`) are kept per arm in
`artifacts/journal_<N>.txt`, with home paths replaced by `~`.

## Decision rule (operator ruling R-floor, 2026-12-13: thresholds kept as groomed)

Implemented in `measure.py decide` and pinned by its unit tests.

1. An arm is **valid** only if all of these hold:
   - all 12 turns returned 200;
   - the Xid delta is 0;
   - the arm was not stopped for MemAvailable < 2 GiB;
   - the closing 16-client check passed.
2. Among valid arms, an arm **qualifies** if both hold:
   - its resumed-turn TTFT p50 is ≤ **1.25×** the 8192 arm's;
   - its MemAvailable minimum is ≥ **4096 MiB**.
3. **Choose the smallest qualifying arm.**
4. If no valid arm meets the floor, choose **0** and record the TTFT cost.
5. Tie-break the ticket left open: if some valid arm meets the floor but none is within the
   TTFT bound (only possible when the 8192 arm itself is below the floor), choose the
   floor-meeting arm with the lowest resumed-turn TTFT p50.

The result is written to the README as `Decision: --cache-ram N`, with `Pi:` and `RAMCheck:`
lines. The pi preset is not changed by this ticket.

## Known limits (stated now, repeated in the README)

- The workload is synthetic: 4 conversations of about 35K tokens each, and short answers.
  Real agent prompts vary in size and arrival order.
- `max_tokens` 32 keeps the window short. It measures prefill or restore cost (TTFT), not
  decode speed, which `--cache-ram` does not change.
- One run per arm and n = 8 resumed turns: a p50 ratio near 1.25 is within noise. The rule
  is applied as written anyway.
