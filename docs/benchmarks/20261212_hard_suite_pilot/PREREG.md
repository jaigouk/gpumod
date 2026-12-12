# Hard-suite pilot (suites A + C): pre-registration

Ticket: gpumod-t7rl (E4 of the harder agent-coding benchmark, epic gpumod-zuxw).
Design: [FINDINGS](../../research/20261212_harder_agent_benchmark/FINDINGS.md), Q3, Q4 and E4.
Host: the eGPU host. Date: 2026-12-12 (re-pre-registered the same night, see below).

This file, `protocol.yaml`, `hard_protocol.yaml`, `items_A.json` and `run_window.sh` are
committed before the window starts. **Nothing here changes after the window starts; the only
in-window edit to `hard_protocol.yaml` is the suite C hash pin.**

## Purpose

The pilot answers two questions:

1. **Is the prod code-mode preset good on the harder suites?** The challenger is
   `swift-qwen4-35b-gsq-iq3xxs-xhigh-code`, the coding service of `modes/code.yaml`, run as
   it is configured in prod. Its per-suite and per-family scores are reported next to the
   reference arm's.
2. **Does the harder suite itself work?** It must not be saturated, it must discriminate, and
   it must have a usable paired sd. The paired-difference sd of suites A and C sizes the full
   benchmark (n via `n_paired_ni`) and decides whether suite B (gpumod-evnw) is worth
   building. The pilot also records per-family difficulty knobs for suite A.

The pilot is not an adopt/keep decision between the arms.

## Operator rulings (2026-12-12)

- **Arms.** The challenger (the evaluated arm) is the prod code-mode preset
  `swift-qwen4-35b-gsq-iq3xxs-xhigh-code`. The incumbent / reference is the Swift S-x bench
  twin `swift-qwen4-35b-gsq-iq3xxs-xhigh`. pi (Qwen3.8) is not an arm.
- **R-proj.** The projected suite B paired sd is **max(suite A paired sd, suite C paired
  sd)**. Suite B is GO only if that value is <= 0.35.
- **R-knob.** Per-family knob decisions are **recorded only**. They are computed from the
  challenger arm only (family mean above 0.80 -> harder, below 0.30 -> easier). No family
  file is edited in this epic.
- **Tiers.** Suite C runs at 64k and 128k only. Both arms could run 200k (262144 ctx), but
  the 2 h window budget holds.
- **Order.** The code arm runs first. It sizes and pins suite C on its own tokenizer.
- **Timing.** The pilot runs on 2026-12-12/13, with no date guard and without waiting for
  gpumod-fibk.

## Arms

Both arms run on llama.cpp v1.1.1 with the same weights (Swift Qwen4-35B-A3B GSQ-RCO
IQ3_XXS), the same sampler and reasoning effort xhigh, 262144 ctx and MTP n1. They differ in
the slot layout and the endpoint.

| Role | REGISTRY / preset id | Port | ctx | Slots | Sampler (protocol name) | Suite C tiers |
|---|---|---|---|---|---|---|
| challenger (evaluated) | `swift-qwen4-35b-gsq-iq3xxs-xhigh-code` | 7145 | 262144 | `--parallel 2 -kvu` | `qwen4_thinking` | 64k, 128k |
| incumbent (reference) | `swift-qwen4-35b-gsq-iq3xxs-xhigh` | 7141 | 262144 | `--parallel 1` | `qwen4_thinking` | 64k, 128k |

The arms run in this order: code first, then the incumbent. The sampler sent with every
request is `REGISTRY[arm].sampler.to_dict()`. The harness sends one request at a time, so the
code arm's second slot stays idle. Its -kvu pool is still the prod configuration under test.

## Items

| Suite | Items | Seeds | Tiers | max_tokens | timeout_s | Grader | Wall budget per arm |
|---|---|---|---|---|---|---|---|
| A | H1-H5 x variants 0-3 = 20 (`items_A.json`) | 0 | n/a | 32768 | 900 | `fence-v2+multifile-v1` | 20 min |
| C | 10 per tier = 20 (`items_C.json`, sized in-window) | 1000-1009 (64k), 1010-1019 (128k) | 64k, 128k | 8192 | 900 | `int-answer-v1` | 35 min |

- Suite A items run in round-robin order (v0 of H1..H5, then v1, ...). Suite C tiers are
  interleaved. A budget stop therefore stays balanced.
- **Timeouts.** Suite C caps each sub-question at `timeout_s` (900 s). The client
  transport timeout is `timeout_s + 60` s, so the per-call cap fires first. Suite A has no
  per-call cap, so the transport timeout (960 s) bounds each generation. Neither timeout
  is ever below 600 s.
- **Wall budget.** Once an arm's budget for a suite is used up, its remaining items are
  logged `not_run`. Nothing is imputed.
- **Failure split (E1).** A model failure (timeout, no extractable answer) is a scored
  record with `error` set. An infrastructure failure (connection error, a non-JSON 5xx,
  an oracle or item-drift error, a token-count error) writes no record and one runlog row.
  Three connection errors in a row abort that (suite, arm).
- **Minimum pairing.** At least **18** paired items per suite (`verify --min-paired 18`,
  gate W6). If fewer pair, the honest exit is `ABANDON: W6 <reason>`. The threshold is
  never lowered.

## Suite C sizing procedure (the one in-window protocol edit)

1. Start the code arm. Before any scored request, size every suite C item with
   `ServerTokenCounter` against the code arm's `/tokenize`:
   `harness items --suite C --tiers 64k,128k --per-tier 10 --first-seed 1000 --counter server --base-url http://127.0.0.1:7145`.
2. Pin the resulting hash into `hard_protocol.yaml` with `harness pin --suite C`. This
   only replaces the all-zero placeholder line, and only once.
3. Both arms then run the identical frozen `items_C.json`. Both arms use the same tokenizer,
   and 128K +- 10% plus 8192 fits 262144. The incumbent's token count for the same prompt is
   recorded per call (`q<k>_prompt_tokens`) and is never used to re-size.

## Summary constants (`gpumod.benchmarks.hard.pilot`)

| Constant | Value |
|---|---|
| `NI_MARGIN` | 0.10 |
| `ALPHA_ONE_SIDED` | 0.05 |
| `POWER` | 0.80 |
| `B_SD_THRESHOLD` | 0.35 |
| `B_SD_SOURCES` | ("A", "C") |
| `KNOB_HIGH` | 0.80 |
| `KNOB_LOW` | 0.30 |

- Paired difference = challenger score - incumbent score over the keys both arms scored.
  Missing keys are counted and never imputed (`stats.paired_diff`).
- s/item = the mean `duration_s` of an arm's records. n required =
  `n_paired_ni(sd, NI_MARGIN, alpha_one_sided=ALPHA_ONE_SIDED, power=POWER)`. Wall per
  arm = n required x s/item / 60.
- Saturation is read from the per-suite means and the family table (a family mean above
  0.80 on the challenger is "harder"). Discrimination and the usable sd are read from the
  paired sd and the B decision.

**B rule (verbatim, `pilot.B_RULE_TEXT`):** Suite B (gpumod-evnw) is GO only if the
projected suite B paired sd, max(suite A paired sd, suite C paired sd), is <= 0.35;
otherwise (including when either sd is missing) it is NO-GO.

**Knob rule (verbatim, `pilot.KNOB_RULE_TEXT`):** Per suite A family, from the challenger arm
only: family mean > 0.80 -> harder, < 0.30 -> easier, otherwise keep. Recorded only; no
family file is edited.

The incumbent's per-family means are reported (FINDINGS E4) but never feed the knob action
(FINDINGS Q1: do not calibrate on the incumbent).

## Isolation and the Xid stop (`run_window.sh`)

- Before the window, the LAN apps and the daily GPU agents are stopped by the operator.
  The script refuses to mutate anything without `ACK_CLIENTS_OFF=1`, and the RUN_BEGIN
  line records the ack and the kernel Xid baseline.
- A `RefuseManualStart` drop-in goes on llama-swap and its pi member (`gpumod-llama-swap`,
  `qwen38-27b-pi-q4xl-mtp`). The code unit gets **no** drop-in: it is an arm, and the
  drop-in would make `gpumod service start` refuse it. llama-swap is the only thing that
  would start it outside the script, and llama-swap is blocked and stopped. Then
  `gpumod mode switch blank` runs. No compute PID may remain on the GPU after blank. The
  eGPU link-integrity check must PASS.
- Per arm: `gpumod preflight all --service-id`, then `gpumod service start`, `/health`, the
  `engine_argv` check (code: `--parallel 2` and `-kvu`; incumbent: `--parallel 1`; both: the
  port, ctx 262144 and `--host 127.0.0.1`), and one warmup request (excluded from results).
- A watchdog runs for the whole arm. A foreign compute PID logs `CONTAMINATION`. A kernel
  Xid delta over the baseline stops the arm unit. A synchronous Xid check also runs after
  every step. **Any Xid aborts the window. There is no retry, and the exposure is recorded
  on gpumod-fibk.**
- Restore (trap, always): stop the arm, remove the drop-ins, run `gpumod mode switch code`
  (this starts the code unit), restart llama-swap if it was active, then log the member
  :7145 and LAN :7140 `/health`.
- **Abort.** `tmux send-keys -t bench C-c` or `kill -TERM <script pid>`. Both restore the
  host. The trap first ignores INT/TERM/HUP/PIPE and moves its own output to
  `isolation.restore.log` (stdout may be a dead `tee`). It then stops the running harness
  step and completes the restore.

## Outputs (written by the window, not pre-registered)

`items_C.json`, `isolation.log`, `run.log`, `host_events.jsonl`, `launch_checks.jsonl`,
`vram_peak.tsv`, `hard/` (E1 layout: `hard_<suite>_<arm>.json`, `runlog_<suite>_<arm>.jsonl`,
`artifacts/<arm>/`), `summary.json`, `summary.md` and `README.md`.

## Re-pre-registration after attempt 1

The first window (2026-12-12 23:29-23:51) ran pi as the calibration arm. The operator
aborted it mid pi suite C when the arms changed (kernel Xid delta 0). Its outputs were
deleted and are not used. The abort is recorded on gpumod-t7rl.

That window exposed a script defect. Ctrl-C on the `tee` pipeline killed `tee`, and the
trap died of SIGPIPE before the restore, so the restore was done by hand. The fix is in
`run_window.sh`: signal-safe `cleanup()`, an interruptible harness step, and a unit test that
sends the abort signal while stdout is a closed pipe.

Changed in this commit:

- Arms: pi out, the code-mode preset in as the challenger. Order: code first.
- `protocol.yaml` arms and notes, so `parent_protocol_hash` changed.
- `hard_protocol.yaml` arms, and suite C reset to the placeholder, because suite C is
  re-sized on the code arm's tokenizer.
- The blocked units drop the code unit. The restore is unchanged.
- The pilot summary names the challenger role instead of pi. The knob and B rules are
  unchanged.

Unchanged: suite A (`items_A.json`, same hash), the summary constants, the tiers, the
budgets, the minimum pairing and the Xid rule.
