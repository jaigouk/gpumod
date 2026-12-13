# Code member prompt cache: an explicit `--cache-ram` (gpumod-m8gu)

> **Status: done (2026-12-13).** The arms, the workload and the decision rule were fixed in
> [PREREG.md](PREREG.md) and committed (9e3c7c9) before any GPU arm ran, and were not changed
> after the numbers.

Decision: --cache-ram 4096

Pi: keep the default (no change). The pi member has 1 slot and no `-kvu`, so there is no idle
slot to save, and it is the frozen bench baseline that the pi-options arms are diffed against.
No follow-up bead.

RAMCheck: no change (operator ruling R-ramcheck, 2026-12-13). The cache grows after start,
while RAMCheck runs once at start, so a start-time reserve would refuse more starts without
protecting the runtime. The explicit cap bounds the growth: about 16 GB MemAvailable in
production minus 4 GiB of cache leaves about 12 GB, above the 4096 MiB floor.

## Question

The code member (`swift-qwen4-35b-gsq-iq3xxs-xhigh-code`, `--parallel 2 -kvu`) runs
llama.cpp's host-RAM prompt cache at the 8192 MiB default, and on 2026-12-13 that cache sat at
its cap under multi-client use. Its entries are anonymous RAM that preflight RAMCheck does not
count. Which explicit `--cache-ram` should the member pin: 8192, 4096 or 0?

## Method

See [PREREG.md](PREREG.md). The scripts are [run_window.sh](run_window.sh) (isolation, arms,
watchdog, restore) and [measure.py](measure.py) (arm argv, workload, closing 16-client check,
decision rule). The pure parts of `measure.py` are pinned by
`tests/unit/test_bench_code_cache_ram.py`.

## Results

One window, 2026-12-13 02:37-02:46, arms in the PREREG order, all on commit 9e3c7c9. The
window ran clean:

- eGPU link integrity PASS (0 bad bytes), with no compute app on the card after the blank;
- the iGPU sidecars restarted (MemAvailable 20847 MiB with them up);
- no contamination, Xid count 2 → 2 (delta 0), and no MemAvailable stop.

Raw rows are in `artifacts/results.jsonl` and the decision in `artifacts/decision.json`.

| `--cache-ram` | resumed TTFT p50 / p90 (s) | ratio vs 8192 | resumed `prompt_n` p50 | cold TTFT p50 (s) | RssAnon peak (MiB) | MemAvailable min (MiB) | swap delta (MiB) | 16 clients | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 8192 | 3.99 / 4.17 | 1.000 | 516 | 12.9 | 3467 | 17147 | -2 | PASS 200x16, 2 busy | qualifies |
| **4096** | 4.00 / 4.18 | 1.003 | 516 | 13.0 | 3348 | 17898 | -45 | PASS 200x16, 2 busy | **qualifies (smallest)** |
| 0 | 10.93 / 19.37 | 2.738 | 35355 | 12.7 | 1314 | 20135 | -7 | PASS 200x16, 2 busy | too slow |

Other per-arm values:

- all 12 turns returned 200 in every arm;
- each context was 35307-35469 tokens;
- the arm loaded in 57, 62 and 52 s (8192, 4096, 0);
- the VRAM peak was 20970, 20946 and 20948 MiB.

**Reading.**

- **With a cache (8192 or 4096), a resumed conversation re-prefills only its new question.**
  `prompt_n` 516 and `cache_n` about 34.9K: the prefix comes back from host RAM in about 4 s.
  The server log shows the mechanism. Under `-kvu`, the idle slot is cleared
  (`n_tokens = 0`) when the other conversation takes it, so the RAM cache is the only place
  the prefix survives.
- **At 0, every resume is a full re-prefill**, 35.4K tokens. The two slots prefill
  serially, so one turn of each pair waits about 11 s and the other about 19 s.
- **The cache costs anonymous RAM.** RssAnon is 1314 MiB without it. With it, 4
  conversations of about 35K tokens added about 2.0-2.1 GiB, roughly 0.5 GiB per 35K-token
  conversation (q8_0 K/V).

**Limits.**

- The workload did not reach either cap. Its 4 conversations used about 2.1 GiB, so this
  run shows that 4096 serves 4 resumable 35K conversations as well as 8192. It does not
  show behaviour at the cap.
- Production entries are larger. The 2026-12-13 journal showed 1208-2219 MiB per entry,
  roughly 80-150K tokens. At 4096, about 2-3 such conversations stay resumable before LRU
  eviction, against about 4-6 at 8192. An evicted conversation pays a full re-prefill on
  its next turn, as in arm 0.
- The trade accepted by the pre-registered rule is: about 4 GiB of anonymous RAM back on a
  host with about 28 GiB usable and swap in use, for fewer long conversations kept warm.
- The workload is synthetic, with short answers (`max_tokens` 32), one run per arm, and
  n = 8 resumed turns.

**Deviation from PREREG.** The `artifacts/journal_<N>.txt` extracts are almost empty. The
transient unit's llama-server lines are logged under the `llama-server` identifier and its
PID, not under the unit, so the script's `journalctl -u m8gu-arm-<N>` filter missed them.
The cache behaviour above was read with `journalctl --user _PID=<pid>`. The server's
default verbosity prints no per-entry `cache state` lines; `cache_n` in the response timings
is the evidence. No metric or decision input depended on these extracts.

## Apply

- The code preset (`presets/llm/swift-qwen4-35b-gsq-iq3xxs-xhigh-code.yaml`) sets
  `--cache-ram 4096` in `extra_args`, with a header comment citing this README.
- `tests/unit/test_preset_code_swift_xhigh.py::test_cache_ram_is_explicit_and_matches_decision`
  pins the value to the `Decision:` line above.
- The bench twin is unchanged.

## Epic QA

Epic gpumod-cfxs, run 2026-12-13 02:47-03:05 after the redeploy (code member live with
`--cache-ram 4096`). LAN clients and agents were stopped until QA8. Raw `--json-out` reports
stay outside the repo.

- **QA1 offline:**
  - unit suite: 5266 passed, 5 skipped;
  - `test_concurrency_check.py` plus `test_cli_llama_swap_check.py`: 43 passed;
  - mutation (a), `<=` → `<` in `_status_reasons`: 1 failed, 42 passed;
  - mutation (b), `--cache-ram` removed from the code preset: 1 failed, 14 passed;
  - both reverted, and `git diff --stat` showed only the intended files.
- **QA2 live ladder** (`:7140`):

  | Command | Result | Wall | Aggregate | Max busy slots |
  |---|---|---|---|---|
  | `--clients 1` | PASS 200x1 | 0.8 s | 83.0 tok/s | 1 |
  | `--clients 2` | PASS 200x2 | 1.3 s | 95.8 tok/s | 2 |
  | `--clients 16` | PASS 200x16 | 12.2 s | 83.7 tok/s | 2 |
  | `--clients 40 --max-tokens 32` | PASS 200x32 429x8 | 19.0 s | 53.8 tok/s | 2 |

  429s appear only on the 40-client run.
- **QA3 LAN path:** `--url http://<LAN address>:7140` → PASS 200x16, 12.9 s, 79.4 tok/s,
  with the note "is not this host; slot parallelism is not checked". It was run from the
  same host only; no second LAN machine was used.
- **QA4 refusal / no swap:** `--model qwen38-27b-pi-q4xl-mtp` → exit 2. Afterwards
  `/v1/models` showed pi `unloaded` and code `loaded`, with 0 pi-unit starts in the journal
  since the call.
- **QA5 host safety** during QA2-QA4: MemAvailable minimum 16250 MiB over 86 one-second
  samples (≥ 4096). 0 `Out of memory` lines since the window started, and Xid 2 → 2
  (delta 0).
- **QA6 watchdog:** `gpumod-slot-watchdog` ran 42 ticks since the window started. All
  finished with `Result=success` and `ExecMainStatus=0`, and `wedges.jsonl` stayed at 0
  records.
- **QA7 docs walk-through:** the three commands in `docs/getting-started/cli.md` §
  "llama-swap check-concurrency" were run verbatim:
  - the bare command: PASS 200x16, max_busy_slots=2;
  - `--clients 40 --max-tokens 32`: PASS 200x32 429x8;
  - `--json-out report.json`: PASS, report written (3035 bytes).

  The `--cache-ram` paragraphs state 4096, which matches the live member's cmdline
  (`--cache-ram 4096`).
  - Finding, filed as **gpumod-c5k1**: after the out-of-band
    `gpumod service restart` of the member, llama-swap reported it `unloaded` and
    check-concurrency refused with exit 2. One request through `:7140` re-adopted it in
    2.9 s with the same PID.
- **QA8 restore:** LAN apps and agents restarted by the operator. `:7145` `/health` 200 and
  `:7140` `/health` 200. The final `check-concurrency --clients 16` gave PASS 200x16,
  11.6 s, 88.3 tok/s, max_busy_slots=2.
