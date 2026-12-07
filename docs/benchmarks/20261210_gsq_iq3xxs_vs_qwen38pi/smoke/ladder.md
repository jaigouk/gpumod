# GSQ-RCO IQ3_XXS smoke ladder — 2026-12-07 (gpumod-95i6)

Host: RTX 4090 24564 MiB (idle free 24049), 28.7 GiB RAM, swap 8 GiB. llama.cpp build:
`~/bin/llama.cpp-v1.1.1` (satisfies the card's PR #33626 requirement — the model loads,
generates, and the `--ple` n-gram path works; the only failure mode seen was a
compute-buffer OOM at MTP + 458752, i.e. a fit problem, not a missing feature).
Stage-0 hashes: `hashes.md`, both files OK vs pinned revision `59927ab1`.

Probe rows: `probes.jsonl` (schema per bqt2). Raw logs: `.notes/2026-12-10/gsq-raw/logs/`
(outside docs/, absolute paths). Driver: `ladder.sh` (`0|A|B|C|D1|D2`), launcher `arm.sh`
(`gsq`), retargeted verbatim from `docs/benchmarks/20261205_qwen4_retune_vs_qwen38pi/smoke/`.

## Rungs

| rung | label | ctx | nmax | result |
|---|---|---|---|---|
| 0 | r0_load | 262144 | 0 | ok. Load log: `appended extra GGUF shard .../ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf (declared split numbering ignored)`, `offloaded 42/42 layers to GPU`, `CPU_Mapped model buffer size = 970.00 MiB` (token embd) + 20752.42 MiB (n-gram, lazy). 0 OOM lines. 18411 MiB VRAM used, 5670 free. |
| (a) | effort_low / effort_high / effort_xhigh | 262144 | 0 | effort.py rows in `effort.jsonl`: low 386.0, high 1550.6, xhigh 1389.6 mean reasoning tokens (all HTTP 200). **low = 0.249×high < 0.8×** (G2). Working spelling: `--chat-template-kwargs '{"reasoning_effort":"low"}'` (per-level HTTP 200, tokenize-backed reasoning counts). xhigh was added as a card-fidelity row (card numbers are all at xhigh); on this probe set xhigh ≈ high (1389.6 vs 1550.6, n=5). A1 stays at the template default high per pre-registration. |
| (b) | ctx climb | 262144→589824 | 0 | 262144 ok 5670 free; 327680 ok 4506; 393216 ok 3406; 458752 ok 2304; **524288 ok 1204 free** (needles found 0.1/0.5/0.9); 589824 `guard:vram_free_lt_500_30s(104)` during load — ceiling. KV at 524288: 5440 + 1360 = 6800 MiB → 13.3 MiB/1K (re-confirms `kv_cache_per_1k: 13`). |
| (c) | MTP | 458752 (pre-registered), then 393216, then 458752+ub256 | 1–3 | 458752 n1/n2/n3: `load_fail` — `cudaMalloc failed: out of memory` (1803.94 MiB pp compute buffer), `failed to create MTP context`. 393216 n1: ok, free 768, decode 116.8 vs 109.1 no-MTP (+7.1%), accept 0.738, prefill 4063 (≥ 0.8×4520); n2/n3: free 766, decode 101.6/102.4, accept 0.515/0.377. 458752 n1 + `--ubatch-size 256`: guard trip at 204 free (smoke ran: decode 117.1, accept 0.738). **Adoption verdict: REJECTED** — pre-registered criteria are vram_free ≥ 1000 AND decode ≥ +5% AND prefill ≥ 0.8×; every ctx where MTP loads leaves < 1000 MiB free (768 at 393216, 204 at 458752). Both presets omit the MTP flags; the challenger runs MTP-less at 524288 while pi runs MTP n2 (pre-registered comparison unchanged). |
| (d) | adopted rows + RAM | 524288 | 0 | `adopt_524288` (A1, `qwen4-35b-gsq-iq3xxs`) and `adopt_low_524288` (A2, `qwen4-35b-gsq-iq3xxs-low`, EFFORT=low): status ok, 1204 MiB free, needles found 0.1/0.5/0.9, decode 109.3/109.0 tps, 8K prefill 4594/4533 tps. RAM: MemAvailable min 11772 (A1) / 12896 (A2) — never below 2048 (G4 floor); rss_max 15130 MiB; 8K RSS 2205/2183; majflt deltas recorded. |

Exactly one `adopted: true` row per arm id (the two 524288 rows); no screen data exists yet,
so no abandon-after-screen ambiguity. Both GSQ arms run effort low vs high difference only
via `--chat-template-kwargs`; no other arm/flag drift.

## mmap_overhead_factor derivation (rung d, e8 rule)

Denominator from real stat sizes (ram_check formula, `size_bytes // 1048576`):
shard 1 15537914144 B → 14825 MiB; ngram Q8_0 21760487616 B → 20756 MiB; total **35570 MiB**.

Factor = ceil_0.05((8192 prompt-cache cap + 8K RSS 2205 + 1024 floor) / 35570)
       = ceil_0.05(0.3207) = **0.35** → 0.35 × 35570 + 1024 = **13473 MiB required**
against 20978–22574 MiB measured idle MemAvailable (e8 headers, 2026-12-06) → starts.
Cross-check vs measured: peak ΔMemAvailable at the adopted ctx = 8968 MiB (A1, 0.252 of the
denominator) and 7897 MiB (A2, 0.222) — 0.35 covers both with margin (G5 test asserts this).

## Deviations / notes

- Rung (a) gained an `effort_xhigh` row (card fidelity; see rung table) — not a rule edit.
- Rung (c) was pre-registered at adopted_ctx − 65536 = 458752; after the OOM there, the
  same rung was measured at 393216 (fits, below the 1000 MiB floor) and at 458752 with
  `--ubatch-size 256` (still below). Verdict unchanged: MTP rejected on this host.
- The ctx climb stops at 589824 on the guard trip; 524288 is the adopted ctx (1204 MiB
  free ≥ the 1000 MiB floor), 458752+MTP does not fit — freed VRAM went to context, not MTP.
- No shard-2 symlink created; `--ple` is PLE-only (gpumod-8dk2), verified by the rung-0 log.
