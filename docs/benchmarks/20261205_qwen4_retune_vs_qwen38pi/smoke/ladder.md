# Qwen4-35B-A3B retune: llama.cpp smoke ladder (gpumod-bqt2.1, C1)

The eGPU host ran this on 2026-12-06 with `~/bin/llama.cpp-v1.1.1` (`1.1.1-dev`, commit `1579b02`). The host was a single tenant: `gpumod mode switch blank`, 24080 MiB free on the 4090, the PCIe link left at Gen1, and private port 7199.
Every server got `GGML_CUDA_NO_PINNED=1` from `arm.sh`. Each probe waited 60 s after the previous stop. The run used a tmux `bench` session plus a separate `monitor` session.

- Raw rows: `probes.jsonl` and `effort.jsonl`. Driver: `ladder.sh` (phases A, A2, B, C, D, DN). Launcher: `arm.sh`. Probe: `probe.sh`, which calls `smoke.sh`, `needle.py` and `effort.py`.
- Server logs and per-request rung files stay outside `docs/`, because they carry absolute paths.
- Each rung changes **one** variable from the preceding rung. Three rungs change more than one, each pre-registered or forced: the MTP rows add the head *and* drop to ctx 131072, because 212992 does not fit with an MTP head (rung c); the UD-IQ4_NL rows swap shard 1 *and* add a `--ple` table, then climb ctx (rung e, as pre-registered); and `effort_off_nothink` pairs `reasoning_effort:off` with `enable_thinking:false`, because `off` alone fails template init (rung a). The baseline arm is the q545 thinking arm `ctx_212992_n0`: UD-IQ4_XS, ctx 212992, q8_0 K/V, `--parallel 1`, no MTP, `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`, Unsloth thinking sampler, no `--flash-attn`.
- Adoption rule: status ok, ≥ 1000 MiB VRAM free, and the needle found at depths 0.1, 0.5 and 0.9 at the arm's ctx.

## Adopted arms (rows with `"adopted":true` in `probes.jsonl`)

| Arm (`arm_id`) | Probe label | Change vs baseline | Ctx | Free MiB | Needles 0.1/0.5/0.9 | Decode t/s | 8K prefill t/s |
|---|---|---|---|---|---|---|---|
| S2 `qwen4-35b-a3b-iq4xs-t06` | `base_212992` | none: the q545 thinking arm, re-probed | 212992 | 1154 | ✅✅✅ | 106.9 | 5264 |
| S1 `qwen4-35b-a3b-iq4xs-low` | `effort_low_212992` | `--chat-template-kwargs '{"reasoning_effort":"low"}'` | 212992 | 1152 | ✅✅✅ | 107.2 | 5431 |
| S3 `qwen4-35b-a3b-iq4xs-e8` | `xs_q8_lazy_212992` | `--ple engram-Q8_0.gguf_file` (lazy) | 212992 | 1154 | ✅✅✅ | 107.4 | 5371 |
| S4 `qwen4-35b-a3b-iq4nl-e8` | `nl_q8_lazy_147456_needles` | UD-IQ4_NL shard 1 + `--ple engram-Q8_0.gguf_file` (lazy) | 147456 | 1176 | ✅✅✅ | 104.6 | 4892 |

- No llama.cpp arm was abandoned. All four meet E2 (ctx ≥ 131072, ≥ 1000 MiB free, needles found).
- **S4 uses the Q8_0 engram, so its id is `-e8`.** The pre-registered fallback to Q5_1 applies only if MemAvailable drops below 2 GiB. It never did: the lowest MemAvailable seen on the Q8_0 rows was 16606 MiB (IQ4_XS) and 17348 MiB (IQ4_NL).
- **The engram stays lazy (`--lazy-mode on`) for S1, S3 and S4.** See rung (d).
- The `adopted` flags were set by hand after the ladder finished. Every other field in those rows is the raw output of `probe.sh`. The `kwargs` fields of the four successful `effort.jsonl` rows were also backfilled by hand (marked `kwargs_note`); `effort.py` now records `--kwargs` itself.
- S2 matches q545 exactly: the same 22836 MiB at load and the same 1154 MiB free, and decode 106.9 t/s against 108.0 in q545.

## (a) Reasoning effort on llama.cpp → `effort.jsonl` (G2)

The effort level is set server-side with `--chat-template-kwargs`; one server start per level. Each level ran five prompts, the coding benchmark's L1–L5 prompts once each. Settings: QWEN4_THINKING sampler, `max_tokens` 32768.
Reasoning tokens come from `/tokenize` on `reasoning_content`, the same way the coding runner counts them. With temperature 1.0 and n = 1 per prompt, the per-level numbers are noisy. The gap between levels is not.

| Effort | Kwargs | HTTP | Reasoning tokens, mean | L1/L2/L3/L4/L5 | Completion tokens, mean | Wall s, mean |
|---|---|---|---|---|---|---|
| off | `{"reasoning_effort":"off"}` | **server does not start** | – | – | – | – |
| off | `{"enable_thinking":false,"reasoning_effort":"off"}` | 5/5 ok | 0.0 | 0/0/0/0/0 | 650.0 | 6.9 |
| **low** | `{"reasoning_effort":"low"}` | 5/5 ok | **193.8** | 5/420/82/123/339 | 922.2 | 9.4 |
| **high** | `{"reasoning_effort":"high"}` | 5/5 ok | **1375.6** | 481/612/121/2166/3498 | 2473.8 | 24.3 |
| xhigh | `{"reasoning_effort":"xhigh"}` | 5/5 ok | 2534.2 | 2119/2879/2313/2161/3199 | 4170.8 | 40.7 |

- **G2 passes.** Low uses 0.14× the reasoning tokens of high (the bar is < 0.8×), and both levels return HTTP 200. The kwarg works on llama.cpp, so S1 is kept.
- **`reasoning_effort: off` on its own is rejected at server start, not per request.** llama-server passes `enable_thinking=true` to the template. The Qwen4 template then raises `Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.` during chat-template init, and the server exits with "exiting due to model loading error". That run is probe row `effort_off` (status `load_fail`).
  The only "off" form the template accepts pairs it with `enable_thinking:false` (row `effort_off_nothink`). The low, high and xhigh kwargs never returned HTTP 400.
- Wall time follows the reasoning length. Low averages 9.4 s per prompt against 24.3 s for high, so low is the arm's only Tc lever (pushback 7).
- Effort does not change decode or prefill speed: shallow decode was 107.1–107.4 t/s at every level.

## (b) 262144 context

| Label | Change | Free MiB | Needles | 8K prefill | Prefill / decode at ~260K depth | Result |
|---|---|---|---|---|---|---|
| `ctx_262144` | ctx 262144, q8_0, default `-ub` 512 | **418** at load (23662 used); 328 during the smoke | not run | 5377 | – | `vram_floor`: the guard stopped it (< 500 MiB free for > 30 s) |
| `ctx_262144_ub256` | + `-ub 256` | **606** | ✅✅✅ | 4301 (−20%) | ~2790 / 50.0 | fits and finds the needles, but is below the 1000 MiB floor |

- As pre-registered, 262144 at q8_0 does not fit. `-ub 256` frees ~190 MiB and costs 20% of prefill (27% at depth), but it still leaves only 606 MiB free, so it cannot be adopted.
- The guard's trip is recorded as the row status `guard:vram_free_lt_500_30s(328)`. That row's `vram_peak_mb` and `vram_free_mb` were read after the guard had stopped the server, so they do not describe the run. Its free VRAM at load is 24080 − 23662 = 418 MiB.
- **`-ctv q4_0` was not run.** A 4-bit V cache is out of scope without operator consent, so the 256K-at-4-bit-V question stays open.
- On llama.cpp IQ4_XS, the measured answer to the 256K ask is: it does not fit with 1000 MiB of headroom at an 8-bit cache.

## (c) MTP n=1 vs n=2 (embedded head, q8_0 MTP KV)

| Label | Ctx | n-max | Free MiB | Decode t/s | 8K prefill t/s | Accept |
|---|---|---|---|---|---|---|
| `mtp_131072_n1` | 131072 | 1 | 1130 | **113.0** | 4563 | 0.71 |
| `mtp_131072_n2` | 131072 | 2 | 1128 | 103.5 | 4578 | 0.53 |
| (no MTP, any ctx in this ladder) | – | 0 | – | 106.9–107.5 | 5264–5448 | – |

- These match q545. n=1 decodes ~5.5% faster than no MTP and prefills ~15% slower. n=2 decodes more slowly than no MTP. The recipe's n=2 is not the best setting on this card.
- 131072 is the largest 16K step that fits with MTP. The next step was not run: by arithmetic, 147456 would leave about 1130 − 16.384 × 16.8 ≈ 855 MiB, below the floor. The 16.8 MiB per 1000 tokens (826 MiB / 49152 tokens) is measured here, from the 23662 − 22836 MiB load difference between 262144 and 212992; q545's figure was 13.3.
- MTP cannot change accuracy (pushback 6), so it is not a screen arm.

## (d) Engram lazy on vs off (RSS, ΔMemAvailable, majflt, decode)

MemAvailable is read before start, after load, after the 8K smoke, and after the three ~211K-token needles. A 5 s sampler records the minimum. The RSS figures are the server PID's VmRSS. "Peak Δ" is MemAvailable before start minus the minimum seen.

| Label | Engram | Lazy | RSS MiB load / 8K / ~211K | MemAvail before → loaded | Δ after 8K | Peak Δ (~211K) | Server majflt | Decode | 8K prefill |
|---|---|---|---|---|---|---|---|---|---|
| `base_212992` | shard 2 (IQ4_NL table) | on | 592 / 1300 / 7926 | 20978 → 21970 | 429 | 7425 | 1937 | 106.9 | 5264 |
| `lazy_off_212992` | shard 2 | **off** | 5009 / 6185 / 13231 | 21957 → 22706 | 57 | 7360 | 15693 | 104.6 | 5227 |
| `xs_q5_lazy_212992` | `--ple` Q5_1 | on | 785 / 1479 / 7290 | 22396 → 21945 | 1045 | 7164 | 7159 | 107.5 | 5338 |
| `xs_q5_off_212992` | `--ple` Q5_1 | **off** | 5818 / 7042 / 11729 | 22134 → 22775 | 260 | 5905 | 19701 | 104.8 | 5096 |

- **Lazy off buys no RAM protection.** With `--load-mode mmap`, the "resident" engram is still file-backed page cache. MemAvailable counts that as reclaimable, which is why it *rose* after a lazy-off load. Under pressure the kernel drops those pages and the engram becomes lazy again (pushback 5a, now measured).
  Lazy off costs ~2.2–2.5% decode and up to 4.5% prefill (Q5_1). Lazy on is therefore kept.
- **Most of the ~211K-prompt MemAvailable drop is llama-server's host prompt cache, not engram paging.** The server logs show each saved ~212K prompt at `total state size = 2821.874 MiB`, with `cache state: 4 prompts, 6321.0 MiB (limits: 8192.000 MiB …)` after the three needles. The figures are identical in every row above.
  That cache is anonymous memory capped by `--cache-ram` (default 8192 MiB). It explains the 5.5–7.4 GB peak drops, and q545's "−5 to −6 GB, engram paging" note should be read the same way. Filed as `gpumod-m8gu`.
- Caveat: `needle.py` filler repeats one sentence, so the needles touch very few distinct engram rows. These probes therefore do not stress engram paging, and they cannot rank the Q8_0 and Q5_1 tables on RAM. Real coding prompts touch more rows.
- `rss_max_mib` in the rows (17–21 GB) is the sampler maximum. It is reached during load, while the GPU-resident shard 1 is read through the mmap before upload, so it is not a steady-state RSS. The table uses the post-load, post-8K and post-needle readings.
- System-wide `pgmajfault` deltas (`majflt_delta`) are noisy, because unrelated processes contribute to them. The table uses the server's own majflt (`proc_majflt_delta`).

## (e) `--ple` engram tables, then the UD-IQ4_NL ctx climb

**`--ple` is honoured.** Every `--ple` row logged both lines and mapped the requested table: `CPU_Mapped` was 20752.42 MiB for Q8_0, 14648.77 MiB for Q5_1, and 10986.57 MiB for the shard-2 baseline.
UD-IQ4_NL load, Q8_0 table (`nl_q8_lazy_147456_needles`):

```text
llama_model_loader: skipping GGUF split ~/bin/models/Qwen4-35B-A3B/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf, per-layer embedding table given separately
llama_model_loader: appended extra GGUF shard ~/bin/models/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file (declared split numbering ignored)
load_tensors: offloaded 42/42 layers to GPU
```

UD-IQ4_XS, Q8_0 table (`xs_q8_lazy_212992`) and Q5_1 table (`xs_q5_lazy_212992`):

```text
llama_model_loader: skipping GGUF split ~/bin/models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf, per-layer embedding table given separately
llama_model_loader: appended extra GGUF shard ~/bin/models/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file (declared split numbering ignored)
llama_model_loader: skipping GGUF split ~/bin/models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf, per-layer embedding table given separately
llama_model_loader: appended extra GGUF shard ~/bin/models/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file (declared split numbering ignored)
```

### `--ple` on UD-IQ4_XS (ctx 212992)

| Label | Table | Lazy | Load MiB | Free MiB | Needles | Decode | 8K prefill | MemAvail min |
|---|---|---|---|---|---|---|---|---|
| `base_212992` | shard 2 (IQ4_NL table) | on | 22836 | 1154 | ✅✅✅ | 106.9 | 5264 | 13553 |
| `xs_q8_lazy_212992` | Q8_0 | on | 22836 | 1154 | ✅✅✅ | 107.4 | 5371 | 16606 |
| `xs_q5_lazy_212992` | Q5_1 | on | 22836 | 1154 | ✅✅✅ | 107.5 | 5338 | 15232 |
| `xs_q5_off_212992` | Q5_1 | off | 22836 | 1154 | ✅✅✅ | 104.8 | 5096 | 16229 |

The engram table costs **zero VRAM**, with an identical load and free at every table, and no speed. Q8_0 is picked for S3 and S4 on quality grounds (RMSE 0.0053 against 0.0377 for Q5_1). Nothing in this ladder favoured Q5_1.

### UD-IQ4_NL + Q8_0 (lazy) ctx climb, smoke only

| Label | Ctx | Load MiB | Free MiB | Decode | 8K prefill | Result |
|---|---|---|---|---|---|---|
| `nl_q8_lazy_131072` | 131072 | 22540 | 1450 | 104.0 | 5247 | fits |
| `nl_q8_lazy_147456` | 147456 | 22814 | **1176** | 104.7 | 5345 | **largest that fits** |
| `nl_q8_lazy_163840` | 163840 | 23090 | 900 | 104.5 | 5167 | below the 1000 MiB floor |
| `nl_q8_lazy_147456_needles` | 147456 | 22814 | 1176 | 104.6 | 4892 | ✅✅✅ (~145K prompt: 4377–4429 prefill, 62.5–62.9 decode) → **S4 adopted** |

- The adopted ctx of 147456 is exactly the predicted fit (pushback 3).
- IQ4_NL decodes ~2.5% more slowly than IQ4_XS (104–105 against 107 t/s).
- The IQ4_NL GPU weights take ~1 GB more than IQ4_XS: 22814 MiB at load at 147456, close to the 22836 MiB IQ4_XS needs at 212992.

## RAM sizing for C3 (pushback 5, against the gpumod-8dk2 corrected size)

Corrected RAMCheck size = shard 1 + the file llama.cpp actually maps: shard 2 for S1/S2, or the `--ple` table for S3/S4. Rule: factor = max(0.6, ceil₀.₀₅((peak ΔMemAvailable + 1024) / size)).

| Arm | Corrected size MiB | Measured peak Δ MiB (row) | (Δ+1024)/size → ceil₀.₀₅ | Rule factor | Required MiB at the rule factor | Idle MemAvailable before each probe |
|---|---|---|---|---|---|---|
| S1 | 19566 + 10987 ≈ 30552 | 8698 (`effort_low_212992`; 5 effort prompts + 3 needles, prompt cache 7342 MiB) | 0.318 → 0.35 | 0.6 | 19355 | 20978–22574 |
| S2 | 30552 | 7425 (`base_212992`) | 0.276 → 0.30 | 0.6 (existing preset) | 19355 | same |
| S3 | 19566 + 20752 = **40318** | 5504 (`xs_q8_lazy_212992`) | 0.162 → 0.20 | 0.6 | **25214** | same |
| S4 | 20582 + 20752 = **41334** | 5226 (`nl_q8_lazy_147456_needles`) | 0.151 → 0.20 | 0.6 | **25824** | same |

- **Flag for C3 and the lead: at the rule's 0.6 floor, RAMCheck would refuse to start S3 and S4.** They would need 25214 and 25824 MiB, against 20978–22574 MiB of idle MemAvailable measured on this blank host.
  The measured ΔMemAvailable supports far less (0.20). For a ~21.5 GB idle host, the largest factor that still starts them is ≈ 0.50 (S3) and ≈ 0.49 (S4).
  A worst case that fills the whole 8192 MiB prompt cache, plus the 1024 MiB floor and ~1 GB of 8K working set, comes to ≈ 0.25 of either size. Choosing a value in that window, and deviating from the 0.6 floor, is C3's call. This ladder does not make it.
- The measured Δ is mostly the prompt cache (rung d) and does not stress engram paging. A factor near the 0.20 measured minimum is therefore not a safe floor.

## Other observations

- Every `status: ok` row reported `offloaded 42/42 layers to GPU` and `oom_lines: 0`. The guard tripped only once: the expected 262144/q8_0 VRAM floor. No `Out of memory` or Xid kernel line appeared during the ladder, and MemAvailable never went below 12807 MiB.
- Shallow decode is the same at every ctx setting (106.9–107.5 t/s on IQ4_XS). Decode at depth falls with the prompt actually loaded: ~62.7 t/s at ~145K, ~54 t/s at ~211K, 50 t/s at ~260K. The ctx setting itself costs only VRAM.
