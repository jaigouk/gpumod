# Qwen4-35B-A3B UD-IQ4_XS smoke ladder (gpumod-q545.2, epic step 4)

eGPU host, 2026-12-04, `$HOME/bin/llama.cpp-v1.1.1` (1579b02), single tenant, port 7199.
Raw rows: `probes.jsonl`; server logs: `logs/<label>.log`.

## Pass 1: recipe as published (f16 K/V) at 163840 does not fit

| Rung | Change | Result | Evidence |
|---|---|---|---|
| R0 | recipe + `--ctx-size 163840 --n-gpu-layers 999 --jinja` | OOM | weights 18656 MiB on GPU; KV f16 3200 MiB + indexer KV 800 MiB; pp compute buffer (787 MiB, 4 auto slots) fails. llama.cpp projected 23695 vs 23685 MiB free |
| R1 | + `--spec-type draft-mtp --spec-draft-n-max 2` | OOM | MTP head adds 566 MiB of weights (19222 MiB); projected 25307 MiB |
| R2 | + `--parallel 1` | OOM (abort) | compute buffer drops to 360 MiB, but the MTP context allocation hits OOM; projected 24405 MiB |
| R3 | n-max 1 / 3 | OOM (abort) | same as R2 |

Facts from the logs:

- `offloaded 42/42 layers to GPU`. The engram is on the CPU as planned (CPU_Mapped 10987 MiB + 333 MiB).
- Only 10 layers carry a KV cache (hybrid architecture). Main KV f16 = 3200 MiB and the
  indexer K cache = 800 MiB at 163840, so about 24.4 MiB per 1K tokens at f16.
- 24080 MiB idle free (nvidia-smi); llama.cpp sees 23685 MiB.

Next (per the epic's fallback order): K1 = q8_0 K/V (saves ~1600 MiB), then K3 q8_0 MTP KV,
then a ctx climb above 163840 while ≥ 1000 MiB free and needles pass.

## Pass 2: q8_0 K/V at 163840 fits; MTP costs more than it gives

| Label | n-max | Decode t/s | 8K prefill t/s | MTP accept | Peak MiB | Free MiB |
|---|---|---|---|---|---|---|
| k1_c160k_n0_p1 | 0 (no MTP) | 107.9 | 5279 | – | 22104 | 1978 |
| k1_c160k_n1_p1 | 1 | **115.0** | 4552 | 0.73 | 23526 | 556 |
| k1_c160k_n2_p1 | 2 (recipe default) | 103.3 | 4636 | 0.53 | 23532 | 550 |
| k1_c160k_n3_p1 | 3 | 97.6 | 4514 | 0.35 | 23530 | 552 |

- q8_0 K/V: main KV 1700 MiB + indexer 425 MiB at 163840, so about 13.3 MiB per 1K tokens.
- MTP costs about 1.4 GB of VRAM: 566 MiB of weights, a 400 MiB f16 KV (320 + 80) and buffers.
  Every MTP rung leaves under 1000 MiB free, so all of them fail the adoption rule at 163840.
- MTP is a small decode gain (n=1: +6.6%) and a prefill loss (−14%). n ≥ 2 is slower than no MTP.
  The recipe's n=2 is not the best setting on this GPU (its acceptance is 0.53 here, against the ~0.68 the doc quotes).

## Pass 3: context climb (q8_0 K/V, --parallel 1)

| Label | MTP | Ctx | Free MiB | Shallow decode | Needles 0.1/0.5/0.9 | Decode at depth | Prefill at depth | MemAvailable after |
|---|---|---|---|---|---|---|---|---|
| ctx_196608_n0 | off | 196608 | **1428** ✅ | 107.7 | ✅✅✅ | 56.6–57.8 (~194K prompt) | ~3920 | 17361 |
| ctx_229376_n0 | off | 229376 | 878 ❌ | 107.8 | ✅✅✅ | 50.5–51.3 (~227K prompt) | ~3675 | 17045 |
| mtp_c128k_n1_kvd8 | n=1, q8_0 MTP KV | 131072 | 1126 ✅ | 109.4 (accept 0.71) | ✅✅✅ | 77.7–81.4 (~129K prompt) | ~3367 | 16161 |

- Shallow decode does not depend on the context setting (107.9 / 107.7 / 107.8). A bigger context
  costs only VRAM until a request actually fills it.
- Decode slows with the prompt actually in context (attention over ~194K tokens: ~57 t/s). This is
  how the model behaves with a long prompt, not a cost of the setting. The hs69.30 rule (deep decode ≥ 95% of shallow) was written for a dense model at
  163840. No long Qwen4 context can meet it, so it is reported here but does not decide.
- With q8_0 MTP KV, MTP n=1 gains only +1.5% shallow decode over no MTP. It costs 14% of
  prefill and 65K tokens of context.
- The engram is paged in from disk on long prompts: MemAvailable drops 5–6 GB (majflt up to 237K).
  This is relevant to gpumod-ixs1 (RAMCheck does not budget shards 2..N).

## Pass 4: MTP at the same depth, the 212992 midpoint, the non-thinking arm, the pi twin

| Label | MTP | Ctx | Free MiB | Shallow decode | Needles | Decode at depth | Prefill at depth | Needle wall time |
|---|---|---|---|---|---|---|---|---|
| c128k_n0 | off | 131072 | 2528 | 107.7 | ✅✅✅ | 67.5–67.7 (~129K) | ~4590 | 43.7–47.5 s |
| mtp_c128k_n1_kvd8 | n=1 | 131072 | 1126 | 109.4 | ✅✅✅ | 77.7–81.4 (~129K) | ~3367 | 51.6–56.2 s |
| **ctx_212992_n0** | off | **212992** | **1154** ✅ | 108.0 | ✅✅✅ | 53.1–55.4 (~211K) | ~3790 | 64.8–82.2 s |
| adopt_nothink | off | 212992 | 1154 | 101.4 | – | – | 5252 (8K) | – |

At the same ~129K depth, MTP decodes 18% faster but prefills 27% slower. A full 1024-token
answer takes about 8 s **longer** with MTP (51.6–56.2 s against 43.7–47.5 s). The prompt is
longer than the answer, so the wall-clock time favours no MTP.

**Pi twin on the new build (build delta):** `pi_twin_v111` = 62.2 t/s decode, 1838 t/s 8K prefill,
accept 0.74, peak 23024 MiB, 66/66 + 66/66 layers offloaded. hs69 on v1.1.0 measured 62.1 t/s,
1825 t/s and a 23022 MiB peak. The build makes no difference within noise, so pi results from v1.1.0 compare directly
with Qwen4 results from v1.1.1.

## Adopted arm settings

| Arm | Ctx | K/V | MTP | --parallel | Peak MiB | Free MiB | Decode | 8K prefill | kv_cache_per_1k |
|---|---|---|---|---|---|---|---|---|---|
| qwen4 thinking | 212992 | q8_0 / q8_0 | off | 1 | 22928 | 1154 | 108.0 | 5429 | 13 |
| qwen4 non-thinking | 212992 | q8_0 / q8_0 | off | 1 | 22928 | 1154 | 101.4 | 5252 | 13 |
| pi twin (v1.1.1) | 163840 | q4_0 / q4_0, q8_0 MTP KV | n=2 | 1 | 23024 | 1058 | 62.2 | 1838 | 20 |

Why no MTP: it never meets the 1000 MiB headroom at ≥ 163840. Where it does fit (131072), it
gains 1.5% shallow decode, loses 14–27% prefill and gives longer wall time at depth, at the cost of 82K tokens of
context. Qwen4 without MTP is still 1.74× pi's decode and 2.9× pi's prefill.

Why 212992: 229376 leaves 878 MiB free (fails the floor); 212992 leaves 1154 MiB with every needle
found. Shallow decode is the same at every context setting (107.7–108.0), so the extra context
costs nothing on short requests. Decode at depth falls with the prompt that is actually loaded (~67 t/s
at 129K, ~54 t/s at 211K). That comes from the model and is reported here; it does not decide anything.

## Response check (`respcheck.sh`, ctx 212992, q8_0 K/V)

The thinking state is read from the responses, not the flags (`respcheck.jsonl`):

| Arm | finish | reasoning_content chars | `<think>` in content | content chars |
|---|---|---|---|---|
| qwen4 (thinking) | stop | 443 | no | 1672 |
| qwen4-nothink (`--reasoning off`) | stop | 0 | no | 1396 |

Thinking is split out into `reasoning_content` on the thinking arm and absent on the non-thinking arm.
Both arms return a fenced Python answer.
