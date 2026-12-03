# gpumod-hs69.8: arm smoke, drafter keep/drop, max-context ladder (2026-12-03)

These runs used the eGPU host (RTX 4090 24 GB, PCIe Gen1) and llama.cpp v1.1.0 for every
arm. Every probe ran on the private port 7199 from a clean `mode blank` GPU, one variable at
a time.

**Tools:**
- [`arm.sh`](arm.sh): the launcher. It mirrors the presets' common block.
- [`probe.sh`](probe.sh): start, smoke, needle, stop.
- [`needle.py`](needle.py): the needle check, sized with `/tokenize` to `ctx − 2048` prompt
  tokens.
- [`respcheck.sh`](respcheck.sh) and [`respcheck2.sh`](respcheck2.sh): the response checks.

**Data:**
- one summary line per probe in [`probes.jsonl`](probes.jsonl);
- per-request speed rows in `rung_<label>.jsonl`;
- key log lines in `logs/<label>.txt` (home path and host name scrubbed).

Speed numbers come from `smoke.sh`: 512-token decode, temp 0, a ChatML-formatted raw
`/completion`, and REPS=2. They are speed-only checks, not the benchmark.

## Headline: the shared 98304 context holds for every arm

The Inkling family (Inkling Q4_K_XL, Inkling NVFP4, Caveling NVFP4) did **not** fit at 98304
with the default `-ub 512`.

- **Cause:** `inkling2_loop`'s prompt-processing compute buffer grows with ctx × ubatch.
  - 9717 MiB at ub 512 (OOM)
  - 4858 MiB at ub 256 (still 374 MiB short)
  - 2429 MiB at ub 128
- **Fix:** the three Inkling-family presets now add **`-ub 128`**.
- **Cost:** about 15% slower 8K prefill (Caveling 1281 vs 1513 t/s). Decode is unchanged.
- **The Qwen arms keep the default ub.** Their compute buffer is 580 MiB.

## Per-arm smoke at 98304 (q8_0 KV, flash-attn on, full offload)

| Arm | Decode t/s | 8K prefill t/s | Drafter accept | VRAM peak | Needle @ ~96K | Load-log checks |
|---|---|---|---|---|---|---|
| qwen36-27b-mtp-q4-b96k (MTP n2) | 73.5 | 2019 | 0.74 | 21530 MiB | found | FA on, q8_0 V, 66/66 |
| qwen38-27b-pi-q4xl-mtp (MTP n2) | 62.9 | 1811 | 0.75 | 22412 MiB | found | FA on, q8_0 V, 66/66 + draft 66/66, LoRA 512 tensors (304 MiB) |
| inkling2-mini-q4xl-dspark (n2, ub 128) | 74.3 | 1249 | 0.56 | 22390 MiB | found | FA on, q8_0 V, 49/49 + draft 4/4 |
| inkling2-mini-nvfp4-dspark (n2, ub 128) | 75.9 | 1212 | 0.60 | 22396 MiB | found | FA on, q8_0 V, 49/49 + draft 4/4 |
| caveling2-mini-nvfp4-dspark (n5, ub 128) | 91.2 | 1241 | 0.56 | 22876 MiB | found | FA on, q8_0 V, 49/49 + draft 4/4 |

The needle test reaches 96K prompt tokens at 430–440 t/s on the Inkling family and about
1135–1210 t/s on the Qwen arms.

**Measured KV, from the load log:**
- **Qwen3.6 / Qwen3.8:** 3264 MiB over 16 attention layers, plus 384 MiB of MTP KV,
  ≈ 37 MiB per 1K tokens.
- **Inkling family:** 1632 MiB over **8** non-SWA layers, plus SWA 106 MiB (1280 cells,
  40 layers) and drafter KV 384 MiB, ≈ 21 MiB per 1K tokens.
- **This settles the loop question.** The 4 global layers become 8: global layers 11 and
  17 sit inside the looped range 6–18, and each extra pass keeps its own KV.

## Responses (thinking from the responses, not the flags)

- **qwen36 twin:** `reasoning_content` is non-empty (4427 chars before `max_tokens`).
  Thinking is on.
- **pi arm:** no `reasoning_content` and no `<think>` in the content. Thinking is off.
- **pi vs base Qwen3.8 at temp 0:**
  - A trivial Fibonacci prompt gives byte-identical output.
  - An agentic shell-fix prompt differs in 88 lines.
  - A 200-word explanation differs in 2 lines.
  - The LoRA is applied (`0 loras -> 1 loras`); its effect depends on the prompt.
- **Inkling / Caveling:** sane output (17×23 = 391) and the needle comes back at 96K. The
  build and layout are right.
- **Reasoning-effort kwarg:**
  - All three Inkling-family GGUFs carry the same chat template (sha256 prefix
    `53a9035f3255`), so all three arms run at the same effort.
  - The kwarg is `reasoning_effort`. Allowed values are `none` 0.0, `minimal` 0.1,
    `low` 0.2, `medium` 0.7, `high` 0.9, `xhigh`/`max` 0.99, or a number in [0, 0.99].
  - **When unset, the default is 0.9 (`high`).** The template emits it as a system line,
    "Thinking effort level: …".

## Drafter keep/drop

**pi arm, MTP on vs off:**
- 62.9 vs 37.5 t/s decode (**×1.68**), acceptance 0.75. The bar was accept ≥ 0.50 and
  ≥ ×1.15, so **MTP is kept**.
- Acceptance matches the base model's 67–78%.
- The LoRA costs about 12% decode against the base preset (71.2 t/s, with mmproj and
  65536 ctx).

**dspark `--spec-draft-n-max` A/B, ub 128, 98304:**

| Arm | none | n2 | n5 | Chosen |
|---|---|---|---|---|
| Inkling Q4_K_XL | 66.2 | **74.3** (0.56) | 69.2 (0.36) | n2 |
| Inkling NVFP4 | 65.5 | **75.9** (0.60) | 70.2 (0.38) | n2 |
| Caveling NVFP4 | 61.6 | 86.8 (0.82) | **91.2** (0.56) | n5 |

The Unsloth README reports n5 as fastest and n2 as possibly slower than no drafter. On this
host, n2 beats both for Inkling, and every drafter setting beats no drafter.

Caveling's n5 lead (+5%) is marginal: REPS=2 at temp 0, while the bench samples at temp 1.0,
where acceptance drops. Treat it as a tuning choice, not a finding.

## Max context per arm (q8_0 KV; fits = loads + ≥ 600 MiB free + needle at ctx − 2048)

| Arm | 98304 | 114688 | 131072 | 147456 | Fits 256K? | Max fitting (tested) |
|---|---|---|---|---|---|---|
| qwen36-27b-mtp-q4-b96k | ✅ 3034 free | — | ✅ 1650 free | ✅ 946 free | no¹ | ≥ 147456 |
| qwen38-27b-pi-q4xl-mtp | ✅ 2152 free | ✅ 1506 free | — | — | no¹ | ≥ 114688 |
| inkling2-mini-q4xl-dspark (ub 128) | ✅ 2174 free | — | — | — | no² | ≥ 98304 |
| inkling2-mini-nvfp4-dspark (ub 128) | ✅ 2168 free | — | — | — | no² | ≥ 98304 |
| caveling2-mini-nvfp4-dspark (ub 128) | ✅ 1688 free | ✅ 966 free | ❌ OOM | — | no² | 114688 |

"Free" is 24564 MiB minus the VRAM peak after the needle request. A dash means not tested.

1. Qwen KV grows about 37 MiB per 1K tokens. 262144 tokens would need about 9.7 GB of KV on
   top of about 17.4 GB of weights.
2. The Inkling-family compute buffer alone grows about 25 MiB per 1K tokens at ub 128.
   Caveling already OOMs at 131072.

The ticket's ladder (start at 262144, walk down to 98304) assumed every arm fits at 98304.
For the Inkling family, the binding limit is the compute buffer, not the KV: KV is only about
21 MiB per 1K tokens, well under the ≤ 50 MiB/1k estimate. Because of that, the ladder was
walked upwards from the shared 98304.

## Written back to the presets (TDD, tests/unit/test_preset_bench_qwen38pi_inkling_caveling.py)

| Preset | vram_mb (measured peak + 300, rounded up) | kv_cache_per_1k | Flag changes |
|---|---|---|---|
| qwen36-27b-mtp-q4-b96k | 21900 | 37 | — |
| qwen38-27b-pi-q4xl-mtp | 22800 | 37 | MTP kept |
| inkling2-mini-q4xl-dspark | 22700 | 21 | `-ub 128` |
| inkling2-mini-nvfp4-dspark | 22700 | 21 | `-ub 128` |
| caveling2-mini-nvfp4-dspark | 23200 | 21 | `-ub 128`, `--spec-draft-n-max 5` |

The preset headers previously quoted the official recipe as n-max 2. The Unsloth
Mainline_Support README actually says `-c 32768` and `--spec-draft-n-max 5`, so the headers
now say that.

## For the bench README (gpumod-hs69.5)

- **Prefill comparability:** the Inkling family runs `-ub 128` and the Qwen arms run the
  default 512. Prefill numbers mix the two. State this, or rerun the Qwen arms at ub 128 if
  prefill is compared head-to-head.
- **Drafter settings:** n-max is tuned per arm (n2 / n2 / n5). The Qwen arms use their
  built-in or separate MTP at n2.
- **Reasoning effort:** Inkling-family arms run at the template default `reasoning_effort`
  0.9 unless the runner passes a value.
