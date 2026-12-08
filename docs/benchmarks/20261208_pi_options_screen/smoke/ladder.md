# pi options smoke ladder — 2026-12-08 (gpumod-ru5q)

Host: RTX 4090 24564 MiB (idle free 24080), llama.cpp build `~/bin/llama.cpp-v1.1.1`.
Stage-0 hashes: `hashes.md`, 5 files OK vs pinned revisions (unsloth/Qwen3.8-27B-GGUF
@ `4af51b35`, harness-hub/Qwen3.8-27B-pi-adapted-GGUF @ `8d558df5`).

Incumbent block (pi / pi_sampler08 / pi_xhigh): UD-Q4_K_XL base + pi LoRA F16 + MTP n2,
ctx 163840, q4_0 K/V + q8_0 MTP KV — byte-equal to the prod preset
`qwen38-27b-pi-q4xl-mtp(-nb).yaml`. Probe rows: `probes.jsonl`. Raw logs:
`.notes/2026-12-08/pi-options-raw/logs/`. Driver: `ladder.sh` (`0|X|A|B|C|S1|S2`),
launcher `arm.sh`, retargeted from the gpumod-95i6 GSQ smoke.

## Rungs

| rung | label | arm | ctx / flags | result |
|---|---|---|---|---|
| 0 | r0_load (first attempt) | pi | 163840 | `load_fail` — probe-side script bug (`--flash-attn` needs a value on v1.1.1); fixed, not a model result. Row kept for honesty. |
| 0 | r0_load | pi | 163840 MTP n2 | ok. Load 41 s; 22532 used, peak 22674, **1408 free**; decode 58.6 t/s, accept 0.675, 8K prefill 1812 t/s; MemAvailable min 20932. |
| X | xhigh_off (baseline) | pi | 163840, `{"enable_thinking":false}` | effort.py: reasoning_tokens_mean **0.0**, HTTP 200, completion 325.4 mean, wall 5.7 s. |
| X | xhigh_on | pi_xhigh | 163840, `{"reasoning_effort":"xhigh"}` | effort.py: reasoning_tokens_mean **10303.4** (>> the 0.0 off baseline), completion 10606.2, wall 197.5 s, HTTP 200 on all 5 levels. The Qwen3.8 template accepts `reasoning_effort: xhigh` natively — no silent fallback (the GSQ screen lesson). **S2 stays xhigh** (groom: escalate to `high` only if the template rejected it). |
| A | adopt_sampler08_163840 | pi_sampler08 | 163840 MTP n2 | ok. Identical block to rung 0 (the S1 sampler recipe is client-side): peak 22674, free 1408, needles 0.1/0.5/0.9 found, decode 58.6 t/s, MemAvailable min 12413. |
| A | adopt_xhigh_163840 | pi_xhigh | 163840 MTP n2 | ok. Same VRAM (identical server flags): peak 22674, free 1408, needles 3/3, MemAvailable min 16929. |
| B | ctx_q5xl_131072 | pi_q5xl | 131072 MTP n2 | `load_fail` — `cudaMalloc failed: out of memory` allocating the KV buffer (512 MiB short); `failed to create MTP context`. |
| B | ctx_q5xl_131072_mtp_ub256 | pi_q5xl | 131072 MTP n2 + `--ubatch-size 256` | `load_fail` — same 512 MiB MTP-context shortfall. **MTP n2 rejected for S3** (same rejection shape as the GSQ ladder's rung (c)). |
| B | ctx_q5xl_131072_nomtp | pi_q5xl | 131072, no MTP | ok. Peak 22686, **free 1396**, needles 3/3, decode 33.1 t/s (no speculative decoding), 8K prefill 1955 t/s, MemAvailable min 14880. |
| B | ctx_q5xl_147456_nomtp | pi_q5xl | 147456, no MTP | ok. Peak 23054, **free 1028** (>= the 1000 MiB floor), needles 3/3, decode 33.1, prefill 1977. |
| B | ctx_q5xl_163840_nomtp | pi_q5xl | 163840, no MTP | ok but **free 660 < 1000** — ineligible; the climb stops here. |
| C | adopt_q5xl_147456 | pi_q5xl | **147456, no MTP** | ok. Peak 23054, free 1028, needles 3/3, decode 33.1 t/s, prefill 1976 t/s, MemAvailable min 14378. **Adopted ctx = 147456, MTP-less** (deviation below). |
| S1 | ctx_q6xl_131072 | pi_q6xl | 131072 MTP n2 | `load_fail` — OOM allocating a 2304 MiB buffer (the UD-Q6_K_XL weights alone leave ~0.4 GiB). |
| S2 | ctx_q6xl_131072_nomtp | pi_q6xl | 131072, no MTP | `load_fail` — same OOM. **S4 REJECTED at the only eligible ctx, as pre-registered** (weights 23.56 GiB). The downloaded file stays for a future host. |

Exactly one `adopted: true` row per arm id (the three `adopt_*` rows), flipped with a
documented jq pass after the rungs passed — the same post-edit the GSQ ladder recorded.
No screen data exists yet, so no abandon-after-screen ambiguity.

## Deviations / notes

- **S3 runs MTP-less at 147456** (groom expected "LoRA + MTP n2 unchanged" at ~131-163K
  with MTP): MTP n2 does not fit on the Q5_K_XL base at 131072 (512 MiB short, also
  with `--ubatch-size 256`). The GSQ precedent applies: the challenger runs MTP-less
  while pi keeps MTP n2, and the comparison stays pre-registered (Tc/Ta caps absorb the
  ~1.77x decode gap MTP gives pi).
- One orphaned probe row was removed (the first `ctx_q5xl_131072_nomtp` attempt wrote
  `load_fail` at the default probe ctx 212992 after its tmux session was killed mid-run;
  `load_s` 0, no server ever started). The retry produced the real row above.
- effort.py was retargeted to the NON_THINKING sampler (the pi arms' recipe), so the
  xhigh rung's 10303.4 mean is thinking tokens on top of the production sampler.
- `vram_mb` for the new presets comes from the adopted rows' peaks (+330..350):
  sampler08/xhigh 23000 (peak 22674), q5xl 23400 (peak 23054). `kv_cache_per_1k`:
  20 for the MTP arms (same KV block as prod, incl. drafter KV), 18 for q5xl
  (2592 MiB main KV at 147456 q4_0 / 147.456K ≈ 17.6, no drafter).
