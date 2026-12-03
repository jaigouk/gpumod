# gpumod-hs69.4 GPU smoke results (2026-12-03, eGPU host)

These are speed-only checks run with [`smoke.sh`](smoke.sh): 512-token decode × REPS and
one prefill probe of about 7–8K tokens, with `cache_prompt:false`, temp 0 and
`GGML_CUDA_NO_PINNED=1`. One variable changes per row. Raw per-request rows are in
`rung_<label>.jsonl`. The tests ran from a clean `mode blank` GPU, and the GPU was
returned to blank afterwards.

| Label | Binary | Change | Decode t/s | Prefill t/s | MTP/dspark accept | VRAM peak |
|---|---|---|---|---|---|---|
| `base_qwen38` | global 5839ba3 | `qwen38-27b-q4xl-mtp` unit as installed (`-ngl -1 -ngld -1`, 90000 ctx, mmproj) | **27.0** | **282** | 0.73 | 22730 MiB |
| `base_qwen38_ngl_all` | global 5839ba3 | same, with `-ngl all -ngld all` | **71.3** | **1470** | 0.73 | 24046 MiB (518 MiB free) |
| `caveling_nvfp4_c32k` | v1.1.0 | Caveling arm flags, `--ctx-size 32768` | 87.3 | 1513 | 0.82 | 23008 MiB |
| `inkling_nvfp4_c32k` | v1.1.0 | Inkling NVFP4 control arm flags, `--ctx-size 32768` | 76.2 | 1493 | 0.60 | 22440 MiB |

## Findings

1. **The Qwen3.8 base preset silently runs part of the model on the CPU.**
   - **Cause:** in the global binary, `-ngl -1` means `auto`, and `--fit on` (default margin
     1024 MiB) moves layers to the CPU when weights + drafter + mmproj + 90000-token q8 KV do
     not fit.
   - **Cost:** decode drops 62% (27.0 vs 71.3 t/s) and prefill drops 81%.
   - **Full offload is borderline:** with every layer on the GPU the peak is 24046 MiB,
     which leaves only 518 MiB free.
   - **Fix needed:** `ngl all` plus less context or no mmproj, and a corrected `vram_mb`.
     `vram_mb` 22500 is an under-count.
   - The model file itself is fine: its sha256 matches HF (see [hashes.md](hashes.md)),
     and it loads and decodes at the expected speed.
2. **98304 context does not fit for the Inkling-family arms.**
   - With the `caveling2-mini-nvfp4-dspark` preset as committed (98304 ctx, q8_0 KV), the
     model loads. Context creation then fails with
     `cudaMalloc failed: out of memory` while allocating a **9717 MiB prompt-processing
     compute buffer**.
   - At the Unsloth recipe's 32768 ctx, both NVFP4 arms load and run.
   - The hs69.8 max-context ladder must pick a context that fits. It should also re-check
     `-ub`/`-b`, because the compute buffer scales with them.
3. **NVFP4 works on the v1.1.0 build.** Both NVFP4 files load with the `inkling2_loop`
   architecture, and the dspark `dflash` drafter is accepted. Both answered `17*23` with
   `391` (temp 0, chat template).
4. **The Qwen3.8-pi arm** (`qwen38-27b-pi-q4xl-mtp`: 98304 ctx + LoRA, no mmproj) is likely
   near the same 24 GB limit. Measure it in hs69.8 before trusting `vram_mb` 22500.
5. **Not run here:** the Unsloth `inkling2-mini-q4xl-dspark` arm load and the
   `--spec-draft-n-max` {none, 2, 5} A/B. Both are hs69.8 scope. Unsloth reports n=5 as
   fastest on the dspark PR and says n=2 can be slower than no drafter.
