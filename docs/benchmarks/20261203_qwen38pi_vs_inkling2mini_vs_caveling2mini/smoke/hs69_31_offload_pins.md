# gpumod-hs69.31: full-offload pins on three AUTO-layer presets (2026-12-04)

Goal: measure three large llama.cpp presets that ran with `n_gpu_layers: -1` (AUTO)
and pin them to `999`. On current llama.cpp builds, AUTO plus the default `--fit on`
quietly moves layers or expert tensors to the CPU when the footprint gets close to the
card. With `999`, fit aborts, so an oversized config fails at load instead of slowing
down. `laguna-s-2.1-q2kxl` was left out on purpose: it is an intentional `--fit on`
CPU/GPU split.

**Host.** The eGPU host: RTX 4090 24 GB on a PCIe Gen1 link, NVIDIA driver 580.159.03.
Each preset ran as a real gpumod unit, and only `n_gpu_layers` changed. For
gemma4-31b, `context_size` also changed, by ticket step 3 plus the preflight
constraint: 32768 met step 3's ≥ 1 GiB free but fails peak + 300 + 512 ≤ 24080. The Gemma flags stayed on
the existing preset recipe.

**Isolation.** We used the hs69.30 script: the prod unit was blocked with
`RefuseManualStart=yes`, the mode was `blank`, the sidecars were inactive, and the GPU
had 0 compute apps before every run.

**Logging.** To get `load_tensors` and the buffer sizes into the journal, a logging-only
runtime drop-in set `LLAMA_ARG_LOG_VERBOSITY=4`. It applied to both BEFORE and AFTER
and was removed at the end of the lane.

**Smoke.** We used [`smoke.sh`](smoke.sh) with REPS=2: two 512-token decodes plus one
8K-token prefill, with `cache_prompt:false`. One 512-token warmup request ran first
and was not recorded. Peak VRAM is the `nvidia-smi` maximum, sampled every 1 s from
load to stop. Free = 24564 − peak.

**Data.**
- `hs31_*` rows in [`probes.jsonl`](probes.jsonl);
- per-request speed in `rung_hs31_*.jsonl`.

The raw journal extracts stay off-repo.

**Gemma pre-check.** Before any measurement, each Gemma preset got one completion with
a 5238-token prompt (300 s timeout). Both finished: the 31B with AUTO in 147 s and with
999 in 8 s, the 26B in 4 s. There was no hang past the 1024-token SWA window on driver
580. The earlier hang note was recorded on driver 595. "Passed" means no hang, not a
correct answer: on raw `/completion` at temp 0 the 26B answered 56 for an item whose
value is 19. That is not a quality signal.

## BEFORE / AFTER

| Preset | Run | ctx | offloaded | CPU_Mapped MiB | CUDA0 model / KV / compute MiB | Decode t/s | 8K prefill t/s | Peak MiB | Free MiB |
|---|---|---|---|---|---|---|---|---|---|
| laguna-xs-2.1-q4km | AUTO (-1) | 131072 | 41/41, **2 overflowing** | 18880 | 19010 / 2784 / 677 | 88.2 | 5659 | 22952 | 1612 |
| laguna-xs-2.1-q4km | **999** | 131072 | 41/41 | 110 | 19221 / 2784 / 677 | **161.4** | 5856 | 23162 | 1402 |
| gemma4-31b-qat-q4 | AUTO (-1) | 131072 | **42/61** | 5728 | 11500 / 9616 / 1253 | 8.0 | 38 | 22862 | 1702 |
| gemma4-31b-qat-q4 | 999 | 131072 | does not load: f16 KV 10240 MiB, cudaMalloc OOM | | | | | | |
| gemma4-31b-qat-q4 | 999 | 32768 | 61/61 | 756 | 16472 / 6160 / 216 | 41.2 | 1128 | 23318 | 1246 |
| gemma4-31b-qat-q4 | **999** | **24576** | 61/61 | 756 | 16472 / 5520 / 208 | **41.3** | 1114 | 22670 | 1894 |
| gemma4-26b-a4b-qat-q4 | AUTO (-1) | 262144 | 31/31 | 396 | 13574 / 2879 / 1339 | 93.0 | 5290 | 19554 | 5010 |
| gemma4-26b-a4b-qat-q4 | **999** | 262144 | 31/31 | 396 | 13574 / 2879 / 1339 | 92.9 | 5104 | 19554 | 5010 |

The KV column is the main KV plus the SWA KV. For the 31B, the SWA KV is 3600 MiB, because
`--parallel` is unset and llama.cpp defaults to 4 sequences.

## Verdicts

All three pins are kept. The rule was: keep the pin if AFTER decode ≥ BEFORE − 2%.

- **laguna-xs-2.1-q4km: 88.2 → 161.4 t/s (+83%). Kept; `vram_mb` stays 23500 (peak + 338).**
  - The preset header expected "already fully on the GPU". With AUTO, the current build's
    fit came about 20 MiB short of its 1024 MiB margin (fit log: "need to reduce device
    memory by 20 MiB") and overflowed part of the expert tensors of 2 layers to the CPU.
    llama.cpp warned that "tensor overrides to CPU are used with mmap".
  - CPU_Mapped 18880 MiB is the mmap view of the file, not the CPU-resident weights.
    The weights that actually moved were about 211 MiB (CUDA0 model 19221 vs 19010 MiB),
    and that small spill alone cost almost half the decode speed.
  - With 999 we get the original 160.6 t/s measurement back.
  - AUTO decode was noisy. Two earlier runs without the warmup averaged 60.5 and 92.0 t/s.
- **gemma4-31b-qat-q4: 8.0 → 41.3 t/s (×5.1), 8K prefill 38 → 1114 t/s. Kept, but context
  drops from 131072 to 24576; `vram_mb` stays 23000 (peak + 330).**
  - The gpumod-1wre figure "22.8 GB, fully on GPU at 128K" was a partial CPU offload
    (42/61 layers).
  - With 999, 131072 doesn't load. 32768 does load (1246 MiB free), but peak + 300 is
    23618, and adding the 512 MiB preflight margin gives more than the 24080 MiB free.
    The VRAM preflight would refuse it, so we went one more step down, to 24576.
  - **Trade-off for the reviewer:** 24K no longer fits AgentWorld's ~81K-token prompts.
    That was the reason 1wre chose 128K, and at 128K the model decoded at 8 t/s.
  - Only `context_size` and `n_gpu_layers` changed. Setting `--parallel 1` would cut the
    3600 MiB SWA KV and allow a larger ctx, but that is a recipe change and out of scope
    here.
- **gemma4-26b-a4b-qat-q4: 93.0 → 92.9 t/s (−0.08%, noise). Kept; `vram_mb` 22500 → 19900
  (peak + 346).**
  - AUTO already loaded everything on the GPU, and the buffers are identical. The pin
    only turns a future silent offload into a load failure.
  - The old 22500 budget overstated the real footprint by about 3 GB. The KV and the mmproj
    compute buffer are pre-allocated at load, so the peak covers them.

## Acceptance

- `uv run gpumod template install-all --yes`: 78 units installed, no errors. The rendered
  units show `--n-gpu-layers 999`, and the 31B shows `--ctx-size 24576`.
- `uv run gpumod doctor offload --gpu-mb 24564`: no audited AUTO-layer preset within
  1536 MiB. `laguna-s-2.1-q2kxl` is listed as an intentional split.
- `laguna-s-2.1-q2kxl` was not touched. The test is
  [`tests/unit/test_preset_full_offload_pins.py`](https://github.com/jaigouk/gpumod/blob/main/tests/unit/test_preset_full_offload_pins.py).
