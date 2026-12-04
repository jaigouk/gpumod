# gpumod-hs69.37: AUTO-layer offload survey, 21.5–22 GB band (2026-12-04)

**Question.** On current llama.cpp builds, AUTO layers (`n_gpu_layers: -1`) plus the default
`--fit on` can quietly put layers or expert tensors on the CPU when a preset's footprint is
close to the card. [hs69.31](hs69_31_offload_pins.md) found this on two presets. Do any of
the other AUTO-layer presets in the 21.5–22 GB band do the same?

**Scope.** `uv run gpumod doctor offload --gpu-mb 24564 --margin-mb 3072` listed **11**
`auto-offload-risk` presets on 2026-12-04. `laguna-s-2.1-q2kxl` is an intentional
`--fit` CPU/GPU split and is not in scope.
- Only 2 of the 11 model files are on the eGPU host, and both were measured.
- The 2 Gemma 4 presets were not measured: Gemma 4 is low priority on this host (operator
  decision).
- The other 7 model files are absent. They were not downloaded.

**Method.** The eGPU host: RTX 4090 24 GB on a PCIe Gen1 link, NVIDIA driver 580.159.03.
Each measured preset ran as a real gpumod unit with its preset unchanged (`n_gpu_layers: -1`):
1. Before the start: mode `blank`, 0 compute apps.
2. `gpumod service start`, then wait for `/health` 200.
3. From the unit's journal: `load_tensors` `offloaded N/M layers`, the `CPU_Mapped` model
   buffer, and the CUDA0 model / KV / compute buffers.
4. `nvidia-smi` used/free at idle, 10 s after healthy; peak VRAM sampled every 1 s from
   start to stop.
5. Stop.

There was no smoke and no needle run, so these figures are load-time and idle only.
Free is measured against the 24080 MiB the driver reports. The raw journal excerpts stay
off-repo.

## Results

| Preset | Offloaded | CPU_Mapped MiB | CUDA0 model / KV / compute MiB | Used / free MiB (idle) | Verdict |
|---|---|---|---|---|---|
| qwen36-35b-a3b-mtp-iq4xs | 42/42 | 515 | 16840 / 1360 + 256 drafter (+188 RS) / 436 + 168 drafter | 19726 / 4356 | **full** |
| qwen36-35b-a3b-mtp-iq4xs-preserve | 42/42 | 515 | 16840 / 1360 + 256 drafter (+188 RS) / 436 + 168 drafter | 19726 / 4356 | **full** |
| gemma4-26b-a4b-qat-mtp-q4 | — | — | — | — | skipped: low priority |
| gemma4-26b-a4b-qat-mtp-q4-multi | — | — | — | — | skipped: low priority |
| agentworld-35b-a3b-q4 | — | — | — | — | absent |
| ornith1-35b-q4km | — | — | — | — | absent |
| qwen35-35b-a3b-q4 | — | — | — | — | absent |
| qwen35-35b-a3b-q4-multi | — | — | — | — | absent |
| qwen35-35b-a3b-unsloth-mxfp4 | — | — | — | — | absent |
| qwen36-35b-a3b-iq4xs | — | — | — | — | absent |
| qwen36-35b-a3b-q4 | — | — | — | — | absent |

**Notes.**
- **The two qwen36 MTP presets load identically.** They differ only in the
  `preserve_thinking` chat-template kwarg. In both, `--fit` projected 18824 MiB against
  23495 MiB free and logged "no changes needed".
- **The MTP drafter** builds its draft context against the target model, from the MTP head
  inside the same GGUF. It has no separate `offloaded` line; its KV (256 MiB) and compute
  buffer (168 MiB) are on CUDA0.
- **Peak equals idle.** The 1 s peak sampler recorded the same 19726 MiB used and
  4356 MiB minimum free from start to stop, so the idle column is also the load-time peak.
- **The 515 MiB `CPU_Mapped` buffer is not a layer offload**: all 42/42 layers are on the GPU.
- Both presets were stopped cleanly after the run; the GPU ended at 1 MiB used and 0 compute
  apps.

## Outcome

- **No measured preset is silently offloading, so no follow-up pin ticket was filed.**
- No preset files were changed.
- Both qwen36 MTP presets declare `vram_mb: 22000` against a measured idle peak of
  19726 MiB, so that value is stale by about 2.3 GB. Under load, compute could grow somewhat
  above the idle figure; this run did not measure it. The value is noted here only. With more
  than 1 GiB free and all layers on the GPU, nothing else is needed.
- The 7 absent presets are still unmeasured. Measure them, using this procedure, if their
  model files are ever downloaded.
