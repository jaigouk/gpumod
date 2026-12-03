# Model file integrity (gpumod-hs69.4)

Verified on 2026-12-03 on the eGPU host. For each file, the local `sha256sum` was compared
with the Hugging Face LFS oid (`/api/models/<repo>/tree/main?recursive=true` → `lfs.oid`).
The repo commit is the HF `sha` at check time. Local paths are under `$HOME/bin/models/`.

| Local file | Repo @ commit (HF lastModified) | Path in repo | sha256 | Result |
|---|---|---|---|---|
| `Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf` | `unsloth/Qwen3.6-27B-MTP-GGUF` @ `5cb35eb` (2026-05-26) | `Qwen3.6-27B-UD-Q4_K_XL.gguf` | `4085665ee36d82a672a238a43f0e5643f2f0e39f2d7bd5d373f0ef10ecf53095` | PASS |
| `Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf` | `unsloth/Qwen3.8-27B-GGUF` @ `4af51b3` (2026-11-12) | `Qwen3.8-27B-UD-Q4_K_XL.gguf` | `2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211` | PASS |
| `Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf` | `unsloth/Qwen3.8-27B-GGUF` @ `4af51b3` | `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | matches lfs.oid | PASS |
| `Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf` | `harness-hub/Qwen3.8-27B-pi-adapted-GGUF` @ `8d558df` (2026-11-27) | `Qwen3.8-27B-pi-lora-F16.gguf` | matches lfs.oid | PASS |
| `Inkling-2-Mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf` | `unsloth/Inkling-2-Mini-GGUF` @ `8078d14` (2026-11-23) | `Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file` | matches lfs.oid | PASS |
| `Inkling-2-Mini/Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf` | `unsloth/Inkling-2-Mini-GGUF` @ `8078d14` | `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` | matches lfs.oid | PASS |
| `Inkling-2-Mini-NVFP4/Inkling-2-Mini-NVFP4.gguf` | `ggml-org/Inkling-2-Mini-GGUF` @ `0bdc580` (2026-11-25) | `Inkling-2-Mini-NVFP4.gguf` | matches lfs.oid | PASS |
| `Caveling-2-Mini/Caveling-2-Mini-NVFP4.gguf` | `caveman-so/caveling-2-mini-GGUF` @ `916f3e9` (2026-12-03) | `Caveling-2-Mini-NVFP4.gguf` | matches lfs.oid | PASS |
| `Caveling-2-Mini/dspark-Caveling-2-Mini-Q8_0.gguf` | `caveman-so/caveling-2-mini-GGUF` @ `916f3e9` | `dspark-Caveling-2-Mini-Q8_0.gguf` | matches lfs.oid | PASS |

Only the two Qwen base-model hashes are written out in full. For the rest, the `check()`
loop compared the local sha256 with the oid the HF API returned at check time.

Notes:

- The Caveling repo was updated on 2026-12-03 (02:51 UTC), after the download started.
  The files still match the current tree.
- The unused `dspark-Caveling-2-Mini-BF16.gguf` was deleted once the Q8_0 drafter was chosen.
- The Unsloth `Mainline_Support/*.gguf_file` downloads were renamed to `.gguf`.

## GGUF metadata

**Drafter layout decision.** All three speculative drafters use the `dflash` architecture.
The two dspark drafters are Q8_0 (`file_type 7`). They share 3 blocks, 2304 embedding,
24/8 heads, SWA 1025, `block_size 8` and `target_layers [5, 23, 41, 48]`. The Q8_0
drafter is used for both the Inkling and Caveling arms (decided in gpumod-hs69.7,
re-confirmed here).

**pi LoRA.** `general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha = 64`,
base architecture `qwen35`. The base is the Qwen3.8 UD-Q4_K_XL (`qwen35`, 65 blocks).

**Inkling family.** The Unsloth Q4_K_XL, the ggml-org NVFP4 and Caveling NVFP4 have
identical keys. This input feeds the KV sizing in gpumod-hs69.8:

| Key | Value |
|---|---|
| `general.architecture` | `inkling2_loop` |
| `block_count` | 24 |
| `attention.head_count` / `head_count_kv` | 24 / 8 (every layer) |
| `key_length` / `value_length` (and `_swa`) | 128 / 128 |
| `attention.sliding_window` | 1024 |
| `sliding_window_pattern` | 5 × SWA then 1 × global, repeated: global layers 5, 11, 17, 23 |
| `loop.start` / `loop.end` / `loop.count` | 6 / 18 / 3 (`gate_rank 64`, `varying False`) |
| `expert_count` / `expert_used_count` | 128 / 8 |
| `context_length` | 1048576 |

KV estimate for gpumod-hs69.8 to check by measurement. Each global layer needs
8 × 128 × 2 (K+V) = 2048 elements per token, which is about 2.1 KiB at q8_0. With
4 global layers at 98304 context that is about 0.8 GiB. If each pass through the looped
range (layers 6–18, which includes global layers 11 and 17) keeps its own KV, the
looped layers count 3 times. That gives 8 global-layer equivalents, about 1.6 GiB.
The 20 SWA layers stay bounded by the 1024-token window.
