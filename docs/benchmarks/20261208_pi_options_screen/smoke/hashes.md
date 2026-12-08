# Stage-0 hash pin — pi-adapted options screen (gpumod-ru5q)

Verified 2026-12-08. Every local sha256 equals the upstream LFS oid (`x-linked-etag`) at
the pinned revision, and every byte size matches (`x-linked-size`).

- unsloth/Qwen3.8-27B-GGUF @ `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`
- harness-hub/Qwen3.8-27B-pi-adapted-GGUF @ `8d558df5eca20528aa20bba007308b23ab9eb873`

| File (local) | Upstream path | Size (B) | sha256 (== LFS oid) | Check |
|---|---|---:|---|---|
| `~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q5_K_XL.gguf` | `Qwen3.8-27B-UD-Q5_K_XL.gguf` | 20976962464 | `a9c4a1d9f7298dfb00c95dd83241530bc07b141ee01ec6962cd31b39d746837c` | OK |
| `~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q6_K_XL.gguf` | `Qwen3.8-27B-UD-Q6_K_XL.gguf` | 25299061664 | `701d8fa9ed214ab21bfc130cd2a7df19ca89bbef7713e2dfb19f3c63696aa917` | OK |
| `~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf` | `Qwen3.8-27B-UD-Q4_K_XL.gguf` | 17659407264 | `2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211` | OK |
| `~/bin/models/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf` | `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` | 1369590656 | `50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e` | OK |
| `~/bin/models/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf` | `Qwen3.8-27B-pi-lora-F16.gguf` | 318802304 | `a64f91844f19e67da500d8628bdf9383aa334e61b7ab687805802e7d272d7b67` | OK |

Re-verify any time with:

```bash
sha256sum ~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q5_K_XL.gguf \
          ~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q6_K_XL.gguf \
          ~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf \
          ~/bin/models/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf \
          ~/bin/models/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf | awk '{print $1}' \
  | paste -sd' ' - # compare against the table above
```

Feasibility note from the sizes: the S4 base (`UD-Q6_K_XL`, 23.56 GiB) leaves ~1.0 GiB of
the 24564 MiB card after weights alone — before the 0.3 GiB LoRA, any KV cache, and the
compute buffers. Expect the smoke's vram_free guard to reject S4 at every ctx; S4 was
pre-registered as optional and the screen proceeds without it if the rung confirms.
