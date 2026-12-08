# pi-adapted options screen (gpumod-ru5q) — Stage 0 downloads

Host: RTX 4090 24 GB eGPU. Only arms S3 (`pi-q5xl`) and S4 (`pi-q6xl`) need new files;
S1 (`pi-sampler08`) and S2 (`pi-xhigh`) are preset-only changes to the existing pi stack.

Already on disk (verify, do not re-download):

| File | Source |
|---|---|
| `~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf` | unsloth/Qwen3.8-27B-GGUF |
| `~/bin/models/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf` | unsloth/Qwen3.8-27B-GGUF (repo path: `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`) |
| `~/bin/models/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf` | harness-hub/Qwen3.8-27B-pi-adapted-GGUF |

## Commands

```bash
# S3 arm — required (~19.5 GB)
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q5_K_XL.gguf \
  --local-dir ~/bin/models/Qwen3.8-27B

# S4 arm — optional, only if S3 shows a gain (~22.4 GB)
hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q6_K_XL.gguf \
  --local-dir ~/bin/models/Qwen3.8-27B

# pi LoRA — already on disk; re-run only to verify/repair (~0.3 GB)
hf download harness-hub/Qwen3.8-27B-pi-adapted-GGUF Qwen3.8-27B-pi-lora-F16.gguf \
  --local-dir ~/bin/models/Qwen3.8-27B-pi
```

Not downloadable for this screen (host cannot fit them, 24 GB GPU / 29 GiB RAM):

- `Qwen3.8-27B-Q8_0.gguf` (base, 28.6 GB) — the adapter card's recommended base, out of scope
- `harness-hub/Qwen3.8-27B-pi-Q8_0.gguf` (merged, 28.6 GB) — no-LoRA serving route, out of scope
- an MTP draft head above Q4_0 — does not exist in the unsloth repo

## After download: pin

Stage-0 convention (every deciding bench): record the HF revision + sha256 of every file
the arms load in `hashes.md` next to this file, then verify before the first run.

```bash
# capture the pinned revision
hf download ... # prints the revision; or:
curl -s https://huggingface.co/api/models/unsloth/Qwen3.8-27B-GGUF/revision/main | head

# sha256 the local copies and compare against the table in hashes.md
sha256sum ~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q5_K_XL.gguf \
          ~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q6_K_XL.gguf \
          ~/bin/models/Qwen3.8-27B/Qwen3.8-27B-UD-Q4_K_XL.gguf \
          ~/bin/models/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf \
          ~/bin/models/Qwen3.8-27B-pi/Qwen3.8-27B-pi-lora-F16.gguf
```
