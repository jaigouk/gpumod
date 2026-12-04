# Model file integrity (gpumod-q545.2, epic AC1)

Verified on 2026-12-04 on the eGPU host with `sha256sum -c`. The expected values are the
Hugging Face LFS oids at a pinned revision. Local paths are under
`$HOME/bin/models/Qwen4-35B-A3B/UD-IQ4_XS/`.

Repo: `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c`
(HF lastModified 2026-12-04T05:25:36Z). The files were downloaded from `resolve/<that sha>`,
not from `main`, so a later upstream update cannot swap the bytes.

| Local file | Bytes | sha256 (= lfs.oid) | Result |
|---|---|---|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20516282464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | PASS |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11520258240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | PASS |

Shard 2 holds the engram (`per_layer_token_embd`). The recipe keeps it on the CPU as a lazy
mmap (`--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`).
