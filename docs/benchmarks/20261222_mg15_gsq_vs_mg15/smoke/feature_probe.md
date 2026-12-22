# G1 feature/load probe — Muse GSQ-RCO IQ3_XXS (gpumod-4eip)

Measured: 2026-12-22T13:37:26+01:00. Host: the eGPU host (24 GB card), blank mode, integrity PASS, 0 bad bytes.
Pinned sha256: 744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762 (matches HF LFS oid; see smoke/hashes.md).

## Build: muse-1.1.1 (`~/bin/llama.cpp-v1.1.1`, 1.1.1-dev build 51, commit 1579b02)

```
  --parallel: yes
  --cache-type-k: yes
  --chat-template-kwargs: yes
  --ubatch-size: yes
  --lazy-mode: yes
```

Load (-c 4096 -ngl 99 --jinja, card sampler + ubatch 256): health 200 after ~40s, gpu_used peak **10140 MiB** (before 0 MiB).

```
ADOPTED_BIN_TAG: muse-1.1.1
load: PASS (health OK, generation coherent)
coherence: PASS
```

Isolation log:
```
2026-12-22T13:36:23+01:00 preconditions OK (memavail=22363 MiB, xid0=0)
2026-12-22T13:36:26+01:00 integrity PASS, 0 bad bytes
2026-12-22T13:36:26+01:00 BLOCK installed, llama-swap stopped (was_active=0)
2026-12-22T13:36:32+01:00 GPU free (0 compute pids)
2026-12-22T13:36:32+01:00 load probe start (gpu_used before=0 MiB)
2026-12-22T13:37:18+01:00 health OK, gpu_used=10140 MiB
2026-12-22T13:37:21+01:00 generation: PROBE_OK
2026-12-22T13:37:26+01:00 probe server stopped
```
