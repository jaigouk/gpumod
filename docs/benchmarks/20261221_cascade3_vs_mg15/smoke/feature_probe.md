# G1 feature/load probe — Cascade-3 IQ4_NL (gpumod-fbx6)

Measured: 2026-12-21T23:34:36+01:00. Host: the eGPU host (24 GB card), blank mode, integrity PASS, 0 bad bytes.
Pinned revision: 9ef754b4 (sha256 e83d1ba0… verified vs SHA256SUMS.txt).

## Build: muse-1.1.1 (`~/bin/llama.cpp-v1.1.1`, 1.1.1-dev build 51, commit 1579b02)

```
  --moe-cache-mib: yes
  --moe-cache-cpu-share: yes
  --moe-cache-fit: no
```

Load (-c 4096 -ngl 99 --jinja, minimal flags): health 200 after ~65s, gpu_used peak **18284 MiB** (before 0 MiB).

```
ADOPTED_BIN_TAG: muse-1.1.1
load: PASS (health OK, generation coherent)
coherence: PASS
```

## latest build (`~/bin/llama.cpp-latest`, version 20, commit 1f66c3c)

flags: --moe-cache-mib: no (measured 2026-12-21, pre-ticket); not load-tested — superseded by muse-1.1.1.
