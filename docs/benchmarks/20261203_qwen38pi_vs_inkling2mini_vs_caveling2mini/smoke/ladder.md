# llama.cpp v1.1.0 speed-delta ladder: incumbent qwen36-27b-mtp-q4 (gpumod-hs69.2)

Run on 2026-12-03 on the eGPU host (RTX 4090 24 GB over OCuLink, PCIe Gen1). This
is a speed-only smoke, **not** a benchmark.

## Builds

| | Global (unchanged) | New side-by-side |
|---|---|---|
| Path | `~/.local/bin/llama-server` → `~/bin/llama.cpp/build/bin/llama-server` | `~/bin/llama.cpp-v1.1.0/build/bin/llama-server` |
| `--version` | `version: 1 (5839ba3)`, built with GNU 13.4.0 | `version: 1.1.0-dev (build 1, commit 1715275)`, built with GNU 15.2.0 |
| Tag | (July build) | `v1.1.0` = b12774, commit `1715275` (2026-11-26) |
| nvcc | 12.4.131 | 12.4.131 (host compiler GNU 13.4.0) |
| CMake | CUDA, arch 89, FA, GRAPHS, NATIVE, **shared** libs, NCCL on | CUDA, arch 89, FA, GRAPHS, NATIVE, **static** (`BUILD_SHARED_LIBS=OFF`) |

`build 1` in the new version string is an artefact of the `--depth 1` clone (the
build number is the commit count); the commit hash is the authoritative id.

`--help` on the new build lists `draft-dspark`, `draft-mtp` and `--lora` (plus
`--lora-scaled` and `--lora-init-without-apply`).

Build commands (with `-j 8` instead of a bare `-j`, to cap RAM on the shared host):

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ggml-org/llama.cpp $HOME/bin/llama.cpp-v1.1.0
cd $HOME/bin/llama.cpp-v1.1.0 && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build -j 8 --target llama-server
```

## Method

- Model: `$HOME/bin/models/Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf` (incumbent preset `qwen36-27b-mtp-q4`).
- Before each rung: `gpumod mode switch blank` was in effect, the previous server
  was killed, and `nvidia-smi` showed no compute apps.
- Server: [run_rung.sh](run_rung.sh) `<rung>`, run in tmux. Its base is the ExecStart
  of `gpumod template generate qwen36-27b-mtp-q4`:

  ```bash
  CUDA_VISIBLE_DEVICES=0 GGML_CUDA_NO_PINNED=1 <bin> \
    --model $HOME/bin/models/Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf \
    --port 7199 --host 127.0.0.1 --ctx-size 40960 \
    --n-gpu-layers -1 --jinja --flash-attn on \
    --parallel 1 --threads 16 --spec-type draft-mtp --spec-draft-n-max 2 \
    --chat-template-kwargs '{"enable_thinking":true}'
  ```

  The server listened on port 7199 instead of the preset's 7102, so no daily client
  could reach it. This does not affect speed.
- Client: [smoke.sh](smoke.sh) `<rung> 7199` POSTs `/completion` with
  `cache_prompt:false, temperature:0, seed:42`:
  - 5 × `n_predict:512` decode on a fixed 40-token coding prompt.
  - 1 × prefill probe: a deterministic 7826-token prompt with `n_predict:32`.
  - Raw timings are in `rung_<n>.jsonl`.

## Ladder (one variable changed per rung)

| Rung | Change vs previous | Decode t/s, mean of 5 (min–max) | Δ decode vs (i) | MTP accept | Prefill t/s (7826-tok probe) | VRAM (nvidia-smi) |
|---|---|---|---|---|---|---|
| (i) | global binary 5839ba3, NO_PINNED=1, 40960 f16 KV | **70.61** (70.26–71.57) | — | 0.732 | 1598.1 | 20314 MiB |
| (ii) | binary → v1.1.0 (1715275) | **74.53** (74.35–74.73) | **+5.6%** | 0.759 | 1880.8 (+17.7%) | 20066 MiB |
| (iii) | `GGML_CUDA_NO_PINNED` unset | 74.11 (73.68–74.48) | +5.0% | 0.759 | 1960.4 (+22.7%) | 20066 MiB |
| (iv) | `--ctx-size 98304 --cache-type-k q8_0 --cache-type-v q8_0` | 72.97 (72.38–73.27) | +3.3% | 0.748 | 1855.4 (+16.1%) | 21424 MiB |

The prefill of the short 40-token decode prompt is too small to be meaningful
(86–96 t/s) and is kept only in the jsonl files.

## Gate: decode regression (ii) vs (i) must be < 5%

**PASS.** The new build is 5.6% *faster* at decode and 17.7% faster at 8K prefill.

Caveats on attribution:

- The swap from (i) to (ii) changes more than the llama.cpp version. It also
  changes the host C++ compiler (g++ 13 → 15) and the linkage (shared → static).
  For the gate this is still "the binary".
- Under greedy decoding the two builds emit slightly different token streams. MTP
  acceptance went from 0.732 to 0.759, so part of the decode gain comes from
  acceptance rather than raw kernel speed.

## Other observations

- **(iii) NO_PINNED unset:** decode is within noise (−0.6%) and the single 8K prefill
  is +4%. That is too small to justify giving up the `GGML_CUDA_NO_PINNED=1` freeze
  protection (see the OOM-protection findings), so keep it set.
- **(iv) 98304 + q8_0 KV:** costs about 1.5% decode vs (iii) and needs about +1.36 GB
  VRAM (21.4 GB total, ~2.6 GB free). This fits on 24 GB for the incumbent.
- **Host headroom during the run:** VRAM free never dropped below ~2.5 GiB, and
  MemAvailable never dropped below ~16 GiB. No abort thresholds were hit.

## Not done here

- **NVFP4 load test:** deferred. The Inkling NVFP4 control GGUF was still
  downloading (a `.incomplete` file was present), so it moves to gpumod-hs69.4 or
  gpumod-hs69.8.
