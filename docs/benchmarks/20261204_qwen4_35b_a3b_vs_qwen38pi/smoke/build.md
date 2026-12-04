# Side-by-side llama.cpp build (gpumod-q545.2, epic AC2/AC3)

Built on 2026-12-04 at `$HOME/bin/llama.cpp-v1.1.1/`. The production binaries were not touched.

- Source: `git clone --depth 1 --branch v1.1.1 https://github.com/ggml-org/llama.cpp`
  → commit `1579b02545274244eb159d204218d8dfab37baf0` (2026-12-04), `git describe` = `v1.1.1`.
- Qwen4 support: PR ggml-org/llama.cpp#33626 (merged 2026-12-03, merge commit
  `74e7f44650e264c311e777cd894e24f9847dc050`). `git merge-base --is-ancestor` after
  `git fetch --deepen 50` → included.
- `llama-server --version` → `1.1.1-dev (build 51, commit 1579b02)`, GNU 15.2.0.
- The v1.1.0 tree is a shallow clone, so `git clone --reference` from it fails
  ("reference repository is shallow"). Clone fresh instead.

cmake flags (same as the hs69 v1.1.0 build):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build -j 8 --target llama-server
```

`--help` lists every flag the arms need: `--load-mode`, `--lazy-mode`, `--override-tensor`,
`--spec-type ... draft-mtp ...`, `--spec-draft-n-max`, `--reasoning [on|off|auto]`
(`grep -cE -- '--load-mode|--lazy-mode|draft-mtp|--reasoning'` → 9, AC2 needs ≥ 4).

The production binaries have the same sha256 before and after the build (AC3):

| Binary | sha256 before | sha256 after |
|---|---|---|
| `$HOME/bin/llama.cpp/build/bin/llama-server` (global, b10068) | `6aad91ba79b53e6009326cdc0324e080e454f52fe4a343fb32d130ae2e97454d` | same |
| `$HOME/bin/llama.cpp-v1.1.0/build/bin/llama-server` | `beca9897e7b949eb62bf4b4ed30790bd3029f1a05dd6fed54c9ab37b0ca7edae` | same |
