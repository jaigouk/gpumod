# Verdict — gpumod-ako5 fit window (2026-12-19)

Decision rule: the PREREG.md R1–R4, applied mechanically to
`fit_table.tsv` (all times CET, RTX 4060 Ti 16 GB, nvdriver, llama.cpp
v1.1.1 native build b12977/1579b0254).

## Fit table (final window + hand-collected shape-B evidence from the stalled first window)

| quant | shape | boot | VRAM peak | VRAM free | RSS peak | needles | conc2 | R1 | R2 |
|---|---|---|---:|---:|---:|---|---|---|---|
| UD-IQ2_XXS | A (2×262144) | RSS-cap breach (10303 MiB > 10240) | 123 | — | — | n/a | n/a | FAIL | FAIL |
| UD-IQ2_XXS | B (2×131072) | OK | 15811 | 569 | 10569 | 3/3 (+3 dup lines from first attempt) | 2×200 | PASS | FAIL (free 569 < 1000; RSS 10569 > 10240) |
| UD-Q2_K_XL | A | no-boot — VRAM alloc fail | 13725 | 2655 | — | n/a | n/a | FAIL | FAIL |
| UD-Q2_K_XL | B | no-boot — VRAM alloc fail | 13725 | 2655 | — | n/a | n/a | FAIL | FAIL |
| UD-Q2_K_XL | C (1×262144) | no-boot — VRAM alloc fail (needs 11782 MiB + KV > 16380−2308) | 13605 | 2775 | — | n/a | n/a | FAIL | FAIL |
| UD-IQ3_XXS | A | no-boot — VRAM alloc fail | 13725 | 2655 | — | n/a | n/a | FAIL | FAIL |
| UD-IQ3_XXS | B | RSS-cap breach (11429 MiB) | 13725 | 2655 | — | n/a | n/a | FAIL | FAIL |
| UD-IQ3_XXS | C | no-boot — VRAM alloc fail | 13725 | 2655 | — | n/a | n/a | FAIL | FAIL |

## Rule application

- R1 (boots at declared ctx, needles 3/3): only UD-IQ2_XXS shape B passes.
- R2 (≥ 1000 MiB VRAM free AND RSS ≤ 10240 MiB): **no arm passes** —
  IQ2_XXS/B leaves only 569 MiB free and its server RSS peaked at
  10569 MiB (> the operator's 10240 desktop cap).
- R3/R4: unreachable — no bake-off-eligible arm exists.

**Exactly 0 arms are bake-off-eligible → KEEP Gemma 4 12B QAT (k3s stays
as is), recorded, line closed for good** (per PREREG: "0 eligible → KEEP").

## Caveats

- The IQ2_XXS/B RSS peak (10569) was measured with the model fully warm
  (needles prefill touching all mmap'd weights); a stricter
  no-warm-cache serving would be idle-cheap but the cap must hold for
  the real workload, which is warm.
- The first window's shape-A stall (bare `wait` also waiting on the
  server background job) is fixed in run_fit_window.sh:174
  (wait curl PIDs only); the hand-collected B row cites the same
  measurements from the live arm (c2 both 200, needles 3/3).
- Cutover implication: 256k × 2 concurrency on this 16 GB card is not
  reachable with ANY Glimmer-1.5 quant that fits — the operator's
  preferred shape requires either a smaller model or more VRAM.
- muse-inference (gpumod-97ig) remains the open alternative for the
  quality question; this verdict only closes the llama.cpp GGUF ladder.
