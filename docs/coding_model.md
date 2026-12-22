# Coding model — what is serving, and what it can handle

The one page to check before pointing an agent at the LAN coding port. Updated at
every member change (the cutover ticket is referenced in the history table). No
addresses beyond ports: the LAN port is llama-swap on **:7140**, members live on
loopback ports behind it.

## Current (since 2026-12-19 — gpumod-f57c)

| | |
|---|---|
| **Model** | Muse-Glimmer-1.5-30B **GSQ-RCO IQ3_XXS** (dense 29.6B + SWA, text-only), llama.cpp v1.1.1 |
| **Model name on :7140** | `code` (alias of `mg15-gsq-rco-iq3xxs-2x524288`, the `modes/code.yaml` member) |
| **Concurrency** | **2 concurrent requests** (2 fixed 524,288-token slots over one 1,048,576-token KV pool, `kv_unified false`) |
| **Per-request context ceiling** | **524,288 tokens** (1048576/2, exact) — enforced server-side; oversize prompts get a clean 400 `exceed_context_size_error` naming both numbers |
| **Sampler** | muse_default (Meta defaults: temp 1.0, top_p 0.95, top_k 64), reasoning effort low server-side. The model reasons before answering even at temp 0 — give requests ≥ 512 max_tokens or the cap eats the answer |
| **VRAM** | declared 23,140 MiB, measured peak 23,132 MiB; usable is 23,649 MiB (902 MiB driver Reserved bucket) |
| **Prompt cache** | per-slot (no cross-slot sharing); reruns of the same prompt re-read ~0 tokens |

## Big-context lane

Model name `mg15-q4xl-low-1m` on :7140 — on-demand single-slot member with a
1,048,576-token window. llama-swap's swap group stops the `code` member to start
it (~60–70 s cold start), so:

- 1M requests are **serialized by design**: a second concurrent 1M request queues.
- In-flight `code` requests are **dropped** when the swap fires — fire 1M work
  when coding agents are idle.
- The next `code` request swaps back (another cold start, 1M cache gone).
- Two concurrent requests each holding 1M is a hardware wall (~21 GiB KV +
  ~15 GiB weights on the 24 GB card), not a config choice.

## Rollback / fallback members (routable, not preloaded)

| Name on :7140 | Port | Role |
|---|---|---|
| `swift-qwen4-35b-gsq-iq3xxs-xhigh-code` | :7145 | Rehearsed rollback member (gpumod-f57c) |
| `qwen38-27b-pi-q4xl-mtp` | :7121 | k3s fallback chain tier-1 |

Note: a heavy GPU stop starts a 10 s quiesce gate — a manual member swap needs a
short pause between stop and start (seen in the f57c rehearsal).

## History

| Member | Alias / name | Concurrency | Context | Cutover | Evidence |
|---|---|---:|---|---|---|
| **Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS 2x524288** | `code` | 2 × 524,288 | 1M pool | gpumod-4eip cutover (2026-12-22) | [quant-only paired run ADOPT](benchmarks/20261222_mg15_gsq_vs_mg15/README.md) |
| Muse-Glimmer-1.5-30B 3x349k (UD-Q4_K_XL, rollback) | service name | 3 × 349,696 | 1M pool | gpumod-f57c (2026-12-19) | [smoke](benchmarks/20261220_mg15_cutover_smoke/), [final run ADOPT](benchmarks/20261219_mg15_final_vs_qwen38pi/README.md) | [smoke](benchmarks/20261220_mg15_cutover_smoke/), [final run ADOPT](benchmarks/20261219_mg15_final_vs_qwen38pi/README.md) |
| Swift Qwen4-35B-A3B GSQ-RCO xhigh | service name | 2 (shared 262144 pool) | 262,144 | gpumod-oic2 (2026-12-12) | [report](benchmarks/20261212_swift_gsq_iq3xxs_vs_qwen38pi/REPORT.md) |
| Qwen3.8-27B + pi LoRA MTP | service name | 1 | 163,840 | gpumod-4us0 | [screen](benchmarks/20261205_qwen4_retune_vs_qwen38pi/README.md) |

The previous members stay registered as presets and routable — a cutover changes
`modes/code.yaml` and `routing/llama-swap.yaml`, it never deletes.

## Quick self-check

```bash
# is the current member healthy?
curl -sf :7140/health -o /dev/null -w '%{http_code}\n'          # 200 = llama-swap up
curl -sf :7149/health -o /dev/null -w '%{http_code}\n'          # 200 = code member up
# one real request through the alias:
curl -s :7140/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"code","messages":[{"role":"user","content":"Say OK."}],"max_tokens":512}' | head -c 200
```
