# SmolSwarm-9B (4-agent swarm) vs gemma4-12b-qat-mtp-q4-multi2 on the 16 GB host — KEEP Gemma

**Overview · 2026-12-21 · RTX 4060 Ti 16 GB (nvdriver), llama.cpp build 9784, driver 580.196.07**

**Outcome: KEEP the incumbent.** SmolSwarm-9B served a 4-slot llama.cpp swarm
at the declared shape but scored **69.0** on the coding suite against the
incumbent's **100.0**. The pre-registered decision rule is conjunctive — a
single failure closes the line — so the 16 GB host's coding model stays
`gemma4-12b-qat-mtp-q4-multi2`.

## What was compared and why

SmolSwarm-9B is a Qwen3.5-9B self-distilled for 4-agent collaboration: one
llama.cpp process holds the weights once and serves **4 × 131,072-token
slots over one 524,288-token KV pool**; copies of the model collaborate over
a shared message board through a pi-swarm client. The question was whether
that shape beats the incumbent (one process, 2 × 131,072 slots, MTP
speculative decoding) as the host's `code` model — inside a hard VRAM budget
that already carries the desktop's sidecars.

The declared arm was fixed before any number existed (see `PREREG.md`):
**Q8_0 weights (9.53 GB), pool 524,288, q4_0 K/V cache, thinking off** — the
only Q8_0 shape at 131,072 tokens/agent that fits the card (q8_0 K/V needs
≈18.7 GB; 4 × 262,144/agent needs ≈19.2 GB; both excluded by frozen
arithmetic). Fit failure or any decision-rule failure = KEEP, no fallback
ladder.

## How we test

- One **exclusive reclaimed window**: k3s workloads scaled down (measured
  free VRAM, never a timer), llama-swap and the incumbent member stopped and
  blocked, desktop untouched (it runs on the iGPU). Restored on exit —
  member first, then k3s, router last; final health checks 200/200.
- Every launched process runs inside a **memory-capped, swap-free cgroup
  scope** (server: `MemoryMax=16G`, `MemorySwapMax=0`; helpers under a
  `safe-run` wrapper) — this host thrashes to a hard freeze instead of
  OOM-killing when an allocation runs away.
- Model file **sha256-pinned** before launch; Xid delta watched (0);
  whole-arm RSS watchdog ≤ 10,240 MiB covering boot, needles and probes.
- Fit gates checked mechanically before serving quality: VRAM peak, RSS
  peak, needle-in-a-haystack 3/3 at depths 0.1/0.5/0.9 at 131,072 tokens,
  4-concurrent probe, and the served shape read back from the server log.

## The two arms

| Arm | GGUF (repo · file) | Weights | KV | Shape |
|---|---|---|---|---|
| smolswarm-9b-q8-4x131072-kv4 | [HuggingFaceSwarms/SmolSwarm-9B-GGUF](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B-GGUF) · `SmolSwarm-9B-Q8_0.gguf` (sha256 `49dfe7e7…cfa06a77`) | Q8_0 (9.53 GB) | q4_0 K/V | pool 524,288 → 4 × 131,072 |
| gemma4-12b-qat-mtp-q4 (incumbent) | [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) · `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` | QAT UD-Q4_K_XL (6.72 GB) | q8_0 K/V | 2 × 131,072 + MTP draft |

Each arm ran its own frozen recipe: the incumbent with its production
settings (thinking on, temp 1.0 / top_p 0.95 / top_k 64 / rep 1.05), the
swarm with the model card's (thinking off, temp 1.0 / top_p 1.0 /
top_k 40 / min_p 0.0). No arm was re-tuned after numbers were seen.

## Results

| Model | Coding (L1–L5 × 5) | TPS | AgentWorld (14) | VRAM peak |
|---|---:|---:|---:|---:|
| smolswarm-9b-q8-4x131072-kv4 | 69.0 (σ 35.8, min 15) | 29.6 | 30.4 | 15,243 MiB |
| gemma4-12b-qat-mtp-q4 | 100.0 | 78.8 | 38.9 | 11,059 MiB |

- **Fit (declared arm): PASS.** Boots and serves the full declared shape —
  4 slots × 131,072 confirmed from the server's own slot log; needles 3/3;
  4-concurrent probe 4×200; 1,137 MiB VRAM headroom at peak; warm RSS
  9,377 MiB. The 4-agent swarm shape *fits* this card.
- **Quality: FAIL.** Coding mean 69.0 vs 100.0 — the rule demands strictly
  beating the incumbent. The per-iteration spread (90, 100, 50, 15, 90)
  shows instability under the frozen sampling recipe.
- **Latency/AgentWorld: PASS** (for the record): AgentWorld 30.4 ≥
  incumbent 38.9 − 10; mean answer time 16.9 s vs 35.2 s (≤ 2× bar). The
  swarm is fast and cheaper in wall time — it just isn't good enough.

Full mechanical rule application with every number re-read from the
committed artifacts: `verdict.md`. Charts and per-level detail: `REPORT.md`,
`charts/`.

## Verdict

**KEEP `gemma4-12b-qat-mtp-q4-multi2`.** The SmolSwarm swarm shape is
serving-viable on 16 GB (D1+D2 pass), but the quality bar is not met and the
decision rule is conjunctive. A later attempt would be a new pre-registered
ticket — most plausibly re-examining the swarm's sampling recipe, whose
variance (σ 35.8) suggests the recipe rather than the architecture as the
primary suspect. The integration work (preset, routing member, pi-swarm
wiring) was not executed on this outcome.
