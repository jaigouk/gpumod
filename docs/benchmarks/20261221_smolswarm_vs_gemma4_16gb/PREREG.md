# PREREG — SmolSwarm-9B (Q8_0, 4-agent swarm) vs gemma4-12b-qat-mtp-q4-multi2 on the 16 GB dGPU host

Ticket: **gpumod-38l2.1** (spike). This file is committed BEFORE the first result
artifact (commit order provable in git log). The decision rule below is frozen: no
threshold may move after numbers are seen; anything learned mid-run is filed, not
patched in.

## Host under test

RTX 4060 Ti 16 GB (16,380 MiB VRAM), 30 GB system RAM, desktop co-tenancy.
Kernel module: nvdriver (`nvidia_rs`), stock `nvidia.ko` blacklisted/stubbed —
every window starts with the module gate (`lsmod`) and a Xid journal watch
(0 new Xid during windows). Hard caps: llama-server warm RSS peak <= 10240 MiB,
VRAM peak <= 15380 MiB (>= 1000 MiB free of the card), MemAvailable never < 2 GiB.
Desktop baseline re-measured at window start.

The host has ~69 GB of swap: an unbounded allocation thrashes instead of being
OOM-killed and freezes the desktop with no kernel log (observed 2026-12-21 from an
ad-hoc GGUF metadata helper). Every process a window starts runs inside a
memory-capped, swap-free cgroup scope (`scripts/safe-run.sh` /
`systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0`).

## Candidate: SmolSwarm-9B (Qwen3.5-9B self-distilled for 4-agent collaboration)

Repo `HuggingFaceSwarms/SmolSwarm-9B-GGUF`. Text-only arm (`--no-mmproj`).

## Declared arm (operator ruling 2026-12-21) — ONE shape, no fallback ladder

| Field | Value |
|---|---|
| File | `SmolSwarm-9B-Q8_0.gguf` — 9,527,502,048 B (9,086 MiB) |
| sha256 | `49dfe7e7c72abe7e90568b67cc4b803e465381d9e17da195a6f01b66cfa06a77` |
| Quant | Q8_0 (no weights downgrade: the model is already a 9B) |
| `-c` / `-np` | `524288` / `4` → **131072 per agent** (fixed partition; the partition IS the per-agent cap, no `-kvu`) |
| KV | `--cache-type-k q4_0 --cache-type-v q4_0` → 4608 MiB |
| Recurrent state | 192 MiB (48 MiB/slot, f32; context-independent) |
| Projected peak | weights 9,086 + KV 4,608 + state 192 + compute ~700 = **~14,586 MiB** → ~1,794 MiB free |
| Preset / registry id | **`smolswarm-9b-q8-4x131072-kv4`** |

Read the `-c 524288 -np 4` pair as TOTAL pool over 4 slots: `-c` is the pool, the
slot window is pool / parallel = 131072 (llama.cpp: per-slot `n_ctx_seq =
n_ctx / n_seq_max` unless `-kvu`).

Launch shape under test (loopback `:7155`, `GGML_CUDA_NO_PINNED=1`):

```
llama-server --jinja --no-mmproj --n-gpu-layers 999 --flash-attn on
  --cache-type-k q4_0 --cache-type-v q4_0 --ctx-size 524288 --parallel 4
  --ctx-checkpoints 4 --reasoning off --temp 1.0 --top-p 1.0 --top-k 40 --min-p 0.0
  --load-mode mmap --lazy-mode on --alias smolswarm-fit --host 127.0.0.1 --port 7155
```

Thinking is OFF (`--reasoning off`): the model card states SmolSwarm-9B was
trained and evaluated with thinking disabled. Sampler = the model card's
(temp 1.0 / top_p 1.0 / top_k 40 / min_p 0.0).

Pre-registered retry: if the default ubatch OOMs at load, retry ONCE with
`--ubatch-size 256`, recorded in `fit_table.tsv` notes. No other shape change.

## Why this shape — frozen exclusion arithmetic (all Q8_0-weights shapes)

KV geometry (PROJECTED; the window measures): 8 full-attention layers
(`full_attention_interval` 4 over 32 layers; the other 24 are DeltaNet recurrent
layers that carry NO KV cache), 4 kv heads, head_dim 256 → 16,384 elements/token
→ q8_0 17.0 KiB/token, q4_0 9.0 KiB/token, per 524,288-token pool: q8_0 8,704 MiB,
q4_0 4,608 MiB.

| Rejected shape | KV MiB | Projected peak | Free | Why |
|---|---:|---:|---:|---|
| Q8_0 @ pool 1048576 → 4 × 262144, q4_0 KV | 9,216 | ~19,194 | -2,814 | the 262144-per-agent wish: impossible even with quantized KV (q8_0 KV: 17,408 → ~27,386) |
| Q8_0 @ pool 524288 → 4 × 131072, q8_0 KV | 8,704 | ~18,682 | -2,302 | q8_0 KV does not fit (the model card's q8_0-KV recipe is only viable at 4 × 65536) |
| Q8_0 @ pool 524288, K q8_0 / V q4_0 | 6,656 | ~16,634 | -254 | over the card before the 1000 MiB bar applies |
| **Q8_0 @ pool 524288, q4_0 K/V — DECLARED** | **4,608** | **~14,586** | **+1,794** | **the only Q8_0 shape at 131072/agent that fits** |

A mixed KV type `K q5_1 / V q4_0` (+768 MiB → ~15,354 MiB, ~1,026 free) clears
the bar by 26 MiB — inside projection noise. It is NOT declared here; it would be
a fresh ticket, not a mid-window switch.

No fallback ladder: Q8_0 weights only. If the declared arm fails a fit bar or a
decision rule, the outcome is KEEP and the line closes.

## Models compared

| Arm | What | Config |
|---|---|---|
| incumbent | `gemma4-12b-qat-mtp-q4-multi2` (loopback `:7107`) | production preset: QAT UD-Q4_K_XL 6.72 GB + MTP n4, `--parallel 2` (2 × 131072), q8_0 KV, thinking ON, temp 1.0 / top_p 0.95 / top_k 64 / rep 1.05 |
| declared | `smolswarm-9b-q8-4x131072-kv4` (loopback `:7155`) | Q8_0 9.53 GB, `--parallel 4` (4 × 131072), q4_0 KV, `--reasoning off`, temp 1.0 / top_p 1.0 / top_k 40 / min_p 0.0, `--ctx-checkpoints 4` |

## Fit bars and decision rule (frozen)

Fit (the declared arm must pass ALL to enter the bake-off):

- boots under nvdriver at the declared shape; journal shows `n_slots = 4`,
  `n_ctx_slot = 131072`, `kv_unified = 'false'`
- needles 3/3 at depth 0.1/0.5/0.9 at 131072
- 4-concurrent probe 4x200
- VRAM peak <= 15380 MiB AND warm RSS peak <= 10240 MiB AND MemAvailable >= 2 GiB

Decision rule — the declared arm is **ADOPT-candidate** iff ALL of:

- **D1 (serve)**: boots under nvdriver at the declared shape; journal shows
  `n_slots = 4`, `n_ctx_slot = 131072`, `kv_unified = 'false'`; needles 3/3 at
  depth 0.1/0.5/0.9 at 131072; 4-concurrent probe 4x200.
- **D2 (fit)**: VRAM peak leaves >= 1000 MiB free AND warm RSS peak <= 10240 MiB.
- **D3 (quality)**: coding mean (L1-L5 × 5 iterations, fence-v2) > incumbent
  `gemma4-12b-qat-mtp-q4-multi2`'s in-window coding mean. Parity is not enough.
  D3 is where the q4_0 KV cost is judged (the DeltaNet recurrent state stays f32;
  only the 8 attention layers see q4_0 K/V — a hypothesis, never a waiver).
- **D4 (latency / AgentWorld)**: AgentWorld mean >= incumbent's in-window mean - 10
  AND coding Tc (time-to-finished-answer) <= 2.0x incumbent's in-window coding Tc.

**ALL of D1-D4 → ADOPT-candidate; ANY failure → KEEP `gemma4-12b-qat-mtp-q4-multi2`**
(the rule is conjunctive; a partial pass is KEEP). A separate cutover ticket owns
the alias move; this spike never edits routing or modes.

## Paired bake-off (after the fit window passes on the declared arm)

Both arms served in-window, never stored baselines, one resident at a time, 60 s
quiesce between arms, frozen order: **incumbent first, then the declared arm**.
Per arm: one untimed warmup request, coding L1-L5 × 5 iterations (max_tokens
32768, fence-v2 grader), AgentWorldBench n=14, judge `claude -p --model opus`,
SAME domain set asserted for both arms. Truncation checked per response
(`finish_reason`), annotated if seen. Contamination: a foreign compute PID marks
that attempt `*.contaminated` and the attempt reruns after the consumer is removed;
Xid delta > 0 stops the arm.

## Isolation (one owner at a time; the k3s gemma arm is the resident owner)

`flux suspend kustomization apps` FIRST (scaling without it is drift-reverted),
scale the gemma and ASR deployments to 0, poll measured free VRAM (never a timer),
`RefuseManualStart=yes` drop-ins on `gpumod-llama-swap.service` and the gemma
member unit so the router cannot restart a member, restore to DECLARED replica
counts gated on measured free VRAM, `flux resume` + `flux reconcile --with-source`,
restart the router if it was active, assert `:7140` and `:7107` `/health` 200.
Signal-hardened restore with a `RESTORE_ONLY=1` recovery path. Whole-arm RSS
watchdog over boot + needles + concurrency probes (the 2026-12-19 freeze lesson).
Every launched process inside the memory-capped, swap-free scope (see above).

## Measurement discipline

- Every number in the final verdict re-measured at report time from committed
  JSONs / TSV / logs.
- Fit: VRAM peak sampled during load and probes; warm RSS sampled over the whole
  arm; journal `n_slots` / `n_ctx_slot` / `kv_unified` captured verbatim.
- Same host window for both bake-off arms (never a stored baseline).
- No private-infra strings in committed artifacts (blocklist applies; generic host
  naming only).
- Public pages (README.md, REPORT.md) carry no ticket codes; PREREG.md is an
  internal artifact and may.
