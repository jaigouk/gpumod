# Swift GSQ-RCO IQ3_XXS smoke — 2026-12-12 (gpumod-n34r)

Host: RTX 4090 24564 MiB (eGPU, PCIe Gen1), 28.7 GiB RAM. Driver: **nvidia_rs 0.2.0 +
580.196.07** (the 20261210 ISTA ladder ran on stock 580.159.03). llama.cpp
`~/bin/llama.cpp-v1.1.1`. Hashes: [hashes.md](hashes.md) (Swift @ `a8525bde`, both OK).

Isolation for every run: prod unit blocked (RefuseManualStart drop-in, refused-start
verified), mode `blank` (iGPU sidecars inactive, no compute PIDs), eGPU integrity check
PASS (0 bad bytes), MemAvailable ≥ 2 GiB, separate tmux `monitor` with a kernel Xid tail.
Prod was restored with `gpumod mode switch code` after each run; :7121 healthy each time.
Kernel Xid lines this boot: 2 before the smoke, 2 after (every row has `xid_delta` 0).

Driver: [run_smoke.sh](run_smoke.sh) → [ladder.sh](ladder.sh) → [probe.sh](probe.sh) /
[arm.sh](arm.sh) (`gsq` = ISTA, `swift` = Swift; both share the ISTA Q8_0 n-gram table
via `--ple`, no copy). Rows: `probes.jsonl`, `effort.jsonl`, `longgen.jsonl`,
`recall.jsonl`. Raw logs: `.notes/2026-12-12/swift-raw/` (outside docs/, absolute paths).

## Timeline and deviations

1. **00:11 phase 0, Swift r0 at 524288 (no MTP):** ok, `offloaded 42/42 layers to GPU`,
   `appended extra GGUF shard …ngram-Q8_0`, 0 OOM, peak 22836 MiB, **827 MiB free**
   (< 1000; ISTA at 524288 had 1204 free on 580.159.03). **Edge case 1 fired**. The
   script stopped before any adopted row and restored prod.
2. **00:15 D1 S-h at 458752 (Edge case 1 ctx):** ok, 1925 MiB free, needles 0.1/0.5/0.9
   found, long-gen 8192/limit at 132.5 t/s. Mid-smoke the operator set a ≥ 160K-context,
   no-quality-or-speed-loss requirement (README amendment A1). They asked whether
   262144 + MTP n1 fits, so probe M ran next (ladder `.order_m_first` sentinel). This row
   was later set `adopted: false` with a `superseded` note; its measured values are
   unchanged. Its effort and long-gen rows carry the same `superseded` tag.
3. **00:30 probe M at 262144** (below). n1 fits with 3259 MiB free for both weights, so per
   the operator's rule **the adopted block became 262144 + MTP n1 (KVD q8_0)** for all
   three arms. K's id became `qwen4-35b-gsq-iq3xxs-xhigh-mtp`, and its two M rows' `arm_id`
   tags were relabelled from the interim `…-458k` (`arm_id_relabel` field).
4. **00:42–01:20 D1 S-h, D2 S-x (+ recall), D3 K (+ recall)** at 262144 + MTP n1, each
   with `ADOPTED=1 NEEDLE=1 EFFORT_RUN=1 LONGGEN=1`.

## Adopted rows (262144 + MTP n1, q8_0 K/V + draft KV, lazy mmap, `--parallel 1`)

| arm | id | VRAM peak / free | decode 8K smoke | accept | needles 0.1/0.5/0.9 | long-gen 8192 | MemAvail drop | 8K RSS |
|---|---|---:|---:|---:|---|---:|---:|---:|
| S-h | `swift-qwen4-35b-gsq-iq3xxs` | 20422 / 3241 | 161.4 | 0.778 | ✓ ✓ ✓ | 168.2 t/s, limit | 9278 | 1178 |
| S-x | `swift-qwen4-35b-gsq-iq3xxs-xhigh` | 20422 / 3241 | 162.5 | 0.778 | ✓ ✓ ✓ | 167.9 t/s, limit | 9018 | 2338 |
| K | `qwen4-35b-gsq-iq3xxs-xhigh-mtp` | 20422 / 3241 | 157.8 | 0.738 | **✗** ✓ ✓ | 153.8 t/s, limit | 9720 | 2204 |

All three: status ok, 42/42 offload, 1 PLE load line, 0 `cudaMalloc failed`, KV
2720 + 680 MiB (+ 272 + 68 MiB draft) at 262144. Presets: `vram_mb: 20750` (peak + 328, the
ISTA margin), `mtp_vram_included: true` (embedded head inside the measured peak).

**K's 0.1-depth needle miss:** at 260081 prompt tokens, with the needle about 234K tokens
back, ISTA's answer degenerated to `3333…` (1024 tokens, 37 t/s). Swift found the same
depth on the identical block. It was not retried: a retry would mean a second adopted
row and picking the better result. E2 is a challenger rule and K is never adoptable, so
this is a reported finding only (G4 records K's needles instead of requiring them).

## Effort rows (L1–L5, QWEN4_THINKING, max 32768; HTTP 200 for all)

| arm | effort | reasoning tokens (mean) | completion tokens (mean) | wall s / level |
|---|---|---:|---:|---:|
| S-h | high (template default) | 826.4 | 1876.6 | 11.9 |
| S-x | xhigh | 971.4 | 1839.0 | 11.9 |
| K | xhigh | 1278.4 | 2478.6 | 15.4 |

Swift xhigh uses **24% fewer reasoning tokens** than ISTA xhigh on the same block
(971.4 vs 1278.4; the card claims 48–54%), and 26% fewer completion tokens. For
reference, pi's Tc is 6.14 s (20261211 nvdriver report). These single-shot walls are not
the screen's Tc, but they put Swift around 2× pi.

## Probe A — MTP at 262144 (descriptive; EFFORT=xhigh, smoke only)

| weights | nmax | VRAM free | decode | prefill 8K | accept |
|---|---:|---:|---:|---:|---:|
| Swift | 0 | 5229 | 137.1 | 4652 | – |
| Swift | 1 | 3259 | 161.9 (+18.1%) | 4245 (0.91×) | 0.778 |
| ISTA (K) | 0 | 5229 | 137.1 | 4684 | – |
| ISTA (K) | 1 | 3259 | 157.6 (+15.0%) | 4241 (0.91×) | 0.738 |

The MTP head (blk.40) is unchanged in Swift, yet it accepts more drafts on Swift's
weights. On the old driver, ISTA n1 at 393216 measured +7.1% / accept 0.738 with only
768 MiB free.

## Probe B — exact records recall (descriptive; thinking off, temp 0)

| arm | ~120K (118365 tok) | ~222K (223330 tok) | ~240K (241403 tok) | prefill t/s |
|---|---|---|---|---|
| S-x | ✓ | ✓ | ✓ | 3233 / 2654 / 2541 |
| K | ✓ | ✓ | ✓ | 3360 / 2667 / 2566 |

Targets are 120000, 240000 and ctx − 40000 = 222144. All 6 answers are exact and
`xid_delta` is 0. The external guide's 435K failure point lies beyond this block's
context, so it was not tested here.

## Preflight (unchanged from ISTA)

RAMCheck size (14818 + 20752) = 35570 MiB for both weights (Swift shard 1 is 64 B smaller
than ISTA's and floors the same). Factor 0.35 → 13473 MiB required. That covers the largest
measured MemAvailable drop (9720 + 1024) and the prompt-cache worst case
(8192 + 2338 + 1024 = 11554), and stays below the lowest idle MemAvailable seen
(23171 MiB). The pin tests assert all three.
