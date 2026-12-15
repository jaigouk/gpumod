# DeepSeek-V4.1-Flash on the eGPU host — feasibility spike (2026-12-14)

Spike question: can DeepSeek-V4.1-Flash-1214 (763.2B MoE, 384 routed experts per layer,
6 active) load, answer coherently, and decode usefully on a 24 GB card behind a PCIe
Gen1 link with ~29 GB RAM? This is a feasibility spike, not the comparison benchmark:
no preset, mode, template or `src/` file is touched, and every probe ran a raw
`llama-server` outside gpumod. Thresholds were pre-registered in
[PREREG.md](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/PREREG.md)
and applied mechanically by
[verdict.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/verdict.py)
over the measured rows in
[artifacts/probes.jsonl](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/probes.jsonl)
(DESK0, P1, P1b).

Computed verdict, verbatim:

```
VERDICT: RUNNABLE-NOT-USABLE GO=no
P2_UNBLOCK=yes
```

- RUNNABLE-NOT-USABLE: the model loads (health OK at the full 163840-token context),
  answers coherently, and no guard trips — but decode is far below the 5 t/s CANDIDATE
  floor.
- GO=no: the follow-up comparison-benchmark ticket stays blocked.
- P2_UNBLOCK=yes: best measured decode 5.747 x the published tandem/llama.cpp ratio
  1.9 = 10.9 ≥ 5.0, so the split-out tandem.cpp P2 spike is unblocked per the D4 rule.

## Measured: P1 vs P1b

Both rows: llama.cpp v1.1.1, `--fit on --lazy-mode on`, ctx 163840, IQ2_XXS, code mode
blanked, isolation restored after each window. P1b adds `--no-op-offload`
(pre-registered: only if P1 was health_ok and ttft_2k_s > 120 — it was, 353.8 s).

| field | P1 (op-offload on) | P1b (op-offload off) |
|---|---|---|
| decode_tps (median of 3) | 4.91 | 5.75 |
| decode_tps reps | 3.86 / 4.91 / 5.42 | 5.05 / 5.75 / 6.15 |
| ttft_2k_s (~2K-token prompt) | 353.8 | 152.7 |
| prefill_tps | 5.55 | 12.85 |
| load_s | 132 | 133 |
| peak_vram_mib | 2426 | 1940 |
| min_memavail_mib | 23156 | 23452 |
| swap_used_delta_mib | 1650 | 1358 |
| peak_psi_io_full / peak_psi_mem_full | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| max_sampler_gap_s | 6.0 | 6.0 |
| guard | none | none |

The dominant single effect was op-offload during prefill: turning it off moved the
~2K-token time-to-first-token from 353.8 s to 152.7 s (prefill 5.55 → 12.85 t/s). The
prefill path was dominated by crossing the CPU-resident routed-expert set per ubatch
over the Gen1 link (see the Gen1 op-offload desk section below). Decode improved too
(4.91 → 5.75), but both arms sit ~10x under the incumbent's decode.

PSI peaks: `peak_psi_io_full` and `peak_psi_mem_full` were ~0 in both rows — there
were no pressure-stall episodes; the slowness is steady-state bandwidth-limited
reading, not host stalls (largest sampler gap 6 s).

## Measured vs desk

Phase-0 desk estimate
([artifacts/desk0.json](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/desk0.json),
measured while the 249 GB download contended the same NVMe, optimistic x2 skew
credit): 5.80 t/s. Best measured decode (P1b): 5.747 t/s. The desk was honest: within
~1% of the best measured arm, and its optimistic posture still correctly classified
the model as sub-CANDIDATE. The post-download header check below confirms the desk0
arithmetic, derived from the allocation table, matches the real GGUF headers.

## Desk: bytes per token

Full GGUF headers of the 6 on-disk files, computed by
[desk.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/desk.py)
into
[artifacts/desk.json](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/desk.json)
(shard 6 is the Engram symlink; its path opens the Engram file):

| tensor class | bytes |
|---|---|
| routed experts `ffn_(gate|up|down)_exps` | 132,073,390,080 |
| shared experts `ffn_*_shexp` | 973,209,600 |
| attention / other backbone | 5,186,519,488 |
| Engram (`per_layer_token_embd`) | 110,595,290,400 |

- `n_expert` = 384, `n_expert_used` = 6, recorded from the metadata keys
  `deepseek41.expert_count` and `deepseek41.expert_used_count` (40 layers).
- Engram rows 768,022,850 (tensor elements // `deepseek41.embedding_length_per_layer_input`
  = 256); `engram_row_bytes` = 110,595,290,816 / 768,022,850 = 144.0 B.
- `bytes_per_token` = 132,073,390,080 x 6/384 + 144.0 = 2,063,646,864 B ≈ 2.064 GB.

These match desk0's allocation-table arithmetic exactly (routed 132,073,390,080 B;
bytes/token 2.064 GB). `desk.py --check artifacts/desk.json` recomputes the
header-derived fields and exits non-zero on mismatch.

## Desk: uniform-routing estimate

- `ssd_seq_mbps` = 6389.1 MB/s, measured on shard 2 (64 x 64 MiB O_DIRECT; the literal
  `dd iflag=direct` is unavailable on this host — uutils coreutils fails it — so the
  equivalent O_DIRECT read was used; see `ssd_method_note` in desk.json).
- (a) cache = MemAvailable at desk time = 21292 MiB. NOTE: this was measured with the
  prod code mode RUNNING (a conservative floor; with code mode blanked the probes saw
  min_memavail 23156-23452 MiB). h = min(1, cache / routed_expert_bytes) = 0.169 →
  estimate (a) = 6389.1e6 / (2.064e9 x (1 − 0.169)) = **3.73 t/s**.
- (b) cache = (a) + spare VRAM (3740 MiB) = 25032 MiB; h = 0.199 → estimate (b) =
  **3.86 t/s**.
- These D1 estimates use the single-skew cache with the code-mode-resident
  MemAvailable, so they sit below desk0's 5.80 optimistic; together they bracket the
  measured best decode of 5.75 t/s.

## Desk: Gen1 op-offload cost

- CPU routed bytes = routed_expert_bytes x (1 − h_b) = 105.8 GB.
- Per-ubatch cost ≈ 105.8 GB / 0.8 GB/s = 132.3 s per 512-token ubatch; a 2048-token
  prompt (4 ubatches) ≈ 529 s.
- Measured: P1 ttft_2k_s = 353.8 s for a 1963-token prompt — same order of magnitude.
  The desk model overestimates the per-ubatch crossing by ~1.5x because `--fit`'s real
  split kept more routed experts cached than the (b) cache model assumes, but the
  direction and the dominance were right: op-offload over Gen1 dominated prefill, and
  P1b (`--no-op-offload`) cut TTFT to 152.7 s.

## Desk: RAMCheck arithmetic

- Model size: 237,307 MiB (6 shards, incl. the Engram symlink target).
- At the shipped default `mmap_overhead_factor` 0.9: 237,307 x 0.9 + 1024 =
  214,600 MiB needed ≈ 7.3x MemTotal (29,353 MiB). A preset at the default can never
  pass, and none is written — the probes ran a raw `llama-server` outside gpumod for
  exactly this reason.
- Factor needed at the desk-time MemAvailable (21292 MiB, code mode running):
  (21292 − 1024) / 237307 = **0.0854**. At the probe-window floor (23452 MiB, code
  mode blanked): **0.0945**.
- Recommendation (input to a possible follow-up only): split MoE is the third RAM
  class (see the OOM-protection research addendum), and the measured behavior here —
  MemAvailable flat at 23.2-23.5 GiB, swap delta 1.3-1.7 GiB, PSI ~0 — supports a
  per-preset factor in the ~0.09-0.10 band, not the 0.9 default. No preset is written
  in this ticket.

## Replacement-bar arithmetic

- Incumbent code model (comparison REPORT): median coding reasoning tokens 831;
  incumbent Tc 12.24 s.
- Replacement bar (pre-registered memory): parity means Tc ≤ 1.05 x 12.24 s, so decode
  must reach 831 / (12.24 x 1.05) ≈ **65 t/s**.
- Best measured decode: 5.75 t/s — ~11x below the bar. Even a CANDIDATE verdict
  (≥ 5 t/s) could not have replaced the code model on speed. GO=no is therefore scoped
  correctly, and a GO=yes comparison would have been a non-replacement
  (quality-ceiling / slow-oracle) role. Code mode stays unchanged either way.

## The 1214 GGUF fact

[artifacts/hf_1214_check.json](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/hf_1214_check.json)
(checked_at 2026-12-14T23:43:55Z): the `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` repo
now EXISTS as GGUFs — 29 .gguf files listed at check time (Q8_0 shards among them).
The spike measured the 1017 GGUFs, whose tensor shapes are identical; moving to 1214
is a file swap and is follow-up material — one variable at a time, on top of an
engine change, never in the same window.

## ssd_read_mbps meter artifact

Both P1 and P1b rows carry `ssd_read_mbps` 0.0. The diskstats meter in
`lib_probe.sh` used regex `^nvme[0-9]+$`, which never matches whole-disk names
(`nvme0n1` — the digits must reach end-of-string only for partition-less controller
names), so it always summed zero. The regex is fixed post-run to
`^nvme[0-9]+n[0-9]+$` and verified live against `/proc/diskstats` (it sums the
`nvme0n1` line). The rows are NOT retro-edited: 0.0 stays as a documented meter
artifact. Those rows were taken while code mode was blanked, so the missing meter was
not masked by concurrent prod reads; the sequential-read speed is covered by the desk
measurements above instead.

## Coherence sandbox false negative

P1's in-window coherence check scored incoherent — a sandbox false negative: bwrap
could not chdir into the host temp directory hidden behind its `--tmpfs /tmp` mount,
so every response scored incoherent regardless of content.
[coherence_check.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/coherence_check.py)
now binds that host directory over the tmpfs (later mounts win) so the runner's
chdir works. Re-evaluated offline on the unchanged P1 rep-1 artifact, the completion
is COHERENCE-OK (all seven `is_prime` asserts pass); the P1 row's `coherent` field
records that re-evaluated result.

## Wiring-defect tally

These defects were found and fixed while wiring the probes (each visible as a guard
or comment in the current scripts):

1. **sourcing** — the probe/window scripts sourced `lib_probe.sh` by a bare relative
   path; resolution now goes through `BASH_SOURCE` with a
   `# shellcheck source=lib_probe.sh` annotation.
2. **preflight VRAM ordering** — the VRAM/compute-PID preconditions ran before
   `window.sh` had blanked the mode and could only fail; `--preflight-only` now skips
   the stateful checks (they run only inside an armed window).
3. **pgrep scoping + bracket** — the compute-PID check originally matched any
   llama-server (including the iGPU Vulkan sidecars) and could match its own grep
   line; it is now `pgrep -f '[l]lama.cpp-v1.1.1.*llama-server'` (bracket trick plus
   engine scoping).
4. **integrity word-split** — the eGPU gate command was invoked unsplit (one word);
   it is now split with `read -r -a EGPU_INTEGRITY_CMD <<< "$EGPU_INTEGRITY"`.
5. **-ngl/--fit contradiction in this build** — passing `-ngl` together with `--fit`
   aborts the load in v1.1.1 ("n_gpu_layers already set by user ... abort" → CUDA0
   OOM); P1/P1b therefore pass no `-ngl` and let `--fit` choose the split.
6. **health_wait dead-PID** — the health loop used to wait out the full 1800 s cap
   after the server process died; it now fails fast when the PID is gone.
7. **write_row argv** — the row writer took its inputs implicitly; the props file and
   the output jsonl are now explicit argv (argv[1] = props, argv[2] = jsonl).
8. **meter field** — the diskstats ssd meter regex, fixed as described in the
   meter-artifact section above.

(The coherence sandbox defect is tallied separately above.)

## Isolation log

Every armed window closed with a `RESTORE OK` line naming the three blocked units —
see
[artifacts/isolation.log](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/isolation.log).
Final state: llama-swap active, the spike port free, and no runtime or persistent
spike drop-in left. Raw probe logs (server, sampler, guards, reps) live under the
gitignored notes directory.

## Bundle index

- [PREREG.md](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/PREREG.md)
  — pre-registered thresholds and rationale; hash-pinned in
  [artifacts/prereg.sha256](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/prereg.sha256),
  every row carries the pinned hash.
- [artifacts/probes.jsonl](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/probes.jsonl)
  — the DESK0, P1, P1b rows.
- [artifacts/sha256_verify.txt](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/sha256_verify.txt)
  — 6x sha256 OK against the HF manifest at pinned revision
  65d53bc8be65123e255ff02f3ded958b6dbf54fd.
- [artifacts/desk0.json](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/desk0.json)
  and
  [artifacts/desk.json](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/artifacts/desk.json)
  — the phase-0 estimate and the post-download header check.
- Scripts:
  [desk0.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/desk0.py),
  [desk.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/desk.py),
  [verify_weights.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/verify_weights.py),
  [hf_1214_check.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/hf_1214_check.py),
  [coherence_check.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/coherence_check.py),
  [verdict.py](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/verdict.py),
  [lib_probe.sh](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/lib_probe.sh),
  [probe_1_llamacpp.sh](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/probe_1_llamacpp.sh),
  [window.sh](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261214_deepseek_v41_flash_spike/window.sh).
