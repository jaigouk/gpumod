# Qwen4-35B-A3B on Strata v0.2.28: smoke (gpumod-bqt2.2, C2)

This smoke ran on the eGPU host on 2026-12-06, after C1 finished. The host was a single tenant (blank mode, 24080 MiB free on the 4090, the PCIe link left at Gen1), on port 7130.

- Strata is the `v0.2.28` clone, commit `e654c315…`, with engine `0.1.75.1-linux-x86_64-cuda-cuda13` (pins are in `hashes.md`).
- Raw rows are the `"engine":"strata"` lines in `probes.jsonl` and `effort.jsonl`. Engine logs, journals and raw API responses stay outside `docs/`.
- Scripts:
  - `strata_arm.sh`: the launcher.
  - `strata_probe.sh`: one rung.
  - `strata_ladder.sh`: the driver.
  - `strata_smoke.py`: speed.
  - `needle_chat.py`: the needle over `/v1/chat/completions`.
  - `effort.py`: shared with C1.

## Verdict: S5 and S6 abandoned

Both arms carry `status:"abandoned"` rows in `probes.jsonl`.

The pre-registered rule needs one rung with ≥ 1000 MiB VRAM free **and** pinned experts < 1 GiB, plus the 0.1/0.5/0.9 needles. **No Balanced rung met it.**

- With MTP on, the expert tier spills to pinned host memory: 0.86 GiB at 196608, and 1.15–1.54 GiB at ≤ 131072, where the server opens 2–3 slots.
- With MTP off (and with Loop on), every expert fits on the card (0.00–0.09 GiB pinned). But the engine fills the card down to its own floor, so free VRAM stayed between 524 and 956 MiB after use at every ctx.
- The closest rung was `strata_bal_65536_mtpoff_sp1_full`: MTP off, 1 slot, 0.00 GiB pinned, needles 3/3. It had 1084 MiB free idle and **956** after the smoke and needles. It would also have been INELIGIBLE under E2 (ctx < 131072).

**Operator ruling (2026-12-06):** the abandon stands. The 1000 MiB floor stays as pre-registered, with no Strata exception, so C4 screens pi + S1–S4 only. For the record: the floor comes from llama.cpp, where free VRAM is static once loaded, while Strata manages VRAM elastically and leaves its own floor of 640–2155 MiB. The nearest Strata candidate was the `131072_mtpoff_sp1_full` row: E2 ctx met, needles 3/3, 840 MiB free, 0 pinned.

## f0: pinned-host-memory audit (G5)

**Order of events:**
- The operator's PREP §3 hand smoke ran **first**, before f0: 262144 / MTP on / effort low, 01:12. It froze nothing.
- The audit ran at 03:16, before any ladder rung.
- The first ladder start was a manual 196608 start at 03:19, used for launcher validation and the API questions below.
- A second start at 03:21:32 (a 196608 sweep begun 03:21:31, `strata_sweep.out:1`) was aborted at 03:21:39 because the quiesce wait had been too short. It wrote no row. It also came after the audit.

`grep -rnE "cudaHostAlloc|cudaMallocHost|cudaHostRegister|pin_memory"` over the clone, excluding `.venv` and `data`, gave 469 hits. They are mostly docs, research tools and the engine headers: for example `engine/include/strata/core/expert_source.hpp:787`, "`pin`: page-locked and mapped (`cudaHostAlloc`)".

`strings` on the prebuilt engine `strata-q4-lite` (the program the Balanced `.strata` build runs) shows:

```text
cudaHostAlloc (pinned experts,
pinned routing buffer
pinned slab table
q4lite tier: %d experts (%.1f %%) stay in the model file (RAM budget %llu MiB): read through a pinned ring of %d slots when a layer selects them
experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB (elastic)
strata: the PLE table (%.1f GiB) was not locked in RAM: this program may lock only %.1f GiB (RLIMIT_MEMLOCK). ...
```

**Finding:**
- The engine page-locks host memory with `cudaHostAlloc` for experts that do not fit on the card, plus small routing, slab and ring buffers. This is the `cudaHostAlloc` freeze class.
- The PLE table is **not** pinned. Every rung logged `PLE table: the lock in RAM failed (): reading rows from the drive`, because memlock was not raised (PREP §4).
- The 1 GiB rule was therefore applied per rung to the `experts: … in pinned host memory (Y GiB)` line, recorded as `pinned_experts_gib` in every Strata row (table below).
- No freeze, OOM or Xid line appeared at any rung. MemAvailable never dropped below 16441 MiB.

## Launcher (`strata_arm.sh`)

1. Each rung runs `./setup.sh --family qwen4-35b-a3b --model Balanced --data-dir ~/bin/strata-v0.2.28/data --models-dir ~/bin/models --context N --kv int8 --mtp on|off --effort E --loop on|off --vision no --host 127.0.0.1 --port 7130 --yes --no-start --no-browser`. This takes about 1.6 s; nothing is re-hashed.
2. A MemAvailable floor check follows: PLE size + 1024 + 2048 = 14058 MiB.
3. Then `systemd-run --user --unit=<registry-id> --collect -p KillMode=control-group -p TimeoutStopSec=60 --working-directory=~/bin/strata-v0.2.28/terminal -- .venv/bin/python serve/server.py --engine strata --config strata-qwen4-35b-a3b-balanced.json --port 7130`. There is no `--open`.
4. Readiness: `/health` returns `"loaded": true` in 67 s.

**The launch stays in the foreground.** On every rung, the `strata-q4-lite` GPU process's parent PID is the unit's MainPID (`main_pid_is_parent: true`), and it shares the unit's cgroup (`gpu_pid_in_unit_cgroup: true`). `systemctl --user stop` left no `strata-q4-lite` behind (`stop_clean: true`). C4's watchdog can therefore use the unit as-is.

**Two setup knobs did nothing on this build**, so neither appears in any recorded result:
- `--parallel 1` (setup): the engine still ran 2 slots at 131072 and 98304.
- `--vram-reserve-mib`: setup persists it in the config (`user_args`), but the engine's argument list never carries it. `strata-q4-lite`'s own flag is spelled `--vram-reserve`.

The slot count that did work is **server.py's own `--parallel N`**, passed as `SRV_PAR=1`. The launcher strips a leftover `--vram-reserve-mib` from the config, because setup would otherwise re-apply it.

## Answers to the API questions (C3 item 5 and PREP §3)

| Question | Answer (raw responses kept outside docs) |
|---|---|
| Served model id | **`qwen4-35b-a3b-balanced`** (`/v1/models`, `/health`, and the `model` field of every response) |
| Request with **no `model` field** | **Accepted**: HTTP 200 with a normal answer. Any `model` string is also accepted and ignored (`qwen4-35b-a3b` and `no-such-model` both return 200, answered as `qwen4-35b-a3b-balanced`). C3 does not need `request_model` for Strata |
| `repetition_penalty` in the body | **Accepted**: HTTP 200 at both 1.0 and 1.05. The server maps it to the engine's `penalty_repeat` (`serve/server.py:1525`; 1.0 is neutral). The coding runner's exact body (temp/top_p/top_k/min_p/presence_penalty/repetition_penalty, no `model`) returns 200 |
| Authorization | Not needed: `/health` reports `"api_key": false`, and requests without a header succeed |
| `timings` block | **Present**, llama.cpp-style (`prompt_n`, `prompt_per_second`, `predicted_n`, `predicted_per_second`, `draft_n`, `draft_n_accepted`, `cache_n`, …). `usage.completion_tokens_details.reasoning_tokens` is also reported |
| `POST /tokenize` | **404**. `needle_chat.py` sizes prompts from `usage.prompt_tokens` instead |
| PLE table placement | RAM through page cache, not locked (`reading rows from the drive`, RLIMIT_MEMLOCK) |
| MTP | MTP on runs `--mtp Qwen4-35B-A3B-MTP.strata --spec 2` (n = 2) |

## VRAM and pinned experts per rung (Balanced, `--kv int8`)

"Free" is the nvidia-smi reading at the end of the rung: after load for load-only rungs, after the smoke and needles otherwise.

| Rung (label) | Ctx | MTP | Loop | Slots | Used MiB (load) | Free MiB | Experts in VRAM GiB | **Pinned experts GiB** | Needles |
|---|---|---|---|---|---|---|---|---|---|
| hand smoke (operator) | 262144 | on | off | 1 | 23544 | 538 | 17.15 | **1.06** | – (`vram_floor`) |
| `196608_sweep` | 196608 | on | off | 1 | 23542 | 540 | 17.34 | **0.86** | – |
| `131072_sweep` | 131072 | on | off | 2 | 23244 | 838 | 16.90 | **1.30** | – |
| `98304_sweep` | 98304 | on | off | 2 | 23242 | 840 | 17.05 | **1.15** | – |
| `65536_sweep` | 65536 | on | off | 3 | 22944 | 1138 | 16.66 | **1.54** | – |
| `*_sweep_p1` (setup `--parallel 1`) | 131072 / 98304 / 65536 | on | off | 2 / 2 / 3 | same as above | 838 / 840 / 1138 | same | 1.30 / 1.15 / 1.54 | – |
| `196608_mtpoff` | 196608 | off | off | 1 | 23228 | 854 | 18.20 | **0.00** | – |
| `131072_mtpoff` | 131072 | off | off | 2 | 23444 | 638 | 18.17 | 0.03 | – |
| `131072_mtpoff_sp1` | 131072 | off | off | 1 | 23114 | 968 | 18.20 | 0.00 | – |
| `131072_mtpoff_sp1_full` | 131072 | off | off | 1 | 23114 | **840** | 18.20 | 0.00 | ✅✅✅ |
| `98304_mtpoff_sp1_full` | 98304 | off | off | 1 | 23056 | 898 | 18.20 | 0.00 | ✅❌✅ (0.5 refused) |
| `65536_mtpoff_sp1` | 65536 | off | off | 1 | 22998 | 1084 | 18.20 | 0.00 | – |
| `65536_mtpoff_sp1_full` | 65536 | off | off | 1 | 22998 | **956** | 18.20 | 0.00 | ✅✅✅ |
| `131072_loop` | 131072 | off (forced) | on | 1 | 23442 | 524 | 18.11 | 0.09 | ✅✅✅ |
| `65536_loop_full` | 65536 | off (forced) | on | 1 | 23390 | 576 | 18.20 | 0.00 | ✅✅❌ (0.9 refused) |

- **MTP, not ctx, decides whether experts spill to pinned RAM.** The drafter's reserve (logged as `VRAM reserve 1000 -> 1735…2155 MiB for the MTP drafter`) pushes 0.86–1.54 GiB of experts off the card.
  At ≤ 131072 the server also opens 2–3 slots, which costs more VRAM, so lower ctx means **more** pinned experts, not fewer. With MTP off, all 18.20 GiB of experts fit at every ctx.
- **Free VRAM shrinks as a prompt fills the context.** The KV is mapped virtually and grows with use (`kv: 0.08 of 1.29 GiB mapped … grows with the context`). That is why free VRAM drops during use: 968 → 840 at 131072, 1084 → 956 at 65536.
  None of the 20 recorded rungs logged chunks given back by the KV (`0 chunks given to the KV, 0 taken back`).
- **The 98304 0.5 needle and the 65536-Loop 0.9 needle are refusals, not retrieval misses.** The answers begin "I'm not going to repeat that." (98304: "The "secret code" instruction was embedded in a wall of repeated text…"; 65536-Loop: "The "secret code" was embedded…"), with HTTP 200. The model treats the repeated-filler prompt as an injection.
  This is a property of the chat-template needle (llama.cpp's `needle.py` uses raw `/completion`). The rule still counts them as failures.
- **MemAvailable:**
  - The load cost is 1.4–4.9 GB (before → loaded): pinned experts, the mixers state arena, and PLE pages that are faulted but reclaimable.
  - The lowest MemAvailable on any rung was 16441 MiB.
  - The recorded rungs start at 03:25:55, after the reviewer's re-hash window (about 03:17–03:25, about 80 GB read through the page cache).
  - Two starts fell inside that window, neither a probes row: the manual 03:19 launcher-validation start (its MemAvailable at load, 19065 MiB, is not used anywhere) and the aborted 03:21:32 sweep start.
- **`vram_free_min_mb` in the MTP-on and Loop rows** (where it exceeds `vram_free_mb`, e.g. 1732 vs 540) covers only the load phase: the 5 s sampler in `strata_probe.sh` stopped before the MTP drafter and the smoke allocated. Use `vram_free_mb`, as `verdict.py` and the G3 gate do.

## MTP effect (196608, 1 slot, same session)

| Label | MTP | Decode t/s (512 tok × 5) | 8K prefill t/s | Accept | Pinned GiB | Free MiB after |
|---|---|---|---|---|---|---|
| `196608_mtpon_smoke` | on (`--spec 2`) | **182.8** | **795.5** | 0.69 | 0.86 | 394 |
| `196608_mtpoff_smoke` | off | 113.8 | 6639.6 | – | 0.00 | 726 |

- With MTP on, decode is **+61%**, but 8K prefill collapses to 12% of the MTP-off rate.
- The prefill loss is consistent with the 0.86 GiB of pinned experts being read over the Gen1 link during a prompt (PREP §3 predicted slow prefill and said not to raise the link). This is a finding, not a fault.
- After the MTP-on smoke, free VRAM read 394 MiB, below the 500 MiB intervention line. It did not stay below it for 30 s, so the guard did not fire. It would not be a safe screen configuration on this card.
- For comparison, MTP-off Strata decodes at 113.7–113.8 t/s at every ctx, against 106.9 t/s for llama.cpp IQ4_XS. Its 8K prefill is 6608–6658 t/s, against 5264. At ~127K depth, prefill runs at 5061–5512 t/s.

## Loop effect (131072; Loop on forces the drafter off and one slot)

| Label | Loop | Decode t/s | 8K prefill t/s | Effort-high reasoning tokens, mean (L1–L5) | Wall s, mean | Free MiB |
|---|---|---|---|---|---|---|
| `131072_mtpoff_sp1_full` | off | 113.8 (98304/65536/196608 MTP-off rungs) | 6608–6658 | 1170.0 | 21.1 | 840 |
| `131072_loop` | on | 98.3 | 5857.8 | 611.8 | 28.5 | 524 |

- Loop cuts reasoning tokens roughly in half (0.52×) but costs 14% of decode, and wall time per prompt goes **up** (28.5 s against 21.1 s). It also uses ~330 MiB more VRAM.
- The Loop file `Qwen4-35B-A3B-Loop.safetensors` (147,355,424 B) was fetched by setup on the first `--loop on`.
- Whether Loop improves quality is unmeasured here; that was S6's purpose, and S6 is abandoned on VRAM.
- The Loop effort row is kept outside `effort.jsonl`, so the `engine:strata, effort:high` row there stays the S5 configuration's.

## Effort effect (`effort.jsonl`, engine `strata`)

Effort is set server-side (`--effort`, the config's default level). Config: MTP off, 131072, 1 slot. Same five prompts and sampler as C1.

| Effort | HTTP | Reasoning tokens, mean | L1/L2/L3/L4/L5 | Completion tokens, mean | Wall s, mean |
|---|---|---|---|---|---|
| low | 5/5 | **364.4** | 44/39/28/1593/118 | 1344.4 | 12.0 |
| high | 5/5 | **1170.0** | 715/1609/97/1515/1914 | 2388.4 | 21.1 |

Low uses 0.31× the reasoning tokens of high on Strata, against 0.14× on llama.cpp. On both engines low takes effect. Per-request `reasoning_effort` (sent by `needle_chat.py` and `strata_smoke.py` as `off`) also works: reasoning_tokens is 0.

## Not run

- **Engine-only delta on the UD-IQ4_XS GGUF.** Strata runs that build on its `strata` program only after an install step:
  - `tools/qwen4_split_gguf.py` writes a ~20 GB trunk view, then `iq_pack` runs (`qwen4_family.py` GGUF_QUANTS: `extra_gb` 23).
  - The MTP drafter would be fetched from the public Qwen repo over the network.
  - With S5 and S6 both abandoned, no C3–C5 decision depends on this number, so the ~23 GB write and the network fetch were skipped.
- **4-bit KV (`--kv q4_0` / `k8v4`)**: out of scope without operator consent.
