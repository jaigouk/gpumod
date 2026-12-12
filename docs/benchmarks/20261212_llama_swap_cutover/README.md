# llama-swap cutover: code + pi behind one LAN port (2026-12-12)

Window D of gpumod-no7z.2, on the eGPU host (RTX 4090, PCIe Gen1 pinned). The
integrity check passed before the window, and LAN clients and agents were stopped.

After this window, llama-swap v282 owns LAN `:7140` and routes each request by its
`model` name to one of two gpumod units on loopback:

- the code member, `swift-qwen4-35b-gsq-iq3xxs-xhigh-code` on `127.0.0.1:7145`;
- the pi member, `qwen38-27b-pi-q4xl-mtp` on `127.0.0.1:7121`.

Only one member is resident on the card at a time. Every member start goes through its
own unit, so `ExecStartPre` preflight still runs. The routing file is
[routing/llama-swap.yaml](https://github.com/jaigouk/gpumod/blob/main/routing/llama-swap.yaml).

The cutover took about 90 s of LAN outage. Code moved off `:7140` (blank), the units
were re-rendered, code came up on `:7145`, and `gpumod llama-swap install` took `:7140`.

## Result

No new Xid at any step of any run.

| Check | Result | Evidence |
|---|---|---|
| C4: only llama-swap on the LAN | PASS: `*:7140` is llama-swap; members on `127.0.0.1` | `windowD_run2.log` |
| D1: routing + switch time | PASS: code→pi 71.3 s, pi→code 61.6 s (window C: 61-69 s) | `windowD_run2.log` |
| D2: busy queue | PASS: a 2048-token code stream completes uncut (1969 chunks, 14.2 s); a pi request sent 5 s in waits, then 200 at +85.5 s | `d2_*.json` |
| D3: client gives up while queued | Code stream uncut. The pi client gave up at 20 s, but llama-swap still finished the swap: 90 s later pi was resident with no client, so the next code request paid a ~61 s swap | `d3_*.json`, `windowD_run2.log` |
| D4: start refused | PASS: llama-swap 500 in 0.49 s, 1 start attempt, 0 unit start events; code served afterwards | `d4_pi.json` |
| D5: slot watchdog | PASS: ticks list only the code service (idle, no wedge), before and after a swap; pi is not opted in | `d5_watchdog_ticks.jsonl` |
| D6 (amended): stop llama-swap | Members keep running: code stayed active at 20890 MiB, since v282 does not run `cmdStop` on shutdown. On restart, preload adopts the running member at once | `windowD_run2.log` |
| D7: rollback drill | PASS. Rollback to llama-server on `0.0.0.0:7140` took 72 s; re-apply of the cutover took 71 s, then C4 passed again | `d7_rollback.log` |
| Concurrency through `:7140` | 16 concurrent → 16 × 200 (9.8 s). 40 concurrent → 32 × 200 + 8 × 429. A bearer header is accepted (no keys, ruling L1) | `concurrency*_via_llama_swap.jsonl` |

## What the window found, and the fixes

The first run (`windowD_run1_pi_refused.log`) failed every pi check. Two defects
caused it, both fixed and committed before the re-run.

1. **Pi could not pass the VRAM preflight (gpumod-ubji, `8f1b975`).**
   - Driver 580.196.07 reserves 902 MiB, so an idle card has 23649 MiB free. On
     the previous driver it was 24080.
   - Pi's `vram_mb` (23400) plus the 256 MiB prod margin was 23656, 7 MiB too many.
   - Window C missed this because llama.cpp router mode skips preflight.
   - Re-measured through pi's unit on this driver: peak 22966 MiB, 697 free, over a
     44.6K-token prompt and a 1024-token answer (`pi_vram_measure.log`,
     `pi_vram_samples.csv`). `vram_mb` is now 23330.
2. **A refused start retried forever (gpumod-8o25, `81139ec`).**
   - `RestartSec=30` × `StartLimitBurst=5` > `StartLimitIntervalSec=60`, so the start
     limit could never trip. Pi restarted 15 times until it was stopped by hand.
   - The interval is now 300 s. On systemd 259 a refused unit stops after 5 restarts.
   - Trade-off: gpumod never runs `reset-failed`, so a unit that tripped the limit
     refuses starts for up to 300 s.

The pre-cutover QA ran through a loopback llama-swap shadow (member `cmd` = `sleep`,
proxy to the live code server). It found the v282 per-model `concurrencyLimit` default
of 10, which answers the 11th in-flight request with a 429 at once. The render now sets
32 (`49a86b5`). See `preqa_direct12.jsonl` and `preqa_shadow40.jsonl`.

## Operational notes

- **Clients must send the exact preset id as `model`.** No aliases are configured
  (A1, operator ruling). v282 answers an unknown name with 404 and logs only
  `status=404`, never the name, even at `logLevel: debug`.
- **`gpumod mode switch blank` alone is not isolation.** llama-swap restarts a member on
  the next request. Stop llama-swap first, then blank, as
  [run_window.sh](https://github.com/jaigouk/gpumod/blob/main/docs/benchmarks/20261212_swift_parallel2/run_window.sh)
  does.
- **Rollback:**
  1. `gpumod llama-swap uninstall --yes`, then `mode switch blank`;
  2. code preset back to `port: 7140` with `unit_vars.host: "0.0.0.0"`;
  3. `template install-all --yes`, then `mode switch code`.

  Pi stays loopback-only unless its host is restored too.

Artifacts are in `artifacts/`. Home paths are replaced with `~`; raw logs stay out of
the repo.
