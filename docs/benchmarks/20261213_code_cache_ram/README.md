# Code member prompt cache: an explicit `--cache-ram` (gpumod-m8gu)

> **Status: pre-registered (2026-12-13).** The arms, the workload and the decision rule are
> fixed in [PREREG.md](PREREG.md), which was committed before any GPU arm ran. The results and
> the decision are added below after the window.

## Question

The code member (`swift-qwen4-35b-gsq-iq3xxs-xhigh-code`, `--parallel 2 -kvu`) runs
llama.cpp's host-RAM prompt cache at the 8192 MiB default, and on 2026-12-13 that cache sat at
its cap under multi-client use. Its entries are anonymous RAM that preflight RAMCheck does not
count. Which explicit `--cache-ram` should the member pin: 8192, 4096 or 0?

## Method

See [PREREG.md](PREREG.md). The scripts are [run_window.sh](run_window.sh) (isolation, arms,
watchdog, restore) and [measure.py](measure.py) (arm argv, workload, closing 16-client check,
decision rule). The pure parts of `measure.py` are pinned by
`tests/unit/test_bench_code_cache_ram.py`.
