# Real-unit smoke (gpumod-q545.3, epic steps 6-7)

2026-12-04, eGPU host, blank GPU (24080 MiB free), presets as committed.

Step 6:

- `uv run gpumod template install-all --yes` → 81 units installed, daemon-reload done.
- `uv run gpumod doctor offload` → OK. All three arms pin `n_gpu_layers: 999`, so none of them is an audited AUTO-layer preset.
- `uv run gpumod preflight all --service-id <arm>` → exit 0 for all three arms.

Step 7: `gpumod service start <arm>`, poll `/health`, read VRAM, then stop. gpumod keeps a 10 s
quiesce period after stopping a heavy GPU service, so wait at least that long between arms.

| Arm | /health | VRAM used after load | Smoke-ladder probe, same config |
|---|---|---|---|
| qwen4-35b-a3b-iq4xs | ok | 22836 MiB | 22836 MiB (`ctx_212992_n0` load; log: offloaded 42/42) |
| qwen4-35b-a3b-iq4xs-nothink | ok | 22836 MiB | 22836 MiB (`adopt_nothink` load) |
| qwen38-27b-pi-q4xl-mtp-nb | ok | 22886 MiB | 22886 MiB (`pi_twin_v111` load; log: offloaded 66/66 + 66/66) |

Full offload on the real units: v1.1.1 at the default verbosity (3) does not print the
`offloaded N/N layers` line to the journal (the ladder ran with `-lv 4`). The evidence is instead
that the VRAM used is byte-identical to the probe at the same config, and that probe's log shows
N/N. The journal does show `n_ctx_slot = 212992` and `listening on http://127.0.0.1:7126`.
It also shows `model has unused tensor blk.40.nextn.*`: the embedded MTP layer is skipped,
as intended without `--spec-type draft-mtp`.
