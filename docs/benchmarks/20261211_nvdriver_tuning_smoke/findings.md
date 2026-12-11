# gpumod-erxi.1 — smoke findings (written at spike close)

One model throughout: `qwen38-27b-pi-q4xl-mtp` (UD-Q4_K_XL + pi LoRA + MTP n2), bench
twin config, v1.1.1. Verdict rule pre-written in the ticket; unchanged after the first
probe row.

## Findings

1. **No `-ub` rung is adoptable at ctx 163840 on this card.** ub1024: 8K prefill
   1866.8 vs 1935.6 t/s (−3.5%, wrong direction) and the sampler guard tripped during
   the needle leg (VRAM free 483 MiB for >30 s). ub2048: cannot load at all — cudaMalloc
   OOM on a 912 MiB compute buffer at 22522 MiB weights. → **KEEP default UB=512**;
   the twin/erxi.2 arms need no `-ub` flag.
2. **Clock offsets (moderate tier, gpc=180/mem=1500) are ADOPTED as a kernel-module
   setting** by the pre-written rule (integrity PASS 0 bad bytes before load, 30 min
   soak Xid 0, clean revert verified) — executed in the 2026-12-11 prep window,
   evidence materialized in `offsets_evidence.md`. They ride along with any erxi.2
   preset ADOPT; erxi.2's OFFSETS arm needs an operator flip window (conf +
   initramfs + reboot, ~10 min each way).
3. **Module unload is permanently blocked** (`modprobe -r nvidia_rs` reports "in use"
   with the compute list empty; ~25 invisible kernel refs). Flip/revert always go
   conf + `sudo update-initramfs -u -k $(uname -r)` + reboot.
4. **A new `/etc/modprobe.d/*.conf` is silently ignored until the initramfs is rebuilt**
   (the nvdriver stack loads during the dracut phase). Verify flips via
   `grep -E "Gpc|Mem" /proc/driver/nvidia/gpus/0000:01:00.0/registry` — idle
   nvidia-smi clocks do not show offsets (210/405 regardless).
5. **`mem_clk_offset_mhz` is data-rate MHz**: +1500 requested → +750 on nvidia-smi Max
   Memory (driver applies half internally).
6. **Load timing**: ~67 s page-cold / ~57 s page-warm health-poll startup for the
   16.4 GiB twin load (load_timing.md); page-cache saves ~10 s. The offline
   metadata/shard check re-ran PASS (1 shard, 0 bytes over the 23400 MiB budget).
7. **Boot-race marker hit live** (bead gpumod-phxs): `egpu-verify-link.service` failed
   at boot (ran before the nvidia_rs stack was enumerable) and wrote
   `/run/egpu-link-unsafe`; the operator re-run after boot PASSed and cleared it. The
   follow-up bead stands.

## Consequence for the wave

erxi.2 arms from adopted rows: **OFFSETS only** (no UB arm — nothing adopted; no
COMBINED). The pre-registered erxi.2 rule stands: ADOPT iff mean coding prefill
> 1.05 × 76.1 = 79.9 t/s, coding ≥ 99.0, decode ≥ 71.9 t/s, AgentWorld ≥ 48.2.
