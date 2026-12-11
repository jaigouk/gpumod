# Clock-offset smoke evidence — gpumod-erxi.1 (AC-4), materialized 2026-12-11

The offsets flip → integrity → soak → revert cycle **already ran end-to-end in the
2026-12-11 operator prep window** (moderate tier only, R1: gpc=180 mem=1500). Per the
groom decision on the ticket this evidence is materialized here, not re-run; the
machine-local procedure and raw notes live in the gitignored prep notes
(`.notes/2026-12-11/erxi-wave-prep.md` step 2 and `.notes/2026-12-11/20261211-nvdriver-etq53-sudo-prep.md`).

## Flip (moderate tier, 12:07 boot — second reboot after the initramfs finding)

- Options: `disable_cuda_p2=1 gpc_clk_offset_mhz=180 mem_clk_offset_mhz=1500` in a temp
  `/etc/modprobe.d/nvdriver-smoke-offsets.conf`, then `sudo update-initramfs -u -k $(uname -r)`, then reboot.
- **Verified applied** — `/proc/driver/nvidia/gpus/0000:01:00.0/registry`:
  `GpcClkOffsetMhz=180` / `MemClkOffsetMhz=1500`.
- GSP applied gpc **+180 MHz** and mclk **+750 MHz internal** (param unit is data-rate
  MHz; the driver applies half internally — +1500 requested → +750 on nvidia-smi Max
  Memory. Do not "re-derive" the number: +750 displayed = +1500 data rate, as requested).
- nvidia-smi Max Clocks 3285/11251 = base+offset exactly.

## Integrity BEFORE any load

`egpu-link-integrity.sh 32 10` → **PASS, 0 bad bytes** (10 DMA passes, byte-compare clean),
run before the soak load.

## Soak (30 min decode under load)

- `journalctl -k --since "-35 min" | grep -c "NVRM: Xid"` → **Xid count 0**
- No OOM, no throttling anomalies recorded in the prep window.

## Clean revert (12:50 boot)

- Temp conf deleted, initramfs rebuilt, reboot.
- Registry back to `GpcClkOffsetMhz=0` / `MemClkOffsetMhz=0` — **verified**.
- `egpu-link-integrity.sh 32 10` → **PASS, 0 bad bytes** again.
- Prod `qwen38-27b-pi-q4xl-mtp` on :7121 healthy after restore (`/health` → ok).

## Adoption decision per the pre-written rule

Adopt offsets iff integrity PASS + soak Xid 0 + revert clean → **all three met →
ADOPTED (moderate tier)**. Offsets are a kernel-module change, NOT a preset change; they
ride along with any erxi.2 preset ADOPT (they need an operator flip window before the
erxi.2 OFFSETS/COMBINED arms and a revert after, P3).

## Unit facts recorded for the wave (smoke findings)

1. `mem_clk_offset_mhz` is in **data-rate MHz**; the driver applies half internally
   (`patch_control_offsets` multiplies by 500). +1500 requested = +750 on nvidia-smi.
2. **Module unload is permanently blocked**: `modprobe -r nvidia_rs` reports "in use"
   even with the compute list empty (~25 invisible kernel refs; all five bridge modules
   unload fine). Flip/revert therefore always go through conf + `update-initramfs -u` +
   reboot — never module reload.
3. **A new `/etc/modprobe.d/*.conf` is silently ignored until the initramfs is rebuilt**
   (the nvdriver stack loads during the dracut phase, before pivot). No error is logged
   anywhere — verify flips via the proc-registry grep (`grep -E "Gpc|Mem"
   /proc/driver/nvidia/gpus/0000:01:00.0/registry`), never via idle nvidia-smi clocks
   (idle shows 210/405 regardless of offsets).
