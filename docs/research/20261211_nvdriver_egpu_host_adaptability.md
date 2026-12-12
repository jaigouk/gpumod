# Research: nvdriver (nvidia_rs) system requirements vs the eGPU host (RTX 4090)

**Date:** 2026-12-11
**Spike Ticket:** gpumod-etq5.1 (parent epic gpumod-etq5)
**Status:** Final
**Repo under test:** nvdriver/nvdriver @ `1c3688c9` (master, 2026-12-10), cloned to a scratch dir outside gpumod

## Summary

GO. Every hard requirement for installing `nvidia_rs.ko` on the eGPU host is either
already met or reachable through apt-managed, reversible changes. The Rust kernel module
**builds and passes the repo's own audit gate on the running kernel 7.0.0-44**, the UVM and
modeset bridges pass symbol conformance against the installed stock 580.159.03 (77/77 and
2/2 MODVERSIONS CRC matches), the RTX 4090 (`10de:2684`) is a recognized product with
route `open_and_proprietary_gsp` and is NOT on the legacy PCI blacklist, all four AD102
GSP boot-ucode files extract cleanly from the official 580.196.07 `.run`, and the userspace
version the RTX 40-series path wants (580.196.07) is exactly Ubuntu's candidate package.

The only mandatory system change: **upgrade `nvidia-driver-580` from 580.159.03 to
580.196.07** (apt-managed, version-pinnable, revertible).

## Research Question — answers

### 1. Userspace version requirement

The default `ga10x_gsp=1` path boots GSP-RM from `gsp_ga10x.bin` of **580.178.04 or
580.196.07** only; install.sh warns explicitly when a host has other-version GSP blobs
only (#501). Installed stack is **580.159.03 → NOT acceptable**; the fix is
`apt install nvidia-driver-580` (candidate = `580.196.07-0ubuntu0.26.04.1` from
resolute-updates). Hold with `apt-mark hold nvidia-driver-580` (or equivalent pin) per
epic plan. The bridge conformance gates tolerate the userspace/kmod version skew
(reference 580.178.04, installed 580.159.03: "measured 77/77 CRC matches").

### 2. Kernel build compatibility (7.0.0-44-generic, Ubuntu)

**PASS — measured.** `make modules` built `nvidia_rs.ko`, `nvidia_rs_modeset.ko`,
`nvidia_rs_drm.ko`, `nvidia_rs_peermem.ko`, and both bridges against
`/usr/src/linux-headers-7.0.0-44-generic`. Repo gate
`tools/check_kernel_module.py`: `{"passed": true, "largest_stack": 1016, "ibt_gate_enforced": false, ...}`
(19/19 checks). Host config: `CONFIG_RUST=y` (`CONFIG_RUST_IS_AVAILABLE=y`,
rustc 1.93.1 per kernel build), `CONFIG_MODVERSIONS=y` (bridges handle it, verified),
`CONFIG_X86_KERNEL_IBT` **not set** (the field report ran with IBT enforced; ours is
simpler), `CONFIG_MODULE_SIG=y` but Secure Boot disabled → unsigned module loads fine.
dkms stock module `nvidia/580.159.03` is installed for kernels 7.0.0-44 and -48; the
nvdriver tree also ships `dkms.conf` for automatic rebuilds across kernel updates.

### 3. Module parameters — verified from the built module (`modinfo -p kernel-open/nvidia_rs.ko`)

| Parameter | Default | Notes |
|---|---|---|
| `enable_resizable_bar` | 1 | ReBAR on by default; skipped when BAR1 is claimed by boot fbcon/display |
| `unlock_nvenc_sessions` | 1 | 8-session GeForce cap removed by default |
| `dyn_bar1_p2p` | 1 | Dynamic BAR1 P2P in GSP-RM registry |
| `force_p2p` | 0x11 | Read+Write bitmask; single card → leave at default |
| `disable_cuda_p2` | **0 (opt-in)** | Keep P0 memory clocks during CUDA compute (+~3% BW on 40-series) — our first benchmark opt-in |
| `gpc_clk_offset_mhz` / `mem_clk_offset_mhz` | 0 (opt-in) | VBIOS-clamped GSP-RM VF offsets; **mem is "1000 = +500 MHz real GDDR6"** — halve your intuition when stepping |
| `unlock_tensor_fp32_acc` / `unlock_ada_tensor` | 0 (opt-in) | SM speed-select unlock, pre-GSP path; GSP-RM path on AD102 not applicable |
| `gsp_abi` | 620 default; `580` = 580.178.04 | RTX 40-series on 580.196.07 userspace → use `gsp_abi=580` (auto via 580.196.07 userspace negotiation; verify at install) |
| `driver_version` | auto | per-client NVML/libcuda version string pinning |
| `strict_version_check` | 0 | permissive auto-negotiation |

### 4. Does the 4090 need Zagitta/gpu-unlock for tensor rate?

No. The FP32-accumulate tensor halving (`feat_ss0/ss1` fuses) is a consumer-SKU cap
relevant to AD107-class cards and Blackwell (#449, #173); RTX 4090 (AD102) has
full-rate tensor cores. `unlock_tensor_fp32_acc` targets the pre-GSP path, not our
GSP-RM boot. Out of scope — confirmed.

### 5. What changes that gpumod cares about

| Concern | Finding | Source |
|---|---|---|
| NVML / nvidia-smi | Unmodified stock userspace works over nvidia_rs; `driver_version` string auto-negotiates per open | README; modinfo params |
| VRAM total | Issue #236 measured `total_mem` ~500 MiB lower under nvidia_rs (23.21 GB vs 23.73 GB stock) | #236 body |
| Code-mode budget fit | Stock peak 22968 MiB (20261204 report) vs ~24060 MiB available under nvidia_rs → fits, ~1.1 GiB headroom; **must be re-verified live at install** | arithmetic |
| Pageable UVM/HMM | `pageable_memory_access` 0 under nvidia_rs vs 1 stock (HMM not implemented) — llama.cpp uses pinned/device memory, unaffected | #236 |
| PCIe link reporting | nvidia-smi may report Gen3 max/current under nvidia_rs while real link is Gen4-class; the eGPU host is Gen1-pinned anyway — verify no link renegotiation at install | #236 "Other observations" |
| Display / iGPU | Display + Vulkan embedding/reranking run on the amdgpu iGPU (card0); NVIDIA is compute-only → the unverified AD102 Graphics/Display columns don't apply | machine: `/sys/class/drm` card0 = amdgpu |
| OCuLink Gen1 | Gen1 pin is host-side; nvdriver does not manage the link. Gen1 x16 ≈ 1 GB/s caps PCIe transfer, not mem bandwidth — driver-side gains unaffected | machine: `nvidia-smi -q` Current:1, Max:4 |
| VRAM preflight | gpumod reads NVML/free memory; −500 MiB shift + device-node names (`/dev/nvidia*` bind-mounted real nodes) keep NVML surface identical; verify one service start at install | epic plan |

### 6. Rollback path (see sibling report `20261211_nvdriver_egpu_host_recovery_runbook.md`)

`./uninstall.sh` removes every file install.sh writes; stock driver is re-enabled by
apt (version pin back to 580.159.03 if desired) + `update-initramfs -u` + reboot.
install.sh never deletes stock userspace or the stock dkms module.

### 7. Reboot before final confirmation

Covered by the recovery runbook: modules-load.d re-loads nvidia_rs after reboot; revert
post-reboot = uninstall.sh + apt stock re-enable; emergency = GRUB kernel param
`module_blacklist=nvidia_rs,nvidia_rs_modeset,nvidia_rs_drm,nvidia_rs_uvm_bridge,nvidia_rs_modeset_bridge`
(Secure Boot off → no signature lockout). Display on iGPU keeps the box reachable even
if the NVIDIA stack is dead.

## Options Considered

| Option | Pros | Cons |
|---|---|---|
| A. Upgrade userspace to 580.196.07 + install nvidia_rs (GO) | apt-managed both ways; all gates pass; 4090 verified on silicon (#236); version exactly what the project wants | −500 MiB VRAM shift must be re-verified; kernel updates need rebuild (dkms.conf ships) |
| B. Extract-only 580.178.04 userspace, keep 580.159.03 stack | no apt change | mixed stack vs Ubuntu package manager; more manual, less revertible |
| C. NO-GO / defer | zero risk | forfeits measured gains (cold-start ~9.8×, D2D +14%, P0 clocks +3%) |

## Recommendation

**GO, with conditions** (each is a gate in the install task):

1. Upgrade + hold userspace `nvidia-driver-580 = 580.196.07-0ubuntu0.26.04.1` first.
2. Rollback drill (uninstall.sh + apt re-enable) BEFORE first benchmark.
3. First install boots with `disable_cuda_p2=1` only; offsets only later, small steps.
4. Test-boot GRUB entry (normal boot stays stock) for the first nvidia_rs session.
5. Live-verify code-mode service fits under nvidia_rs VRAM accounting.

## References

- nvdriver/nvdriver master `1c3688c9`: README.md, docs/40-series-notes.md, docs/FIELD-REPORT-rtx-4090-ad102-615.md, install.sh, uninstall.sh
- Issue #236 (RTX 4090 AD102 field report, closed completed) — BAR1 ≥ 512 MiB, boot ucode, 37/37 parity
- Machine evidence: this session's `nvidia-smi`/dkms/config queries; build log `check_kernel_module.py passed:true`

## Follow-up Tasks

- [ ] Task: install + rollback drill + CUDA smoke on the eGPU host (gpumod-etq5.3)
- [ ] Task: A/B benchmark report stock vs nvidia_rs (gpumod-etq5.4)
