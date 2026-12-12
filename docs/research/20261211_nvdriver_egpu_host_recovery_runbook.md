# Research: nvdriver safety drill — non-destructive verification + recovery runbook (the eGPU host)

**Date:** 2026-12-11
**Spike Ticket:** gpumod-etq5.2 (parent epic gpumod-etq5)
**Status:** Final
**Repo under test:** nvdriver/nvdriver @ `1c3688c9`, scratch clone; **zero system writes made** (only repo-local `target/` staging)

## Summary

**The system is recoverable at every stage, including after a reboot.** install.sh
blacklists the stock driver but never deletes it; uninstall.sh removes everything
install.sh writes; the stock driver is an apt package that re-enables with one command;
and the desktop/SSH session lives on the amdgpu iGPU, so the box stays reachable even
if the NVIDIA stack dies at boot. A non-destructive dry-run was completed today:
module build passed the repo audit gate, bridges passed conformance, and the four
AD102 boot-ucode files were extracted to repo-local `target/` (176 KiB) with no
system writes.

## Dry-run results (evidence, no install performed)

| Check | Result | Evidence |
|---|---|---|
| `make modules` on kernel 7.0.0-44 | PASS | `tools/check_kernel_module.py` → `{"passed": true, "largest_stack": 1016, ...}` 19/19 checks |
| UVM bridge + conformance vs installed stock | PASS | 77/77 MODVERSIONS CRC matches (exact-version gate skipped: reference 580.178.04 vs stock 580.159.03) |
| Modeset bridge + conformance | PASS | 2/2 CRC matches |
| AD102 boot ucode extraction | PASS | 4 files from `NVIDIA-Linux-x86_64-580.196.07.run` kernel-open object → `target/firmware/nvidia-rs/580.196.07/ad102/gsp/{bootloader,booter_load,booter_unload,scrubber}-580.bin` (sha256 logged by tool) |
| GSP blob for 580.196.07 | PRESENT | `gsp_ga10x.bin` + `gsp_tu10x.bin` in the official `.run` firmware/ |
| PCI admission for `10de:2684` | ADMITTED | product-matrix row `open_and_proprietary_gsp`; NO legacy-blacklist entry (the `2684` in pci-blacklist.json is **decimal** = device 0xA7C, an unrelated card) |
| Secure Boot | OFF | no MOK signing path needed; install.sh aborts safely when SB is on without a MOK key |

## install.sh → uninstall.sh write/remove map (from source, line-verified)

| install.sh writes | uninstall.sh removes |
|---|---|
| `/lib/modules/<krel>/updates/nvdriver/*.ko` + `depmod` | ✅ same dirs + `depmod` |
| `/etc/modprobe.d/nvdriver.conf` (blacklist stock nvidia*, `install nvidia /bin/false`, alias char-major-195, `options nvidia_rs …`) | ✅ |
| `/etc/modules-load.d/nvdriver.conf` (autoload) | ✅ |
| `/etc/udev/rules.d/70-nvdriver.rules` + reload | ✅ |
| `/etc/systemd/system/nvdriver-devnodes.service` (enabled) + `/usr/local/sbin/nvdriver-bind-dev-nodes` | ✅ |
| optional CDI patch `/usr/local/sbin/nvdriver-cdi-patch` + drop-in `nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf` | ✅ |
| GSP blobs copied into `/lib/firmware/nvidia/<ver>/` (only when missing) | ❌ left (may belong to the stock package) |
| `/lib/firmware/nvidia-rs/**` packs | ⚠ only with `REMOVE_FIRMWARE=1` |
| volta-forever | n/a on this host (no Volta GPU) |

**Not restored automatically by uninstall.sh** (final line of the script says so):
the stock driver must be re-enabled by the package manager, and the initramfs rebuilt
if the distribution caches modprobe.d there.

## Recovery runbook

### 0. Pre-install snapshot (run and store before `./install.sh`)

```sh
apt-mark showhold | tee /var/tmp/nvdriver-snapshot/holds.txt
dpkg -l | grep -E 'nvidia|cuda-drivers' > /var/tmp/nvdriver-snapshot/dpkg-nvidia.txt
dkms status > /var/tmp/nvdriver-snapshot/dkms.txt
sha256sum /etc/modprobe.d/*.conf /etc/modules-load.d/*.conf /etc/udev/rules.d/*.rules 2>/dev/null \
  > /var/tmp/nvdriver-snapshot/conf-sums.txt
lsmod | grep -E 'nvidia' > /var/tmp/nvdriver-snapshot/lsmod.txt
```

### A. Normal revert (nvdriver loaded, before or after reboot)

```sh
cd <nvdriver-clone> && sudo ./uninstall.sh            # UNLOAD=1 default; stops service, unbinds, rmmods, removes files
sudo apt install nvidia-driver-580=580.159.03-0ubuntu0.26.04.1   # or keep 580.196.07 stock (package reinstall re-enables)
sudo apt-mark unhold nvidia-driver-580                # if a hold was added
sudo update-initramfs -u
sudo reboot
```

Note: keeping 580.196.07 stock userspace is also a valid original-ish state (it is
Ubuntu's candidate); the true pre-spike original is 580.159.03.

### B. Reboot happened before final confirmation (nvdriver auto-loaded via modules-load.d)

Identical to A — uninstall.sh works while nvidia_rs is loaded (it unbinds GPUs, checks
`fuser` clients, refuses-or-warns cleanly). After removal + reboot, stock nvidia loads
again because the blacklist is gone and the dkms module is still installed.

### C. Emergency: NVIDIA stack broken/dead at boot (box otherwise fine — display is on the iGPU)

At the GRUB prompt, append to the kernel command line:

```
module_blacklist=nvidia_rs,nvidia_rs_modeset,nvidia_rs_drm,nvidia_rs_peermem,nvidia_rs_uvm_bridge,nvidia_rs_modeset_bridge,nvidia,nvidia_uvm,nvidia_modeset,nvidia_drm
```

Boot → uninstall.sh → apt re-enable → reboot. If even GRUB is inaccessible, boot a
live USB and delete `/etc/modprobe.d/nvdriver.conf`, `/etc/modules-load.d/nvdriver.conf`,
`/etc/udev/rules.d/70-nvdriver.rules`, `/etc/systemd/system/nvdriver-devnodes.service`,
`/lib/modules/*/updates/nvdriver/` on the mounted root.

### D. Test-boot isolation (recommended first session — normal boot stays 100% stock)

Add a GRUB entry (copy of the current one) with:

```
module_blacklist=nvidia,nvidia_drm,nvidia_modeset,nvidia_uvm,nouveau
```

…plus the nvdriver tree installed to disk (modules + conf as install.sh writes them).
Stock loads in the default boot; nvidia_rs loads only in the test boot. Adoption flips
the default entry only after the benchmark verdict. This mirrors issue #236's
time-boxed trial harness (`tools/ada_single_gpu_trial.sh` pattern).

## Damage ceiling and residual risks

- **Failure mode in evidence**: the one observed Ada failure (BAR1 256 MiB EINVAL,
  #236 trial 1) tore down cleanly — fwsec/booter-unload result 0, no taint beyond
  O/E, no stuck tasks. Software failure → GPU unusable until driver swap/reboot, not
  hardware damage.
- **Clock offsets** are VBIOS-clamped through GSP-RM's official interface; no raw
  register overclocking.
- **Process hangs**: a stuck CUDA client can hold nvidia_rs loaded (install.sh/uninstall.sh
  WARN and wait). Mitigation: run benchmarks with no other GPU clients; `sudo fuser -v /dev/nvidia*`
  to find holders.
- **OCuLink Gen1**: host-pinned; nvdriver does not renegotiate the link. Residual check
  at install: confirm link state unchanged post-load.
- **VRAM −500 MiB** under nvidia_rs (#236): code-mode budget still fits on paper
  (~1.1 GiB headroom); live-verify at install; OOM behavior would surface at service
  start, before any data risk.

## Issue/PR sweep for our setup

| Issue | Relevance | Outcome |
|---|---|---|
| #236 (closed completed) | RTX 4090 AD102 verified CUDA; BAR1 ≥ 512 MiB; AD102 boot ucode extraction needed (install.sh does NOT auto-extract) | all follow-ups merged on master except manual extraction step — done in dry-run |
| #501 (README/installer warn) | non-580 GSP blobs trigger WARN | we will have genuine 580.196.07 blobs from the `.run` |
| #178/#133/#177 (module pinning on unload) | stock DRM/modeset pinning during install | install.sh handles with WARN + reboot-clean path |
| #449/#173 (tensor caps) | not applicable to un-nerfed AD102 | out of scope |
| No issue found | describing unrecoverable states on Ada/GeForce | — |

## Addendum (2026-12-11, from the live install drill): two things that look like failures

### 1. Bridge `modprobe: ERROR: ... Exec format error` during install.sh is EXPECTED while stock nvidia is loaded

**Phenomenon.** At the end of a first install (stock nvidia modules still loaded and
owning the GPU), `modprobe` refuses the two bridge modules:

```
modprobe: ERROR: could not insert 'nvidia_rs_uvm_bridge': Exec format error
modprobe: ERROR: could not insert 'nvidia_rs_modeset_bridge': Exec format error
```

**Root cause** (read from the kernel log, not guessed): the bridges deliberately
export the same symbol names as the stock modules they front
(`nvUvmInterfaceAddressSpaceCreate...` for the UVM bridge, `nvidia_get_rm_ops` for
the modeset bridge). The kernel refuses to load a module that exports a symbol
already owned by a loaded module, and modprobe surfaces that refusal as
`-ENOEXEC` / "Exec format error". The module files themselves are fine — vermagic,
MODVERSIONS CRCs and the conformance gates all pass; it is purely the co-residency
with the stock modules.

**Evidence.** `journalctl -k` at install time:

```
nvidia_rs: /proc/driver/nvidia already exists; skipping procfs tree
nvidia_rs_modeset: registered /dev/nvidia-rs-modeset ...
nvidia_rs_uvm_bridge: exports duplicate symbol nvUvmInterfaceAddressSpaceCreate (owned by nvidia)
nvidia_rs_modeset_bridge: exports duplicate symbol nvidia_get_rm_ops (owned by nvidia)
```

**Resolution.** None needed. After the reboot the modprobe blacklist (and
`install nvidia /bin/false`) keeps the stock modules out, the symbols are unowned,
and the bridges load cleanly. install.sh itself prints the companion WARN
("/dev/nvidia* not bound now; ... binds them on the next boot, once the blacklist
keeps stock nvidia out").

**How to tell this apart from a real bridge failure.** Real failures show up in the
kernel log as `Unknown symbol`, `disagrees about version`, `Invalid module format`
(vermagic), or signature errors. A bare `duplicate symbol ... (owned by nvidia)`
pair is the benign co-residency case: reboot, then re-check `lsmod` before
diagnosing anything.

### 2. install.sh copies the GSP blob but NOT the AD102 GSP boot-ucode (known #236 gap, verified in source)

install.sh's firmware loops cover (a) pre-GSP `.fw` packs from
`target/firmware/nvidia-rs/*/*.fw` and (b) `gsp_ga10x.bin` from
`/usr/src/nvidia*/firmware`. They do NOT handle the AD102 GSP boot-ucode `.bin`
files produced by `tools/extract_gsp_boot_ucode.py --chip ad102` — the extraction
runs against the 580 `.run` object (the distro dkms kernel object lacks the needed
symbols), and the outputs must be installed manually:

```sh
install -d -m 0755 /lib/firmware/nvidia/ad102/gsp
install -m 0644 <clone>/target/firmware/nvidia-rs/<ver>/ad102/gsp/*.bin \
  /lib/firmware/nvidia/ad102/gsp/
```

The runtime `request_firmware` names are plain and versionless —
`nvidia/ad102/gsp/{bootloader,booter_load,booter_unload,scrubber}-580.bin` (see
`gsp_ucode.rs` `bootloader_firmware_name()` / `booter_firmware_names()` and the
`ga10x_gsp.rs` scrubber fallback path). Skipping this step reproduces the
clean-teardown GSP-boot failure shape documented in issue #236 trial 1, on every
reboot. Note the uninstall leaves `/lib/firmware/nvidia/ad102/` in place — only
REMOVE_FIRMWARE-style nvidia-rs packs are cleaned, so re-installs after the first
don't need this step again unless the directory is manually cleaned.

### 3. After uninstall.sh, the initramfs may still resurrect the nvdriver stack at boot

**Phenomenon (observed live in the drill).** uninstall.sh removed every file it
wrote (verified: modprobe.d, modules-load.d, udev rules, devnodes service,
`/lib/modules/*/updates/nvdriver/` all gone) — yet after the reboot the
nvidia_rs family was loaded again, and in a broken half-state: the udev rules
were gone so `/dev/nvidia*` was never bound, `nvidia-smi` failed, and the stock
stack was kept out by nothing in particular — the GPU was simply unusable for
CUDA until another reboot.

**Root cause.** On this distribution `update-initramfs` is a dracut wrapper, and
an initramfs regeneration that happened *while the nvdriver configuration was
present* baked `/etc/modules-load.d/nvdriver.conf` (and the module files) into
the image. uninstall.sh does not regenerate the initramfs, so the next boot
loads the nvdriver stack straight out of the stale image, bypassing the fact
that its on-disk support files no longer exist.

**Rule.** After `./uninstall.sh`, ALWAYS run `update-initramfs -u -k $(uname -r)`
and verify `lsinitrd /boot/initrd.img-$(uname -r) | grep -c nvdriver` returns 0
before rebooting. The symmetric rule also holds: after install.sh, regenerate
the initramfs so the *intended* stack (and the stock blacklist) is what boots.
The runbook §A already lists `update-initramfs -u` — this addendum explains why
it is not optional bookkeeping but the difference between a clean revert and a
zombie driver boot.

### 4. install.sh must run from the user session, not a bare root shell

**Phenomenon (observed live).** Running `./install.sh` from a root shell failed in
the build phase with `/bin/sh: 3: : Permission denied` building the Rust rlibs —
an empty command name, i.e. the resolved `$(RUSTC)` was empty. utils.mk resolves
the rust toolchain via `$(HOME)/.cargo/bin` and `rustup which`, and root's home
has neither (the toolchain lives in the user's rustup home). Earlier root-shell
runs only "worked" because the rlibs already existed from a user-session build
("Nothing to be done"), which masked the issue until a clean target forced the
rustc invocation.

**Rule.** Run install.sh and uninstall.sh from the normal user session (the
scripts call sudo internally for the privileged steps). A bare root shell can
install already-built artifacts but cannot rebuild them.

## Recommendation

**GO** for the install task (gpumod-etq5.3), with the rollback drill as its first gate
and the test-boot GRUB entry as the first session. All evidence above was collected
without a single system write.

## References

- install.sh / uninstall.sh @ `1c3688c9` (quoted logic in main research report)
- Issue #236 (trial harness + clean-teardown evidence)
- Sibling report: `docs/research/20261211_nvdriver_egpu_host_adaptability.md`

## Follow-up Tasks

- [ ] gpumod-etq5.3 — install + rollback drill + CUDA smoke (created)
- [ ] gpumod-etq5.4 — A/B benchmark report (created)
