---
title: Create or change a preset or mode
description: The canonical how-to for adding or editing a gpumod preset or mode on the eGPU host — upstream recipe, llama.cpp v1.1.x flags, measured-peak VRAM sizing, the fit test, llama-swap routing and going live.
last_reviewed: 2026-12-13
---

# Create or change a preset or mode

This is the one procedure for adding a new preset, changing an existing one, or
bundling presets into a mode. Other docs own the facts it relies on and link
here instead of repeating the steps:

| Topic | Owner |
|---|---|
| YAML schema, defense flags, MTP contract, RAMCheck factors | [Presets Reference](presets.md) |
| Commands and flags | [CLI Reference](../getting-started/cli.md) |
| Environment variables | [Configuration](../getting-started/configuration.md) |
| Design (preflight, watchdog, llama-swap router) | [Architecture](../architecture/index.md) |

The numbers below describe the **eGPU host** (RTX 4090, 24 GB). A preset for the
benchmark host (RTX 4060) needs that host's own measured idle free VRAM.

---

## 1. Start from the upstream recipe

- Start from the **upstream recipe**: the model card or the Unsloth recipe,
  verbatim. If a proven preset for the same model already exists, reproduce
  that one verbatim first.
- Change **one variable at a time**, and measure after each change. Confounded
  A/B swaps produce false fixes.
- Garbage output (`<unused49>`, broken tool calls) usually means a stale GGUF.
  Re-download it and check the HF commit date and the LFS sha256 before you
  debug flags.
- Do not blame the hardware first. eGPU link, PCIe generation, driver and CUDA
  toolkit were all chased and all wrong in the 2026-07-17 investigation.

The Gemma 4 section of the project's `.claude/CLAUDE.md` is the worked example
of this rule (minimal QAT recipe; MTP adds only two flags).

---

## 2. Host facts (eGPU host)

| Fact | Value | Where it comes from |
|---|---|---|
| NVIDIA driver | 580.196.07 with the `nvidia_rs` module | `nvidia-smi` |
| Driver reservation | 902 MiB of the 24564 MiB card | measured 2026-12-12 |
| Idle free VRAM | **23649 MiB** (it was 24080 on the previous driver) | measured 2026-12-12 |
| Production preflight margin | `GPUMOD_VRAM_SAFETY_MARGIN_MB=256` | `~/.config/environment.d/gpumod-vram-margin.conf` |
| Code default margin | 512 (`DEFAULT_SAFETY_MARGIN_MB`, `vram_safety_margin_mb`) | `src/gpumod/preflight/vram_check.py`, `src/gpumod/config.py` |

The production margin `GPUMOD_VRAM_SAFETY_MARGIN_MB` is 256 on this host. It is
set in `~/.config/environment.d/`, which the systemd user manager reads at
start, so the unit's `ExecStartPre` preflight sees it. A shell `export` does
not reach the unit. Check the live value with:

```bash
systemctl --user show-environment | grep GPUMOD_VRAM_SAFETY_MARGIN_MB
```

The CLI shell you run `gpumod` from must see the same value (log in again
after editing `environment.d`, or export the same number in that shell).

**Source of truth:** `tests/unit/egpu_vram_budget.py`
(`IDLE_FREE_MB_CURRENT_DRIVER`, `PROD_VRAM_MARGIN_MB`). A driver change edits
that file and this table, nothing else. `tests/unit/test_docs_preset_workflow.py`
fails when the two disagree.

---

## 3. The llama.cpp binary and v1.1.x semantics

### Which binary runs

The unit's `ExecStart` resolves the binary in this order:

1. `unit_vars.llamacpp_bin` in the preset (a per-preset pin)
2. `settings.llamacpp_vulkan_bin` (only for `unit_vars.backend: vulkan`)
3. `settings.llamacpp_bin` (env `GPUMOD_LLAMACPP_BIN`, then the DB setting,
   then `llama-server` on `PATH`)

Current presets pin llama.cpp v1.1.x builds side by side, for example
`llamacpp_bin: $HOME/bin/llama.cpp-v1.1.0/build/bin/llama-server`. Confirm the
build before you measure anything:

```bash
$HOME/bin/llama.cpp-v1.1.0/build/bin/llama-server --version
```

### GPU layers: write `n_gpu_layers: 999`

- Write `n_gpu_layers: 999` for a full offload. 999 is clamped to the real
  layer count by every llama.cpp version.
- In llama.cpp v1.1.x, `-1` means **AUTO**: it hands the layer count to
  `--fit`, which may silently leave layers on the CPU (measured: a 27B loaded
  7987 of 15947 MiB and decoded at 2.07 t/s). `n_gpu_layers: -1` in the
  `unit_vars` key is only safe because the template rewrites that one key to
  999.
- Never put `-ngl -1` or `--n-gpu-layers -1` in `extra_args` or on a bare
  `llama-server` command line. The template does not rewrite `extra_args`, so
  that reaches llama.cpp as AUTO.
- With a draft file, also add `--n-gpu-layers-draft 999`.
- After the first start, confirm the load log says `offloaded N/N layers to GPU`
  for the target (and the drafter):

```bash
journalctl --user -u <id>.service | grep -i 'offloaded'
```

### MTP (multi-token prediction)

- MTP is `--spec-type draft-mtp --spec-draft-n-max N` in `extra_args`
  (start at 2; the best N is hardware-dependent).
- With a separate draft file, add `-md <drafter.gguf>` (alias
  `--model-draft` / `--spec-draft-model`). Then `vram_mb` must include the
  drafter, its KV cache and draft scratch; preflight charges nothing extra.
- With an MTP head embedded in the GGUF and no draft file, preflight adds a
  1500 MB overhead unless `unit_vars.mtp_vram_included: true`. Set that key
  only after a measured peak (section 5) that includes the head.
- The full contract is in
  [Presets Reference, Preflight VRAMCheck and MTP accounting](presets.md#preflight-vramcheck-and-mtp-accounting).

### KV cache

`kv_cache_per_1k` is measured, not estimated, and carries a dated comment, for
example `kv_cache_per_1k: 20  # measured 2026-12-03`. The bench-preset tests
require the `# measured` comment. Before the first measured peak exists (a
brand-new preset, section 5), write an estimate from the GGUF metadata and
mark it as such, for example `kv_cache_per_1k: 110  # estimated from GGUF
metadata, not measured yet`, and replace it with the measured value and dated
comment after section 5.

---

## 4. Write the YAML

- **Schema:** [Presets Reference, Preset YAML schema](presets.md#preset-yaml-schema).
- **id:** 1-64 characters from letters, digits, `-`, `_` and `.`; starts with a
  letter or digit; no leading, trailing or doubled dot. It becomes
  `<id>.service`, so it must not collide with another user unit or with
  gpumod's own infrastructure names (`mcp-server`, `slot-watchdog`,
  `llama-swap` and their `gpumod-*` unit stems).
- **port:** a free port. The template binds `--host 127.0.0.1` by default; keep
  it on loopback. LAN clients reach it through llama-swap (section 8).
- **Model paths:** GGUF files under `$HOME/bin/models/`, written with `$HOME`.
- **Header comment:** the ticket id, the upstream recipe you started from, and
  each measurement (date, peak MiB, context, prompt length).
- **Provisional `vram_mb`:** pick a value that lets real preflight pass on an
  idle card (`vram_mb + MTP overhead + 256 <= 23649`) so you can start the unit
  and measure. Replace it in section 5. For a brand-new model, get the starting
  number from the model registry: `gpumod model register <name> --source gguf
  --file-path <path>`, then `gpumod model info <name> --context-size <ctx>`. It
  reports the Base VRAM (weights only); for GGUF-sourced models it shows no
  KV/1k (`-`), so add your own KV estimate (section 3) and roughly 300 MB of
  compute buffers, then round up. The registry number is a starting point only
  — section 5's measured peak replaces it. `gpumod model remove <name>` deletes
  a scratch registry row.

Example (from `presets/llm/qwen38-27b-pi-q4xl-mtp.yaml`):

```yaml
vram_mb: 23330  # measured 2026-12-12
kv_cache_per_1k: 20  # measured 2026-12-03
unit_vars:
  n_gpu_layers: 999
  flash_attn: true
  llamacpp_bin: $HOME/bin/llama.cpp-v1.1.0/build/bin/llama-server
  extra_args: >-
    --parallel 1
    -md $HOME/bin/models/Qwen3.8-27B/mtp-Qwen3.8-27B-Q4_0.gguf
    --n-gpu-layers-draft 999
    --spec-type draft-mtp --spec-draft-n-max 2
```

---

## 5. Measure the peak, then size `vram_mb`

`vram_mb` comes from a peak measured on the current driver, through the real
unit, with real preflight. No file-size formula, no "start small and
increase".

1. **Isolate the card.** Stop LAN clients and long-running agents that talk to
   GPU-backed endpoints. Stop llama-swap **first** (it would restart its
   preload), then blank the mode:

   ```bash
   systemctl --user stop gpumod-llama-swap.service
   gpumod mode switch blank
   nvidia-smi --query-gpu=memory.used,memory.free --format=csv
   ```

2. **Start through gpumod**, with real preflight and no margin override:

   ```bash
   gpumod service start <id>
   ```

   If preflight refuses the provisional `vram_mb`, lower the provisional
   `vram_mb` (or the context), not the margin.

3. **Sample and load.** Sample VRAM every 200 ms while you send a
   near-full-context prompt and a long answer:

   ```bash
   nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 \
       > /tmp/vram-<id>.csv
   ```

   The peak is the maximum of that file.

4. **Size it:** `vram_mb = ceil10(peak + 300)`, that is, peak plus 300 MiB
   rounded up to the next multiple of 10. The fit tests pin
   `peak + 300 <= vram_mb <= peak + 400`. Record the peak and date in the
   preset header and write `vram_mb: <n>  # measured <YYYY-MM-DD>`.

5. **Restore:** stop the service, `gpumod mode switch code` (or the mode you
   left), start llama-swap again
   (`systemctl --user start gpumod-llama-swap.service`), and check that the
   LAN port answers.

**Host RAM: the prompt cache (`--cache-ram`).** VRAM is not the only budget.
llama-server keeps a host-RAM prompt cache, sized by `--cache-ram N` in MiB
(default 8192 on v1.1.x; `0` disables it, `-1` removes the cap). Its entries
are anonymous memory, not reclaimable page cache, and preflight RAMCheck does
not count them: RAMCheck checks `model_size × factor + 1024 MB` once, at start.
With `--parallel N -kvu`, `--cache-idle-slots` (on by default, and it needs
cache-ram) saves an idle slot's state to this cache when another request
takes the slot. That is what makes a resumed conversation cheap, so
`--cache-ram 0` re-prefills every resumed conversation. A multi-slot serving
preset therefore pins `--cache-ram` explicitly in `extra_args`, sized against
the host's MemAvailable and not left at the default. The code member pins
`--cache-ram 4096`, measured in
`docs/benchmarks/20261213_code_cache_ram/README.md` (gpumod-m8gu). Bench presets keep the
default, so that their arms stay comparable.

Runs longer than a few minutes follow the tmux rule in the project's
`.claude/CLAUDE.md` ("Running Long Benchmarks"): one session for the run, a
separate one for `nvidia-smi`, `journalctl` and `free -h`.

---

## 6. Add the fit test

Every new eGPU-host preset gets `tests/unit/test_preset_<id>.py` that pins the
measured peak and checks the real preflight budget against the shared helper
in `tests/unit/egpu_vram_budget.py`. Pattern
(`tests/unit/test_preset_bench_pi_options.py`):

```python
from tests.unit.egpu_vram_budget import (
    IDLE_FREE_MB_CURRENT_DRIVER,
    prod_preflight_required_mb,
)

# _PRESET (the YAML path) and _raw() (its parsed dict) as in the pattern file.
_PEAK_MB = 22966  # measured 2026-12-12 through the unit


def test_vram_mb_matches_measured_peak() -> None:
    assert _PEAK_MB + 300 <= _raw()["vram_mb"] <= _PEAK_MB + 400


def test_vram_fits_current_driver_prod_margin() -> None:
    service = PresetLoader().to_service(PresetLoader().load_file(_PRESET))
    assert prod_preflight_required_mb(service) <= IDLE_FREE_MB_CURRENT_DRIVER
```

`prod_preflight_required_mb(service)` is `vram_mb + MTP overhead + 256`,
exactly what production preflight requires free. Never compare against a
hard-coded idle-free value or the code-default margin.

---

## 7. Register the preset and go live

- **Where it lives:** `presets/llm/<id>.yaml`, or a directory listed in
  `GPUMOD_EXTRA_PRESET_DIRS` (`:`-separated; set it in the environment every
  gpumod process sees). A directory that is not listed there is dropped by the
  next sync.
- **A syncing CLI call takes the edit live.** `gpumod preset sync`,
  `gpumod service start`, `gpumod mode switch` and most other commands sync the
  working-tree YAML into the DB and re-render the unit. So an edit to a
  production preset goes live at the next start or mode switch: park
  production edits until you have a GPU window.
- **Verify the sync took:** `gpumod service status <id>` (or
  `gpumod service list --json`, which carries the ids — the `service list`
  table shows display names only). Do not judge by the sync summary's
  `inserted` counter: an insert through an extra preset dir is currently
  reported as `unchanged` (gpumod-iqxz.1).
- **Re-render everything** to catch preset-matrix bugs the unit tests miss:

  ```bash
  uv run gpumod template install-all --yes
  ```

- **Restart policy:** llamacpp units use `Restart=on-abnormal`. A refused start
  (preflight, bad args, load failure) is **not** retried; the unit stays
  `failed`. `gpumod service start` and the llama-swap member `cmd` reset a
  `failed` unit before starting it. A crash by signal (abort, OOM kill) is
  still retried.
- **Slot watchdog (opt-in):** production presets that should be watched for
  decode wedges set `unit_vars.slot_watchdog: restart` (or `alert`); see
  [Presets Reference, slot watchdog](presets.md#unit_varsslot_watchdog-decode-wedge-watchdog-gpumod-4vcz).
  Never opt in a bench preset: a restart mid-run corrupts the benchmark.

---

## 8. Route it through llama-swap

LAN clients reach models through llama-swap on LAN `:7140`, which routes by the
request's `model` name to loopback gpumod units. A new member needs:

1. A `members` entry in `routing/llama-swap.yaml`: `preset: <id>` (the preset
   id is the model name) plus any `aliases`. Members must be on loopback; the
   render refuses others. For a scratch or throwaway preset that must not go
   into the repo's routing file, write the same shape into a scratch file and
   use it for both commands below via `--routing <file>.yaml`.
2. Check the rendered config:

   ```bash
   gpumod llama-swap render
   ```

3. Install it in a GPU window (it restarts the router):

   ```bash
   gpumod llama-swap install --yes
   ```

Details: [CLI Reference, gpumod llama-swap](../getting-started/cli.md#gpumod-llama-swap).

---

## 9. Create a mode

- **Where it lives:** `modes/<id>.yaml`, or a directory listed in
  `GPUMOD_EXTRA_MODE_DIRS`. Use `modes/code.yaml` as the template (`id`,
  `name`, `description`, `services`).
- `gpumod mode create` writes the mode to the DB only: syncs leave it alone,
  but it is not in the repo and no other host or clone gets it. Prefer a YAML
  file. Mode ids allow letters, digits, `-` and `_` (no dots).
- Check the VRAM sum, then sync and switch:

  ```bash
  gpumod simulate mode <id>
  gpumod mode sync
  gpumod mode switch <id>
  ```

- Optional: pin the mode's services in `tests/unit/test_migration_modes.py`
  (`EXPECTED_MODES`) so an accidental edit turns a test red.

---

## 10. Troubleshooting

### Preflight refuses on an idle card

```
VRAM insufficient: 23656 MB required (23400 declared) exceeds 23649 MB available
```

The `vram_mb` (plus MTP overhead and the 256 margin) does not fit 23649 MiB.
Re-measure the peak (section 5) on the current driver and re-size `vram_mb`,
or reduce the context or quant. Do not lower the margin to make a preset fit.

### Slow decode, VRAM not full

Layers are on the CPU. Look for `-1` in `extra_args` (AUTO), and confirm
`offloaded N/N layers to GPU` in the journal (section 3).

### Garbage output

Stale GGUF or the wrong chat template. Re-download and verify the hash before
changing flags (section 1).

### Unit stays `failed` after a fix

`Restart=on-abnormal` does not retry a refused start. Run
`gpumod service start <id>` again; it resets the failed state.

---

## Quick reference: quant types

| Quant | Bits/Weight | Relative Size | Quality | Use Case |
|-------|-------------|---------------|---------|----------|
| Q8_0 | 8.0 | 100% | Best | Have VRAM to spare |
| Q6_K | 6.5 | ~81% | Excellent | Recommended default |
| Q5_K_M | 5.5 | ~69% | Very Good | Good balance |
| Q4_K_M | 4.5 | ~56% | Good | Popular choice |
| Q4_K_S | 4.5 | ~54% | Good | Smaller Q4 |
| Q3_K_M | 3.4 | ~44% | OK | VRAM constrained |
| Q2_K | 2.6 | ~34% | Degraded | Extreme constraint |
| IQ2_XXS | 2.1 | ~26% | Degraded | Last resort |

Use this to pick a quant to try; the `vram_mb` still comes from a measured peak.

---

## Related

- [Presets Reference](presets.md): YAML schema and examples
- [Architecture](../architecture/index.md): system overview
- [CLI Reference](../getting-started/cli.md): commands
- [Configuration](../getting-started/configuration.md): environment variables
