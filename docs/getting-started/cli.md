---
title: gpumod CLI Reference
description: Complete command reference for gpumod — status, service, mode, simulate, model, template, plan, and tui commands for GPU service management.
last_reviewed: 2026-12-13
---

# CLI Reference

gpumod uses a subcommand structure. Every command supports `--help` for
detailed usage.

```bash
gpumod --help
```

## gpumod status

Show system status including GPU info, VRAM usage, active mode, and
running services.

```bash
# Default table output
gpumod status

# Visual VRAM bar chart
gpumod status --visual

# JSON output for scripting
gpumod status --json
```

## gpumod init

Initialize the database: sync presets (as services) and modes from their
YAML directories, then report what changed, for example
`Services: 78 preset(s): 0 inserted, 1 updated, 77 unchanged, 0 deleted`.
Running it again is safe. A sync error, such as a duplicate id, makes `init`
fail with a non-zero exit code.

```bash
# Use default database path (~/.config/gpumod/gpumod.db)
gpumod init

# Specify a custom database path
gpumod init --db-path /path/to/custom.db

# Extra preset directories (persisted; see below)
export GPUMOD_EXTRA_PRESET_DIRS="$HOME/ladder-a:$HOME/ladder-b"
gpumod init

# Optionally assert that a directory is configured (repeatable)
gpumod init --preset-dir ~/ladder-a --preset-dir ~/ladder-b

# Extra mode directories work the same way
export GPUMOD_EXTRA_MODE_DIRS="$HOME/ladder-modes"
gpumod init --mode-dir ~/ladder-modes
```

Extra preset directories are configured with the `GPUMOD_EXTRA_PRESET_DIRS`
environment variable: directories separated by `:` (the OS path separator).
They are searched in addition to the built-in `presets/` directory, not
instead of it. Every command reads the same setting (`gpumod init`, every
other CLI command, `gpumod watch`, the TUI and the MCP server), so presets from
these directories survive each command's automatic preset sync. A configured
directory that does not exist (for example an unmounted disk) is skipped
with a warning, and the presets that came from it stay in the database until
it is back.
Entries must be absolute paths (`~/...` and `$HOME/...` are fine). A
directory that is world-writable or owned by another user is used, but
gpumod logs a warning, because its presets become systemd services that run
as you.

`--preset-dir` does not add a directory on its own. It checks that each
given directory is the built-in directory or is listed in
`GPUMOD_EXTRA_PRESET_DIRS`, and `init` fails otherwise (a missing directory is
also an error).

Extra **mode** directories follow the same rules with
`GPUMOD_EXTRA_MODE_DIRS` and `--mode-dir`: searched after the built-in
`modes/` directory, read by every command and the MCP server, absolute paths
only, missing directories skipped without deleting their modes, and mode ids
unique across all mode directories.

**Preset ids must be unique across all preset directories.** If a preset in
an extra directory has the same `id` as a built-in preset (or as another
extra preset), `init` fails and names both files instead of silently letting
one override the other. To vary a built-in preset, copy it under a new `id`.
The same file reached through overlapping directories (for example
`presets/` plus `presets/llm/`) is loaded once and is not a duplicate.

### What a sync deletes

gpumod records which directory each preset and mode was synced from. When a
preset's (or mode's) YAML file is no longer found, a sync deletes it from the
database **only if its recorded directory was actually scanned in this run
and contained at least one YAML file**. (A directory below a scanned
directory counts as scanned.) So deleting one YAML file from a configured
directory removes its service, while these are kept with a warning:

- items from a configured directory that is missing right now, or that
  vanished while `gpumod watch` was running (including a missing built-in
  directory);
- items from a directory that contains no YAML files at all right now (for
  example an empty mountpoint);
- items from a directory that is not configured in this run, for example a
  shell, cron job or MCP server started without `GPUMOD_EXTRA_PRESET_DIRS`;
- items with no recorded directory (databases created before this feature).

Modes created with `gpumod mode create` are database-only: syncs leave them
alone silently and `gpumod prune` never offers them.

The warning names `gpumod prune`, which removes the last three groups on
purpose (see [gpumod prune](#gpumod-prune)). Use it after you remove a
directory from `GPUMOD_EXTRA_PRESET_DIRS` / `GPUMOD_EXTRA_MODE_DIRS`, or empty
one, on purpose. `gpumod init` reports how many items were kept and why.

If the database is opened by an older gpumod version and then by this one
again, the recorded directories are cleared (an older version does not keep
them up to date), so every item is kept until a sync finds its YAML again.

!!! note
    Still set `GPUMOD_EXTRA_PRESET_DIRS` (and `GPUMOD_EXTRA_MODE_DIRS`)
    wherever gpumod runs: in your shell profile for the CLI and TUI, and in
    the MCP server's environment. A run without it keeps the extra presets
    in the database, but cannot pick up changes to their YAML. If a service
    is removed from the database while its unit is running (for example by
    hand), the unit keeps running but gpumod no longer knows about it, so
    `gpumod mode switch` cannot see or stop it. Stop it with
    `systemctl --user stop <id>.service`. `gpumod prune` refuses to remove a
    service whose unit is not stopped.

## gpumod service

Manage individual GPU services.

### service list

List all registered services with their current state.

```bash
gpumod service list
gpumod service list --json
```

### service status

Show detailed status of a specific service.

```bash
gpumod service status llama-3-1-8b
gpumod service status llama-3-1-8b --json
```

Output includes service name, driver type, port, VRAM allocation, state,
uptime, and health check status.

### service start

Start a registered service.

```bash
gpumod service start llama-3-1-8b
```

### service stop

Stop a running service.

```bash
gpumod service stop llama-3-1-8b
```

## gpumod mode

Manage service modes -- named groups of services for specific use cases.

### mode list

List all defined modes.

```bash
gpumod mode list
gpumod mode list --json
```

### mode status

Show the currently active mode.

```bash
gpumod mode status
gpumod mode status --json
```

### mode switch

Switch to a different mode. This starts services in the target mode and
stops services not in the target mode.

```bash
gpumod mode switch chat-mode
gpumod mode switch chat-mode --json
```

**Drift recovery (gpumod-hrgg):** if the database already records the
target mode as current but the systemd units have drifted (host reboot,
manual stop, prior failed boot), `mode switch` now reconciles against the
actual `running` set and re-issues `systemctl start` for any target
service that's not actively running. The `Started:` block in the output
will list each service that was launched.

**Exit code:** `0` when the switch succeeded, `1` when it failed (the output,
or the `--json` payload with `"success": false`, lists the errors), so
scripts can check `$?` or run under `set -e`.

**Back-to-back switches:** a switch issued within the quiesce period of the
previous one (`GPUMOD_QUIESCE_SECONDS`, default 10 s) waits out the seconds
left before its first start instead of failing.

### mode sync

Sync YAML mode files into the database. Compares each `modes/*.yaml`
against the DB and inserts new modes or updates changed ones. Calculates
total VRAM from member service VRAM values, counting only discrete-GPU
services (iGPU/Vulkan sidecars use system RAM). **Run this after editing any
mode YAML file or after `template install-all` re-renders service units —
otherwise `mode switch` may target the stale service set.** It syncs the
presets first (mode VRAM is read from the services table), without printing a
preset summary; the printed counts are the mode sync's own work.

```bash
gpumod mode sync
```

### mode create

Create a new mode from existing services.

```bash
gpumod mode create "Coding Mode" \
  --services devstral-small-2,bge-large \
  --description "Code completion with embedding retrieval"
```

The mode ID is auto-generated from the name (e.g., "Coding Mode" becomes
`coding-mode`).

## gpumod template

Manage Jinja2 systemd unit file templates.

### template list

List available template files.

```bash
gpumod template list
gpumod template list --json
```

### template show

Show a rendered template with sample context.

```bash
gpumod template show vllm.service.j2
```

### template generate

Generate a systemd unit file for a registered service. The template is
selected automatically based on the service driver type.

```bash
# Preview the generated unit file
gpumod template generate llama-3-1-8b

# Write to a file
gpumod template generate llama-3-1-8b --output /tmp/llama.service

# JSON output
gpumod template generate llama-3-1-8b --json
```

### template install

Install a generated unit file to the systemd directory. Requires
confirmation via `--yes`.

```bash
# Preview first (no --yes)
gpumod template install llama-3-1-8b

# Install with confirmation
gpumod template install llama-3-1-8b --yes
```

The unit file is written to `~/.config/systemd/user/{service_id}.service`.

**Ownership and shadowing.** Every unit gpumod writes starts with a
`# Managed by gpumod (service: <id>) ...` marker line naming the service it
belongs to. gpumod overwrites an existing unit file only if:

- its marker names the same service id, or
- it is byte-identical to what gpumod renders now without the marker line
  (a gpumod unit written before the marker existed; adopted automatically), or
- you adopt it explicitly with `--adopt` (a hand-written unit, one rendered by
  an older gpumod template, or one marked for another service).

Anything else is refused with an error that suggests
`gpumod template install <id> --yes --adopt`. An explicit adoption first copies
the old file to `<name>.service.gpumod-bak` (or `.gpumod-bak.1`, ... if a backup
already exists; systemd ignores these files) and is reported as
`Adopted (overwrote unmarked file): <path>`. The automatic install that runs
before `gpumod service start` never adopts.

gpumod also refuses to install `<id>.service` when a unit with that name exists
in another systemd user unit directory (for example `/usr/lib/systemd/user`):
a unit in `~/.config/systemd/user` (or `$XDG_CONFIG_HOME/systemd/user`) would
silently override it. Rename the preset id instead. The ids `mcp-server` and
the unit name `gpumod-mcp` are reserved for `gpumod install-server`.

```bash
# Take over an existing, unmarked unit file (old file kept as *.gpumod-bak)
gpumod template install llama-3-1-8b --yes --adopt
```

### template install-all

Re-render every registered service against the current templates. **Mandatory
acceptance step** for any change to `src/gpumod/templates/` or any preset
YAML schema expectation — the test suite covers the template engine but
not the full preset matrix; running install-all surfaces latent preset
bugs that pytest misses (gpumod-56md lesson).

```bash
gpumod template install-all --yes
```

A service that cannot be installed (unsafe unit name, render failure, write
error) is reported as `Skipped: <service-id>: <error>` and skipped; every other
unit is still written (atomically) and `daemon-reload` runs once if anything was
installed. The command then exits `1` if any service was skipped, so check the
exit code in scripts. Without `--yes` (dry run) the same services are listed as
`SKIPPED: <error>` and the exit code is also `1`. With `--json`, skipped entries
carry `"skipped": true` and an `"error"` message.

`install-all` applies the same ownership and shadow rules per service (a refused
unit is reported as skipped). Adoption is opt-in per service:

```bash
# Adopt only these services' existing unit files (repeatable)
gpumod template install-all --yes --adopt llama-3-1-8b --adopt qwen3-8b

# Bulk migration: list every file that would be adopted (writes nothing) ...
gpumod template install-all --adopt-all
# ... then adopt them all
gpumod template install-all --yes --adopt-all
```

With `--json`, adopted entries carry `"adopted": true` and the `"backup"` path.

### Per-host llama.cpp build-tag map (gpumod-jvzz)

Presets in this repo are shared across hosts, but llama.cpp binaries are not:
different hosts build into different directories, and a binary transferred
between hosts can die with `Illegal instruction` on an older CPU. So presets
do **not** pin binary paths — they name a build by tag:

```yaml
unit_vars:
  llamacpp_bin_tag: muse-1.1.1   # the Muse-template-capable v1.1.1 build
```

Each host resolves tags through its own map file (outside the repo, never
committed):

```bash
~/.config/gpumod/llamacpp-bins.yaml        # default
# override the location with GPUMOD_LLAMACPP_BIN_MAP_PATH
```

The file is a single YAML mapping of tag to path (`~` and `$HOME` are
expanded; relative paths are rejected):

```yaml
muse-1.1.1: ~/bin/llama.cpp-v1.1.1/build/bin/llama-server
reasoning-5839ba3: ~/bin/llama.cpp/build/bin/llama-server
```

Documented tags and a copy-per-host example live in
[`docs/examples/llamacpp-bins.example.yaml`](../examples/llamacpp-bins.example.yaml).

Behavior:

- A preset whose tag is missing from the host map **fails the render loudly**
  (install-all reports it as `Skipped:`), naming the tag and the map file. It
  never silently falls back to a different binary.
- `unit_vars.llamacpp_bin` (absolute path) remains a documented escape hatch
  that overrides the tag — it must not appear in committed presets.
- Preflight includes a **BinaryCheck**: the resolved binary must exist, be
  executable, and `llama-server --version` must run (CPU-only probe). A
  wrong-arch/unrunnable binary is caught at preflight instead of crashing at
  start. An optional `unit_vars.llamacpp_build` must appear in the
  `--version` output when set.
- If the map file does not exist, the map is empty; only presets WITHOUT a
  tag render normally.

## gpumod preflight

Pre-start safety checks. Services with `preflight_required: true` run
`gpumod preflight all` from their systemd `ExecStartPre`, so a start is refused
when the model file, VRAM or RAM checks fail.

### preflight all

Run the full pipeline (model file, VRAM, RAM) for one registered service.

```bash
# Silent on success (exit 0); diagnostics on stderr on failure (exit 1)
gpumod preflight all --service-id qwen36-27b-mtp-q4

# Print every check's result, even on success
gpumod preflight all --service-id qwen36-27b-mtp-q4 --verbose
```

With `--verbose` (`-v`), each check prints one `[check] PASS|FAIL: message`
line to stdout. The VRAM line shows the declared MiB, any MTP overhead and the
safety margin compared against free VRAM, measured on your host at run time.
How the free-VRAM baseline and margin are derived: [Add a model: preset or
mode](../internal/presets-workflow.md#5-measure-the-peak-then-size-vram_mb).
Illustrative output:

```text
[vram] PASS: VRAM OK: 19000 MB required +256 MB margin fits in 23649 MB free
```

Exit codes: `0` all checks pass, `1` at least one check failed, `2` unknown
service id.

## gpumod watchdog

Slot-progress watchdog for llama.cpp services: catches a server whose decode
froze while `/health` still answers 200 (gpumod-4vcz). Services opt in with
`unit_vars.slot_watchdog: alert | restart` (see the
[presets reference](../internal/presets.md)).

### watchdog slots

Run one tick over every opted-in, active llamacpp service. The systemd timer
runs this every 30 s; run it by hand for drills.

```bash
# One tick; silent when healthy. WARNING per wedge, ERROR per config error (stderr)
gpumod watchdog slots

# Tick results as JSON
gpumod watchdog slots --json

# Drill: watch a service that is not opted in, with a short stall window and
# a throwaway state dir (never on the production code-mode service)
gpumod watchdog slots --service-id <id> --action restart --stall-seconds 60 \
    --state-dir /tmp/gpumod-drill
```

| Option | Meaning |
| ------ | ------- |
| `--json` | Print the per-service tick results as JSON |
| `--state-dir PATH` | State + evidence dir (default `~/.local/state/gpumod/slot-watchdog`, env `GPUMOD_SLOT_WATCHDOG_STATE_DIR`); must be under `$HOME` or `/tmp` |
| `--service-id ID` | Only these services (repeatable); watched even if not opted in |
| `--action alert\|restart` | Override the action (default `alert` for a non-opted-in service) |
| `--stall-seconds N` | Override `stall_seconds` (min 60) |

A wedge is recorded once per episode in `<state-dir>/wedges.jsonl`; with
`restart`, an `action_outcome` line with the same `record_id` follows. A
restart kills every in-flight request on the service (both slots with
`--parallel 2`). One stuck slot beside a progressing slot is not detected (the
watchdog catches a frozen server, not a stuck request).

Exit codes: `0` tick done, `1` a config error, a failed restart, or a service's tick raised (recorded as verdict
`error`; the other services still run), `2` unknown `--service-id` or a bad option.

### watchdog install

Write `gpumod-slot-watchdog.service` (oneshot, `TimeoutStartSec=180`) and
`gpumod-slot-watchdog.timer` to `~/.config/systemd/user/`, run
`daemon-reload`, then enable and start the timer.

```bash
gpumod watchdog install --dry-run          # print both units, write nothing
gpumod watchdog install                    # install, enable, start (30 s interval)
gpumod watchdog install --interval 60 --no-enable
```

Options: `--interval N` (seconds, min 15), `--unit-dir PATH`, `--no-reload`,
`--no-enable`, `--adopt` (take over existing unit files gpumod cannot prove it
wrote; old files backed up to `*.gpumod-bak`). `gpumod doctor units` treats the
installed service file as gpumod's own, not orphaned.

## gpumod llama-swap

One LAN port that routes by the request's `model` name. A pinned
[llama-swap](https://github.com/mostlygeek/llama-swap) (v282) runs as the
infrastructure unit `gpumod-llama-swap.service` in front of the existing gpumod
units. llama-swap never starts a model process itself: each member's `cmd` is
`/bin/sh -c 'systemctl --user is-failed --quiet <unit> && systemctl --user
reset-failed <unit>; exec systemctl --user start --wait <unit>'` and its
`cmdStop` is `systemctl --user stop <unit>`, so every load still runs the
member unit's preflight, and a unit that tripped its start limit is cleared
first instead of refusing swaps for up to 300 s. `gpumod service start` does the
same: it resets a `failed` unit after its own preflight, right before starting.
Why llama-swap and not llama.cpp router mode:
[Architecture, llama-swap router](../architecture/index.md#llama-swap-router).

Adding a member: add a `members` entry (the preset id, plus any `aliases`) to
the routing file for a loopback preset, check it with `gpumod llama-swap render`,
then run `gpumod llama-swap install --yes` in a GPU window. The whole
procedure for a new preset, from sizing to routing, is
[Create or change a preset or mode](../internal/presets-workflow.md).

The config is rendered from a routing file and the preset YAML files (the DB is
not read). The routing file defaults to `routing/llama-swap.yaml` beside the
`presets/` dir (env `GPUMOD_LLAMA_SWAP_ROUTING`); it lives outside `presets/`
so the preset loader never reads it:

```yaml
listen: 0.0.0.0:7140          # host:port llama-swap listens on (default)
members:                      # model name = preset id; aliases = extra names
  - preset: swift-qwen4-35b-gsq-iq3xxs-xhigh-code
  - preset: qwen38-27b-pi-q4xl-mtp
    aliases: [pi]
preload: swift-qwen4-35b-gsq-iq3xxs-xhigh-code   # must be a member
swap_group: true              # at most one member resident (only true for now)
concurrency_limit: 32         # in-flight requests per member before a 429 (default 32)
# api_keys_env: GPUMOD_LLAMA_SWAP_KEY   # optional: NAME of an env var, never a key
```

Unknown keys are rejected. The render refuses a member that is not bound to
loopback (`unit_vars.host` must be `127.0.0.1`, `localhost` or `::1`; vllm and
fastapi templates always bind `0.0.0.0`), a member on the listen port, an
unknown preset id, and a duplicate model name or alias. With `api_keys_env`
set, the config holds `apiKeys: ["${env.NAME}"]`; llama-swap refuses to start
if `NAME` is not set in its environment.

Each member gets `concurrencyLimit: <concurrency_limit>`. llama-swap v282's own
default is 10: it answers the 11th in-flight request for a model with an immediate
`429` rather than queueing it, while the bare llama-server it replaces queued every
request beyond `--parallel`.

### llama-swap render

```bash
gpumod llama-swap render                          # print the config (stdout)
gpumod llama-swap render --routing ./other.yaml
```

### llama-swap install

Write the rendered config to `~/.config/gpumod/llama-swap.yaml` (env
`GPUMOD_LLAMA_SWAP_CONFIG`, must be under `$HOME` or `/tmp`) and
`gpumod-llama-swap.service` to `~/.config/systemd/user/`, run `daemon-reload`,
then enable and start the unit. The unit runs
`<llama-swap bin> --config <config> --listen <listen>`; the binary defaults to
`~/bin/llama-swap/llama-swap` (env `GPUMOD_LLAMA_SWAP_BIN`).

**It restarts a running router when the install changed it.** After writing,
install compares the config and unit bytes against what was on disk before:
if either file is new or different it runs `enable` and `restart` — that
restarts a running router — and prints
`Restarted gpumod-llama-swap.service on <listen> (config changed)`. If both
files are unchanged it only runs `enable --now` (a no-op on an active unit,
and it starts a stopped one) and prints `... (config unchanged; not restarted)`.

**Cost of the restart:** each member's `cmdStop` is `systemctl --user stop
<unit>`, so on shutdown llama-swap stops the members it has loaded; on startup
llama-swap starts the routing preload member again. A changed install
therefore reloads the code member, which can take minutes. An unchanged
install never restarts.

```bash
gpumod llama-swap install                 # asks first
gpumod llama-swap install --yes --routing ./routing.yaml
```

Options: `--routing PATH`, `--yes`, `--unit-dir PATH`, `--adopt` (take over an
existing unit file gpumod cannot prove it wrote; the old file is backed up to
`*.gpumod-bak`). `gpumod doctor units` treats the unit as gpumod's own.

### llama-swap uninstall

`disable --now` the unit, then remove the unit file and the rendered config
(only files carrying gpumod's `llama-swap` marker). Member units are not
stopped.

```bash
gpumod llama-swap uninstall --yes
```

Exit codes: 0 ok; 1 a bad routing file, an unsafe member, a refused unit write,
a declined prompt, or a failed `systemctl` call.

### llama-swap check-concurrency

Prove the live endpoint serves several clients at once. It sends `--clients`
chat completions in parallel, as that many independent clients would (half
streaming, half not), and polls the member's `/slots` while they run.

```bash
gpumod llama-swap check-concurrency                 # 16 clients, the preload model
gpumod llama-swap check-concurrency --clients 40 --max-tokens 32   # probe the 429 limit
gpumod llama-swap check-concurrency --json-out report.json
```

Defaults come from the routing file: the URL is `http://127.0.0.1:<listen port>`,
the model is `preload`, and the 429 threshold is `concurrency_limit`. `--model`
takes a member's preset id or one of its routing aliases. When the model is a
member, the expected slot count comes from `--parallel N` in its preset's
`extra_args`, and `/slots` is read from the member's loopback port. Members bind
loopback only, so with a `--url` on another host the slot rule is skipped (a
note says so); run the command on the serving host to check slots.

PASS needs:

- with `--clients` up to `concurrency_limit`: every request returns 200 with tokens;
- above it: only 200 and 429, at least one 429 and at least `concurrency_limit` 200s;
- with a `--parallel N` member (N of 2 or more) and at least N clients: N slots
  seen decoding at once. An unreadable `/slots` is printed as a note, not a failure.

The last line is the verdict, for example
`PASS clients=16 model=... statuses=[200x16] wall=14.7s aggregate=104.4 tok/s max_busy_slots=2`.

**It refuses to cause a swap.** Before sending load it reads `/v1/models`. If
the model is not `loaded`, it exits 2 and sends nothing, because a request for
a non-resident member makes llama-swap swap it in (about 60-70 s) and evicts
the model other clients are using. Pass `--allow-swap` to accept that. The
check and the load are not atomic: if another client asks for the other member
in between, this run's load swaps the model back.

One case it handles itself: after `gpumod service restart` or a mode switch, llama-swap
may list the member `unloaded` even though its unit is running, because the restart
stopped and started the unit outside llama-swap and ended the `start --wait` process
llama-swap tracks. `check-concurrency` then re-adopts the member — it sends one
`max_tokens: 1` request, which makes llama-swap re-run the member's start and list it
`loaded` again — but only when the member's unit is `active`, its own `/health` returns
200, and every other member is `unloaded` or absent from `/v1/models`, so re-adoption
cannot evict a resident model. If any of that fails, or the member is still not `loaded`
afterwards, it exits 2 as usual and the message says why re-adoption was not tried. A
slot-watchdog restart does not cause this (it uses `systemctl try-restart`, which the
tracked process survives).

Load is bounded: at most 128 clients and 512 `max_tokens`. A run above
`concurrency_limit` briefly answers other LAN clients with 429 too, so run it
when they can tolerate that.

Exit codes: 0 PASS; 1 FAIL; 2 refused or usage error (bad routing file,
endpoint unreadable, unknown model, model not loaded without `--allow-swap`,
a `--json-out` directory that does not exist or cannot be written).

## gpumod model

Manage the ML model registry for VRAM estimation.

### model list

List all registered models.

```bash
gpumod model list
gpumod model list --json
```

### model info

Show detailed model information and VRAM estimates.

```bash
# Default context size (4096 tokens)
gpumod model info meta-llama/Llama-3.1-8B-Instruct

# Custom context size
gpumod model info meta-llama/Llama-3.1-8B-Instruct --context-size 32768
```

### model register

Register a model in the registry. Metadata is automatically fetched from
HuggingFace Hub for `huggingface` source models.

```bash
# Register a HuggingFace model (metadata auto-fetched)
gpumod model register meta-llama/Llama-3.1-8B-Instruct

# Register a GGUF model with file path
gpumod model register my-gguf-model \
  --source gguf \
  --file-path ~/models/model.gguf

# Register a local model with manual metadata
gpumod model register my-local-model \
  --source local \
  --vram 8192 \
  --params 7.0 \
  --architecture llama
```

### model remove

Remove a model from the registry.

```bash
gpumod model remove meta-llama/Llama-3.1-8B-Instruct
```

## gpumod simulate

Simulate VRAM usage without starting or stopping services.

### simulate mode

Simulate VRAM usage for a defined mode, optionally adding or removing
services from the simulation.

```bash
# Simulate a mode as-is
gpumod simulate mode chat-mode

# Add a service to the simulation
gpumod simulate mode chat-mode --add mistral-7b

# Remove a service from the simulation
gpumod simulate mode chat-mode --remove bge-large

# Override context sizes for specific services
gpumod simulate mode chat-mode --context llama-3-1-8b=32768

# Visual VRAM bar comparison
gpumod simulate mode chat-mode --visual

# JSON output
gpumod simulate mode chat-mode --json
```

When services exceed GPU VRAM, gpumod suggests alternatives such as
dropping optional services or reducing context window sizes.

### simulate services

Simulate VRAM usage for an explicit list of services.

```bash
# Simulate specific services
gpumod simulate services llama-3-1-8b,bge-large,mistral-7b

# With context overrides
gpumod simulate services llama-3-1-8b,bge-large \
  --context llama-3-1-8b=16384

# Visual output
gpumod simulate services llama-3-1-8b,bge-large --visual
```

## gpumod plan

AI-assisted VRAM allocation planning.

### plan suggest

Get an AI-generated VRAM allocation plan. The LLM analyzes your
registered services and GPU capacity to suggest an optimal configuration.

```bash
# Get a plan for all registered services
gpumod plan suggest

# Plan for a specific mode
gpumod plan suggest --mode chat-mode

# Set a VRAM budget (e.g., leave headroom for other processes)
gpumod plan suggest --budget 20000

# Preview the prompt without calling the LLM
gpumod plan suggest --dry-run

# JSON output
gpumod plan suggest --json
```

The plan output includes:

- AI-suggested service allocations with VRAM amounts
- Simulation results showing whether the plan fits the GPU
- Advisory CLI commands you can copy-paste to implement the plan
- Reasoning from the LLM about its allocation decisions

Plans are **advisory only** -- gpumod never auto-executes LLM suggestions.

## gpumod tui

Launch an interactive terminal dashboard powered by
[Textual](https://textual.textualize.io/).

```bash
gpumod tui
```

The TUI displays a live GPU status bar, service list with state
indicators, a command input for `/status`, `/switch <mode>`,
`/simulate`, and `/quit`, and a footer with keyboard shortcuts.

Press `q` to quit or type `/help` for available commands.

## gpumod discover

Discover GGUF models from HuggingFace and generate ready-to-use presets.

```bash
# List unsloth models (default)
gpumod discover

# Search by name
gpumod discover --search deepseek

# Search in a specific organization
gpumod discover -s kimi -a moonshotai

# Combine author and search
gpumod discover --author bartowski --search llama

# Filter by task type
gpumod discover --task code
```

### Options

| Option | Short | Description |
|--------|-------|-------------|
| `--search` | `-s` | Search models by name (e.g., "deepseek", "kimi") |
| `--author` | `-a` | HuggingFace organization (default: unsloth) |
| `--task` | | Filter by task: code, chat, embed, reasoning |
| `--vram` | | VRAM budget in MB (default: detected available) |
| `--context` | | Context size (default: 8192) |
| `--dry-run` | | Preview without writing files |
| `--json` | | Output JSON, no interaction |
| `--no-cache` | | Bypass HuggingFace cache |
| `--verbose` | `-v` | Debug output |

### Workflow

1. **System detection** -- Detects GPU, VRAM, and running services
2. **Model search** -- Fetches GGUF models matching your criteria
3. **VRAM filtering** -- Shows only models that fit your VRAM budget
4. **Interactive selection** -- Pick a model and quantization
5. **Preset generation** -- Creates a ready-to-use YAML preset

### Examples

```bash
# Find coding models from unsloth that fit 24GB VRAM
gpumod discover --task code --vram 24576

# Search for DeepSeek models from any author, output as JSON
gpumod discover --search deepseek --author "" --json

# Preview a preset without writing it
gpumod discover --search qwen --dry-run
```

After generating a preset, follow the printed instructions to download
the model and register the service.

## gpumod watch

Watch preset and mode directories for YAML file changes and automatically
sync to the database. Useful for rapid iteration during development.

```bash
# Start watching with default settings (500ms debounce)
gpumod watch

# Custom debounce window
gpumod watch --debounce 200

# Skip initial sync before starting
gpumod watch --no-sync

# Timeout after N seconds (for testing)
gpumod watch --timeout 60
```

The watcher monitors `.yaml` and `.yml` files, ignoring editor temp files
(`.swp`, `.tmp`, `~` backups). Changes are debounced to coalesce rapid saves
from editors. Press `Ctrl+C` to stop.

## gpumod preset

Manage service presets.

### preset sync

Sync YAML preset files into the database. Compares each preset YAML
against the DB and inserts new services or updates changed ones.
Unchanged services are skipped. The printed counts are this command's own work
(inserted, updated, unchanged, deleted), followed by a warning for any service
a sync kept instead of deleting (see [What a sync deletes](#what-a-sync-deletes)).
It then syncs the modes too, without printing a mode summary.

```bash
# Sync presets using the default database
gpumod preset sync

# Use a custom database path
gpumod preset sync --db-path /path/to/custom.db
```

## gpumod prune

Remove services and modes whose YAML file is no longer found and whose
recorded directory is not configured in this run (or is unknown). These are
the items a sync keeps instead of deleting; see
[What a sync deletes](#what-a-sync-deletes).

```bash
# List what would be removed (no changes)
gpumod prune

# Remove them from the database
gpumod prune --yes
```

`prune` lists each item with the reason, and for services the modes that
use them; it deletes only with `--yes`. It refuses:

- a service whose systemd unit is not stopped (anything other than
  `inactive` or `failed`, including a state it cannot read);
- a service that is part of the current mode, and the current mode itself.

It exits with code 1 if anything was refused. Items from a configured
directory that is missing right now are never pruned; items from an empty
directory are listed, because the directory may only be unmounted.
Pruning removes database rows only; installed unit files under
`~/.config/systemd/user/` are left in place (check them with
`gpumod doctor units`).

## gpumod install-server

Install the gpumod MCP server as a systemd user service. Auto-detects the
Python interpreter, venv, and project working directory.

```bash
# Preview the generated unit file without writing
gpumod install-server --dry-run

# Install to ~/.config/systemd/user/gpumod-mcp.service
gpumod install-server

# Install with custom host and port
gpumod install-server --host 0.0.0.0 --port 8808

# Install to a custom directory, skip daemon-reload
gpumod install-server --unit-dir /tmp/units --no-reload
```

The MCP unit follows the same rules as service units (see
[template install](#template-install)): it is refused if a `gpumod-mcp.service`
exists in another systemd user unit directory, and an existing
`gpumod-mcp.service` is only overwritten if gpumod wrote it (marker line, or
identical to the current render without the marker). A refusal is printed as
an error and the command exits with code 1. To take over an existing
`gpumod-mcp.service` that gpumod cannot prove it wrote, pass `--adopt`: the
old file is backed up to `gpumod-mcp.service.gpumod-bak` first.

```bash
gpumod install-server --adopt
```

After installation, enable and start the service:

```bash
systemctl --user enable gpumod-mcp
systemctl --user start gpumod-mcp
```

## gpumod doctor

System health checks for GPU stability and host protection.

### doctor sysctl

Verify kernel sysctl tuning for GPU stability. Checks that
`vm.min_free_kbytes` is high enough to prevent CUDA pinned-memory
allocation hangs caused by page fragmentation.

```bash
# Check with default threshold (1 GiB)
gpumod doctor sysctl

# Custom threshold
gpumod doctor sysctl --threshold 524288
```

Exit codes: 0 = OK, 1 = below threshold or unreadable.

### doctor oom-protection

Verify that OOM protection drop-ins are installed for code-server and
systemd-oomd. These drop-ins prevent systemd-oomd from killing
code-server during LLM model loads.

```bash
gpumod doctor oom-protection
```

If the check fails, install the drop-ins:

```bash
sudo scripts/oom-protection/install.sh
```

Exit codes: 0 = protection correctly installed, 1 = missing or misconfigured.

### doctor units

Audit the systemd user unit directory against the registered services. Report
only: nothing is modified or deleted.

```bash
gpumod doctor units

# Audit another directory
gpumod doctor units --unit-dir /tmp/units
```

Findings (each printed as one line):

- `[orphaned]`: a unit file carrying the gpumod marker whose service is no longer
  registered.
- `[missing]`: a registered service with no unit file.
- `[needs-adopt]`: a file at a registered service's path that gpumod will not
  overwrite until you run `gpumod template install <id> --yes --adopt`: it is
  unmarked, marked for a different service, or a symlink.

Unmarked files that are byte-identical to the current render without the marker
are adopted automatically on the next install and are reported as `[info]`.
Unmarked files with no registered service (hand-written units, or units left
over from removed presets that predate the marker) are only counted as
"ignored", not listed.

Exit codes: 0 = no findings, 1 = at least one finding.

### doctor offload

Flag llama.cpp presets that risk silently running layers on the CPU. Report
only: nothing is modified.

A llamacpp preset whose `unit_vars.n_gpu_layers` is `-1`, `auto` or unset runs
llama-server in AUTO mode with `--fit on` (the default on current builds). When
the weights, KV cache and extras do not fit, llama.cpp moves layers to the CPU
instead of failing, and decode can drop by more than half. The check lists every
such preset whose `vram_mb` is within the margin of the card.

```bash
# Card size from a read-only nvidia-smi query of GPU 0
gpumod doctor offload

# Explicit card size (no GPU query) and a wider margin
gpumod doctor offload --gpu-mb 24564 --margin-mb 2048
```

Findings are printed as `[auto-offload-risk] <id>: ...` lines, tightest
headroom first. The check reads the declared `vram_mb`, so a preset whose
`vram_mb` was measured while AUTO was already offloading can be under-counted
and slip through. The fix is to measure the preset, pin `n_gpu_layers: 999`, and
set `vram_mb` to the measured peak.

A preset whose `unit_vars.extra_args` passes `--fit on` (also `-fit on`, `--fit=on`)
explicitly is treated as an intentional CPU/GPU split, for example a model
larger than the card that llama.cpp spreads over GPU and host RAM on purpose.
Pinning such a preset to the GPU would run out of VRAM, so it is not audited as
a risk. It is printed as an informational `[intentional-split] <id>: ...` line
and does not count toward exit code 1. Flags such as `--fit-target` do not
count as `--fit on`.

Exit codes: 0 = no findings, 1 = at least one finding or the card size could
not be read (pass `--gpu-mb`).

### doctor model-freshness

Verify pinned model files against their Hugging Face LFS oids (gpumod-n40t.6).
For every pinned file, the local sha256 is compared with the file's LFS oid at
the pinned revision, and when the repo's head commit has moved past the pin,
files whose oid changed upstream are flagged. A missing local file is a
failure, not a skip.

Two argument arms — either an explicit pin, or a bench protocol:

```bash
# Explicit pin: repo, 40-hex revision, local dir, one or more files
# (without --file, every LFS path at the pinned revision is checked)
gpumod doctor model-freshness \
  --repo org/Model-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --dir ~/models/Model-35B-A3B \
  --file UD-IQ4_XS/Model-UD-IQ4_XS-00001-of-00002.gguf

# Bench protocol: every arm's model: pin (un-pinned arms are warned, not failed)
gpumod doctor model-freshness --protocol bench/protocol.yaml

# Options
gpumod doctor model-freshness --protocol bench/protocol.yaml --json --allow-stale --no-cache
```

A branch name is refused as `--revision` (exit 2): a pin is a 40-hex commit,
not a moving ref. Output paths are relative to the model dir; the command
never prints an absolute local path.

Hashes are cached under `$XDG_CACHE_HOME/gpumod/sha256.json` keyed by the file
stat (device, inode, size, mtime), so hard-linked shards are hashed once; pass
`--no-cache` to bypass it.

Exit codes: 0 = fresh (or only un-pinned arms; or `--allow-stale` with a
warning), 1 = local mismatch or missing local file, 2 = cannot verify (usage
error, bad revision, network/auth failure — never treated as fresh), 3 =
upstream changed a pinned file (`--allow-stale` downgrades this to a warning
naming the files and exits 0).

This check needs the network and can take minutes on a cold cache, so it is
deliberately not wired into systemd `ExecStartPre`. Run it at bench start and
on demand.
