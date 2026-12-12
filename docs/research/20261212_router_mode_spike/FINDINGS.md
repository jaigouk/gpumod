# Spike: one LAN port, model chosen by name (llama.cpp router mode vs llama-swap vs a name proxy)

**Ticket:** gpumod-7ggy.1 (spike, parent epic gpumod-7ggy, split from gpumod-r1av) ·
**Date:** 2026-12-12 · **Pinned engine:** llama.cpp v1.1.1 (`~/bin/llama.cpp-v1.1.1`) ·
**Host:** the eGPU host (one 24 GB card, PCIe Gen1 pinned, about 28.6 GB usable RAM shared
with the iGPU sidecars)

**Status: MEASURED.** Q1, Q5 and Q6 are answered from source and docs. Q2, Q3 and Q4 were
measured in window C on 2026-12-12 (loopback :7150, about 9 min of window and 7.5 min of router time, prod blocked,
0 new Xid lines, no contamination, :7140 restored to `/health` 200). Raw numbers are in
[`artifacts/`](https://github.com/jaigouk/gpumod/tree/main/docs/research/20261212_router_mode_spike/artifacts).

Recommendation: GO-WITH-CHANGES. Serve one LAN port (:7140) that routes by the request's
model name, using llama-swap in front of the existing gpumod units (design b), so every load
still runs gpumod preflight. Window C confirmed that llama.cpp router mode (design a) works
mechanically (NO_PINNED inherited, full argv parity, clean stop), but its children skip
preflight and the router also serves models from the local cache that nobody configured
(F14). The operator accepted the measured swap cost (61-69 s to first token per switch on
the one 24 GB card) on 2026-12-12. Implementation is gpumod-no7z. It was first planned
outside the epic (S6), and the operator moved it under gpumod-7ggy later that day.

## Why this spike

The operator, on 2026-12-12: "I do not like adding new ports and opening ports with ufw again
and again. Ideally we only change model names when we add new models on the same port, and
the backend handles multiple requests." Today every preset owns a port: 7121 pi, 7140 code,
7141-7144 bench arms. Each port that faces the LAN needs its own firewall rule and its own
client config.

The central risk is the host's dominant failure mode, the `cudaHostAlloc` freeze class
([.claude/CLAUDE.md](https://github.com/jaigouk/gpumod/blob/main/.claude/CLAUDE.md) "Host
Stability"). Two defences matter here:

- **Defence 1:** `GGML_CUDA_NO_PINNED=1`, rendered into every llamacpp unit by
  `llamacpp.service.j2`.
- **Defence 2:** preflight RAMCheck, run by `ExecStartPre=gpumod preflight all`.

Any design that starts model processes outside a gpumod unit has to say what happens to
both.

### Facts settled from source (llama.cpp v1.1.1, read 2026-12-12)

| # | Fact | Where |
|---|---|---|
| F1 | Router = `llama-server` with no `--model`; `--models-preset <ini>` lists models; POST routes by the JSON `model`, GET by `?model=` | `tools/server/README.md` "Using multiple models", "Routing requests" |
| F2 | Children inherit the router's **environment** (a copy of `environ` taken at router start) and CLI args | README "Model sources"; `server-models.cpp` `get_environment()`, `base_env`, `child_env = base_env` |
| F3 | Every child runs the router's **own binary** (`readlink /proc/self/exe`) | `server-common.cpp` `get_server_exec_path()`; `server-models.cpp` ctor `bin_path = get_server_exec_path()` |
| F4 | The router owns host, port and alias. Each child gets `--host 127.0.0.1`, a free port and `--alias <section name>` | README "Model presets" note; `server-models.cpp` `update_args`; `server-common.h` `CHILD_ADDR "127.0.0.1"` |
| F5 | Precedence is router CLI > model section > `[*]`. Values are raw to end of line (no quote stripping); `;` or `#` starts a comment; each option appears once per section; per-model environment variables are rejected unless they map to a CLI flag | README "Model presets"; `common/preset.cpp` `parse_ini_from_file`, `load_from_ini` |
| F6 | Children get the **last** spelling of each flag: `-ot` becomes `--override-tensor`, `-ctkd` becomes `--cache-type-k-draft`, `--ple` becomes `--shard`, `-md` becomes `--model-draft` | `common/preset.cpp` `to_args` (`opt.args.back()`); `common/arg.cpp` |
| F7 | `--models-max N` counts models, not memory. A model in the middle of a request (`req_count != 0`) is never evicted. A request for an unloaded model **queues with no timeout**: it waits until the busy model goes idle, then the idle LRU model is evicted. Only a client disconnect ends the wait | `server-models-sched.cpp` `pick_victim`, `tick`, `try_claim`; `server-models.cpp` `ensure_model_ready` (`cv.wait_for(200 ms)`) |
| F8 | A new child is not spawned while the evicted child's process is still alive: `count_running()` counts stopping models, and `load()` throws "model limit reached" until the old child exits. `stop-timeout` (default 10 s) applies before a force kill | `server-models-sched.cpp` `has_capacity`, `make_room`; `server-models.cpp` `load()`, `DEFAULT_STOP_TIMEOUT 10` |
| F9 | Memory measurement children run only with `--models-memory-margin > 0` | `server-models-sched.cpp` `memory_enabled()` |
| F10 | "Host (CPU) memory is assumed to be unlimited", and the router never touches a GPU | README "Memory-based unloading" notes |
| F11 | The router answers `/health` itself and proxies `/slots`, `/metrics`, `/props` per model. **A GET with `?model=X` auto-loads X** unless `autoload=false` is given (or the router runs `--no-models-autoload`) | `server.cpp` `server_run_router`; `server-models.cpp` `proxy_get`, `is_autoload`, `router_validate_model` |
| F12 | In router mode `model` is **required** and must match a section name or an alias (`alias = a,b`). In single-model mode it is ignored | README `/v1/chat/completions` "model: (Required in router mode)"; `server-models.cpp` alias parsing |
| F13 | The router also exposes model management: `POST /models/load`, `POST /models/unload`, `POST /models` (download), `DELETE /models` | `server.cpp` `server_run_router`; README "POST /models/load" ff. |
| F14 | **Measured:** with only `--models-preset`, `GET /models` also listed two models from the local llama.cpp download cache (`OuteAI/OuteTTS-0.2-500M-GGUF:Q8_0`, `ggml-org/WavTokenizer:F16`) that are in no preset. Any client can name them and trigger a load | window C `artifacts/models_initial.txt` |

## Q1 Fit with gpumod's model

**Answer: it fits as one gpumod service, a new kind of llamacpp preset. Most of the plumbing
already exists. Three gaps remain: the template, the INI renderer and the ledger.**

**Plumbing that already exists:**

- `SleepMode.ROUTER` in `src/gpumod/models.py`.
- `LlamaCppDriver` in `src/gpumod/services/drivers/llamacpp.py`. It already calls
  `GET /models`, `POST /models/load` and `POST /models/unload`, and it reads both the old and
  new `/models` formats (gpumod-iag9).
- `LifecycleManager.start`, after health, calls `driver.wake()` for router services. That
  loads `unit_vars.default_model` (`src/gpumod/services/lifecycle.py`).
- The llamacpp template has a `models_dir` branch (`--models-dir`, `--no-models-autoload`,
  `--models-max`).
- Three legacy presets use it: `nemotron-3-nano`, `qwen3-coder` and `qwen3-coder-next`.

**What a router preset needs (follow-up design, not built here):**

1. **Template branch for `--models-preset`.** Today's `models_dir` branch always renders
   `--n-gpu-layers` (and `--ctx-size` when set). By F5 those flags then **override every
   member's INI value**. The router branch must render only `--models-preset`,
   `--models-max`, `--host` and `--port`. It keeps `GGML_CUDA_NO_PINNED=1` and
   `CUDA_VISIBLE_DEVICES` in `Environment=`, which F2 hands to every child.
2. **INI rendered from member presets.** A new `unit_vars.members: [<preset id>, ...]`
   renders one section per member:
    - **Section name:** the member's preset id, which is also today's `--alias`, so clients
      keep their model name.
    - **Keys** come from the member's `model_path`, `context_size`, `n_gpu_layers`, `jinja`,
      `flash_attn` and `extra_args`. Flags are tokenized and written without dashes; short
      forms are accepted as keys (README).
    - **Values:** shell quoting is stripped (F5). `--host`, `--port` and `--alias` are
      dropped (F4).
    - **Rejected:** a flag repeated within one member (F5), and `$HOME` paths left
      unexpanded (llama.cpp expands neither `~` nor `$HOME`).
    - **Draft:** [`models.ini`](https://github.com/jaigouk/gpumod/blob/main/docs/research/20261212_router_mode_spike/models.ini),
      written by hand from the code preset (with gpumod-7ggy.2's `--parallel 2 -kvu`) and
      the pi preset. Every key was checked against `common/arg.cpp` of v1.1.1.
      `load-on-startup` and `stop-timeout` are preset-only (`arg.cpp:4869`, `:4875`).
3. **One binary for all members (F3).** pi's preset pins v1.1.0 and would run on v1.1.1.
   Its v1.1.1 twin `qwen38-27b-pi-q4xl-mtp-nb` measured parity (gpumod-q545.2: 62.2 vs
   62.1 t/s, peak 23024 vs 23022 MiB), so this is acceptable. Future members on another
   build cannot share the router.
4. **Port uniqueness.**
    - The router must take :7140 because that rule is already open on the LAN.
    - `tests/unit/test_preset_code_swift_xhigh.py` pins 7140 as unique across presets, so
      the code preset must give up 7140 (move to a loopback-only port) or become a member
      with no port.
    - The member YAMLs stay for single-model use (bench arms, rollback).

**Modes.** `modes/code.yaml` lists the router service in place of
`swift-qwen4-35b-gsq-iq3xxs-xhigh-code`. The router's `default_model` is the code member, so
`gpumod mode switch code` brings code up warm. The iGPU sidecars are unchanged. Membership
lives in the router preset (`unit_vars.members`), not in the mode.

**VRAM ledger.**

- The router is one service row. With `--models-max 1` the honest figure is
  `vram_mb = max(member vram_mb)`, which is 23400 (pi) against 21250 (code after
  gpumod-7ggy.2).
- Code mode's ledger therefore grows by 2150 MiB even while only code is loaded. It still
  fits on the 24 GB card because the sidecars live on the iGPU.
- `LlamaCppDriver.wake()` checks `service.vram_mb + 512` against free VRAM before
  `/models/load`. Loads the router makes on its own (autoload from a LAN request) skip that
  check.
- With `--models-max 1` and F8, only one member is resident at a time. The only way the
  card overcommits is a foreign GPU consumer, the same exposure as today.

**`gpumod service stop`.**

- The children are plain subprocesses in the router unit's cgroup. systemd's default
  `KillMode=control-group` sends SIGTERM to every process in the cgroup. gpumod-4vcz adds
  `TimeoutStopSec=20` and then SIGKILL, and that bound covers router plus children.
- `LlamaCppDriver.status()` reports `SLEEPING` when the router is up with no member loaded.
  That is correct for `load-on-startup = false`.
- **Gap:** `wake()` posts `/models/load` and returns before the model is loaded. A mode
  switch would report success while code is still loading. Follow-up: poll `GET /models`
  until `status.value == "loaded"` (or use `/models/sse`) within the preset's
  `startup_timeout`.
- **Window C check:** after stop, no `llama-server` process and 0 MiB used.

**Bench isolation is unchanged in kind.** Bench arms keep their own loopback ports outside
the router. A bench window blocks the router unit with the same `RefuseManualStart` drop-in
that `run_window.sh` puts on the prod unit today.

## Q2 Preflight / freeze class

**Measured (window C, gate S2):**

- **`GGML_CUDA_NO_PINNED=1` is present** in the child's `/proc/<pid>/environ`, inherited from
  the router unit's environment (F2). `artifacts/child_environ.txt` holds exactly
  `CUDA_VISIBLE_DEVICES=0` and `GGML_CUDA_NO_PINNED=1`. Defence 1 survives router mode.
- **No preflight runs per child.** The router journal has 0 preflight lines across all 7 child
  loads. `ExecStartPre=gpumod preflight all` would run once, at router start, for the router's
  own service id (F2, F10). RAMCheck, VRAMCheck and ModelFileCheck never see a child load,
  and neither does the 10 s quiesce gate in `manager._wait_out_quiesce`. Defence 2 is lost.
- For reference, W1 ran gpumod's preflight for both members by hand before the router
  started: both passed (`artifacts/preflight_*.txt`; pi needs 23400 MB VRAM, 22599 MB RAM was
  available). In router mode nothing would have run them.
- **Memory per load** (`artifacts/cgroup_mem.tsv`, read with care):
    - `MemoryPeak` is the unit's lifetime high-water mark, not a per-model figure. The
      honest per-model reading is `MemoryCurrent`: 20.3 GB with pi loaded, 19.9 GB with
      code after the pi → code swap (the 20.4 GB peak in that row may include the swap
      overlap).
    - The **first** code load registered only 1.08 GB. Code's GGUF pages were already in
      the page cache from the prod unit, and memcg charges a page to the cgroup that
      first faulted it. Code's reload after pi then charged about 20 GB to the router,
      most likely because pi's load had evicted those pages (inferred, not traced).
    - So a `MemoryHigh=` bound (option iii) cannot see a load whose files are cached and
      charged elsewhere. It can bound the router's own growth, but it does not stand in
      for a MemAvailable check.

So a child load that a LAN request triggers can start a 20 GB mmap at any moment with no
MemAvailable check. Today the same load needs `gpumod mode switch`, where preflight can
refuse.

**Options for per-child RAM safety (desk):**

| Option | Mechanism | Verdict |
|---|---|---|
| i. Router-unit preflight sized for the largest member | `ExecStartPre` checks `max(member file_size × factor) + 1024 MiB` once at router start | Necessary, not sufficient: it runs once, but loads happen at arbitrary later times |
| ii. Wrapper binary as the child | Not possible without patching: the child is `/proc/self/exe` (F3) | Ruled out |
| iii. cgroup bound on the router unit | `MemoryHigh=` (maybe `MemoryMax=`); mmap page cache counts toward memcg, so an over-budget child is throttled or OOM-killed inside its own cgroup | Partial at best. It only helps **because** NO_PINNED removes the driver-hang class (page-locked driver memory is not charged to memcg), and it cannot see files already cached and charged to another cgroup (window C: first code load 1.08 GB). Size from `MemoryCurrent` (about 20.3 GB), not `MemoryPeak` |
| iv. gpumod gates loads | Router with `--no-models-autoload`, and gpumod preflights then `POST /models/load` | Breaks the goal: a request for an unloaded model gets 400 "model is not loaded" (F11) |
| v. Upstream hook | A pre-spawn hook in llama.cpp | Out of scope (no upstream patch) |
| vi. Use design (b) | llama-swap runs `systemctl --user start <gpumod unit>`, so `ExecStartPre` preflight runs on **every** load | Closes the gap fully (Q6) |

Desk sizing for (i) and (iii), from file sizes on disk and each preset's factor:

- **Code:** 35571 MiB of GGUF (14818 MiB model plus the 20752 MiB `--ple` ngram shard on
  CPU) × 0.35 + 1024 ≈ 13.5 GB.
- **pi:** 18452 MiB (base plus LoRA plus drafter) × 0.9 + 1024 ≈ 17.6 GB.

This is arithmetic, not a RAMCheck run. W1 did run `gpumod preflight all --verbose` for both,
and both passed, but the `[ram]` line prints only MemAvailable (22590 and 22599 MB), not
the required figure. So these desk numbers remain the only sizing estimate.

## Q3 Swap cost on one 24 GB card

**Measured (window C, gate S3; `artifacts/swap.jsonl`, plus the W3 first load from the raw
`first_load.json`):**

| Switch | Time to first token | Notes |
|---|---|---|
| none → code (first load) | 53.8 s | page cache partly warm |
| code → code (warm reference) | 0.21 s | already loaded; labelled `"from": "none"` in `swap.jsonl` |
| code → pi | **68.8 s** | pi files page-cold; peak 22932 MiB used |
| pi → code | **60.8 s** | code files partly cached |

- With `--models-max 1` only one model was ever resident (VRAM 20872 MiB with code, 22932 MiB
  with pi, never both), confirming F8. The SSE log shows each swap as `unloaded` (exit 0) for
  the old model in the same second as `loading` for the new one.
- **The operator accepted 61-69 s per switch** (2026-12-12). During a switch, every client of
  the incoming model waits; clients of the outgoing model get a cold load on their next
  request.

**In-flight behaviour: only partly exercised.**

- The window's in-flight prompts were too short ("count to 50", about 2 s of decode), so the
  busy model was already idle when the cross-model request arrived. Each "queued" request
  therefore measured a plain cold switch (pi 69.5 s), not a wait behind a busy model.
- **Measured:** a client that disconnects (20 s timeout) after its request has started a model
  load does **not** cancel the load. The router finished loading code and evicted the idle pi
  model anyway (SSE: pi `unloaded` at 17:13:11, code still `loading` 20 s later).
- **Not measured, from source only (F7):** a request for another model while one generates
  waits with no timeout, and the busy model is never evicted. The implementation ticket must
  verify this with a long generation before cutover.
- From source: a **wedged** child (the 2026-12-11 class) keeps `req_count > 0` forever, so
  every request for any other model queues behind it. A wedge in router mode blocks **all**
  models, which makes the gpumod-4vcz watchdog matter more.

## Q4 Parity

**Measured (window C, gate S4; `artifacts/argv_parity.txt`):** each child's
`/proc/<pid>/cmdline` against the rendered prod unit's `ExecStart`, after normalising flag
spellings (F6) and ignoring host, port, alias and `--log-colors`:

| Member | Identical flags | Differences |
|---|---|---|
| code (`swift-qwen4-35b-gsq-iq3xxs-xhigh-code`) | 20 | `--temp 1.0` is spelled `--temperature 1.0` (same value) |
| pi (`qwen38-27b-pi-q4xl-mtp`) | 17 | none; binary is v1.1.1 instead of the preset's v1.1.0 (F3) |

Everything that had to survive did: code's MTP draft (`--spec-type draft-mtp
--spec-draft-n-max 1`, q8_0 draft KV), `--shard`, `--parallel 2 --kv-unified` and the xhigh
`chat-template-kwargs` JSON; pi's `--lora`, `--model-draft`, `--n-gpu-layers-draft 999`,
`--flash-attn on` and its `enable_thinking:false` JSON. The INI's quoted JSON values reached
the child intact.

`gpumod.benchmarks.engine_argv --expect` does **not** fit this check. It requires every
`llama-server` in the unit's cgroup to carry the flags, and the router process carries none
of them. W5 compares `/proc/<child>/cmdline` directly.

## Q5 Migration and watchdog

**Single LAN port: :7140.** Its firewall rule is already open (gpumod-oic2), and code clients
already use it. The router (or llama-swap) takes :7140 on `0.0.0.0`. Members run on loopback
only: router children always do (F4), and llama-swap members bind `127.0.0.1`.

**Clients.**

- **Code clients:** no change (section name = preset id = today's `--alias`).
- **pi clients** (`pi()` helpers on other hosts, the k3s fallback chain on :7121): change the
  base URL from :7121 to :7140 and keep model `qwen38-27b-pi-q4xl-mtp`. Then remove the
  :7121 firewall rule.
- **Risk (F12):** single-model llama-server ignores `model`, so a client that sends a
  placeholder (`"default"`, an old name, an empty string) works today and gets **400 "model
  not found"** behind the router. Before cutover, audit each client's `model` value. Map any
  legacy names with `alias = a,b` in the member section (router), or `aliases:` (llama-swap).
- Clients that pick "the first model" from `/v1/models` see every member and may pick the
  wrong one.

**Adding a model later.** Add a member and re-render. No new port, no firewall rule, no
client change apart from the new name. A preset-file change shows up via
`GET /models?reload=1`: running models whose preset changed are unloaded, and new models are
listed but not loaded (README "GET /models" note 1).

**Bench arms stay outside.** They keep their loopback ports (7141-7144, 7128, ...) and are
never members. A bench window blocks the router unit, as it blocks the prod unit today.

**Watchdog (gpumod-4vcz, shipped in `9850d52` and `c305c5f`).** As shipped:

- `LlamaCppDriver.probe_slots(service, *, model=None)` (`drivers/llamacpp.py`) sends
  `params={"model": model}` and nothing else. A 400 maps to `needs_model`.
- `slot_watchdog.py` refuses opt-in for `models_dir` presets.
- State is keyed `<id>.state.json`. The 4vcz design reserved `<id>@<model>.state.json` for
  router members, but no code implements it yet.

To guard a router, the follow-up needs four changes:

1. **Enumerate loaded members only.** Call `GET /models` and keep entries whose
   `status.value == "loaded"` (`LlamaCppDriver._is_loaded` already parses both formats).
   With `--models-max 1` there is at most one.
2. **Always send `autoload=false`:** `GET /slots?model=<m>&autoload=false`. Without it, a
   tick for a member that was just evicted **loads that member and evicts the one in use**
   (F11). That would be a self-inflicted swap every 30 s. A 400 "model is not loaded" then
   means "evicted between the two calls", which resets that track and is not a wedge.
3. **Extend the opt-in refusal.** It must also cover the new `models_preset` key until
   enumeration exists. Today only `models_dir` is refused.
4. **Detector and action.** The detector is unchanged per member: decision 3b's rule that
   any progress on any slot counts still holds inside each child. Each member gets its own
   track under `<router id>@<model>`. The action restarts the router unit. With
   `--models-max 1` only one child exists, so nothing else is lost. `POST /models/unload`
   is finer-grained, but its force kill cannot free a D-state child either (the 2026-12-11
   case needed SIGKILL), so it adds no safety.

`/health` stays the router's own answer (F11) and says nothing about a child, the same blind
spot as today.

**Cached models (F14).** Router mode as run here also offered two models from the local
download cache to any client. A router deployment must restrict the model list to the preset
(verify the v1.1.1 option for this) or prune the cache. Under design (b), llama-swap serves
only the models in its config.

Under design (b) the watchdog needs **no change**. Every member is still its own gpumod unit
on its own loopback port.

**Security note (LAN-facing).**

- The router's `/models/load`, `/models/unload`, `POST /models` and `DELETE /models` (F13)
  become reachable from the LAN on :7140. Any LAN client can then unload or swap the model
  for everyone, and POST /models can start a download.
- llama-swap exposes its own model-management API and a web UI.
- Either way, decide on `--api-key` (router) or `apiKeys` (llama-swap) before cutover, or
  record that the LAN is trusted.

## Q6 Alternatives

Desk comparison. Only (a) gets GPU time in window C.

- **(a) llama.cpp router mode:** `llama-server --models-preset models.ini --models-max 1`
  on :7140, as one gpumod unit.
- **(b) llama-swap:** MIT, Go single binary, release v282 published 2026-12-12 (GitHub
  releases API, read 2026-12-12). It runs on :7140, and each model entry starts the existing
  gpumod unit:
    - `cmd` runs a small shim, `systemctl --user start <unit>`, then blocks while the unit is
      active;
    - `cmdStop` is `systemctl --user stop <unit>`;
    - `proxy` is `http://127.0.0.1:<member port>` and `checkEndpoint` is `/health`;
    - `aliases` carry legacy names;
    - one `swap: true` group holds the GPU members.

    llama-swap's own Docker example (`docker run` without `-d`, plus `cmdStop: docker stop`)
    establishes the pattern of a foreground cmd plus an external stop. The systemd shim
    follows it; this is an inference, not a documented systemd recipe.
- **(c) Thin name proxy:** a small proxy we write on :7140 that maps `model` to a gpumod
  mode or service, calls `gpumod mode switch`, then forwards.

Score: 2 = good, 1 = partial, 0 = weak.

| Criterion | (a) router mode | (b) llama-swap over gpumod units | (c) name proxy over `gpumod mode switch` |
|---|---|---|---|
| Freeze class, defence 1: `GGML_CUDA_NO_PINNED=1` in the loading process | **2**: inherited from the router unit's env (F2); S2 measured it | **2**: each member unit renders it | **2**: same units |
| Freeze class, defence 2: preflight on **every** load | **0**: router start only (F10); quiesce gate skipped; mitigation (i)+(iii) | **2**: `ExecStartPre` runs on each `systemctl start`; a refusal fails the load cleanly | **2**: lifecycle preflight plus `ExecStartPre` plus the 10 s quiesce gate |
| Swap latency (load dominates in all three) | **2**: old child exits (at most 10 s), then a cold spawn; no Python in the path | **1**: same cold load, plus systemd stop/start, a preflight CLI cold start (a few seconds) and `checkEndpoint` polling | **0**: as (b), plus a `gpumod` cold start, plus `_wait_out_quiesce` (up to 10 s) |
| In-flight protection | **2**: built in; a busy model is never evicted (F7) | **2**: queues when the eviction victim is busy (documented for the matrix engine; group engine to verify) | **0**: we would write the queueing, streaming and cancellation |
| gpumod integration cost | **1**: driver and lifecycle already speak the router API; needs a template branch, INI renderer, ledger row, wake-until-loaded, watchdog enumeration plus `autoload=false` | **1**: new external binary to pin (frequent releases), a shim, an infrastructure unit, a config renderer; members move to loopback; watchdog, parity, bench drop-ins and ledger **unchanged** | **0**: we own a streaming OpenAI proxy (in effect a re-implementation of b) |
| One port, one firewall rule | **2** | **2** | **2** |
| Argv parity with today's units (Q4) | **1**: measured in window C; flag spellings change; pi moves to v1.1.1 | **2**: by construction | **2**: by construction |
| **Total (of 14)** | **10** | **12** | **8** |

**Reading the table:**

- (c) loses: it costs the most to build and gives nothing (b) does not.
- (a) and (b) differ on one thing that matters on this host. (b) keeps defence 2 and keeps
  every existing per-unit tool working: the watchdog, `RefuseManualStart` bench blocks,
  `engine_argv` and the ledger. (a) is faster to adopt, but it relaxes RAMCheck for every
  LAN-triggered load. `.claude/CLAUDE.md` says not to relax RAMCheck "without a fresh
  GGML_CUDA_NO_PINNED benchmark on the new floor".
- Swap latency is about the same in all three because model load dominates.

## What window C decided

1. **S2 / Q2: passed.** `GGML_CUDA_NO_PINNED=1` reaches the child. Preflight does not run
   per child, as predicted.
2. **S4 / Q4: passed.** Full argv parity apart from one flag spelling and pi's binary.
3. **S3 / Q3: measured.** 61-69 s per switch. **The operator accepted this.** Busy-queue
   behaviour is from source only (see Q3).
4. **Stop and cgroup: passed.** After `systemctl --user stop`, 0 router-spawned
   `llama-server` processes and 0 MiB used. `MemoryCurrent` was about 20 GB per loaded model
   when the router itself faulted the files in, but only 1.08 GB when they were already
   cached (Q2).

Result: **GO-WITH-CHANGES, design (b) llama-swap over gpumod units.** Design (a) stays the
fallback only if the operator explicitly accepts the preflight gap with mitigations (i) and
(iii) and closes F14. The follow-up ticket, gpumod-no7z (child of gpumod-7ggy,
`discovered-from` gpumod-7ggy.1), carries the Q1/Q5 design points, the F14 restriction, an API-key decision, a client `model`
audit, and a busy-queue test with a long generation.

## Window C runbook

Run on 2026-12-12 with three fixes, which are applied in the blocks below:
`--models-preset` takes an absolute path (`systemd-run` starts in `$HOME`); `iso` is a shell
function and cannot be called from `xargs`; and the stop check counts only `llama-server`
processes that did not exist before the router (the host also runs iGPU embedding and
rerank containers). The in-flight prompts were too short to keep a model busy (see Q3); use
a long generation when repeating them.

Hard limits: **loopback :7150 only, `--models-max 1`, `load-on-startup = false`, at most
90 min**. Isolation per the wave's hard constraint 3:

- prod blocked with a `RefuseManualStart` drop-in;
- `gpumod mode switch blank`;
- LAN clients and daily agents stopped by the operator;
- contamination watchdog and isolation log;
- a trap that restores `gpumod mode switch code` and `/health` 200 on :7140.

Patterns are copied from
[`run_window.sh`](https://github.com/jaigouk/gpumod/blob/main/docs/benchmarks/20261212_swift_parallel2/run_window.sh):
block/unblock, `watchdog`, `is_descendant`, `xid_count`, `cleanup` and the integrity gate.

**Before the window (operator):**

- `tmux new -s bench` for the run and a separate `tmux new -s monitor` with `nvidia-smi -l 5`,
  `journalctl --user -u r7ggy-router.service -f` and `watch -n 5 'free -h; dmesg | tail -3'`;
- LAN apps and agents stopped;
- `/run/egpu-link-unsafe` absent;
- `sudo /usr/local/sbin/egpu-link-integrity.sh 32 10` must PASS.

Budget: W0-W2 about 10 min, W3 5, W4 about 30, W5 5, W6 5, restore 5. About 60 min, leaving
30 min of slack.

### W0: setup and isolation

```bash
cd "$(git rev-parse --show-toplevel)"
export XDG_RUNTIME_DIR=/run/user/$(id -u) PYTHONUNBUFFERED=1
D=docs/research/20261212_router_mode_spike; A=$D/artifacts; mkdir -p "$A"
R=.notes/2026-12-12/router; mkdir -p "$R"           # raw, gitignored
ISO=$A/isolation.log
BIN=$HOME/bin/llama.cpp-v1.1.1/build/bin/llama-server
CODE=swift-qwen4-35b-gsq-iq3xxs-xhigh-code; PI=qwen38-27b-pi-q4xl-mtp
U=r7ggy-router; B=http://127.0.0.1:7150
iso() { echo "$(date -Iseconds) $*" | tee -a "$ISO"; }
xid_count() { journalctl -k -b --no-pager -q 2>/dev/null | grep -c Xid || true; }
mem_avail_mib() { awk '/^MemAvailable:/{printf "%d", $2/1024}' /proc/meminfo; }
SINCE=$(date -Iseconds); XIDBASE=$(xid_count)
iso "RUN_BEGIN xidbase=$XIDBASE driver=$(head -1 /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"

for P in $CODE $PI; do
  dd="$XDG_RUNTIME_DIR/systemd/user/$P.service.d"; mkdir -p "$dd"
  printf '[Unit]\nRefuseManualStart=yes\n' > "$dd/99-bench-block.conf"
done
systemctl --user daemon-reload
for P in $CODE $PI; do iso "BLOCK $P RefuseManualStart=$(systemctl --user show -p RefuseManualStart --value $P.service)"; done

cleanup() {
  systemctl --user stop $U.service 2>/dev/null; systemctl --user reset-failed $U.service 2>/dev/null
  iso "ROUTER_STOP leftover_llama_server=$(new_ls) used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
  for P in $CODE $PI; do rm -f "$XDG_RUNTIME_DIR/systemd/user/$P.service.d/99-bench-block.conf"; done
  systemctl --user daemon-reload; iso "UNBLOCK"
  uv run gpumod mode switch code > "$R/restore.log" 2>&1
  for _ in $(seq 1 60); do curl -sf http://127.0.0.1:7140/health >/dev/null && break; sleep 5; done
  iso "RESTORE :7140 /health=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7140/health) (operator: check from a LAN client, restart LAN apps + agents)"
  uv run python -m gpumod.benchmarks.host_events --since "$SINCE" --engine llamacpp --arm-id router --label windowC --jsonl "$A/host_events.jsonl"
  iso "RUN_END xid_now=$(xid_count) base=$XIDBASE contamination_lines=$(grep -c CONTAMINATION "$ISO")"
}
trap cleanup EXIT

uv run gpumod mode switch blank > "$R/blank.log" 2>&1 || exit 1; sleep 10
iso "GPU after blank: compute_pids=[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
iso "MemAvailable=$(mem_avail_mib) MiB"
```

Stop if compute pids are not empty, if `/run/egpu-link-unsafe` exists, or if the integrity
check did not PASS.

### W1: what preflight would have said (the router will not run it)

```bash
for P in $CODE $PI; do
  uv run gpumod preflight all --service-id $P --verbose 2>&1 | sed "s#$HOME#~#g" > "$A/preflight_$P.txt"
  iso "PREFLIGHT $P rc=${PIPESTATUS[0]}"
done
```

### W2: start the router (transient unit, loopback, nothing loaded)

```bash
sed "s#~/#$HOME/#g" "$D/models.ini" > "$R/models.rendered.ini"     # never committed
BASE_LS=" $(pgrep -x llama-server | tr '\n' ' ')"   # pre-existing (iGPU containers), excluded from stop checks
new_ls() { local n=0; for p in $(pgrep -x llama-server); do case "$BASE_LS" in *" $p "*) ;; *) n=$((n+1));; esac; done; echo $n; }
systemd-run --user --unit=$U --property=TimeoutStopSec=20 \
  --setenv=CUDA_VISIBLE_DEVICES=0 --setenv=GGML_CUDA_NO_PINNED=1 \
  "$BIN" --models-preset "$PWD/$R/models.rendered.ini" --models-max 1 --host 127.0.0.1 --port 7150
for _ in $(seq 1 30); do curl -sf $B/health >/dev/null && break; sleep 1; done
curl -s $B/models | python3 -c 'import json,sys; [print(m["id"], m.get("status",{}).get("value")) for m in json.load(sys.stdin)["data"]]' | tee "$A/models_initial.txt"
iso "ROUTER_UP pid=$(systemctl --user show -p MainPID --value $U.service) used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
( RP=$(systemctl --user show -p MainPID --value $U.service)
  is_desc() { local p=$1; while [ -n "$p" ] && [ "$p" -gt 1 ]; do [ "$p" = "$RP" ] && return 0; p=$(awk '{print $4}' /proc/$p/stat 2>/dev/null); done; return 1; }
  while :; do for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d ' '); do
      is_desc "$p" || iso "CONTAMINATION foreign_pid=$p comm=$(cat /proc/$p/comm 2>/dev/null)"; done
    [ "$(xid_count)" -gt "$XIDBASE" ] && { iso "XID delta: stopping $U"; systemctl --user stop $U.service; }
    sleep 15; done ) & WD=$!
```

Expected: both members listed as `unloaded`, about 0 MiB used (F10).

### W3: Q2 child environment and preflight

```bash
req() {  # $1=model $2=max_tokens -> one streamed request; prints time-to-first-chunk and total
  uv run python - "$B" "$1" "$2" <<'EOF'
import json, sys, time, urllib.request
base, model, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
body = json.dumps({"model": model, "stream": True, "max_tokens": n,
                   "messages": [{"role": "user", "content": "Count from 1 to 50."}]}).encode()
t0 = time.monotonic(); first = None; code = None
try:
    r = urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", body,
                               {"Content-Type": "application/json"}), timeout=900)
    code = r.status
    for line in r:
        if first is None and line.startswith(b"data:") and b"[DONE]" not in line:
            first = time.monotonic() - t0
except urllib.error.HTTPError as e:
    code = e.code
print(json.dumps({"model": model, "http": code, "first_s": round(first, 2) if first else None,
                  "total_s": round(time.monotonic() - t0, 2)}))
EOF
}
req $CODE 16 | tee "$R/first_load.json"
RP=$(systemctl --user show -p MainPID --value $U.service)
CP=$(pgrep -P "$RP" -x llama-server | head -1)
ps -o pid,ppid,etimes,args --ppid "$RP" | sed "s#$HOME#~#g" > "$A/child_tree.txt"
tr '\0' '\n' < /proc/$CP/environ | grep -E '^(GGML_CUDA_NO_PINNED|CUDA_VISIBLE_DEVICES|LLAMA_ARG_)' \
  | sed "s#$HOME#~#g" > "$A/child_environ.txt"                        # gate S2
iso "Q2 child=$CP NO_PINNED=$(grep -c '^GGML_CUDA_NO_PINNED=1$' "$A/child_environ.txt")"
iso "Q2 preflight_lines_in_router_journal=$(journalctl --user -u $U.service --since "$SINCE" --no-pager -o cat | grep -ciE 'preflight')"   # expected 0
printf 'model\tMemoryPeak\tMemoryCurrent\tMemAvailable_MiB\n' > "$A/cgroup_mem.tsv"
cg() { printf '%s\t%s\t%s\t%s\n' "$1" "$(systemctl --user show -p MemoryPeak --value $U.service)" \
       "$(systemctl --user show -p MemoryCurrent --value $U.service)" "$(mem_avail_mib)" >> "$A/cgroup_mem.tsv"; }
cg $CODE
```

Do not capture the full environ. Only the filtered variables go to `artifacts/`.

### W4: Q3 swap latency and in-flight behaviour

```bash
swap() {  # $1=from $2=to : one row in swap.jsonl, "switch_s" = time to first token of $2
  local before=$(mem_avail_mib) r; r=$(req "$2" 16)
  python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(json.dumps({"from":sys.argv[2],"to":sys.argv[3],"http":d["http"],"switch_s":d["first_s"],"total_s":d["total_s"],"mem_avail_before_mib":int(sys.argv[4])}))' \
    "$r" "$1" "$2" "$before" | tee -a "$A/swap.jsonl"
  cg "$2"; iso "SWAP $1->$2 $r used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
}
curl -sN $B/models/sse | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done > "$R/sse.log" & SSE=$!
swap none $CODE          # warm reference
swap $CODE $PI           # cold switch 1 (S3 row)
swap $PI $CODE           # cold switch 2 (S3 row)

# in-flight 1: long code generation, then a pi request 5 s later
( req $CODE 2048 > "$R/inflight_code.json" ) & L=$!; sleep 5
req $PI 16 > "$R/inflight_pi.json"; wait $L
iso "INFLIGHT code=$(cat "$R/inflight_code.json") pi=$(cat "$R/inflight_pi.json")"

# in-flight 2: a queued request whose client gives up must not evict the busy model
( req $PI 2048 > /dev/null ) & L=$!; sleep 5
timeout 20 bash -c "$(declare -f req); B=$B req $CODE 16" > "$R/cancel.json" 2>&1; wait $L
iso "CANCEL after: $(curl -s $B/models | python3 -c 'import json,sys; print([(m["id"], m.get("status",{}).get("value")) for m in json.load(sys.stdin)["data"]])')"   # expected: pi still loaded (measured: pi evicted, because the short prompt left pi idle; see Q3)
kill $SSE 2>/dev/null
```

Copy the `sse.log` `model_status` lines (timestamps plus status only, no paths) to
`artifacts/sse_status.txt`. During the swaps, peak VRAM must show one model at a time (F8).

### W5: Q4 argv parity

```bash
for M in $PI $CODE; do
  req $M 4 > /dev/null
  CP=$(pgrep -P "$(systemctl --user show -p MainPID --value $U.service)" -x llama-server | head -1)
  tr '\0' '\n' < /proc/$CP/cmdline > "$R/child_argv_$M.txt"
done
uv run python - "$R" "$CODE" "$PI" <<'EOF' | sed "s#$HOME#~#g" > docs/research/20261212_router_mode_spike/artifacts/argv_parity.txt
import os, shlex, sys
from pathlib import Path
raw, members = Path(sys.argv[1]), sys.argv[2:]
ALIAS = {"-ot": "--override-tensor", "-ctkd": "--cache-type-k-draft", "--spec-draft-type-k": "--cache-type-k-draft",
         "-ctvd": "--cache-type-v-draft", "--spec-draft-type-v": "--cache-type-v-draft", "--ple": "--shard",
         "-md": "--model-draft", "--spec-draft-model": "--model-draft", "-kvu": "--kv-unified",
         "-ngld": "--n-gpu-layers-draft", "--spec-draft-ngl": "--n-gpu-layers-draft", "--gpu-layers-draft": "--n-gpu-layers-draft",
         "-t": "--threads", "-np": "--parallel", "-fa": "--flash-attn", "-c": "--ctx-size", "-ngl": "--n-gpu-layers",
         "-m": "--model", "-lm": "--load-mode", "-lzm": "--lazy-mode"}
IGNORE = {"--host", "--port", "--alias", "--log-colors"}
def norm(argv):
    out, i = {}, 1
    while i < len(argv):
        f = ALIAS.get(argv[i], argv[i]); v = None
        if i + 1 < len(argv) and not argv[i + 1].startswith("--") and not (argv[i + 1].startswith("-") and not argv[i + 1][1:2].isdigit()):
            v = argv[i + 1]; i += 1
        if f not in IGNORE: out[f] = v
        i += 1
    return out
def unit_argv(sid):
    text = Path(os.path.expanduser(f"~/.config/systemd/user/{sid}.service")).read_text()
    line = text.split("ExecStart=", 1)[1].split("\n\n", 1)[0].replace("\\\n", " ")
    return shlex.split(line)
for m in members:
    prod, child = unit_argv(m), (raw / f"child_argv_{m}.txt").read_text().split("\n")[:-1]
    p, c = norm(prod), norm(child)
    print(f"== {m}\nbinary prod={prod[0]} child={child[0]}")
    for k in sorted(set(p) | set(c)):
        if p.get(k, "<absent>") != c.get(k, "<absent>"):
            print(f"DIFF {k}: prod={p.get(k, '<absent>')} child={c.get(k, '<absent>')}")
    print(f"same={sum(1 for k in p if k in c and p[k] == c[k])} prod_only={sorted(set(p) - set(c))} child_only={sorted(set(c) - set(p))}")
EOF
```

The code prod unit is whatever `gpumod template install` last rendered. Since gpumod-7ggy.2
it carries `--parallel 2 -kvu`, and the expected diff is empty apart from spelling and the
ignored keys (measured: only `--temp`/`--temperature`).

### W6: stop semantics, then restore (trap)

```bash
kill $WD 2>/dev/null
systemctl --user stop $U.service
sleep 2; iso "STOP_CHECK llama_server_procs=$(new_ls) used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
# leaving the shell runs cleanup(): unblock, mode switch code, :7140 /health 200, host_events, RUN_END
```

**Any Xid:** stop, rename that step's artifacts to `*.xid`, and comment on gpumod-fibk. Do
not retry blindly.

**After the window (done 2026-12-12 in `10893f4`):** the S7 PII scan on `artifacts/`, Q2-Q4
filled in, and the provisional `Recommendation:` line replaced.

## References

Primary, authoritative for the pinned build (local v1.1.1 tree, read 2026-12-12):

- llama.cpp server README: router mode, model presets, routing, memory-based unloading,
  `/models` API, `/slots`, `/metrics`, sleeping. Local `tools/server/README.md` of v1.1.1.
  Upstream: <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>
- llama.cpp v1.1.1 source, for F2-F13:
    - `tools/server/server-models.cpp`: `get_environment`, `update_args`, `load`,
      `request_stop`, `ensure_model_ready`, `proxy_get`, `router_validate_model`
    - `tools/server/server-models-sched.cpp`: `has_capacity`, `pick_victim`, `tick`,
      `try_claim`, `make_room`, `memory_enabled`
    - `tools/server/server.cpp`: `server_run_router`
    - `tools/server/server-common.cpp`: `get_server_exec_path`
    - `common/preset.cpp`: INI grammar, `load_from_ini`, `to_args`
    - `common/arg.cpp`: flag spellings, `load-on-startup`/`stop-timeout`, `--timeout`
      default 3600 s

llama-swap:

- Repository (MIT, Go; latest release v282, 2026-12-12 via the GitHub releases API):
  <https://github.com/mostlygeek/llama-swap>
- Config reference (`cmd`, `cmdStop`, `proxy`, `checkEndpoint`, `ttl`, `aliases`, `env`,
  `concurrencyLimit`, routing `group`/`matrix`/`capacity`, `hooks.on_startup.preload`):
  <https://github.com/mostlygeek/llama-swap/blob/main/docs/config.example.yaml>
- "Writing the cmd for a model" (updated 2026-11-04):
  <https://github.com/mostlygeek/llama-swap/blob/main/docs/kb/guides/model-runtime/writing-cmd.md>

Secondary write-ups. Their claims are treated as leads and checked against the README and
source above:

- "llama.cpp Router Mode in 2026: One Endpoint for All Your GGUF Models (Setup, Preset Files,
  and the VRAM Traps)", 2026-08-04. It says `--models-max` counts models not memory, warns
  of a reported limit-check race (issue #20137, closed as stale) and says idle models are not
  unloaded by default:
  <https://runaihome.com/blog/llama-server-router-mode-multi-model-setup-2026/>
- "llama-swap and llama-server Router Mode: Many Models Behind One Endpoint", 2026-09-28.
  Side-by-side of (a) and (b); no swap measurements; says nothing about pinned memory:
  <https://www.bigiron.cc/guides/llama-swap-and-llama-server-router-mode-many-models-behind-one-endpoint>
- "Llama-Server Router Mode: Dynamic Model Switching Without Restarts":
  <https://www.glukhov.org/llm-hosting/llama-cpp/llama-server-router-mode/>
- "From One Model to Many: Hosting Multiple Local Models with llama.cpp":
  <https://soypetetech.substack.com/p/from-one-model-to-many-hosting-multiple>
- "The new Router mode in llama cpp server":
  <https://medium.com/@kalyanks/the-new-router-mode-in-llama-cpp-server-27f4e3606be9>
- llama-swap quickstart: <https://www.glukhov.org/llm-hosting/llama-swap/>; KDnuggets, "How to
  Run Multiple LLMs Locally Using Llama-Swap on a Single Server":
  <https://www.kdnuggets.com/how-to-run-multiple-llms-locally-using-llama-swap-on-a-single-server>

Swap-cost research. None of these measures llama.cpp:

- "Breaking the Ice: Analyzing Cold Start Latency in vLLM", arXiv 2606.07362 (v1 2026-06-05,
  v3 2026-06-29). It finds that engine startup is mostly CPU-bound and splits it into six
  steps: <https://arxiv.org/abs/2606.07362>
- "PhOSv1: Efficient Scaling of Model Sleeping on a Single Server ... with GPU-Context
  Deduplication", arXiv 2610.39999 (2026-10-29). On A800 80 GB with vLLM: average cold start
  24.41 s against 4.89 s with sleep, and about 430 ms to create a CUDA context. Sleeping
  engines keep memory resident, which a 24 GB card cannot spare for a second 20 GB model:
  <https://arxiv.org/html/2610.39999>
- Background, older than the window: vLLM Sleep Mode (2025-10-26):
  <https://vllm.ai/blog/2025-10-26-sleep-mode>

gpumod (this repository):

- Code preset: [`presets/llm/swift-qwen4-35b-gsq-iq3xxs-xhigh-code.yaml`](https://github.com/jaigouk/gpumod/blob/main/presets/llm/swift-qwen4-35b-gsq-iq3xxs-xhigh-code.yaml);
  pi preset: [`presets/llm/qwen38-27b-pi-q4xl-mtp.yaml`](https://github.com/jaigouk/gpumod/blob/main/presets/llm/qwen38-27b-pi-q4xl-mtp.yaml)
- Unit template: [`src/gpumod/templates/systemd/llamacpp.service.j2`](https://github.com/jaigouk/gpumod/blob/main/src/gpumod/templates/systemd/llamacpp.service.j2);
  router-mode driver: [`src/gpumod/services/drivers/llamacpp.py`](https://github.com/jaigouk/gpumod/blob/main/src/gpumod/services/drivers/llamacpp.py)
- r1av window harness and results: [`docs/benchmarks/20261212_swift_parallel2/`](../../benchmarks/20261212_swift_parallel2/README.md)
- Freeze class and RAMCheck calibration: [OOM protection findings](../20260525_oom_protection_findings/FINDINGS.md)
