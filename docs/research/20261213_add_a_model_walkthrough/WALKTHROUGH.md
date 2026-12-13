# Add-a-model walkthrough (gpumod-7rtq.4, 2026-12-13)

Acceptance test for the docs epic gpumod-7rtq: an operator who knows nothing about
gpumod's code walks the published docs from the front door to a routed model, and
every gap found is either fixed in the docs or filed as a ticket. Offline portion
only — the live start + request + restore is a supervised GPU window (script at the
end of this file). Scratch preset, mode and routing file lived under
`~/gpumod-walkthrough/`, registered via `GPUMOD_EXTRA_PRESET_DIRS` /
`GPUMOD_EXTRA_MODE_DIRS` (documented in the how-to, section 7 and 9). Nothing was
written under `presets/`, `modes/` or `routing/` in the repo.

The walk-through model: the smallest chat-capable GGUF under `~/bin/models/`
(`qmd/qmd-query-expansion-1.7B-q4_k_m.gguf`, Qwen3 architecture per its GGUF header,
1.28 GiB). Scratch preset id `qmd-query-expansion-1p7b-q4`, scratch mode
`walkthrough`, scratch port 7189. All scratch state was removed after the offline
steps (see Cleanup).

| step | doc + anchor followed | result | gap | status |
|---|---|---|---|---|
| 1. Front door: find the add-a-model procedure | `docs/index.md` -> Getting Started -> "Create or change a preset or mode" (published, `internal/presets-workflow.md`) | The how-to is linked from the front door and from getting-started/index.md; no source reading needed to find it | none | ok |
| 2. Preconditions: gpumod installed, DB initialized, GPU visible | docs/getting-started/index.md (Installation, First-time setup), `gpumod status` | `gpumod status` showed the GPU, the active mode and the service table | none | ok |
| 3. Pick a small GGUF under `~/bin/models/` | how-to §1 (upstream recipe) + §4 (model paths under `$HOME/bin/models/`) | Walked the local files, read the GGUF header directly (llama reader not needed by docs; general metadata gave architecture, layer count, ctx, KV-head geometry) | none | ok |
| 4. Get a VRAM starting number for an unseen model | `gpumod model register --source gguf` / `gpumod model info --context-size N` (docs/getting-started/cli.md#gpumod-model) | Worked: Base VRAM 1346 MB for the GGUF. But the how-to §4 never points here; the operator has no documented way to arrive at a provisional `vram_mb` for a brand-new model. Also `model info` shows no KV/1k for GGUF-sourced models (`-`) | How-to §4 lacked the registry starting point and the KV/buffer add-on | fixed (how-to §4 now points at `model register`/`model info`, says Base VRAM is weights only, points the KV estimate at §3, and names `gpumod model remove` for a scratch row) |
| 5. Provisional `vram_mb` for preflight | how-to §4 ("Provisional `vram_mb`") | The constraint (`vram_mb + MTP overhead + 256 <= 23649`) is clear, but the same bullet gave no method for the first number (see step 4) | same as step 4 | fixed (same edit) |
| 6. `kv_cache_per_1k` before the first measurement | how-to §3 (KV cache) | §3 says "measured, not estimated" with a `# measured` comment required — but a brand-new preset needs a value for `simulate` before any measured peak exists. Wrote an estimate from the GGUF metadata, marked `# estimated ... not measured yet` | §3 did not say what to write before the first measurement | fixed (§3 now allows a clearly marked pre-measurement estimate, replaced after §5) |
| 7. Write the preset YAML in a scratch dir, register it | how-to §7 (GPUMOD_EXTRA_PRESET_DIRS, `:`-separated), Presets Reference "Creating custom presets" and "Preset YAML schema" | Schema was complete (id rules, required fields, unit_vars); the scratch dir was accepted both flat and with an `llm/` subdir; a duplicate built-in id in the scratch dir errored loudly naming both files | none | ok |
| 8. Sync and verify the preset registered | how-to §7 ("A syncing CLI call takes the edit live"), docs/getting-started/cli.md#preset-sync | The preset WAS synced (visible in `service status <id>` and `service list --json`), but two verification traps: the `service list` table shows display names, not ids (grepping the id finds nothing), and the sync summary counted the insert as `unchanged` ("0 inserted ... 95 unchanged") | §7 had no verification step; the counter misreport is a CLI bug | fixed (§7 verification step added; counter bug filed as ticket gpumod-iqxz.1) |
| 9. Write the mode YAML in a scratch mode dir | how-to §9 (GPUMOD_EXTRA_MODE_DIRS, use `modes/code.yaml` as template, id rules), mode list | `gpumod mode list` showed the scratch mode with its VRAM sum; `mode status` correctly takes no argument (docs are right; an early operator mistake, not a gap) | none | ok |
| 10. Re-render the whole matrix | how-to §7 (`gpumod template install-all --yes`), cli.md#template-install-all | exit 0, every unit written (scratch unit included), daemon-reload done, no skipped/error lines | none | ok |
| 11. Preflight the scratch service | how-to §4/§5, cli.md#gpumod-preflight | `--verbose` printed per-check lines. VRAM check FAILed because the production code member holds the card — correct behavior offline, re-runs in the GPU window. `[model_file]` skipped for a non-split `model_path`-only preset, which the Presets Reference (RAMCheck section) documents | none | ok |
| 12. Simulate the mode | how-to §9 (`gpumod simulate mode <id>`) | Fits line + service table, exit 0 | none | ok |
| 13. Add a llama-swap routing member (offline) | how-to §8, cli.md#gpumod-llama-swap | Wrote the member into a scratch routing file and rendered it with `gpumod llama-swap render --routing <file>` — exit 0, correct v282 config (member cmd/cmdStop via systemctl, loopback proxy, concurrencyLimit 32). But how-to §8 only says "add a members entry in `routing/llama-swap.yaml`"; trying a member without touching the repo routing file was undocumented | §8 lacked the scratch-routing-file variant (`--routing` on render and install) | fixed (§8 step 1 now says write the same shape into a scratch file and use `--routing <file>.yaml` for both commands) |
| 14. Fit test (how-to §6) | how-to §6 | Skipped: the walkthrough preset is throwaway; the fit-test pattern targets permanent eGPU-host presets | none | ok |

No step forced reading `src/`. The how-to's host-facts table cites `src/` and
`tests/unit/` paths as "where it comes from", but always gives the values inline,
so an operator never has to open them.

## LIVE WINDOW SCRIPT

Commands for the supervised GPU window (operator present, LAN clients stopped).
Env before anything: `export XDG_RUNTIME_DIR=/run/user/$(id -u)`,
`export GPUMOD_EXTRA_PRESET_DIRS="$HOME/gpumod-walkthrough/presets"`,
`export GPUMOD_EXTRA_MODE_DIRS="$HOME/gpumod-walkthrough/modes"`.

```bash
# --- re-register the scratch state (cleaned after the offline steps) ---
# scratch files restored at ~/gpumod-walkthrough/{presets/llm,modes}/
gpumod preset sync                          # registers the scratch preset (verify: gpumod service status qmd-query-expansion-1p7b-q4)
gpumod mode sync                            # registers the scratch mode
gpumod template install qmd-query-expansion-1p7b-q4 --yes   # re-write the scratch unit

# --- isolate the card (how-to section 5, step 1) ---
systemctl --user stop gpumod-llama-swap.service
gpumod mode switch blank
nvidia-smi --query-gpu=memory.used,memory.free --format=csv

# --- preflight on the idle card (how-to section 4) ---
gpumod preflight all --service-id qmd-query-expansion-1p7b-q4 --verbose   # must PASS now

# --- start through gpumod (how-to section 5, step 2) ---
gpumod service start qmd-query-expansion-1p7b-q4
journalctl --user -u qmd-query-expansion-1p7b-q4.service | grep -i 'offloaded'   # expect "offloaded N/N layers"

# --- measure the peak (how-to section 5, step 3) ---
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > /tmp/vram-scratch.csv &
curl -s http://127.0.0.1:7189/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qmd-query-expansion-1p7b-q4","messages":[{"role":"user","content":"<near-full-context prompt, ~7.5k tokens>"}],"max_tokens":512}'
kill %1   # peak = max of /tmp/vram-scratch.csv

# --- size it (how-to section 5, step 4) ---
# vram_mb = ceil10(peak + 300); edit ~/gpumod-walkthrough/presets/llm/*.yaml
# (vram_mb + kv_cache_per_1k with "# measured <date>" comments), then:
gpumod preset sync
gpumod template install qmd-query-expansion-1p7b-q4 --yes

# --- route it through llama-swap (how-to section 8, step 3; scratch routing, not the repo file) ---
gpumod llama-swap install --yes --routing "$HOME/gpumod-walkthrough/routing.yaml"

# --- one client request through :7140 (epic G4) ---
curl -s http://127.0.0.1:7140/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qmd-query-expansion-1p7b-q4","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":32}'
# expect HTTP 200, choices[0].message content, usage with tokens > 0, model = qmd-query-expansion-1p7b-q4

# --- restore the production state (how-to section 5, step 5) ---
gpumod service stop qmd-query-expansion-1p7b-q4
gpumod llama-swap install --yes            # re-render from the repo routing/llama-swap.yaml (production members)
gpumod mode switch code
systemctl --user start gpumod-llama-swap.service
gpumod mode status
# and confirm the LAN port answers for the production member:
curl -s http://127.0.0.1:7140/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"swift-qwen4-35b-gsq-iq3xxs-xhigh-code","messages":[{"role":"user","content":"ping"}],"max_tokens":8}'

# --- scratch cleanup after the window ---
rm -f ~/.config/systemd/user/qmd-query-expansion-1p7b-q4.service && systemctl --user daemon-reload
unset GPUMOD_EXTRA_PRESET_DIRS GPUMOD_EXTRA_MODE_DIRS
rm -f ~/gpumod-walkthrough/presets/llm/*.yaml ~/gpumod-walkthrough/modes/*.yaml
gpumod prune --yes                          # drops the scratch service + mode rows
gpumod model remove qmd-query-expansion-1.7B-q4_k_m.gguf
rm -rf ~/gpumod-walkthrough
```

## Cleanup performed after the offline steps (2026-12-13)

- Removed `~/.config/systemd/user/qmd-query-expansion-1p7b-q4.service` (written by
  `template install-all --yes`) and ran `systemctl --user daemon-reload`. The unit
  was never started, so no stop was needed.
- Removed the scratch preset YAML, mode YAML and the probe YAMLs used to bisect
  loader behavior, then ran `gpumod preset sync` (items kept with the documented
  "origin dir not configured" warning) and `gpumod prune --yes`, which deleted the
  scratch service row and the scratch mode row.
- Removed the model-registry row with `gpumod model remove
  qmd-query-expansion-1.7B-q4_k_m.gguf`.
- Removed `~/gpumod-walkthrough/` entirely.
- Verified: `service list --json` holds exactly the 94 built-in presets (1:1 with
  the YAML files on disk), no scratch mode, no registry row, no unit file.
  `llama-swap render` never wrote anything (it prints to stdout); the live
  llama-swap config and unit were not touched.

## Gaps and how they were closed

1. Provisional `vram_mb` for a brand-new model had no documented starting point —
   fixed in how-to §4 (model registry pointer + KV/buffer add-on + `model remove`).
2. `kv_cache_per_1k` had no documented pre-measurement value — fixed in how-to §3
   (clearly marked estimate, replaced after the measured peak).
3. No sync verification step, and the two traps that cost the walkthrough time
   (`service list` shows display names only; the sync summary counts an extra-dir
   insert as `unchanged`) — verification step fixed in how-to §7; the counter bug
   filed as ticket gpumod-iqxz.1 (preset-tooling epic).
4. llama-swap routing for a scratch preset (try a member without touching the repo
   routing file) — fixed in how-to §8 (`--routing` on render and install).

Open gaps: 0

## GPU window performed (2026-12-13, operator present)

The LIVE WINDOW SCRIPT ran as written (env vars, re-register, isolate, preflight
PASS on the idle card, start, peak measurement, sizing, scratch routing, the
:7140 request, restore) with these results and one deviation:

- Scratch service: started clean, `offloaded` line not present in the journal
  (v1.1.1 logs `model loaded` instead); health :7189 -> 200, 2448 MiB resident.
- Peak measurement: first attempt hit the 8192 ctx limit with a 16k-token prompt
  (the how-to's "near-full-context" phrase has no token-count guidance - a
  readability nit, recorded here, not a gate gap); second attempt with 7009
  prompt + 178 completion tokens: peak 2458 MiB. Sized vram_mb = ceil10(2458+300)
  = 2760, marked `# measured`.
- :7140 request: HTTP 200, model `qmd-query-expansion-1p7b-q4`,
  completion_tokens 32, prompt_tokens 14 (G4 evidence).
- Restore deviation (gap, ticketed): `gpumod llama-swap install --yes` on the
  already-running router rewrote the config but did not reload the process;
  /v1/models kept serving the scratch-only config until a manual
  `systemctl --user restart gpumod-llama-swap.service`. Filed as
  **gpumod-hrtf** (add-a-model path, parent gpumod-iqxz). After the manual
  restart: production members restored, code member loaded (20884 MiB), one
  ping through :7140 returned 200 with 8 completion tokens, `gpumod mode status`
  shows code mode active.
- Cleanup: scratch unit removed + daemon-reload, scratch YAMLs removed,
  `preset sync` + `prune --yes` dropped the scratch rows, `model remove` cleared
  the registry row, `~/gpumod-walkthrough/` deleted, scratch env vars unset.

Open gaps: 0
