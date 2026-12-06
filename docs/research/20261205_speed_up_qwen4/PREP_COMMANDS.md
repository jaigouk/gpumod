# Prep commands for the Qwen4-35B-A3B retune (operator runs these)

Run these by hand on the eGPU host before the retune ticket starts. Nothing here
changes the production presets. Only the two smoke tests (end of sections 1
and 3) use the GPU, and they need the GPU free. Every download is pinned and
checked against its published hash. Section 2 installs third-party code
(Strata), so read what you run first.

New folders this creates, and nothing else:

- `~/bin/models/Qwen4-35B-A3B/engram/` and `~/bin/models/Qwen4-35B-A3B/UD-IQ4_NL/`, next to the existing `UD-IQ4_XS/`
- `~/bin/models/qwen4-35b-a3b/` for the Strata packs
- `~/bin/strata-v0.2.28/`, the Strata clone. Its venv, engine and prepared files stay inside it, under `data/`

Disk needed: about 100 GB, or about 125 GB with the optional UD-Q4_K_S
(`df` showed ~819 GB free on 2026-12-05). Hashing about 90 GB takes a while.

Checked on 2026-12-05:

| Item | Value |
|---|---|
| Unsloth repo | `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c` (2026-12-04) |
| llama.cpp | `~/bin/llama.cpp-v1.1.1` already has `--ple`, `--lazy-mode`, `--chat-template-kwargs` and `--spec-draft-n-max`, so no rebuild is needed |
| Strata | git tag `v0.2.28` (2026-12-05), installed natively with `setup.sh` (no Docker). Qwen4 support starts at 0.2.26 |
| Strata packs | `strata-engine/Qwen4-35B-A3B-Strata` (ships a `SHA256SUMS.txt`) |
| Driver | 580.159.03. Strata's CUDA 13 builds need ≥ 580 |

---

## 0. Pre-checks

```bash
cd /path/to/gpumod   # the repo checkout
df -h ~/bin/models | tail -1
free -g | head -2
nvidia-smi --query-gpu=driver_version,name,memory.total --format=csv,noheader
```

Two stray zero-byte files are in the existing model folder. They came from an
earlier command that went wrong. They do no harm, but you can delete them:

```bash
ls -la ~/bin/models/Qwen4-35B-A3B/UD-IQ4_XS/
rm -i -- ~/bin/models/Qwen4-35B-A3B/UD-IQ4_XS/'**Sources**' ~/bin/models/Qwen4-35B-A3B/UD-IQ4_XS/-
```

---

## 1. llama.cpp quality upgrades (Unsloth files)

The idea is to change the weights (shard 1) and the engram table separately.
llama.cpp `--ple <file>` loads a different engram table, so there is no need to
rename shards and no need to download a quant's own 11.5 GB table again.

| File | Size | Why |
|---|---:|---|
| `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` | 21.76 GB | Most precise practical table (BF16 is 41 GB) (rel. RMSE 0.0053 vs 0.0758 for the current IQ4_NL). Too big to keep in RAM on this host, so use it as a lazy mmap |
| `engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file` | 15.36 GB | Middle option (RMSE 0.0377). Borderline for keeping in RAM |
| `engram/set_split.py`, `engram/README.md` | tiny | Fallback swap tool, in case `--ple` misbehaves |
| `UD-IQ4_NL/...-00001-of-00002.gguf` | 21.58 GB | Mean KLD 0.0474 vs 0.0532; best BFCL tool-call score (0.885). About 1.1 GB more VRAM than IQ4_XS |
| `UD-Q4_K_S/...-00001-of-00002.gguf` (optional) | 22.66 GB | KLD 0.0429. Probably too big for long context on 24 GB. Download it only if the ladder has room |

Run from the repo checkout: `uv run` uses the repo's venv, which has `hf` and
`huggingface_hub`.

```bash
cd /path/to/gpumod
REV=85a51187d937d87d799be9a10fa30732ee31432c
DEST=~/bin/models/Qwen4-35B-A3B

# engram tables + swap script (shared by every quant)
uv run hf download unsloth/Qwen4-35B-A3B-GGUF --revision "$REV" \
    --include "engram/*Q8_0*" --include "engram/*Q5_1*" \
    --include "engram/set_split.py" --include "engram/README.md" \
    --local-dir "$DEST"
# NOTE: repeat --include once per pattern. `--include a b c` keeps only `a`
# (the CLI warns "Ignoring --include since filenames have being explicitly set")
# and silently skips the rest; the verify step below cannot see a missing file.

# UD-IQ4_NL weights only
uv run hf download unsloth/Qwen4-35B-A3B-GGUF --revision "$REV" \
    --include "UD-IQ4_NL/*-00001-of-00002.gguf" \
    --local-dir "$DEST"

# UD-IQ4_NL shard 2 is byte-identical to UD-IQ4_XS shard 2 (same LFS sha256
# 419b9385...). llama.cpp v1.1.1 does not strictly need it when the --ple file
# exists (it then skips shard 2), but gpumod's ModelFileCheck and the ticket's
# hash gate expect the file. Hard-link it (same filesystem, no extra disk):
ln "$DEST/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
   "$DEST/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf"

# optional: UD-Q4_K_S weights only
# uv run hf download unsloth/Qwen4-35B-A3B-GGUF --revision "$REV" \
#     --include "UD-Q4_K_S/*-00001-of-00002.gguf" --local-dir "$DEST"
```

### Verify against the LFS sha256 (do not trust timestamps)

```bash
cat > /tmp/verify_qwen4.py <<'EOF'
import hashlib, pathlib, sys
from huggingface_hub import HfApi
repo, rev, root = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]).expanduser()
paths = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.stat().st_size > 10_000_000]
ok = True
for info in HfApi().get_paths_info(repo, paths, revision=rev):
    if not getattr(info, "lfs", None):
        continue
    h = hashlib.sha256()
    with open(root / info.path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    good = h.hexdigest() == info.lfs.sha256
    ok &= good
    print("OK  " if good else "BAD ", info.path)
sys.exit(0 if ok else 1)
EOF
uv run python /tmp/verify_qwen4.py unsloth/Qwen4-35B-A3B-GGUF 85a51187d937d87d799be9a10fa30732ee31432c ~/bin/models/Qwen4-35B-A3B
```

Every line should start with `OK`, and the exit code should be 0. The script
only checks files that exist, so also confirm **all six** lines are present:
UD-IQ4_XS ×2, UD-IQ4_NL ×2 (shard 2 is the hard link), engram Q8_0, engram Q5_1
(seven with optional Q4_K_S). Paste the output into the ticket's `smoke/hashes.md`.

### Sanity-load test (optional, needs about 2 minutes of GPU and the GPU free)

```bash
gpumod mode status            # note the current mode, to restore it afterwards
gpumod mode switch blank
GGML_CUDA_NO_PINNED=1 ~/bin/llama.cpp-v1.1.1/build/bin/llama-server \
  -m ~/bin/models/Qwen4-35B-A3B/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --ple ~/bin/models/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  -ngl 999 --jinja -c 32768 --parallel 1 -ot per_layer_token_embd=CPU \
  --load-mode mmap --lazy-mode on --port 7199 -v 2>&1 | grep -iE "per-layer|split|offloaded|error" &
sleep 90; curl -s localhost:7199/health; kill %1
nvidia-smi --query-gpu=memory.used --format=csv   # back near idle
gpumod mode switch code
```

`GGML_CUDA_NO_PINNED=1` matters. gpumod's template sets it for every llama.cpp
unit (the anti-freeze default), but a hand-started server does not get it.

Check three things in the log:

- It names the `--ple` table, not the quant's own shard 2.
- It says `skipping GGUF split ...-00002-of-00002.gguf, per-layer embedding table given separately` (present, but not loaded). `failed to load GGUF split` means the `--ple` file itself is missing or unreadable: llama.cpp only skips shard 2 after it has opened a PLE-only `--ple` file, so a missing engram file makes it fall back to the quant's own shard 2.
- It says `offloaded 42/42 layers to GPU`.

---

## 2. Strata engine: native install from a pinned git tag (no Docker)

Docker is **not** needed. `setup.sh` makes a private venv inside the clone
(`terminal/.venv`), pip-installs NVIDIA's CUDA libraries into it, and downloads
a prebuilt engine for RTX 40 cards. It asks for `sudo` only if `python3-venv` is missing. Strata is
MIT-licensed third-party code (github.com/Niko1221/Strata), and its Qwen4
support is days old, so pin the tag.

**Do not use the stratallm.org quickstart lines.** That site is a community page
not affiliated with the project, and its commands do not match the code:

- `--model qwen3.8-125b-q4` is a different model (Qwen3.8-Flash-Next) and not a
  valid `--model` value.
- `setup.py` has no `--install-service` flag, and Strata ships no system
  `strata-engine` unit. "strata-engine" is only the name of an internal
  component.
- A system-wide `sudo systemctl` service would hold the GPU outside gpumod and
  break benchmark isolation anyway. If Strata wins, gpumod runs it as a
  user-level unit, like every other service.

```bash
cd ~/bin
git clone --branch v0.2.28 --depth 1 https://github.com/Niko1221/Strata.git strata-v0.2.28
cd strata-v0.2.28
git log -1 --format='%H %cd'          # expect e654c315... (the tag object is ea6895db...); record it in the ticket
less setup.sh                          # 81 lines: finds/creates Python 3.10+ venv, then runs terminal/setup.py
./setup.sh --help | less               # first run creates terminal/.venv; real flags; Qwen4 = --family qwen4-35b-a3b
./setup.sh --check                     # checks GPU/driver/RAM/disk only
```

**Always pass `--data-dir ~/bin/strata-v0.2.28/data`.** Without it, Strata
creates `~/bin/Strata-data` next to the clone, puts the engine and prepared
files there, and remembers that folder for every Strata checkout on this PC.
With it, the tokenizer and prepared files stay inside the clone. Two things
still land outside it (observed on the v0.2.28 install, 2026-12-06):

- the Qwen4 engine binary (~1 GB) under `~/.local/share/strata/components/`
- the remembered data folder and install list in `~/.config/strata/settings.json`

The start script is `terminal/run-qwen4-35b-a3b-balanced.sh` and the engine
args are in `terminal/strata-qwen4-35b-a3b-balanced.json`; `--open` there tries
to open a browser. To remove Strata completely:
`rm -rf ~/bin/strata-v0.2.28 ~/.local/share/strata ~/.config/strata ~/bin/models/qwen4-35b-a3b`.

The Qwen4 flags, as read from `terminal/setup.py` and
`terminal/strata_control/qwen4_family.py` on main (2026-12-05):

| Flag | Values | Notes |
|---|---|---|
| `--family` | `qwen4-35b-a3b` | |
| `--model` | `Compact` / `Balanced` / `Ultra` | Case-sensitive: `Balanced`, not `balanced` |
| `--context` | int, e.g. `262144` | Above 262144, setup adds YaRN |
| `--kv` | `int8` (default), `fp8`, `k8v8`, `q4_0`, `k8v4`, `fp16` | |
| `--mtp` | `auto` (default), `on`, `off` | |
| `--effort` | `off`, `low`, `high`, `xhigh` | The default reasoning effort. Clients can also send `reasoning_effort` per request |
| `--loop` | `on` / `off` (default off) | Turns MTP off and allows only one request at a time. It does nothing when effort is `off` |
| `--data-dir DIR` | | Engine, prepared files, run scripts. Default: `Strata-data` next to the clone |
| `--models-dir DIR` | | Qwen4 files go to `DIR/qwen4-35b-a3b/`. Files already there are hashed and reused, not downloaded again |
| `--port`, `--host`, `--api-key` | | Without `--api-key`, any key (or none) is accepted on 127.0.0.1. The served model name is `qwen4-35b-a3b` |
| `--yes`, `--no-start`, `--setup` | | Use recommended answers; install without starting; change settings |

---

## 3. Strata model packs

Let `setup.sh` fetch and hash them. Point `--models-dir` at the shared models
folder:

```bash
cd ~/bin/strata-v0.2.28
./setup.sh --family qwen4-35b-a3b --model Balanced \
    --data-dir ~/bin/strata-v0.2.28/data --models-dir ~/bin/models \
    --context 262144 --kv int8 --mtp on --effort low --loop off \
    --vision no --port 7130 --yes --no-start
ls -la ~/bin/models/qwen4-35b-a3b/ ~/bin/strata-v0.2.28/data/
curl -s https://huggingface.co/api/models/strata-engine/Qwen4-35B-A3B-Strata | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['sha'],d['lastModified'])"
```

| File (fetched by setup) | Size | Use |
|---|---:|---|
| `Qwen4-35B-A3B-Balanced.strata` | 22.64 GB | Main candidate: KL 0.0267 vs BF16, half of UD-IQ4_XS's 0.0532 |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | 11.52 GB | Engram table, kept in RAM (setup picks the Q8_0 table only on PCs with plenty of RAM; this host is not one) |
| `Qwen4-35B-A3B-MTP.strata` | 0.38 GB | MTP drafter |
| `Qwen4-35B-A3B-Loop.safetensors` | 0.15 GB | Loop add-on. Fetched only with `--loop on`; re-run setup with `--loop on --no-start` to fetch it. Its claimed quality gain is unverified |

If you would rather download the packs by hand first, put them in
`~/bin/models/qwen4-35b-a3b/` and check them with
`sha256sum -c --ignore-missing SHA256SUMS.txt`. Setup reuses them.

### Strata hand smoke (about 5 minutes of GPU, GPU free)

Setup prints two warnings on this host; the smoke is what settles them:

- **`Balanced needs about 41 GB; this PC has 30 GB`** (it recommends Compact).
  The 41 GB counts the 22.6 GB pack plus the 11.5 GB PLE table plus KV and
  buffers. Whatever does not fit in VRAM is read from RAM, so watch
  MemAvailable closely; if the smoke freezes or swaps hard, Balanced is out
  and S5/S6 fall back to Compact.
- **`PCIe: 4.0 x4`** is the link's *maximum*. The eGPU is deliberately pinned to
  **Gen1** (`nvidia-smi --query-gpu=pcie.link.gen.current --format=csv` → `1`),
  roughly 1 GB/s. Strata copies RAM-resident experts over this link during long
  prompts, so expect slow prefill and record it. Do **not** raise the link
  generation to help Strata.

Use exactly the same flags as above, minus `--no-start`. Setup sees that
everything is installed and starts the server. Strata is not ggml, so
`GGML_CUDA_NO_PINNED` does not apply. Keep `watch -n 5 free -h` open in another
terminal and stop it if MemAvailable drops below 2 GiB.

```bash
# terminal 1 (foreground; Ctrl-C here stops Strata; `kill %1` from another terminal does nothing)
gpumod mode switch blank
cd ~/bin/strata-v0.2.28
./setup.sh --family qwen4-35b-a3b --model Balanced \
    --data-dir ~/bin/strata-v0.2.28/data --models-dir ~/bin/models \
    --context 262144 --kv int8 --mtp on --effort low --loop off \
    --vision no --port 7130 --yes 2>&1 | tee /tmp/strata-smoke.log

# terminal 2, after terminal 1 prints "ready: http://127.0.0.1:7130/v1":
curl -s localhost:7130/health
curl -s localhost:7130/v1/models          # served id is qwen4-35b-a3b-balanced
time curl -s localhost:7130/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-balanced","messages":[{"role":"user","content":"Write a Python function that returns None for an unknown key in a dict."}],"reasoning_effort":"low","max_tokens":512}' \
  | python3 -m json.tool | head -60
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
grep -iE "error|fail|tier|pinned|PLE|VRAM|spec|tok" ~/bin/strata-v0.2.28/terminal/strata-qwen4-35b-a3b-balanced.log | tail -30

# terminal 1: Ctrl-C, then check nothing survived (pkill -x matches the process name only):
pgrep -x strata-q4-lite || echo "engine gone"     # if it survived: pkill -x strata-q4-lite
nvidia-smi --query-gpu=memory.used --format=csv   # back near idle
gpumod mode switch code
```

Write down the following for the ticket. These answers decide whether the
runner needs changes:

- Does `/v1/chat/completions` work with **no** `Authorization` header? The
  coding runner sends none.
- Does the response body have a llama.cpp-style `timings` block, and does
  `POST /tokenize` exist?
  (`curl -s localhost:7130/tokenize -H 'Content-Type: application/json' -d '{"content":"hi"}'`)
- What does the log say about MTP being active, where the PLE table is
  (RAM or SSD), and the engine's INFO line?
- How much VRAM is in use, and how much is free, at 262144 context?
- Does `reasoning_effort` change the length of `reasoning_content`? Compare
  `low` with `high`.

---

## 4. Host limits (optional)

`ulimit -l` is 8192 KB here. Strata warns that it cannot mlock the PLE table.
The warning is harmless (an issue thread confirms this). **Do not** raise memlock
host-wide for llama.cpp. `GGML_CUDA_NO_PINNED=1` stays the default, because
pinned host memory is the freeze class on this host.

---

## 5. Before the bench (the ticket automates this; listed so nothing surprises you)

```bash
tmux new -s bench      # benchmark session
tmux new -s monitor    # separate session: nvidia-smi -l 5 | journalctl --user -f | watch free -h
gpumod mode switch blank
# stop the daily agents / anything holding a client to a GPU port (see the benchmark-isolation memory)
```

## What you hand back to the ticket

1. The output of `verify_qwen4.py` (all `OK`), and the `ls -la` of `~/bin/models/qwen4-35b-a3b/`. Setup hash-checks the packs itself, and the log says so.
2. The Strata commit (`git log -1`) and the `./setup.sh --help` output.
3. The five answers from the Strata hand smoke.
