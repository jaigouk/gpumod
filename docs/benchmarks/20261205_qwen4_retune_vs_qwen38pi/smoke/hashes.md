# Stage-0 hashes (gpumod-bqt2.1, G1)

eGPU host, 2026-12-06. Nothing was re-downloaded; this re-runs the checks on the files
already on disk. Raw outputs below are verbatim at column 0 (paths relative to the
model folders).

## Unsloth GGUFs: `verify_qwen4.py` (PREP_COMMANDS.md §1)

Repo `unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c`, folder
`~/bin/models/Qwen4-35B-A3B`. Each file's sha256 is compared with that path's own LFS oid
at the pinned revision, so the UD-IQ4_NL shard 2 line proves the hard link (to the UD-IQ4_XS
shard 2, same 11520258240 B) matches the **IQ4_NL repo path's own** oid (`419b9385…`).

```
OK   UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
OK   UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
OK   UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf
OK   UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf
OK   engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
OK   engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file
```

Exit code: 0. Six lines, all `OK`: UD-IQ4_XS ×2, UD-IQ4_NL ×2, engram Q8_0, engram Q5_1.
The optional UD-Q4_K_S was not downloaded.

## Strata packs: `sha256sum -c --ignore-missing SHA256SUMS.txt`

`SHA256SUMS.txt` fetched from `strata-engine/Qwen4-35B-A3B-Strata` at the pinned HF repo sha
`e41f3637798568c4e0f7844bf14c217bbbe0f69e`; run in `~/bin/models/qwen4-35b-a3b/`.
Not present locally (and so skipped by `--ignore-missing`): Ultra, Compact, Loop, PLE-Q8_0.
The Loop add-on is fetched by C2's first `--loop on` run.

```
Qwen4-35B-A3B-Balanced.strata: OK
Qwen4-35B-A3B-MTP.strata: OK
Qwen4-35B-A3B-Vision.strata: OK
Qwen4-35B-A3B-PLE-Q4.gguf: OK
```

Exit code: 0.

## Strata version pins

| Item | Value |
|---|---|
| Clone | `~/bin/strata-v0.2.28`, tag `v0.2.28` |
| Commit (`git log -1`) | `e654c31512de7dce66cd767c210ffb28d8e26fb9 Sat Dec 5 04:28:36 2026 +0100` |
| Annotated tag object | `ea6895db0092dc6fbc6c08c2b8fe5e8cab3fee30` |
| HF pack repo | `strata-engine/Qwen4-35B-A3B-Strata` @ `e41f3637798568c4e0f7844bf14c217bbbe0f69e` |
| Engine | `0.1.75.1-linux-x86_64-cuda-cuda13` (under `~/.local/share/strata/components/shapes/q4_lite/engine/`) |
| Data dir | `~/bin/strata-v0.2.28/data` (`~/.config/strata/settings.json`) |

## `./setup.sh --help` (v0.2.28)

```text
    usage: setup.py [-h]
                    [--family {qwen,swift,coder,unsloth,gyro,nvfp4,qwen36,ornith,hy4-flash,inkling-2-mini,ling-3.2-air,qwen4-35b-a3b}]
                    [--model {Q2_0,IQ2_XS,IQ3_XXS,IQ3_S,IQ1_M,UD-IQ4_XS,UD-Q4_K_XL,UD-Q5_K_XL,UD-Q6_K_XL,Q8_0,UD-IQ1_M,UD-Q2_0,UD-IQ2_XS,UD-Q2_K_XL,UD-IQ3_XXS,UD-Q3_K_XL,UD-IQ4_XS-v31,Gyro-S,Gyro-M,NVFP4,NVFP4-NVIDIA,NVFP4-QAD,Q4_K_M,Q5_K_M,Q6_K,SQ-64,SQ-96,SQ-128,Q4_K_M_MTP_Q8_0,Q4_K_M_MTP_Q8_0_Prune25,SQ-20,SQ-15,SQ-10,GSQ-RCO-IQ3_S,UD-Q8_K_XL,UD-Q4_K_M,UD-IQ2_XXS,UD-IQ1_S,Compact,Balanced,Ultra}]
                    [--context CONTEXT] [--rope-scaling {none,linear,yarn}]
                    [--rope-scale ROPE_SCALE]
                    [--kv {int8,q4_0,k8v4,fp16,fp8,k8v8}]
                    [--vision {yes,no,none,gpu,cpu}] [--vision-tokens N]
                    [--experimental-speed-projection on|off|GGUF] [--port PORT]
                    [--gpu GPU] [--gpus GPUS] [--gpu-roles LIST]
                    [--layer-split LAYER_SPLIT] [--no-remote-expert-opt]
                    [--host HOST] [--api-key API_KEY] [--no-browser] [--browser]
                    [--data-dir DATA_DIR] [--move-data] [--set-default-data-dir]
                    [--models-dir MODELS_DIR] [--feed URL|DIR]
                    [--gguf-dir GGUF_DIR] [--gguf-file ROLE=PATH]
                    [--prepared-beside-files] [--custom-label NAME] [--yes]
                    [--setup] [--no-start] [--output {human,jsonl}] [--update]
                    [--rollback-engine] [--build]
                    [--source {auto,modelscope,huggingface}] [--set-source SOURCE]
                    [--prepare-pack PACK_DIR] [--inspect SOURCE [VARIANT ...]]
                    [--cuda {12,13,auto}] [--prebuilt PREBUILT] [--check]
                    [--calibrate]
                    [--draft-vocab {cjk,en,cyrillic,fr,latin,arabic}]
                    [--low-ram {auto,on,off,resident,mmap}]
                    [--resident-budget-gib N] [--tier auto|A|B|C]
                    [--vram-budget-gib N] [--ram-budget-gib N]
                    [--expert-skip {off,medium}] [--turbo-ssd] [--cpu-coexec N]
                    [--thinking on|off] [--loop on|off]
                    [--effort off|low|high|xhigh] [--ple q4|q8]
                    [--vram-reserve-mib N] [--peer-reserve-mib N]
                    [--mtp {on,off,auto}]
                    [--drafter {mtp,dflash2,dfly2,dspark,off}] [--parallel N]
                    [--replicas N] [--replica-profile]
                    [--kv-streaming {auto,on,off}] [--backend {cuda,hip,sycl}]
    
    Strata one-click setup and start (Windows and Linux, NVIDIA or AMD GPUs).
    
        START-HERE.bat  (Windows)   /   ./setup.sh  (Linux)      - they install Python if needed and run this file
    
    The first time it asks four questions - which model (the original Qwen3.8-Flash-Next or the Swift 1.5 fine-tune),
    which size, how much context, and whether the model should also read images - then installs everything and starts the model on http://127.0.0.1:8080 (OpenAI- and Anthropic-compatible
    API; a small page there shows that it runs). Every later start skips straight to running the model: nothing that
    is already downloaded, installed or prepared is done again.
    
    What the first run does (each step is skipped when it is already done):
    
      1. checks your PC: NVIDIA or AMD GPU and driver, RAM, CPU, free disk space
      2. asks the questions
      3. installs the Python packages it needs into .venv (numpy, jinja2, ..., and NVIDIA's CUDA libraries)
      4. gets the Strata engine: a ready-made build for RTX 20/30/40/50 cards (no compiler needed); if none fits your PC,
         it installs the missing build tools (asks first) and compiles the engine for your GPU.  AMD (--backend hip, chosen by
         itself on a PC with no usable NVIDIA card): the ready-made HIP engine on Windows, compiled here on Linux
      5. downloads the model from Hugging Face (resumable), and the vision encoder if you want images
      6. prepares the model for Strata and fetches the MTP draft layer (~5 GB, from the original Qwen checkpoint)
      7. writes run-<model>.bat / run-<model>.sh and starts the model
    
    Options: --family qwen|swift, --model Q2_0|IQ2_XS|IQ3_XXS|IQ3_S, --context 32768, --rope-scaling none|linear|yarn
    (--rope-scale F; past the trained 262144 the setup adds yarn and the factor is the final context over 262144,
    at least 1 - an explicit --rope-scaling none is refused for such a context), --vision yes|no|gpu|cpu, --port
    8080, --yes (recommended
    answers, no questions), --setup (install another model / change settings instead of starting), --no-start,
    --host 0.0.0.0 --api-key KEY (reach it over IPv4; use --host :: for IPv6), --experimental-speed-projection on|off
    (EXPERIMENTAL, off by default),
    --models-dir DIR, --gguf-dir DIR (use GGUF files you already have), --build (compile instead of the ready-made
    engine), --check (only check this PC), --resident-budget-gib N (UD-Q4_K_XL's or UD-IQ4_XS's experts in RAM),
    --kv-streaming on|off|auto.
    
    Setup recommends, it never forces: the recommended answers are the defaults (--yes, or Enter), and a bigger choice
    than it recommends - a longer context, more GPUs, a bigger RAM budget, a size it thinks will not fit - is kept, with
    what it risks.  With --yes, an explicit flag (--model, --gpus, ...) is the consent to a risk setup would otherwise
    stop at; --yes alone is not.
    
    options:
      -h, --help            show this help message and exit
      --family {qwen,swift,coder,unsloth,gyro,nvfp4,qwen36,ornith,hy4-flash,inkling-2-mini,ling-3.2-air,qwen4-35b-a3b}
                            qwen = Qwen3.8-Flash-Next, swift = Swift 1.5, qwen36 =
                            Qwen3.6-35B-A3B (pictures with --vision, several
                            requests at once with --parallel; docs/QWEN36.md),
                            ornith = Ornith-1.5-35B-A3B (the same engine path;
                            Q4_K_M / Q5_K_M / Q6_K / Q8_0), hy4-flash = Tencent
                            Hy4-Flash (SQ-64 / SQ-96 / SQ-128), inkling-2-mini =
                            Thinking Machines Inkling-2-Mini (SQ-20 / SQ-15 /
                            SQ-10 / GSQ-RCO-IQ3_S / UD-Q4_K_XL), ling-3.2-air =
                            inclusionAI Ling-3.2-Air (SQ-96; --tier, --thinking),
                            qwen4-35b-a3b = Qwen Qwen4-35B-A3B (Compact / Balanced
                            / Ultra; --ple, --thinking)
      --model {Q2_0,IQ2_XS,IQ3_XXS,IQ3_S,IQ1_M,UD-IQ4_XS,UD-Q4_K_XL,UD-Q5_K_XL,UD-Q6_K_XL,Q8_0,UD-IQ1_M,UD-Q2_0,UD-IQ2_XS,UD-Q2_K_XL,UD-IQ3_XXS,UD-Q3_K_XL,UD-IQ4_XS-v31,Gyro-S,Gyro-M,NVFP4,NVFP4-NVIDIA,NVFP4-QAD,Q4_K_M,Q5_K_M,Q6_K,SQ-64,SQ-96,SQ-128,Q4_K_M_MTP_Q8_0,Q4_K_M_MTP_Q8_0_Prune25,SQ-20,SQ-15,SQ-10,GSQ-RCO-IQ3_S,UD-Q8_K_XL,UD-Q4_K_M,UD-IQ2_XXS,UD-IQ1_S,Compact,Balanced,Ultra}
      --context CONTEXT
      --rope-scaling {none,linear,yarn}
                            the RoPE extension for a context past the model's
                            trained 262144: linear (position interpolation) or
                            yarn - llama.cpp's types. Omitted with a scaled
                            context, the setup picks yarn; 'none' is refused for
                            such a context
      --rope-scale ROPE_SCALE
                            the extension factor, finite and >= 1 (default: the
                            final context over the trained 262144, at least 1 -
                            1.5 for 384K, 2 for 512K, 1 inside the trained range)
      --kv {int8,q4_0,k8v4,fp16,fp8,k8v8}
                            KV cache precision above 8K context: int8 (default),
                            q4_0 (half the memory, a little less precise) k8v4
                            (hybrid: INT8 K + 4-bit V, 816 B/cell) or fp16
                            (16-bit, twice the memory of int8)
      --vision {yes,no,none,gpu,cpu}
                            let the model read images (on by default where the
                            model can; yes = the best reader for this card: the
                            CPU under 24 GB of VRAM, the GPU from 24 GB, any make;
                            gpu / cpu = that reader; no = text only)
      --vision-tokens N     the most image tokens a picture becomes (default 1024
                            with the encoder on the GPU, 300 on the CPU): more
                            reads small text and charts better, and takes longer
                            to encode; remembered for this model
      --experimental-speed-projection on|off|GGUF
                            EXPERIMENTAL, off by default: the control vector in
                            data/experimental-speed-projection (or another GGUF)
                            as a projection on layers 4-44; see docs/DETAILS.md
      --port PORT           the server's port (default: the one the install was
                            set up with, 8080 for a new one)
      --gpu GPU             one GPU, numbered as nvidia-smi numbers them (AMD: as
                            setup lists them) (default: asked when several can be
                            used; with --setup it is saved, when starting it is
                            for that start only)
      --gpus GPUS           several GPUs sharing one model, as nvidia-smi numbers
                            them (AMD: as setup lists them): "0,2", or "all"
                            (every card that can); Strata puts the faster card
                            last, and the last card is the Main one. Saved, also
                            when starting (see docs/MULTI_GPU.md)
      --gpu-roles LIST      a role for each GPU: main, helper or off, e.g.
                            1=main,0=helper (cards you do not name are off). Main
                            does the last steps of every answer. Saved
                            (docs/MULTI_GPU.md)
      --layer-split LAYER_SPLIT
                            with --gpus: where each later GPU's layers start
                            ("18", "16,32"), one rising number per GPU after the
                            first - not layers per card; default auto, placed from
                            each GPU's free VRAM
      --no-remote-expert-opt
                            with two or more GPUs: leave out --remote-expert-opt,
                            which setup adds there (#578)
      --host HOST           where the server listens: 127.0.0.1 = this PC only
                            (default), 0.0.0.0 = all IPv4 interfaces, :: = all
                            IPv6 interfaces (issue #26; an --api-key is
                            recommended)
      --api-key API_KEY     require this key from clients (recommended with --host
                            0.0.0.0 or --host ::); several keys: key1,key2
      --no-browser          do not open the chat page in the browser when the
                            model is ready (for a harness or an app that uses the
                            API; remembered for this model, also in
                            run-<model>.bat/.sh)
      --browser             open the chat page again when the model is ready (the
                            default; undoes --no-browser)
      --data-dir DATA_DIR   where the model files go (~70-120 GB): default Strata-
                            data next to this folder, remembered for every Strata
                            folder on this PC
      --move-data           with --data-dir: move the model files already on this
                            PC into the new folder (without it nothing is moved:
                            the old files stay usable and the new folder gets the
                            new downloads)
      --set-default-data-dir
                            with --data-dir: remember the new folder as the data
                            folder without moving anything
      --models-dir MODELS_DIR
                            where the GGUF files go (default: <data
                            folder>/models)
      --feed URL|DIR        where the signed update feed is: default
                            STRATA_UPDATE_FEED, a remembered https feed, or the
                            release's (as `strata update --feed`; a folder is a
                            local test feed)
      --gguf-dir GGUF_DIR   use GGUF files you already have (a folder with every
                            shard: <name>-00001-of-0000N.gguf ...
                            -0000N-of-0000N.gguf)
      --gguf-file ROLE=PATH
                            with --gguf-dir (Qwen4 GGUF builds): a file of yours
                            under a name of its own, by role (shard1, shard2,
                            mmproj, mtp): `strata scan` finds them by content and
                            passes them. Used where it is: never copied, renamed
                            or changed
      --prepared-beside-files
                            with --gguf-dir (Qwen4 GGUF builds): write the
                            prepared files (the model view for the engine, the
                            expert table, the draft layer's runtime) next to your
                            files; the default is Strata's own folder, so nothing
                            is added to yours
      --custom-label NAME   with --gguf-dir: your own model files (a fine-tune, a
                            merge, another maker's quantization) of a model Strata
                            runs, under a name of your choice: they get their own
                            settings file and the official install of that model
                            is left alone
      --yes                 accept the recommended answers
      --setup               install another model or change settings
      --no-start            install only, do not start the model
      --output {human,jsonl}
                            jsonl: one JSON object per line on stdout (step, ok,
                            warning, progress, error, done) for a program that
                            installs a model; the usual text goes to stderr. Use
                            it with --yes --no-start
      --update              update the installed engine, Python packages and model
                            settings as a start would, without starting the model;
                            in a git clone it gets the newest code first (git
                            pull)
      --rollback-engine     put back the engine an update replaced (kept in
                            engine/.previous), and keep the current one there
      --build               compile the engine instead of using the ready-made one
      --source {auto,modelscope,huggingface}
                            where the model files come from, for this run (the
                            Download source setting is the default): auto (Hugging
                            Face; for the Qwen4 files that ModelScope holds too,
                            the faster of the two, measured at the start),
                            huggingface, or modelscope (the same files, checked
                            against the same pinned SHA-256; Hugging Face stays
                            its fallback after an error); STRATA_SOURCE
      --set-source SOURCE   save the Download source setting (auto, huggingface or
                            modelscope) for every later run, and stop
      --prepare-pack PACK_DIR
                            only build the pack of the GGUF files in --gguf-dir
                            into PACK_DIR (what `strata launch` runs for an Intel
                            Arc card): fetches llama.cpp's gguf-py by itself, runs
                            tools/iq_pack.py, changes nothing else
      --inspect SOURCE [VARIANT ...]
                            what a GGUF is and whether Strata runs it, from its
                            headers only (no download): a file, a folder, a URL,
                            ms:owner/repo (ModelScope) or hf:owner/repo, and
                            optionally a variant name
      --cuda {12,13,auto}   NVIDIA: the CUDA toolkit of this model's engine. auto
                            (default): CUDA 13, the ready-made engine; CUDA 12
                            (experimental) when a chosen card is older than CUDA
                            13 supports (Pascal, Volta). 12 also runs with an
                            older driver (Windows 528+, Linux 525+).
                            docs/OLDER_GPUS.md
      --prebuilt PREBUILT   where the ready-made engine is (a URL folder or a
                            local folder)
      --check               only check this PC and exit
      --calibrate           tune the engine's settings for this PC (about 15-30
                            minutes, longer on a slow card), then start the model
      --draft-vocab {cjk,en,cyrillic,fr,latin,arabic}
                            the draft layer's tokens: cjk = with Chinese, Japanese
                            and Korean (default), en = English and code only (~110
                            MiB less VRAM, English answers 1-2% faster), cyrillic
                            = English, code and the Cyrillic script (Russian: 26%
                            more tokens a second), fr = English, code and French
                            (French answers: 18% more drafts accepted), latin =
                            English, code and the Latin-script languages (German,
                            Spanish, French, Polish: 8-12% more tokens a second).
                            Without this setting Strata picks cyrillic or latin by
                            itself from the languages of this computer, and keeps
                            the default when one of them is Chinese, Japanese or
                            Korean
      --low-ram {auto,on,off,resident,mmap}
                            read the model's experts from one file in its folder
                            instead of copying them all into RAM (for a PC with a
                            big GPU and little RAM); auto: when the experts would
                            not fit the RAM. In this mode the experts the GPU does
                            not hold are copied into RAM once when they fit
                            (resident), else read through the OS file cache
                            (mmap); resident / mmap force one of the two
      --resident-budget-gib N
                            UD-Q4_K_XL, UD-IQ4_XS: the GiB of its experts kept in
                            RAM (default: the RAM less 17 GB, 47 on 64 GB; more is
                            kept as you choose, with a note)
      --tier auto|A|B|C     Ling-3.2-Air only: where its experts go. auto
                            (default) lets Strata choose from your video memory,
                            RAM and disk; A = all in video memory, B = hot ones in
                            video memory and the rest in RAM, C = the rest read
                            from the SSD (slow)
      --vram-budget-gib N   Ling-3.2-Air only: use at most N GiB of the card
                            (default: what is free)
      --ram-budget-gib N    Ling-3.2-Air only: let the engine hold at most N GiB
                            of RAM (default: the available RAM less 6 GiB)
      --expert-skip {off,medium}
                            Ling-3.2-Air only: medium = faster, slightly less
                            exact (about 1 word in 60 differs); offered on every
                            Ling engine except the Mac's. Off unless asked
      --turbo-ssd           Ling-3.2-Air only: faster, may change answers. In tier
                            C the engine skips a cold expert read from the SSD
                            once the experts in memory cover enough of the routing
                            weight. Off unless you ask
      --cpu-coexec N        Ling-3.2-Air only: N CPU threads work on experts that
                            are not on the card (bit-identical answers; off unless
                            you ask)
      --thinking on|off     Ling-3.2-Air and Qwen4-35B-A3B only: whether it thinks
                            before it answers (default: off; a request can ask the
                            other way). For Qwen4-35B-A3B on = --effort high, off
                            = --effort off
      --loop on|off         Qwen4-35B-A3B only: Loop (2 steps). Looped transformer
                            loops over each word twice. Performance will be slower
                            but the quality of response will be higher with much
                            less thinking.
      --effort off|low|high|xhigh
                            Qwen4-35B-A3B only: how much it thinks before it
                            answers (default: high, the model's own; a request can
                            ask the other way)
      --ple q4|q8           Qwen4-35B-A3B only: the PLE table to download and use.
                            Default: q4, or q8 (Q8_0, 21.8 GB) when the RAM holds
                            it
      --vram-reserve-mib N  VRAM in MiB the engine leaves free for other programs
                            (a game, another model; the engine's default: 700);
                            the expert cache takes that much less
      --peer-reserve-mib N  Qwen3.6-35B-A3B on two GPUs (--gpus): VRAM in MiB the
                            second-card expert tier (--peer-device) leaves free
                            there (the engine's default: 600)
      --mtp {on,off,auto}   the draft layer (MTP): off starts the model without
                            it, which frees about 1 GB of graphics memory for the
                            expert cache and takes less RAM, at the price of
                            speed; it is kept in the run config ("mtp": false) and
                            a later setup run does not undo it. on: back to the
                            default
      --drafter {mtp,dflash2,dfly2,dspark,off}
                            which drafter this model will use. dflash2: the MTP
                            draft layer's ~5 GB are not downloaded (the DFlash2
                            drafter is fetched by `strata drafting fetch`); the
                            arguments keep the --mtp folder so a later switch to
                            the MTP works. mtp (the default): the draft layer is
                            fetched as before. Nothing is written about it in the
                            run config: the choice is its "drafting" key
      --parallel N          up to N requests decode together (batch slots, opt-in;
                            default: one at a time, the others wait). Each slot
                            takes VRAM from the expert cache; setup says what it
                            recommends
      --replicas N          several GPUs: run N independent engines, each on its
                            own equal group of the chosen cards (2 replicas on 4
                            cards = two 2-card engines), requests spread over them
                            (opt-in; more total throughput for a model that fits
                            fewer cards; each replica holds its own copy of the
                            model)
      --replica-profile     two or more GPUs, Qwen3.8 IQ3_S/IQ3_XXS/Q2_0: one
                            engine per card behind the server instead of one layer
                            split, the experts shared in RAM, the batch switches
                            on (opt-in; about 1.8 times the throughput at 8-16
                            requests at once on 4 Radeon AI PRO R9700; needs about
                            61 GB of RAM for 2 engines and 66 GB for 4; a layer
                            split you chose, replicas or --parallel always win)
      --kv-streaming {auto,on,off}
                            from a 64K context: keep the KV cache in RAM and only
                            the attention's window in VRAM (more experts fit on
                            the GPU); auto: when the RAM has room for it
      --backend {cuda,hip,sycl}
                            cuda = NVIDIA (default), hip = AMD RX 7900 / 7800 /
                            7700 XT, RX 9060 XT / 9070 / AI PRO R9700 on Linux or
                            Windows (chosen by itself when the PC has no NVIDIA
                            card Strata can use), sycl = Intel Arc, EXPERIMENTAL:
                            Linux, built from source (docs/INTEL_ARC.md)
```
