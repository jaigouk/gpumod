# Laguna 2.1

<https://huggingface.co/unsloth/Laguna-S-2.1-GGUF>

Laguna-S-2.1-UD-Q2_K_XL.gguf

## The breakdown

The file is 39.7 GB, which is **36.97 GiB** — worth noting since your RAM and VRAM are measured in GiB, and I was sloppy mixing the units earlier.

Weight distribution matters here. Routed experts are \~96% of this model's parameters (roughly 114B of 118B), and Unsloth's dynamic quants deliberately keep attention, embeddings, and the shared expert at higher precision while pushing the experts low. Working backwards: \~4 GiB of non-expert weights, leaving \~33 GiB of experts across 48 layers ≈ **0.69 GiB per layer**.

With `--n-cpu-moe 28`:

|     |     |
|-----|-----|
| GPU: non-expert weights | \~4.0 GiB |
| GPU: experts for 20 layers | \~13.8 GiB |
| GPU: KV cache, 32K, q8_0 | \~0.9 GiB |
| GPU: compute buffers | \~1.5 GiB |
| **GPU total** | **\~20.2 GiB** of \~23.5 usable |
| CPU: experts for 28 layers | \~19.3 GiB of \~29.5 usable |

So it fits, with \~3 GiB of VRAM headroom. The KV cache is genuinely cheap — only 12 of 48 layers use global attention, the other 36 are sliding-window at 512 — which is what makes 32K context affordable at all on this budget.

## Where I was overconfident

`**--n-cpu-moe 28**` **is a guess.** That 0.69 GiB/layer figure comes from inferring the architecture's hidden dimensions, not from measuring the file. If Unsloth kept more in high precision than I assumed, the split lands differently. Don't trust my number — use `--fit on` for the first launch and let llama.cpp compute the split, then read the values it actually chose from the load log:

```
load_tensors: CUDA0 model buffer size = ... MiB
load_tensors:   CPU model buffer size = ... MiB
llama_kv_cache: CUDA0 KV buffer size  = ... MiB
llama_context:  CUDA0 compute buffer  = ... MiB
```

Those four lines are ground truth. Once you have them, hand-tune `--n-cpu-moe` downward from whatever `--fit on` picked — lower means more on GPU and faster — until you OOM, then back off by two.

**The real risk isn't load, it's prefill.** This is the part I glossed over. That \~1.5 GiB compute buffer scales with batch size, and Claude Code sends 20–30K token prompts. Your first serious agentic request is where you'll OOM, not at startup — which is a nastier failure because the server looked healthy. Add:

```
-b 1024 -ub 256
```

That trades some prefill throughput for a substantially lower peak. On a 3 GiB margin it's cheap insurance.

`**-fa on**` **may not hold.** Laguna uses per-head softplus attention gating, which is unusual. Flash attention support for it should be in b10087 since that's the release that added the architecture, but if you get a crash or garbage output, try `-fa off` before assuming the quant is broken.

## Revised command

```bash
./build/bin/llama-server \
  --model ~/bin/models/Laguna-S-2.1/Laguna-S-2.1-UD-Q2_K_XL.gguf \
  --alias "unsloth/Laguna-S-2.1" \
  --fit on -fa on \
  --ctx-size 32768 --kv-unified \
  -b 1024 -ub 256 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --jinja --host 0.0.0.0 --port 8001
```

Watch `nvidia-smi -l 1` and `free -h` in another pane during the first big prompt, not just at load.

One expectation to set: 32K context is workable but tight for agentic coding, and it's a hard ceiling for you — the KV cache and the offloaded experts are competing for the same 32 GiB of RAM. Launch Claude Code with `--bare --exclude-dynamic-system-prompt-sections` so more of that window goes to your actual code instead of the harness prompt.