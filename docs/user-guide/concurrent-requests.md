---
title: Several clients on one port
last_reviewed: 2026-12-22
description: How one OpenAI-compatible port serves many clients at once, how the two code-mode slots share one context pool (-kvu), and the one way two long sessions can fail together.
---

# Several clients on one port

*How code mode serves many apps and agents at the same time on one port, and what that
means for the context each request can use.*

!!! note "Which host this describes"

    The **two-slot** numbers below are the **eGPU host (RTX 4090, 24 GB VRAM)**
    code mode (`--parallel 2`, 262144-token unified pool). The **16 GB dGPU
    host (RTX 4060, 30 GiB RAM)** serves the `code` model name with **one
    slot** (131072 ctx — under the model's 262144 native max, so the ASR
    sidecar fits; member `gemma4-12b-qat-mtp-q4`) since 2026-12-22 —
    one slot keeps a whole window for a single agent and leaves ~4.4 GB
    free for the `transcribe-cohere-2.0` ASR sidecar (:8205) whose per-request
    burst fits beside the member. See
    [One LAN port: the code model through llama-swap](llama-swap.md) for the
    deployed choices. The queueing and 429 behavior below applies to both.

## The short version

- **One port, one API.** Every client sends OpenAI-style requests
  (`POST /v1/chat/completions`) to llama-swap on port **7140**, with
  `"model": "code"` — the llama-swap alias of whatever the gpumod `code`
  mode currently serves. No client needs its own port.
- **Two requests run at the same time.** The code model has **2 slots**
  (`--parallel 2`). A slot is one request being processed.
- **More requests wait in line.** Requests 3 to 32 queue and start as soon as a slot frees.
  Request 33 and later get HTTP **429** (too many requests); the client should retry.
- **The two slots share one context pool of 262144 tokens** (`-kvu`, "unified KV").
  - One request can use the **whole 262144** when the other slot is free.
  - When two requests run together, they split the pool between them.
- **One caution:** if two **long** sessions are both still generating and together need
  more than 262144 tokens, llama.cpp stops **both** with "Context size has been exceeded."
  Below that point, sharing costs nothing.

Measured on 2026-12-13 (`gpumod llama-swap check-concurrency`):

| Clients sent at once | Result |
|---|---|
| 1 | 200 |
| 2 | 200 × 2, both slots working at the same time |
| 16 | 200 × 16, 2 working and the rest queued, about 84-88 tok/s in total |
| 40 | 200 × 32 and 429 × 8: requests beyond 32 are refused cleanly |

## Picture it as one shared desk

The **context** (KV cache) is the model's working memory for a request: the prompt, the
conversation so far, and the answer being written. It lives in GPU memory, and code mode
has room for **262144 tokens** of it in total.

There are two ways to give that room to two slots:

```
Shared pool (-kvu)  ← what code mode uses
┌──────────────────────── 262144 tokens ────────────────────────┐
│ slot 0: as much as it needs  │  slot 1: whatever is left       │
└───────────────────────────────────────────────────────────────┘

Split (no -kvu)  ← the alternative, not used
┌──────── 131072 ────────┬──────── 131072 ────────┐
│ slot 0 only            │ slot 1 only            │
└────────────────────────┴────────────────────────┘
```

With the **shared pool**, a single 200K-token request fits, because the other slot is not
holding half the room in reserve. The price is that two slots can, together, ask for more
than the room there is.

## What happens in each situation

| Situation | What you see |
|---|---|
| One request, up to 262144 tokens, the other slot idle | Works. A 251473-token prompt was answered correctly on this setup. |
| Two requests that together stay under 262144 (e.g. 120K + 100K) | Both run at the same time. |
| More than 2 requests | The extra ones queue. A queued request takes no context until it starts. |
| A long conversation pauses (its client is thinking or idle) while another request needs the room | The paused one is moved out of the GPU into a RAM cache (`--cache-ram 4096`). When it resumes, it continues in about 4 s instead of re-reading the whole prompt. |
| The RAM cache is full | The oldest paused conversation is dropped from it. Its next turn re-reads the whole prompt: about 11-19 s for 35K tokens, longer for bigger ones. |
| Two requests **both still generating** and together over 262144 | **Both fail** with "Context size has been exceeded." The client must resend. |

The last row is the only failure the shared pool adds. In a test with two 138K-token
prompts sent at the same moment (277K in total), **both still succeeded**: the first one had
finished its answer before the second filled the pool, so the server could free its room.
The failure needs both requests to still be **writing** at the moment the pool fills, for
example two agents that each hold a 140K-token session and both reason at length.

## How to avoid the one failure

- Run very long jobs (over about 130K tokens each) **one at a time**, or keep them on one
  client.
- Short and medium requests (most chat and coding turns) never come near the limit, even
  in pairs.
- If it happens, resend. Nothing else is affected: the server keeps running and the next
  requests are served normally.

If two long sessions at the same time become a regular need, switch to the split layout
(`--parallel 2` without `-kvu`). Each request is then capped at 131072 tokens, and one
request can never fail the other. This was measured and **not chosen**: the operator kept
the shared pool on 2026-12-13 (gpumod-l25a), to keep 262144 available to a single request.

## The RAM prompt cache (`--cache-ram`)

When a slot is handed to another conversation, the conversation that was there is saved to
a **prompt cache** in host RAM, so it can pick up where it left off. Code mode caps that
cache at **4096 MiB** (`--cache-ram 4096`).

| Cache size | A paused 35K-token conversation resumes in |
|---|---|
| 4096 MiB (used) | about 4.0 s |
| 8192 MiB (llama.cpp default) | about 4.0 s |
| 0 (off) | about 11-19 s: the whole prompt is read again |

4096 was chosen because it was as fast as 8192 on the test and returns about 4 GiB of RAM
to a host that needs it. The cost is that fewer very long conversations stay cached at once:
roughly 2-3 of 80K-150K tokens. See the
[cache-ram measurement](../benchmarks/20261213_code_cache_ram/README.md).

## The alias: `code`

llama-swap picks the model from the request's `model` field. Clients send the **alias
`code`** (set as `aliases: [code]` on the preloaded member in `routing/llama-swap*.yaml`);
the alias routes to whatever the gpumod `code` mode currently serves, so a model change
needs no client edit. The rollback members (`mg15-q4xl-low-1m`, `swift-qwen4-...`,
`qwen38-27b-pi-q4xl-mtp`) carry no alias: a client that needs one names the exact preset
id. Any other name gets HTTP **404**, and the llama-swap log shows only `status=404`, not
the name that was sent, so check the client's configuration first.

Per-host ceilings differ: the 24 GB host's `code` member runs 3 slots at ~349k tokens;
the 16 GB host's runs 2 slots at 131,072 each.

## One model at a time

Port 7140 can route to **code** and **pi**, but only **one model is loaded** at a time.

- A request for pi while code is loaded makes llama-swap swap models. That takes about
  60-70 s and unloads code for everyone.
- **A swap that has started always finishes**, even if the client that asked for it gives up
  or disconnects. pi then stays loaded with no client, and the next code request pays the
  swap back (about 61 s). This is how llama-swap works and was accepted as is (gpumod-4hr0).
- So point all concurrent clients at the same model name, and send pi requests only on
  purpose.

## If the model stops answering

A watchdog (`gpumod-slot-watchdog`, every 30 s) watches the code model. If a request is in
flight and **no slot makes progress for 120 s** while `/health` still says OK (a frozen
server), it restarts the code model. A restart ends **both** slots' in-flight requests, so
clients see an error and should resend. It restarts at most once per 900 s and writes each
event to `~/.local/state/gpumod/slot-watchdog/wedges.jsonl`. It detects a frozen *server*,
not one stuck request while the other slot keeps working. Details:
[Architecture, slot watchdog](../architecture/index.md).

## Check it yourself

```bash
gpumod llama-swap check-concurrency                                 # 16 clients at once
gpumod llama-swap check-concurrency --clients 40 --max-tokens 32   # see the 429 limit
curl -s http://127.0.0.1:7145/slots | python3 -m json.tool | grep -E '"id"|n_ctx|is_processing'
```

`check-concurrency` prints `PASS` when every request succeeded (or only 200/429 above the
limit), and `max_busy_slots=2` when both slots worked at the same time. It refuses with exit
code 2, instead of swapping, if the model is not loaded. See the
[CLI reference](../getting-started/cli.md).

One detail: llama-swap can list the member as `unloaded` even while its unit is running.
`gpumod service restart` (and `gpumod mode switch`) stop and start the unit outside
llama-swap, which ends the `start --wait` process llama-swap tracks and marks the member
unloaded in `/v1/models`. The next request through the port re-adopts it — llama-swap runs
that start again and lists the member `loaded` again — and `check-concurrency` does the
same on its own: it re-adopts the member with one one-token request when the unit is
`active`, the member's own `/health` answers 200, and no other member is resident. A
slot-watchdog restart does **not** cause this: it uses `systemctl try-restart`, which the
tracked process survives.

## Where the numbers come from

- [Code mode, two clients on one port (`--parallel 2` spike)](../benchmarks/20261212_swift_parallel2/README.md):
  the shared-pool and split layouts, the 251473-token needle, and the 2 × 138K pool-full
  test.
- [Code member prompt cache (`--cache-ram`)](../benchmarks/20261213_code_cache_ram/README.md):
  the 8192 / 4096 / 0 comparison and the epic QA run (1 / 2 / 16 / 40 clients).
