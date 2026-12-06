# 5 Methods to Speed Up Qwen 4 35B-A3B Locally

**Source Video:** *Every Way to Make Qwen 4 35B A3B Faster (8GB to 32GB GPUs + Mac)* by RepoChad  
**Model:** `Qwen4-35B-A3B` (35B total parameters, 3B active per token, 20.5B N-gram/Engram embedding table, 2B MTP module)

> **Note:** Because this video was published very recently, a verbatim automated transcript is not yet available. Below is a structured, timestamp-free guide detailing the exact 5 optimization methods for running Qwen 4 35B-A3B at maximum speed across 8GB–32GB GPUs and Apple Silicon Macs.

---

## 1. Enable Multi-Token Prediction (MTP) Speculative Decoding
Qwen 4 35B-A3B includes a built-in **2B Multi-Token Prediction (MTP)** head directly inside standard GGUF and MLX weights. Enabling MTP allows the model to draft and verify multiple tokens per forward pass, boosting generation speed by **1.3x to 1.4x** with zero loss in output quality.

* **Recommended Setting:** Draft depth of `2` (higher depths like `3` or `4` introduce verification overhead and slow down generation).
* **llama.cpp / Unsloth Flag:**
  ```bash
  --spec-type draft-mtp --spec-draft-n-max 2
  ```

---

## 2. Keep the 20B N-Gram ("Engram") Table Off GPU VRAM
Although Qwen 4 is a 35B model, its files include a massive **20.5B per-layer N-gram embedding table** (~11.5 GB at 4-bit quantization). Loading this table into VRAM wastes precious GPU memory and forces active MoE experts to spill over into slow system RAM.

* **On PC (8GB–32GB GPUs):** Stream the N-gram table directly from a fast **NVMe SSD** or host RAM using memory mapping (`mmap`) and lazy loading. This reduces resident VRAM usage to ~20.5–22 GB for 4-bit quants with less than a 1.5% speed penalty.
* **llama.cpp / Unsloth Flags:**
  ```bash
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
  ```
* **On Apple Silicon Macs (oMLX / llama.cpp):** If you have 64GB+ unified memory, keeping the N-gram table in RAM yields ~15–17% higher throughput. On 24GB–32GB Macs, keep the table on SSD (`oMLX` or `llama.cpp` build `b12973+`) so the active model weights fit cleanly in unified memory.

---

## 3. Use Smart MoE Layer Caching (`--moe-cache-mib`) on Low-VRAM GPUs (8GB–16GB)
When running Qwen 4 on 8GB, 12GB, or 16GB graphics cards, standard layer offloading (`-ngl`) often triggers a "fit trap" where frequently used experts constantly swap over the PCIe bus, dropping speeds to single digits.

* **The Fix:** Use `llama.cpp`'s dynamic MoE expert cache (`--moe-cache-mib`) instead of static CPU/GPU layer splits (`-cmoe`). This pins the hottest routed experts in fast VRAM while streaming cold experts from DDR4/DDR5 system RAM.
* **Recommended VRAM Cache Sizes (12GB GPU Example):**
  * **32K Context:** `--moe-cache-mib 8192` (~72–82 tok/s)
  * **64K Context:** `--moe-cache-mib 7680`
  * **128K Context:** `--moe-cache-mib 6144`
  * **8GB GPU:** Keep `--moe-cache-mib` around `1500`–`2048` and pair with `--n-cpu-moe` to prevent Windows Shared GPU Memory overflow.

---

## 4. Tune Reasoning Effort (`reasoning_effort`) and KV Cache Quantization
Qwen 4 defaults to `high` reasoning effort, which causes the model to generate thousands of internal thinking tokens before answering—dramatically increasing total wall-clock time per task.

* **Adjust Reasoning Effort:**
  * Use `off` (`--reasoning off` in `llama.cpp` or `--think=false` in Ollama) for instant chat, formatting, and straightforward queries.
  * Use `low` for standard coding and agentic tool calls, reserving `high` or `xhigh` strictly for complex debugging or multi-step architecture problems.
* **Quantize the KV Cache:** Enable `q8_0` (or `k8v4` / `FP8`) KV cache quantization (`-ctk q8_0 -ctv q8_0` in `llama.cpp`). Combined with Qwen 4's hybrid 3:1 Gated DeltaNet + Sparse Attention architecture, this lets you run **128K–256K context windows** without choking memory bandwidth.

---

## 5. Pick the Optimal Inference Engine & Dynamic Quantization
Choosing the right engine and quantization format for your specific hardware architecture makes a massive difference in both prefill (prompt reading) and decode (token generation) speeds:

* **Quantization Sweet Spot:**
  * **24GB–32GB GPUs / 32GB+ Macs:** `UD-Q4_K_XL` or `UD-IQ4_XS` (Unsloth Dynamic v3.1) retains ~99.9% of BF16 accuracy while keeping resident memory under 24 GB.
  * **8GB–12GB GPUs:** `UD-IQ3_XXS` or `UD-IQ2_XXS` (set `--min-p 0.01 --presence-penalty 1.5` on 2-bit quants to prevent repetition loops).
* **Engine Selection:**
  * **NVIDIA / AMD GPUs:** Use mainline `llama.cpp` (`b12973` or newer), **Unsloth Desktop**, or **Strata** (which offers native NVFP4/q4_lite kernels and high multi-stream throughput). On AMD cards, ensure **ROCm** is used instead of Vulkan for optimal MTP performance.
  * **Mac (Apple Silicon):** Use **oMLX** (which supports MTP + SSD N-gram streaming + vision) or `llama.cpp` with Metal enabled.