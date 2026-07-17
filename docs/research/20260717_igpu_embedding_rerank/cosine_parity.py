"""Cosine-parity checker: iGPU (Vulkan0) embeddings vs a CPU-only reference.

Part of spike gpumod-vkig. Embeds a fixed corpus of varied-length sentences
against two running ``llama-server --embedding`` endpoints -- one pinned to the
Radeon 780M iGPU (``--device Vulkan0``) and one forced onto the CPU
(``--device none --n-gpu-layers 0``) -- then computes the per-vector cosine
similarity between the two. Vulkan and CPU kernels plus Q8_0 quantization can
diverge; the gate requires min cosine >= 0.9995 before an iGPU production
cutover.

The reference is the CPU, never the RTX 4090 (per the spike's hard constraint
that the 4090 is off-limits for embedding/rerank).

Usage::

    uv run python cosine_parity.py \\
        --igpu-url http://127.0.0.1:8310 \\
        --cpu-url  http://127.0.0.1:8312 \\
        --threshold 0.9995

Exit code 0 if min cosine >= threshold, else 1.
"""
# ruff: noqa: T201  -- this is a stand-alone research CLI; print is its output.

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request

# Fixed corpus: 8 sentences of varied length (short phrase -> long paragraph).
CORPUS: list[str] = [
    "Hello.",
    "The quick brown fox jumps over the lazy dog.",
    "Vector databases index high-dimensional embeddings for semantic retrieval.",
    "The Radeon 780M is an RDNA3 integrated GPU that shares system DDR5 memory "
    "rather than carrying dedicated VRAM.",
    "Reranking reorders a candidate set of documents by their relevance to a "
    "user query, typically as a second stage after a fast vector recall.",
    "Photosynthesis in plant chloroplasts uses chlorophyll to capture sunlight, "
    "splitting water molecules and fixing atmospheric carbon dioxide into glucose "
    "through the light-independent reactions of the Calvin cycle.",
    "In distributed systems, consensus protocols such as Raft and Paxos allow a "
    "cluster of unreliable nodes to agree on a single ordered log of operations "
    "even when some participants crash, restart, or experience network partitions "
    "of arbitrary duration.",
    "def cosine(a, b): return sum(x * y for x, y in zip(a, b)) / (norm(a) * norm(b))",
]


def embed(base_url: str, text: str, timeout: float = 120.0) -> list[float]:
    """Return the embedding vector for ``text`` from a llama-server endpoint."""
    payload = json.dumps({"model": "m", "input": text}).encode()
    req = urllib.request.Request(  # noqa: S310 - localhost only
        f"{base_url}/v1/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        body = json.loads(resp.read().decode())
    vec: list[float] = [float(x) for x in body["data"][0]["embedding"]]
    return vec


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"dim mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        raise ValueError("zero-norm vector")
    return dot / (na * nb)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--igpu-url", default="http://127.0.0.1:8310")
    parser.add_argument("--cpu-url", default="http://127.0.0.1:8312")
    parser.add_argument("--threshold", type=float, default=0.9995)
    args = parser.parse_args()

    sims: list[float] = []
    print(f"{'#':>2} {'len':>4} {'cosine':>10}  text")
    for i, text in enumerate(CORPUS):
        v_igpu = embed(str(args.igpu_url), text)
        v_cpu = embed(str(args.cpu_url), text)
        sim = cosine(v_igpu, v_cpu)
        sims.append(sim)
        preview = text[:48].replace("\n", " ")
        print(f"{i:>2} {len(text):>4} {sim:>10.6f}  {preview}")

    mn = min(sims)
    mean = sum(sims) / len(sims)
    threshold = float(args.threshold)
    passed = mn >= threshold
    print(f"\ndim={len(embed(str(args.igpu_url), CORPUS[0]))}")
    print(f"min  cosine = {mn:.6f}")
    print(f"mean cosine = {mean:.6f}")
    print(f"threshold   = {threshold:.6f}")
    print("RESULT: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
