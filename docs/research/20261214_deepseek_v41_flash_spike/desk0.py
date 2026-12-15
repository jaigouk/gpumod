#!/usr/bin/env python3
"""Phase 0 desk estimate for the DeepSeek-V4.1-Flash spike (D0), small files only.

Inputs: artifacts/hf_manifest.json sizes, the base-model config.json (fetched once,
cached as artifacts/base_config.json), the on-disk rco-allocation txt, and the GGUF
header metadata of shard 1 (metadata-only shard, read locally via gguf-py).

Estimate (pre-registered in PREREG.md, applied mechanically):
  bytes_per_token = routed_expert_bytes * n_used/n_expert + engram_row_bytes
  h               = min(1, cache_bytes / routed_expert_bytes)
  cache_bytes     = 2 * (MemTotal - 4 GiB + spare VRAM)     # x2 skew credit
  optimistic_tps  = ssd_seq_mbps / (bytes_per_token * (1 - h))
  kill iff optimistic_tps < desk_kill.optimistic_tps_max (2.5)

ssd_seq_mbps is measured with dd iflag=direct read-only on an existing large file on
the models filesystem. NOTE: the 249 GB download is running concurrently, so the
measurement is under download contention and can only UNDERSTATE the real speed.

Output: artifacts/desk0.json + a DESK0 row appended to artifacts/probes.jsonl.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO_ID = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF"
CONFIG_URL = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/config.json"
BUNDLE = Path(__file__).resolve().parent
ART = BUNDLE / "artifacts"
MODEL_DIR = Path(
    os.environ.get("MODEL_DIR", Path.home() / "bin/models/DeepSeek-V4.1-Flash/GSQ-RCO")
)
PROBES_JSONL = ART / "probes.jsonl"

# llama.cpp standard bits-per-weight incl. scales, per GGML type.
BPW = {
    "F32": 32.0,
    "BF16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.5625,
    "Q5_K": 5.5,
    "Q4_K": 4.5,
    "IQ4_NL": 4.5,
    "IQ4_XS": 4.25,
    "IQ3_XXS": 3.0625,
    "IQ3_XS": 3.3,
    "IQ3_S": 3.44,
    "IQ3_M": 3.66,
    "IQ2_XXS": 2.0625,
    "IQ2_XS": 2.3125,
    "IQ2_S": 2.5,
    "IQ2_M": 2.7,
    "IQ1_S": 1.5625,
    "IQ1_M": 1.75,
}
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
ENGRAM_ROWS_KEY = "engram_num_embeddings"


def load_prereg_thresholds() -> dict:
    text = (BUNDLE / "PREREG.md").read_text()
    blocks = re.findall(r"```json\n(.*?)\n```", text, re.DOTALL)
    if len(blocks) != 1:
        raise SystemExit("PREREG.md must contain exactly one fenced json block")
    return json.loads(blocks[0])


def shard1_metadata() -> dict:
    gguf_py = os.environ.get("GGUF_PY", str(Path.home() / "bin/llama.cpp-v1.1.1/gguf-py"))
    sys.path.insert(0, gguf_py)
    import gguf

    shard1 = MODEL_DIR / "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf"
    reader = gguf.GGUFReader(str(shard1))
    md = {}
    for field in reader.fields.values():
        if field.types and field.types[0] != gguf.GGUFValueType.ARRAY:
            v = field.contents()
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            md[field.name] = v
    return md


def load_allocation() -> dict[str, str]:
    path = MODEL_DIR / "IQ2_XXS.rco-allocation.txt"
    types: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ": " not in line:
            continue
        name, quant = line.rsplit(": ", 1)
        types[name] = quant
    return types


def ensure_config() -> dict:
    cache = ART / "base_config.json"
    if not cache.exists():
        req = urllib.request.Request(  # noqa: S310 - https URL constant
            CONFIG_URL, headers={"User-Agent": "gpumod-spike-jzmv"}
        )
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - https URL constant
            cache.write_bytes(r.read())
    return json.loads(cache.read_text())


def find_ssd_probe_file() -> Path:
    """Largest existing file >= 8 GiB on the models filesystem, outside the download dir."""
    best: Path | None = None
    best_size = 0
    root = Path(os.environ.get("SSD_PROBE_ROOT", str(Path.home() / "bin/models")))
    probe_file = os.environ.get("SSD_PROBE_FILE")
    if probe_file:
        p = Path(probe_file)
        if not p.is_file() or p.stat().st_size < 8 << 30:
            raise SystemExit(f"SSD_PROBE_FILE is not an existing >= 8 GiB file: {p}")
        return p
    for p in root.rglob("*.gguf"):
        if "DeepSeek-V4.1-Flash" in p.name or not p.is_file():
            continue
        size = p.stat().st_size
        if size >= 8 << 30 and size > best_size:
            best, best_size = p, size
    if best is None:
        raise SystemExit("no >= 8 GiB reference file found on the models filesystem")
    return best


def measure_ssd_seq_mbps(path: Path) -> float:
    """O_DIRECT sequential read, 2 GiB, wall-clock timed (stdlib only).

    Equivalent to `dd iflag=direct`; not literally dd because this host ships
    uutils coreutils whose dd iflag=direct fails with `IO error: Invalid input`.
    """
    import mmap

    chunk = 16 << 20
    target = 2 << 30  # 2 GiB total
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    buf = mmap.mmap(-1, chunk)  # page-aligned, O_DIRECT requires it
    try:
        total = 0
        offset = 0
        t0 = time.monotonic()
        while total < target:
            n = os.preadv(fd, [buf], offset)
            if n == 0:
                break
            total += n
            offset += n
        elapsed = time.monotonic() - t0
    finally:
        os.close(fd)
        buf.close()
    if total < (1 << 30):
        raise SystemExit(f"O_DIRECT read got only {total} bytes from {path}")
    return total / elapsed / 1e6


def download_in_progress() -> bool:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "curl" in cmd and "DeepSeek-V4.1-Flash" in cmd:
            return True
    return False


def memtotal_mib() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) // 1024
    raise SystemExit("cannot read MemTotal")


def spare_vram_mib() -> tuple[int, str]:
    if not shutil.which("nvidia-smi"):
        return 0, "nvidia-smi unavailable"
    out = (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[0]
    )
    used, total = (int(x) for x in out.split(","))
    return total - used, "nvidia-smi memory.total - memory.used"


def main() -> int:
    now = datetime.now(UTC).isoformat()
    prereg = load_prereg_thresholds()
    kill_max = prereg["desk_kill"]["optimistic_tps_max"]
    prereg_sha = (ART / "prereg.sha256").read_text().split()[0]

    md = shard1_metadata()
    n_expert = int(md["deepseek41.expert_count"])
    n_used = int(md["deepseek41.expert_used_count"])
    n_layers = int(md["deepseek41.block_count"])
    n_embd = int(md["deepseek41.embedding_length"])
    n_moe_ff = int(md["deepseek41.expert_feed_forward_length"])

    alloc = load_allocation()
    expert_numel = n_expert * n_embd * n_moe_ff
    routed_bytes = 0
    per_quant: dict[str, int] = {}
    for name, quant in alloc.items():
        if not EXPERT_RE.match(name):
            continue
        layer = int(EXPERT_RE.match(name).group(1))  # type: ignore[union-attr]
        if layer >= n_layers:
            continue
        b = int(expert_numel * BPW[quant] / 8)
        routed_bytes += b
        per_quant[quant] = per_quant.get(quant, 0) + b

    manifest = json.loads((ART / "hf_manifest.json").read_text())
    sizes = {f["name"]: f["size"] for f in manifest["files"]}
    engram_bytes = sizes["DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"]
    cached_before = (ART / "base_config.json").exists()
    config = ensure_config()["text_config"]
    engram_rows = sum(int(x) for x in config[ENGRAM_ROWS_KEY])
    engram_row_bytes = engram_bytes / engram_rows

    bytes_per_token = routed_bytes * n_used / n_expert + engram_row_bytes

    memtotal = memtotal_mib()
    vram_free, vram_source = spare_vram_mib()
    cache_mib = 2 * (memtotal - 4096 + vram_free)
    cache_bytes = cache_mib << 20
    h = min(1.0, cache_bytes / routed_bytes)

    probe_file = find_ssd_probe_file()
    contention = download_in_progress()
    ssd_seq_mbps = measure_ssd_seq_mbps(probe_file)

    if h >= 0.999:
        optimistic_tps = None  # experts fully cache-resident: estimate not meaningful
        killed = False
        kill_note = (
            "h >= 1 (all routed experts fit the optimistic cache); kill rule not applicable"
        )
    else:
        optimistic_tps = ssd_seq_mbps * 1e6 / (bytes_per_token * (1 - h))
        killed = optimistic_tps < kill_max
        kill_note = f"kill iff optimistic_tps < {kill_max}"

    shard_prefix = "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-"
    shards25_bytes = sum(
        sizes[n]
        for n in sizes
        if n.startswith(shard_prefix) and not n.endswith("00001-of-00006.gguf")
    )
    backbone_residual_bytes = shards25_bytes - routed_bytes

    result = {
        "measured_at": now,
        "prereg_sha256": prereg_sha,
        "engine": "llamacpp-v1.1.1",
        "quant": "IQ2_XXS",
        "metadata_source": "shard 1 GGUF header (metadata-only shard, read locally)",
        "config_source": CONFIG_URL,
        "config_cached": cached_before,
        "n_expert": n_expert,
        "n_expert_used": n_used,
        "n_layers": n_layers,
        "n_embd": n_embd,
        "n_moe_ff": n_moe_ff,
        "routed_expert_bytes": routed_bytes,
        "routed_expert_bytes_by_quant": per_quant,
        "bpw_table": BPW,
        "engram_bytes": engram_bytes,
        "engram_rows": engram_rows,
        "engram_row_bytes": engram_row_bytes,
        "bytes_per_token": bytes_per_token,
        "memtotal_mib": memtotal,
        "spare_vram_mib": vram_free,
        "spare_vram_source": vram_source,
        "cache_mib": cache_mib,
        "h": h,
        "ssd_probe_file": probe_file.name,
        "ssd_probe_bytes": probe_file.stat().st_size,
        "ssd_seq_mbps": ssd_seq_mbps,
        "ssd_under_download_contention": contention,
        "contention_note": (
            "ssd_seq_mbps measured while the 249 GB download writes the same NVMe; "
            "the measurement can only understate the real sequential read speed"
            if contention
            else "no DeepSeek download process detected at measurement time"
        ),
        "backbone_residual_bytes": backbone_residual_bytes,
        "optimistic_tps": optimistic_tps,
        "desk_kill_threshold_tps": kill_max,
        "killed": killed,
        "kill_note": kill_note,
    }
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "desk0.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    row = {
        "probe": "DESK0",
        "prereg_sha256": prereg_sha,
        "killed": killed,
        "optimistic_tps": optimistic_tps,
        "bytes_per_token_b": bytes_per_token,
        "ssd_seq_mbps": ssd_seq_mbps,
        "h": h,
        "cache_mib": cache_mib,
        "routed_expert_bytes": routed_bytes,
        "engram_row_bytes": engram_row_bytes,
        "measured_at": now,
        "ssd_under_download_contention": contention,
    }
    with PROBES_JSONL.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")

    print("=" * 64)
    print("DESK0 (Phase 0 optimistic estimate, pre-registered kill rule)")
    print(
        f"  ssd_seq_mbps        : {ssd_seq_mbps:.1f} MB/s "
        f"(file {probe_file.name}, under download contention: {contention})"
    )
    print(
        f"  routed_expert_bytes : {routed_bytes / 1e9:.2f} GB "
        f"({n_layers} layers x 3 tensors x {n_expert} experts x {n_embd}x{n_moe_ff})"
    )
    print(
        f"  engram_row_bytes    : {engram_row_bytes:.1f} B "
        f"({engram_bytes / 1e9:.2f} GB / {engram_rows} rows)"
    )
    print(
        f"  bytes_per_token     : {bytes_per_token / 1e9:.3f} GB "
        f"(= routed x {n_used}/{n_expert} + engram row)"
    )
    print(
        f"  cache_mib (x2 skew) : {cache_mib} MiB (MemTotal {memtotal} - 4096 + VRAM {vram_free})"
    )
    print(f"  h                   : {h:.3f}")
    if optimistic_tps is not None:
        print(f"  optimistic_tps      : {optimistic_tps:.2f} t/s")
        verdict = (
            "KILL (skip window; download ruling: download continues)" if killed else "CONTINUE"
        )
        print(
            f"  KILL RULE           : {optimistic_tps:.2f} {'<' if killed else '>='} {kill_max}"
            f" -> {verdict}"
        )
    else:
        print(f"  optimistic_tps      : n/a ({kill_note})")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
