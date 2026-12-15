#!/usr/bin/env python3
"""Verify the DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XXS weights against the HF manifest.

--fetch-manifest  fetch the HF file list (repo, revision, per-file name/size/LFS sha256)
                  for the IQ2_XXS shards + Engram + tensor-allocation files
                  -> artifacts/hf_manifest.json (repo filenames only).
--sizes-only      check on-disk files exist with the manifest sizes and that the
                  Engram symlink resolves (exit 1 on any failure).
(default)         stream sha256 of the 6 model files -> artifacts/sha256_verify.txt,
                  "<name> <sha256> OK|MISMATCH" per line, exit 1 on any mismatch.

Env: MODEL_DIR (default $HOME/bin/models/DeepSeek-V4.1-Flash/GSQ-RCO).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF"
# pinned revision (AC4/G6 discipline): the manifest must describe exactly this revision
REVISION = "65d53bc8be65123e255ff02f3ded958b6dbf54fd"
SHARD_NAMES = [
    f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-{i:05d}-of-00006.gguf" for i in range(1, 7)
]
ENGRAM_NAME = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
MODEL_FILES = SHARD_NAMES  # shard 6 is the Engram symlink target
INCLUDE_PATTERNS = [
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-*",
    "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
    "tensor-allocation/*IQ2_XXS*",
]
MODEL_DIR = Path(
    os.environ.get("MODEL_DIR", Path.home() / "bin/models/DeepSeek-V4.1-Flash/GSQ-RCO")
)
ART_DIR = Path(__file__).resolve().parent / "artifacts"


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(  # noqa: S310 - https URL constant
        url, headers={"User-Agent": "gpumod-spike-jzmv"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - https URL constant
        return json.load(r)


def fetch_manifest() -> None:
    # The tree endpoint carries the true LFS sha256 per file. Do NOT use the
    # resolve redirect's x-linked-etag: on Xet-migrated repos it is the xet
    # content hash, not the LFS oid (that bug produced all-MISMATCH verifies).
    data = fetch_json(f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}?recursive=true")

    def wanted(name: str) -> bool:
        return any(
            Path(name).match(p) or f"{name}/".startswith(p.rstrip("*")) for p in INCLUDE_PATTERNS
        )

    files = []
    for s in data:
        name = s.get("path", "")
        if s.get("type") != "file" or not wanted(name):
            continue
        lfs = s.get("lfs") or {}
        files.append(
            {
                "name": name,
                "size": s.get("size"),
                "lfs_sha256": lfs.get("oid"),
                "xet_hash": s.get("xetHash"),
            }
        )
    out = {
        "repo": REPO,
        "revision": REVISION,
        "fetched_at_utc": datetime.now(UTC).isoformat(),
        "files": sorted(files, key=lambda f: f["name"]),
    }
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "hf_manifest.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"MANIFEST {REPO} rev={out['revision']} files={len(files)}")


def load_manifest() -> dict:
    path = ART_DIR / "hf_manifest.json"
    if not path.exists():
        print(f"FAIL-INTERNAL missing {path}; run --fetch-manifest first", file=sys.stderr)
        raise SystemExit(2)
    return json.loads(path.read_text())


def check_sizes_only() -> int:
    manifest = load_manifest()
    sizes = {f["name"]: f["size"] for f in manifest["files"]}
    # shard 6 is a symlink to the Engram file; expect the Engram's numbers under
    # its name too (the manifest lists the Engram, not the symlink path)
    sizes[SHARD_NAMES[5]] = sizes.get(ENGRAM_NAME)
    ok = True
    for name in MODEL_FILES:
        p = MODEL_DIR / name
        if not p.exists():
            print(f"MISSING {name}")
            ok = False
            continue
        actual = p.stat().st_size
        expected = sizes.get(name)
        status = "OK" if expected is not None and actual == expected else "SIZE-MISMATCH"
        print(f"{name} size={actual} expected={expected} {status}")
        if status != "OK":
            ok = False
    link = MODEL_DIR / SHARD_NAMES[5]
    if link.is_symlink():
        target = link.resolve()
        if target.name == ENGRAM_NAME and target.exists():
            print(f"SYMLINK OK {link.name} -> {target.name}")
        else:
            print(f"SYMLINK BAD {link.name} -> {target}")
            ok = False
    else:
        print(f"SYMLINK MISSING {link.name}")
        ok = False
    return 0 if ok else 1


def stream_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def full_verify() -> int:
    manifest = load_manifest()
    oids = {f["name"]: f["lfs_sha256"] for f in manifest["files"]}
    # shard 6 is a symlink to the Engram file; hash it via its own name but
    # expect the Engram's oid (the manifest lists the Engram, not the symlink)
    oids[SHARD_NAMES[5]] = oids.get(ENGRAM_NAME)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    lines = []
    rc = 0
    for name in MODEL_FILES:
        p = MODEL_DIR / name
        if not p.exists():
            lines.append(f"{name} - MISSING")
            rc = 1
            continue
        digest = stream_sha256(p)
        expected = oids.get(name)
        status = "OK" if expected and digest == expected else "MISMATCH"
        lines.append(f"{name} {digest} {status}")
        print(lines[-1])
        if status != "OK":
            rc = 1
    (ART_DIR / "sha256_verify.txt").write_text("\n".join(lines) + "\n")
    return rc


def main() -> int:
    if "--fetch-manifest" in sys.argv:
        fetch_manifest()
        return 0
    if "--sizes-only" in sys.argv:
        return check_sizes_only()
    return full_verify()


if __name__ == "__main__":
    raise SystemExit(main())
