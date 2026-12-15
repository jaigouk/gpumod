#!/usr/bin/env python3
"""Record whether a DeepSeek-V4.1-Flash-1214 GGUF exists on HF (AC2, dated fact).

Writes artifacts/hf_1214_check.json:
  {repo, checked_at (UTC ISO), revision, gguf_files: [{name, size}]}
A 404 or a repo without .gguf siblings both record gguf_files: [].
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO = "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"
ART_DIR = Path(__file__).resolve().parent / "artifacts"


def main() -> int:
    gguf_files: list[dict] = []
    revision = None
    http_status = None
    try:
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{REPO}?blobs=true",
            headers={"User-Agent": "gpumod-spike-jzmv"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - https URL constant
            http_status = r.status
            data = json.load(r)
        revision = data.get("sha")
        gguf_files = [
            {"name": s["rfilename"], "size": s.get("size")}
            for s in data.get("siblings", [])
            if s.get("rfilename", "").endswith(".gguf")
        ]
    except urllib.error.HTTPError as e:
        http_status = e.code

    out = {
        "repo": REPO,
        "checked_at": datetime.now(UTC).isoformat(),
        "revision": revision,
        "http_status": http_status,
        "gguf_files": gguf_files,
    }
    ART_DIR.mkdir(parents=True, exist_ok=True)
    (ART_DIR / "hf_1214_check.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(
        f"HF1214 checked_at={out['checked_at']} gguf_files={len(gguf_files)} status={http_status}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
