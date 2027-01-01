#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Write the Hub facts that the Qwen-Image fingerprint is built on.

Reads file sizes, SHA-256 values, the two configs and the safetensors headers of the
pinned revision. No weights are downloaded and no token is needed.

    python tools/weights/snapshot_qwenimage_checkpoint.py [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl_engine.models.qwenimage import fingerprint as fp  # noqa: E402

HUB = "https://huggingface.co"


def _get(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"Range": "bytes=%d-%d" % byte_range} if byte_range else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as reply:
        if byte_range and reply.status != 206:
            raise RuntimeError(f"{url} ignored the byte range")
        return reply.read()


def build_snapshot() -> dict:
    files: dict[str, dict] = {}
    configs: dict[str, dict] = {}
    table: dict[str, tuple[str, tuple[int, ...]]] = {}
    for directory in ("transformer", "scheduler"):
        tree = json.loads(
            _get(f"{HUB}/api/models/{fp.REPO}/tree/{fp.REVISION}/{directory}?recursive=true")
        )
        for entry in sorted(tree, key=lambda entry: entry["path"]):
            path = entry["path"]
            url = f"{HUB}/{fp.REPO}/resolve/{fp.REVISION}/{path}"
            if "lfs" in entry:
                sha256 = entry["lfs"]["oid"]
                (length,) = struct.unpack("<Q", _get(url, (0, 7)))
                header = json.loads(_get(url, (8, 7 + length)))
                header.pop("__metadata__", None)
                table |= {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()}
            else:
                raw = _get(url)
                sha256 = hashlib.sha256(raw).hexdigest()
                if path.endswith("config.json"):
                    configs[directory] = json.loads(raw)
            files[path] = {"size": entry["size"], "sha256": sha256}
    return {
        "repo": fp.REPO,
        "revision": fp.REVISION,
        "files": files,
        "configs": configs,
        "tensor_table": {
            "digest": fp.tensor_table_digest(table),
            "parameters": fp.parameter_count(table),
            "tensors": len(table),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=fp.PINNED_CHECKPOINT_PATH)
    args = parser.parse_args()
    args.out.write_text(json.dumps(build_snapshot(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
