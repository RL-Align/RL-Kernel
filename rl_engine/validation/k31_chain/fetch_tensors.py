# SPDX-License-Identifier: Apache-2.0
"""Fetch a subset of Kimi-K3.1-Pro tensors with HTTP Range requests.

The released checkpoint is 96 safetensors shards of ~16 GB; only the tensors the
reduced K-layer chain needs are downloaded.  Every tensor is written to a small
local safetensors cache and recorded in ``manifest.json`` (source shard, absolute
byte offsets inside the shard, dtype, shape, sha256 of the raw bytes).

This is a data-provisioning tool, not a library import of the checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

REPO = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_BASE = "https://hf-mirror.com"
CHUNK = 32 << 20
PREFIX = "language_model.model."


def _get(url: str, start: int, end: int, retries: int = 6) -> bytes:
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"expected 206, got {resp.status}")
                data = resp.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"short read {len(data)} != {end - start + 1}")
            return data
        except Exception as exc:  # noqa: BLE001 - retried, re-raised below
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"range {start}-{end} of {url} failed: {last}")


def shard_url(base: str, shard: str) -> str:
    return f"{base}/{REPO}/resolve/main/{shard}"


def read_header(url: str) -> Tuple[Dict[str, dict], int]:
    """Return (header dict, absolute offset of the data section)."""
    (hlen,) = struct.unpack("<Q", _get(url, 0, 7))
    header = json.loads(_get(url, 8, 8 + hlen - 1))
    header.pop("__metadata__", None)
    return header, 8 + hlen


def fetch_range(url: str, start: int, end: int, pool: ThreadPoolExecutor) -> bytes:
    """Fetch the inclusive [start, end] range, split in parallel chunks."""
    spans = [(s, min(s + CHUNK, end + 1) - 1) for s in range(start, end + 1, CHUNK)]
    parts = list(pool.map(lambda se: _get(url, se[0], se[1]), spans))
    return b"".join(parts)


def write_safetensors(path: str, items: Sequence[Tuple[str, str, List[int], bytes]]) -> None:
    header = {}
    off = 0
    for name, dtype, shape, raw in items:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode()
    hbytes += b" " * ((8 - len(hbytes) % 8) % 8)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for _, _, _, raw in items:
            f.write(raw)
    os.replace(tmp, path)


def fetch_group(
    out_dir: str,
    group: str,
    names: Sequence[str],
    index: Dict[str, str],
    base: str = DEFAULT_BASE,
    workers: int = 24,
) -> dict:
    """Fetch ``names`` into ``out_dir/<group>.safetensors``; merge into manifest.json."""
    os.makedirs(out_dir, exist_ok=True)
    headers: Dict[str, Tuple[Dict[str, dict], int]] = {}
    for shard in sorted({index[n] for n in names}):
        headers[shard] = read_header(shard_url(base, shard))
    entries = {}
    t0 = time.time()

    def one(name: str, chunk_pool: ThreadPoolExecutor):
        shard = index[name]
        url = shard_url(base, shard)
        header, data0 = headers[shard]
        meta = header[name]
        lo, hi = meta["data_offsets"]
        raw = fetch_range(url, data0 + lo, data0 + hi - 1, chunk_pool) if hi > lo else b""
        entry = {
            "file": f"{group}.safetensors",
            "source_shard": shard,
            "source_abs_offsets": [data0 + lo, data0 + hi],
            "dtype": meta["dtype"],
            "shape": meta["shape"],
            "nbytes": hi - lo,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        return (name, meta["dtype"], meta["shape"], raw), entry

    # Tensors are fetched concurrently (small expert tensors fit in one chunk, so chunk-level
    # parallelism alone would serialise them); the chunk pool is shared and separate.
    with (
        ThreadPoolExecutor(max_workers=workers) as chunk_pool,
        ThreadPoolExecutor(max_workers=max(1, workers // 3)) as name_pool,
    ):
        results = list(name_pool.map(lambda n: one(n, chunk_pool), names))
    items = [r[0] for r in results]
    for item, entry in results:
        entries[item[0]] = entry
    nbytes = sum(e["nbytes"] for e in entries.values())
    write_safetensors(os.path.join(out_dir, f"{group}.safetensors"), items)
    secs = time.time() - t0
    mpath = os.path.join(out_dir, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {"repo": REPO, "tensors": {}}
    manifest["tensors"].update(entries)
    manifest.setdefault("downloads", {})[group] = {
        "bytes": nbytes,
        "seconds": round(secs, 1),
        "MB_per_s": round(nbytes / 1e6 / max(secs, 1e-9), 2),
    }
    json.dump(manifest, open(mpath + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(mpath + ".tmp", mpath)
    return manifest["downloads"][group]


def fetch_rows(
    out_dir: str,
    group: str,
    name: str,
    row_lo: int,
    row_hi: int,
    index: Dict[str, str],
    base: str = DEFAULT_BASE,
    workers: int = 24,
) -> dict:
    """Fetch the contiguous row window [row_lo, row_hi) of a 2-D tensor (embedding table).

    The table is 163840 x 7168 BF16 (2.3 GB); the fixture only draws token ids from a window,
    so only those rows are downloaded.  The manifest records the row window and byte offsets.
    """
    os.makedirs(out_dir, exist_ok=True)
    shard = index[name]
    url = shard_url(base, shard)
    header, data0 = read_header(url)
    meta = header[name]
    rows, cols = meta["shape"]
    esize = {"BF16": 2, "F16": 2, "F32": 4}[meta["dtype"]]
    lo, _ = meta["data_offsets"]
    start = data0 + lo + row_lo * cols * esize
    end = data0 + lo + row_hi * cols * esize
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        raw = fetch_range(url, start, end - 1, pool)
    secs = time.time() - t0
    write_safetensors(
        os.path.join(out_dir, f"{group}.safetensors"),
        [(name + ".rows", meta["dtype"], [row_hi - row_lo, cols], raw)],
    )
    mpath = os.path.join(out_dir, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {"repo": REPO, "tensors": {}}
    manifest["tensors"][name + ".rows"] = {
        "file": f"{group}.safetensors",
        "source_shard": shard,
        "source_abs_offsets": [start, end],
        "dtype": meta["dtype"],
        "shape": [row_hi - row_lo, cols],
        "full_shape": [rows, cols],
        "row_window": [row_lo, row_hi],
        "nbytes": end - start,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    manifest.setdefault("downloads", {})[group] = {
        "bytes": end - start,
        "seconds": round(secs, 1),
        "MB_per_s": round((end - start) / 1e6 / max(secs, 1e-9), 2),
    }
    json.dump(manifest, open(mpath + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(mpath + ".tmp", mpath)
    return manifest["downloads"][group]


def load_index(path: str) -> Dict[str, str]:
    """Load tensor name -> shard from the index json or the 'name shard' keys listing."""
    idx: Dict[str, str] = {}
    with open(path) as f:
        head = f.read(1)
        f.seek(0)
        if head == "{":
            idx = json.load(f)["weight_map"]
        else:
            for line in f:
                k, v = line.split()
                idx[k] = v
    return idx


def layer_non_expert_names(index: Dict[str, str], layer: int) -> List[str]:
    p = f"{PREFIX}layers.{layer}."
    return sorted(k for k in index if k.startswith(p) and ".experts." not in k)


def layer_expert_names(index: Dict[str, str], layer: int, experts: Sequence[int]) -> List[str]:
    out = []
    for e in experts:
        for w in ("w1", "w2", "w3"):
            for part in ("weight_packed", "weight_scale"):
                out.append(f"{PREFIX}layers.{layer}.block_sparse_moe.experts.{e}.{w}.{part}")
    return out


def common_names(index: Dict[str, str]) -> List[str]:
    return [
        "language_model.model.norm.weight",
        "language_model.model.output_attn_res_norm.weight",
        "language_model.model.output_attn_res_proj.weight",
        "language_model.lm_head.weight",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", required=True, help="k31 index json or 'name shard' listing")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--group", required=True, help="output file stem")
    ap.add_argument("--layer", type=int, default=None, help="fetch non-expert tensors of layer")
    ap.add_argument("--common", action="store_true", help="final norm, output AttnRes, lm_head")
    ap.add_argument("--experts-layer", type=int, default=None)
    ap.add_argument("--experts", type=str, default="", help="comma separated expert ids")
    ap.add_argument("--embed-rows", type=str, default="", help="LO,HI row window of embed_tokens")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    index = load_index(a.index)
    if a.embed_rows:
        lo, hi = (int(x) for x in a.embed_rows.split(","))
        name = "language_model.model.embed_tokens.weight"
        print(json.dumps(fetch_rows(a.out, a.group, name, lo, hi, index, a.base, a.workers)))
        return
    if a.common:
        names = common_names(index)
    elif a.layer is not None:
        names = layer_non_expert_names(index, a.layer)
    else:
        ids = [int(x) for x in a.experts.split(",") if x]
        names = layer_expert_names(index, a.experts_layer, ids)
    missing = [n for n in names if n not in index]
    if missing:
        raise SystemExit(f"names not in index: {missing[:5]}")
    print(json.dumps(fetch_group(a.out, a.group, names, index, a.base, a.workers)))


if __name__ == "__main__":
    main()
