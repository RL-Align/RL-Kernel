# SPDX-License-Identifier: Apache-2.0
"""Materialize a reduced-layer slice of the pinned release by exact HTTP byte ranges.

The slice keeps original tensor names, original shard file names and the
unmodified released config; the layer subset lives only in
``reduced_profile.json`` so training and rollout read one shared definition.
Nothing is renumbered, converted or synthesized, and Engram tables are copied
whole because rollout hashes arbitrary prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .checkpoint import PinnedCheckpointReader
from .config import DeepSeekV41Config, ReducedProfile

GLOBAL_TEXT_KEYS = ("embed.weight", "norm.weight", "head.weight")
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
MANIFEST_VERSION = 1


def reduced_keys(weight_map: dict[str, str], profile: ReducedProfile) -> dict[str, str]:
    """Text tensors for the profile's original layers plus embed/norm/head, in index order."""
    layers = set(profile.layer_ids)
    selected = {}
    for key, shard in weight_map.items():
        parts = key.split(".")
        if key in GLOBAL_TEXT_KEYS or (parts[0] == "layers" and int(parts[1]) in layers):
            selected[key] = shard
    missing = [k for k in GLOBAL_TEXT_KEYS if k not in selected]
    found = {int(k.split(".")[1]) for k in selected if k.startswith("layers.")}
    if missing or found != layers:
        raise ValueError(f"release index lacks {missing} or layers {sorted(layers - found)}")
    return selected


def plan_shard(header: dict, keys: list[str], chunk_bytes: int):
    """Compact header for ``keys`` plus (src_start, src_end, dst_start) copy chunks."""
    ordered = sorted(keys, key=lambda k: header[k]["data_offsets"][0])
    new_header, cursor = {}, 0
    for key in ordered:
        a, b = header[key]["data_offsets"]
        new_header[key] = {**header[key], "data_offsets": [cursor, cursor + b - a]}
        cursor += b - a
    encoded = json.dumps(new_header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    data_start = 8 + len(encoded)
    merged = []
    for key in ordered:
        a, b = header[key]["data_offsets"]
        dst = data_start + new_header[key]["data_offsets"][0]
        for lo in range(a, b, chunk_bytes):
            hi, d = min(lo + chunk_bytes, b), dst + lo - a
            if merged:
                plo, phi, pdst = merged[-1]
                if lo == phi and d == pdst + phi - plo and hi - plo <= chunk_bytes:
                    merged[-1] = (plo, hi, pdst)
                    continue
            merged.append((lo, hi, d))
    prefix = struct.pack("<Q", len(encoded)) + encoded
    return prefix, data_start + cursor, merged


class _ShardWriter:
    """Preallocated ``.partial`` file with a per-chunk completion log for resume."""

    def __init__(self, path: Path, prefix: bytes, total: int, chunks):
        self.path, self.total = path, total
        self.partial = path.with_name(path.name + ".partial")
        self.log = path.with_name(path.name + ".progress.jsonl")
        self.plan_digest = hashlib.sha256(prefix + json.dumps(chunks).encode()).hexdigest()
        self.lock = threading.Lock()
        self.done = {}
        if self.partial.exists() and self.log.exists():
            for line in self.log.read_text().splitlines():
                entry = json.loads(line)
                if entry.get("plan") == self.plan_digest:
                    self.done[tuple(entry["chunk"])] = entry
        if not self.done:
            self.log.unlink(missing_ok=True)
            with self.partial.open("wb") as f:
                f.write(prefix)
                f.truncate(total)
        self.fd = os.open(self.partial, os.O_WRONLY)

    def write(self, chunk, data: bytes, digest: str):
        os.pwrite(self.fd, data, chunk[2])
        os.fsync(self.fd)
        entry = {"plan": self.plan_digest, "chunk": list(chunk), "sha256": digest}
        with self.lock:
            self.done[tuple(chunk)] = entry
            with self.log.open("a") as f:
                f.write(json.dumps(entry) + "\n")

    def finish(self):
        os.close(self.fd)
        if self.partial.stat().st_size != self.total:
            raise RuntimeError(f"{self.partial} has the wrong final size")
        os.replace(self.partial, self.path)
        self.log.unlink(missing_ok=True)


def _fetch_range(reader: PinnedCheckpointReader, shard: str, start: int, end: int, retries: int):
    """Bytes [start, end) of ``shard``, rejecting any response that is not the exact range."""
    url = reader.base + shard
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or not content_range.startswith(
                    f"bytes {start}-{end - 1}/"
                ):
                    raise RuntimeError(f"server ignored exact range: {response.status}")
                buf = bytearray(end - start)
                view, got = memoryview(buf), 0
                while got < len(buf):
                    n = response.readinto(view[got:])
                    if not n:
                        raise RuntimeError("truncated checkpoint range")
                    got += n
                if response.read(1):
                    raise RuntimeError("oversized checkpoint range")
            return buf
        except (OSError, RuntimeError):
            if attempt + 1 == retries:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch_reduced(
    output: Path,
    profile_name: str,
    *,
    workers: int = 16,
    chunk_bytes: int = 256 << 20,
    retries: int = 5,
    reader: PinnedCheckpointReader | None = None,
) -> dict:
    reader = reader or PinnedCheckpointReader()
    output.mkdir(parents=True, exist_ok=True)
    side = {}
    for name in ("config.json", *SIDE_FILES):
        path = output / name
        if not path.exists():
            with urllib.request.urlopen(reader.base + name, timeout=60) as response:
                path.write_bytes(response.read())
        side[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    config = DeepSeekV41Config.from_json(output / "config.json")
    profile = config.reduced_profile(profile_name)
    selected = reduced_keys(reader.index, profile)
    by_shard: dict[str, list[str]] = {}
    for key, shard in selected.items():
        by_shard.setdefault(shard, []).append(key)

    writers, jobs, shard_info = {}, [], {}
    for shard in sorted(by_shard):
        keys = sorted(by_shard[shard])
        marker = output / (shard + ".complete.json")
        if marker.exists() and (output / shard).exists():
            info = json.loads(marker.read_text())
            if info["tensor_keys"] != keys or (output / shard).stat().st_size != info["bytes"]:
                raise ValueError(f"existing {shard} slice differs from the selection")
            shard_info[shard] = info
            continue
        source_offset, header = reader.header(shard)
        prefix, total, chunks = plan_shard(header, keys, chunk_bytes)
        writer = _ShardWriter(output / shard, prefix, total, chunks)
        writers[shard] = (writer, source_offset, keys, total)
        jobs += [(shard, c) for c in chunks if tuple(c) not in writer.done]

    pending = sum(c[1] - c[0] for _, c in jobs)
    print(
        f"profile {profile.name} {len(selected)} tensors; {len(jobs)} chunks "
        f"{pending / 1e9:.2f} GB to fetch",
        flush=True,
    )
    started, copied = time.time(), 0

    def run(shard, chunk):
        writer, source_offset, _, _ = writers[shard]
        lo, hi, _ = chunk
        data = _fetch_range(reader, shard, source_offset + lo, source_offset + hi, retries)
        writer.write(chunk, data, hashlib.sha256(data).hexdigest())
        return hi - lo

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, s, c) for s, c in jobs]
        for future in as_completed(futures):
            copied += future.result()
            rate = copied / max(time.time() - started, 1e-6) / 1e6
            print(f"{copied / 1e9:.2f}/{pending / 1e9:.2f} GB {rate:.0f} MB/s", flush=True)

    for shard, (writer, source_offset, keys, total) in writers.items():
        ranges = sorted(writer.done.values(), key=lambda e: e["chunk"][0])
        writer.finish()
        info = {
            "file": shard,
            "bytes": total,
            "tensor_keys": keys,
            "source_data_offset": source_offset,
            "ranges": [{"chunk": e["chunk"], "sha256": e["sha256"]} for e in ranges],
        }
        (output / (shard + ".complete.json")).write_text(json.dumps(info, indent=2) + "\n")
        shard_info[shard] = info

    verify_slice(output, selected)
    (output / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": selected}, indent=2) + "\n"
    )
    (output / "reduced_profile.json").write_text(
        json.dumps({**profile.to_dict(), "fingerprint": profile.fingerprint}, indent=2) + "\n"
    )
    manifest = {
        "version": MANIFEST_VERSION,
        "revision": reader.revision,
        "profile": profile.to_dict(),
        "profile_fingerprint": profile.fingerprint,
        "scope": "text layers of the profile plus embed/norm/head; whole Engram tables",
        "side_files_sha256": side,
        "tensor_count": len(selected),
        "bytes": sum(i["bytes"] for i in shard_info.values()),
        "shards": [{k: shard_info[s][k] for k in ("file", "bytes")} for s in sorted(shard_info)],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_slice(output: Path, selected: dict[str, str]) -> None:
    """Every selected key appears exactly once, in its original shard, with a sane span."""
    seen = set()
    for shard in sorted(set(selected.values())):
        path = output / shard
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        end = 0
        for key, info in header.items():
            if selected.get(key) != shard:
                raise ValueError(f"{shard} carries unselected tensor {key}")
            a, b = info["data_offsets"]
            if a != end:
                raise ValueError(f"{shard} has a gap or overlap at {key}")
            end = b
            seen.add(key)
        if path.stat().st_size != 8 + size + end:
            raise ValueError(f"{shard} size disagrees with its header")
    if seen != set(selected):
        raise ValueError(f"slice lacks {sorted(set(selected) - seen)[:5]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunk-mib", type=int, default=256)
    args = parser.parse_args()
    free = shutil.disk_usage(args.output.parent if not args.output.exists() else args.output).free
    print(f"free space {free / 1e9:.0f} GB", flush=True)
    manifest = fetch_reduced(
        args.output, args.profile, workers=args.workers, chunk_bytes=args.chunk_mib << 20
    )
    print("COMPLETE", manifest["tensor_count"], "tensors", manifest["bytes"], "bytes", flush=True)


if __name__ == "__main__":
    main()
