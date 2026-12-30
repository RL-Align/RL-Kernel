#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Verify Wan checkpoint snapshots and pinned Hub metadata (RFC #1352 row 01)."""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl_engine.models.wan import checkpoint_identity as identity  # noqa: E402
from rl_engine.models.wan.bf16_digest import weights_digest_from_shards  # noqa: E402

PROFILES = ("wan2.1-t2v-1.3b", "wan2.2-ti2v-5b", "wan2.1-vace-1.3b", "wan2.1-vace-14b")
_MAX_META = 8 * 1024 * 1024
_require = identity._require


def _fetch(url, limit, headers=None, partial=None):
    request = urllib.request.Request(
        url, headers={"Accept-Encoding": "identity", **(headers or {})}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if partial is None:
                _require(response.status == 200, f"{url}: HTTP {response.status}")
            else:
                start, end, total = partial
                _require(response.status == 206, f"{url}: HTTP {response.status}")
                got = response.headers.get("Content-Range", "").strip()
                _require(got == f"bytes {start}-{end}/{total}", f"{url}: Content-Range {got!r}")
            data = response.read(limit + 1)
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
        raise identity.CheckpointIdentityError(f"{url}: {exc}") from exc
    _require(len(data) <= limit, f"{url}: response exceeds {limit} bytes")
    return data


def _range(url, start, end, total):
    data = _fetch(url, end - start + 1, {"Range": f"bytes={start}-{end}"}, (start, end, total))
    _require(len(data) == end - start + 1, f"{url}: short range body {len(data)}")
    return data


def _verify_remote(profile):
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    repo, rev = profile["hf_repo"], profile["revision"]
    api = f"{endpoint}/api/models/{repo}"
    meta = json.loads(_fetch(f"{api}/revision/{rev}", _MAX_META))
    _require(meta.get("sha") == rev, f"{repo}: revision {meta.get('sha')!r} != {rev}")
    tree = json.loads(_fetch(f"{api}/tree/{rev}?recursive=true&expand=true", _MAX_META))
    entries = {item["path"]: item for item in tree if item.get("type") == "file"}
    contents, headers = {}, {}
    for path in sorted(profile["files"]):
        pin = profile["files"][path]
        entry = entries.get(path)
        _require(entry is not None, f"{path}: missing from Hub tree")
        _require(entry.get("size") == pin["size_bytes"], f"{path}: Hub size mismatch")
        url = f"{endpoint}/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"
        lfs = entry.get("lfs")
        if pin["lfs"]:
            ok = isinstance(lfs, dict) and lfs.get("oid") == pin["sha256"]
            _require(ok and lfs.get("size") == pin["size_bytes"], f"{path}: Hub LFS mismatch")
        else:
            _require(lfs is None, f"{path}: unexpected LFS pointer")
            if path == "README.md" or (
                path.endswith(".json") and not path.startswith("tokenizer/")
            ):
                body = _fetch(url, pin["size_bytes"])
                _require(len(body) == pin["size_bytes"], f"{path}: size mismatch")
                _require(identity.sha256_hex(body) == pin["sha256"], f"{path}: sha256 mismatch")
                contents[path] = body
        if not path.endswith(".safetensors"):
            continue
        prefix = _range(url, 0, 7, pin["size_bytes"])
        header_len = struct.unpack("<Q", prefix)[0]
        ok = 0 < header_len <= identity.MAX_HEADER_BYTES and 8 + header_len <= pin["size_bytes"]
        _require(ok, f"{path}: bad header length {header_len}")
        raw = _range(url, 0, 7 + header_len, pin["size_bytes"])
        header = identity.read_safetensors_header(
            raw, label=path, expected_file_size=pin["size_bytes"]
        )
        identity.verify_header_pin(profile, path, header)
        if path.startswith("transformer/"):
            headers[path] = header
    before, _, rest = contents.get("README.md", b"").partition(b"---\n")
    front_matter, end, _ = rest.partition(b"---\n")
    license_line = f"license: {profile['license'].lower()}".encode()
    ok = not before and end and license_line in front_matter.splitlines()
    _require(ok, f"{repo}: README.md: license is not {profile['license']}")
    config = json.loads(contents[identity.CONFIG_PATH])
    index = json.loads(contents[identity.INDEX_PATH])
    identity.verify_config_and_weights(profile, config, index, headers)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify pinned Wan checkpoints (RFC #1352 row 01)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--root", type=Path, help="local snapshot root directory")
    mode.add_argument("--remote-metadata", action="store_true", help="verify pinned Hub metadata")
    parser.add_argument("--profile", default="all", help="checkpoint profile id or 'all'")
    parser.add_argument(
        "--require-bf16-digest",
        action="store_true",
        help="with --root: fail if the profile pins no BF16 digest. The digest of "
        "wan2.1-vace-14b comes with RFC #1353 row 14",
    )
    args = parser.parse_args(argv)
    if args.require_bf16_digest and args.root is None:
        parser.error("--require-bf16-digest requires --root")
    profile_ids = list(PROFILES) if args.profile == "all" else [args.profile]
    try:
        if args.root is not None:
            if len(profile_ids) != 1:
                parser.error("--root requires a single --profile")
            profile = identity.verify_snapshot(args.root, profile_ids[0])
            shards = [
                args.root / path
                for path in sorted(profile["files"])
                if path.startswith("transformer/") and path.endswith(".safetensors")
            ]
            digest = weights_digest_from_shards(shards)
            pinned = profile.get("bf16_sha256")
            _require(pinned in (None, digest), f"{profile_ids[0]}: bf16_sha256 {digest} mismatch")
            _require(
                pinned or not args.require_bf16_digest,
                f"{profile_ids[0]}: snapshot ok, but bf16_sha256 {digest} is not pinned",
            )
            state = "ok" if pinned else "not pinned"
            print(f"{profile_ids[0]}: snapshot ok; bf16_sha256 {digest} {state}")
            return 0
        ok = True
        for checkpoint_id in profile_ids:
            try:
                _verify_remote(identity.load_checkpoint_profile(checkpoint_id))
            except identity.CheckpointIdentityError as exc:
                print(f"error: {checkpoint_id}: {exc}", file=sys.stderr)
                ok = False
            else:
                print(f"{checkpoint_id}: remote metadata ok; payload bytes not verified")
        return 0 if ok else 1
    except identity.CheckpointIdentityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
