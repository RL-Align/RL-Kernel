# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Fetch an OCI image by manifest digest and apply its layers into an empty directory.

`enroot import` cannot convert this image's whiteouts, so the layers are applied here
with the OCI semantics. Every blob is checked against its digest.

    python unpack_image.py sha256:<platform-manifest-digest> <work-dir>
    mksquashfs <work-dir>/rootfs image.sqsh -all-root -comp zstd
"""

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request

REPO = "vllm/vime"
ACCEPT = (
    "application/vnd.oci.image.manifest.v1+json,"
    "application/vnd.docker.distribution.manifest.v2+json"
)


def token():
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)["token"]


def fetch(kind, digest, dest):
    request = urllib.request.Request(
        f"https://registry-1.docker.io/v2/{REPO}/{kind}/{digest}",
        headers={"Accept": ACCEPT},
    )
    # The blob redirects to a signed URL which must not receive the registry token.
    request.add_unredirected_header("Authorization", "Bearer " + token())
    sha = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=300) as response, open(dest, "wb") as out:
        while chunk := response.read(1 << 22):
            sha.update(chunk)
            out.write(chunk)
    if "sha256:" + sha.hexdigest() != digest:
        raise RuntimeError(f"digest mismatch for {digest}")
    return dest


def fetch_retry(kind, digest, dest):
    for attempt in range(4):
        try:
            return fetch(kind, digest, dest)
        except Exception as exc:
            print(f"retry {digest[:19]} {attempt}: {exc}", flush=True)
    return fetch(kind, digest, dest)


def inside(root, relative):
    """True when the parent of ``root/relative`` resolves inside ``root``."""
    parent = os.path.realpath(os.path.dirname(os.path.join(root, relative)))
    return parent == root or parent.startswith(root + os.sep)


def remove(path):
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def apply_layer(root, blob):
    with tarfile.open(blob, "r:*") as tar:
        members = [(m.name.lstrip("/").removeprefix("./"), m.isdir()) for m in tar]
    for name, is_dir in members:
        parent, base = os.path.split(name)
        # Fail closed. A link made by this same layer is not on disk yet; GNU tar delays
        # absolute and ".." links, so a later member under one makes tar fail below.
        if not inside(root, name):
            raise RuntimeError(f"layer entry resolves outside the root: {name!r}")
        if base == ".wh..wh..opq":
            directory = os.path.join(root, parent)
            if os.path.isdir(directory) and not os.path.islink(directory):
                for entry in os.listdir(directory):
                    remove(os.path.join(directory, entry))
        elif base.startswith(".wh."):
            if base[4:] in ("", ".", ".."):  # would remove a whole directory
                raise RuntimeError(f"malformed whiteout entry: {name!r}")
            remove(os.path.join(root, parent, base[4:]))
        else:
            target = os.path.join(root, name)
            # A directory replacing a file, or a file replacing a directory.
            if is_dir and (os.path.islink(target) or os.path.isfile(target)):
                os.unlink(target)
            elif not is_dir and os.path.isdir(target) and not os.path.islink(target):
                shutil.rmtree(target)
    command = ["tar", "-xf", blob, "-C", root, "--no-same-owner"]
    command += ["--delay-directory-restore", "--exclude=.wh.*"]
    # Anchored: only the top-level /dev, not directories that happen to be named dev.
    command += ["--anchored", "--exclude=dev/*", "--exclude=./dev/*", "--no-anchored"]
    subprocess.run(command, check=True)
    subprocess.run(["chmod", "-R", "u+rwX", root], check=False)


def main():
    digest, work = sys.argv[1], os.path.realpath(sys.argv[2])
    root, blobs = os.path.join(work, "rootfs"), os.path.join(work, "blobs")
    os.makedirs(root)
    os.makedirs(blobs)
    with open(fetch_retry("manifests", digest, os.path.join(work, "manifest.json"))) as f:
        manifest = json.load(f)
    config_path = os.path.join(work, "config.json")
    fetch_retry("blobs", manifest["config"]["digest"], config_path)
    layers = [layer["digest"] for layer in manifest["layers"]]
    unique = sorted(set(layers))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        paths = dict(
            zip(
                unique,
                pool.map(lambda d: fetch_retry("blobs", d, os.path.join(blobs, d[7:])), unique),
            )
        )
    print(f"verified {len(unique)} blobs for {len(layers)} layers", flush=True)
    for index, layer in enumerate(layers):
        apply_layer(root, paths[layer])
        print(f"applied layer {index + 1}/{len(layers)} {layer[:19]}", flush=True)
    with open(config_path) as f:
        env = json.load(f)["config"]["Env"]
    with open(os.path.join(root, "etc/environment"), "w") as f:
        f.write("\n".join(env) + "\n")


if __name__ == "__main__":
    main()
