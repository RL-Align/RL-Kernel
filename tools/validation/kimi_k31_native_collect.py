# SPDX-License-Identifier: Apache-2.0
"""RFC #924 row 03: copy one native run into a redacted evidence bundle with its manifest.

    python -m tools.validation.kimi_k31_native_collect <run> <bundle> [--extra-secret STR ...]

Writes ``manifest.json`` (``kimi-k31.native-run.v1``: Miles / SGLang / Megatron-LM commits, image
digest, checkpoint identity and shard check, dataset SHA-256, RL-Kernel commit, resolved plan,
gates) and copies plan, identity, GPU inventory, checkpoint report, evidence, probe, the Miles
launcher log (gzip) and the tail of every node log. The redaction rules are item 40's collector
(``h100-handoff/.../collect.py``): the run directory becomes ``<RUN>``, every other absolute path
outside the image's own prefixes (/usr, /opt, /root, /sgl-workspace, ...) becomes ``<path>``, user
and host names become ``<redacted>``, PCI ids, GPU UUIDs and every IPv4 address but 127.0.0.1 /
0.0.0.0 (plain, URL-encoded or right after an ANSI color code) are replaced. A final scan of every
written file, gzip included, refuses (exit 1, bundle removed) if anything is left.
"""

from __future__ import annotations

import argparse
import getpass
import gzip
import json
import os
import re
import shutil
import socket
import sys
from pathlib import Path
from typing import Any

HEX = "[0-9A-Fa-f]"
PCI = re.compile(
    rf"(?<!{HEX[:-1]}:])(?:{HEX}{{8}}|{HEX}{{4}}):{HEX}{{2}}:{HEX}{{2}}\.[0-7](?!{HEX})"
)
UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
SYSTEM = (
    "/usr/",
    "/opt/",
    "/root/",
    "/sgl-workspace/",
    "/lib",
    "/bin/",
    "/sbin/",
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/tmp/",
)
ANSI = r"(?<=\[\dm)|(?<=\[\d\dm)"
ABS_ANY = re.compile(rf"(?:{ANSI}|(?<![\w.<>/-]))/(?:[\w.+@%~-]+/)*[\w.+@%~-]+/?")
SCAN_PATH = re.compile(rf"(?:{ANSI}|(?<![\w./-]))/(?:[\w.+@%~-]+/)*[\w.+@%~-]+")
OURS = re.compile(r"<RUN>(?:/[\w.+@%~-]+)*/?")
DOT = r"(?:\.|%2[eE]|\\u002[eE])"
IPV4 = re.compile(r"(?<![0-9.])(?:\d{1,3}" + DOT + r"){3}\d{1,3}(?!\d)(?!" + DOT + r"\d)")
LOCAL = {"127.0.0.1", "0.0.0.0"}
# files copied whole (if present) and logs kept as tails
WHOLE = (
    "plan.json",
    "identity.json",
    "gpu.txt",
    "checkpoint.json",
    "evidence.json",
    "exit.json",
    "probe_tokens.json",
)
TAIL_LINES = 300


def _foreign(m: re.Match) -> bool:
    path = m.group(0)
    if path == "/" or path.startswith(SYSTEM) or path in ("/root", "/usr", "/opt", "/tmp"):
        return False
    http = m.string[max(0, m.start() - 7) : m.start()].endswith(("POST ", "GET ", "PUT "))
    return not (http and path.count("/") == 1)


def secrets(run: Path, extra: list[str]) -> list[str]:
    host = socket.gethostname()
    found = [
        str(run.resolve()),
        str(run),
        os.path.expanduser("~"),
        getpass.getuser(),
        host,
        host.split(".")[0],
        *extra,
    ]
    return sorted({s for s in found if s and len(s) > 2}, key=len, reverse=True)


def redact(text: str, words: list[str], roots: list[tuple[str, str]]) -> str:
    for prefix, name in roots:
        text = re.sub(re.escape(prefix) + r"(?=[/\"'\s,;:)\]]|$)", name, text)
    text = ABS_ANY.sub(lambda m: "<path>" if _foreign(m) else m.group(0), text)
    for w in words:
        text = text.replace(w, "<redacted>")
    text = PCI.sub("<pci>", text)
    text = IPV4.sub(lambda m: m.group(0) if m.group(0) in LOCAL else "<ip>", text)
    return UUID.sub("<gpu-uuid>", text)


def residue(text: str, words: list[str]) -> list[str]:
    hits = [w for w in words if w in text]
    rest = OURS.sub("", text)
    hits += [m.group(0) for m in SCAN_PATH.finditer(rest) if _foreign(m)][:3]
    hits += PCI.findall(text)[:3] + UUID.findall(text)[:3]
    hits += [m.group(0) for m in IPV4.finditer(text) if m.group(0) not in LOCAL][:3]
    return hits


def _load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def manifest(run: Path) -> dict[str, Any]:
    plan = _load(run / "plan.json") or {}
    ident = _load(run / "identity.json") or {}
    ckpt = _load(run / "checkpoint.json") or {}
    ev = _load(run / "evidence.json") or {}
    return {
        "schema": "kimi-k31.native-run.v1",
        "row": "RFC #924 row 03 native_miles_baseline",
        "run_id": plan.get("run_id"),
        "model": plan.get("model"),
        "model_revision": plan.get("model_revision"),
        "image": plan.get("image"),
        "image_digest": plan.get("image_digest_declared"),
        "image_identity": ident,
        "pin": plan.get("pin"),
        "miles_revision": plan.get("miles_revision"),
        "sglang_revision": plan.get("sglang_revision"),
        "megatron_revision": plan.get("megatron_revision"),
        "topology": plan.get("topology"),
        "workload": plan.get("workload"),
        "observation_only": plan.get("observation_only"),
        "dataset_sha256": plan.get("dataset_sha256"),
        "checkpoint": {
            "check": plan.get("checkpoint_check"),
            "manifest_digest": ckpt.get("manifest_digest"),
            "scope": ckpt.get("verification_scope_summary"),
            "verified_shards_count": ckpt.get("verified_shards_count"),
        },
        "gates": {k: v.get("pass") for k, v in (ev.get("gates") or {}).items()},
        "adapter_digests": ((ev.get("gates") or {}).get("N2_adapter_changed") or {}).get("digests"),
        "all_pass": ev.get("all_pass"),
    }


def collect(run: Path, dst: Path, extra: list[str]) -> int:
    words = secrets(run, extra)
    roots = sorted(
        {(str(run.resolve()), "<RUN>"), (str(run.absolute()), "<RUN>")},
        key=lambda x: len(x[0]),
        reverse=True,
    )
    if dst.exists():
        print(f"refusing to overwrite {dst}")
        return 2
    dst.mkdir(parents=True)

    def put(name: str, text: str, gz: bool = False) -> None:
        path = dst / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = redact(text, words, roots).encode()
        if gz:
            with gzip.GzipFile(str(path) + ".gz", "wb", mtime=0) as f:
                f.write(data)
        else:
            path.write_bytes(data)

    put("manifest.json", json.dumps(manifest(run), indent=2, sort_keys=True) + "\n")
    for name in WHOLE:
        if (run / name).exists():
            put(name, (run / name).read_text(errors="replace"))
    if (run / "probe.jsonl").exists():
        put("probe.jsonl", (run / "probe.jsonl").read_text(), gz=True)
    if (run / "native.log").exists():
        put("native.log", (run / "native.log").read_text(errors="replace"), gz=True)
    for p in sorted((run / "nodes").glob("*.log")) if (run / "nodes").is_dir() else []:
        lines = p.read_text(errors="replace").splitlines()
        put(f"nodes/{p.name}.tail.txt", "\n".join(lines[-TAIL_LINES:]) + "\n")

    bad = []
    for p in sorted(x for x in dst.rglob("*") if x.is_file()):
        raw = gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()
        hits = residue(raw.decode(errors="replace"), words)
        if hits:
            bad.append((p.relative_to(dst), hits[:3]))
    if bad:
        for p, h in bad:
            print("RESIDUE", p, h)
        shutil.rmtree(dst)
        return 1
    print(f"collected {sum(1 for x in dst.rglob('*') if x.is_file())} files into {dst}; scan clean")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--extra-secret", action="append", default=[])
    a = ap.parse_args(argv)
    return collect(a.run, a.dst, a.extra_secret)


if __name__ == "__main__":
    sys.exit(main())
