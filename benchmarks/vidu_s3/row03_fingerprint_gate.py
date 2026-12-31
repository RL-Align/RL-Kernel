# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 03 gate: architecture fingerprint of the released checkpoints (CPU).

usage: python benchmarks/vidu_s3/row03_fingerprint_gate.py --checkpoint <Vidu-S3 snapshot>
       --out row03.json

Accepts: the four BF16 backbones and the two int8 refiners match their presets
(config.json, safetensors key set, dropped ``final_layer.a_*`` keys, manifest
totals, and dtype / shape of every tensor in every shard present).

Rejects (fail closed): each checkpoint presented as another variant, a mutated
``config.json`` (layers, FFN size, experts, top-k, an extra field), a key moved
or removed from the index, and a MoE key in block 0. Only names, shapes and
dtypes are read; the report holds counts and verdicts, no values.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from rl_engine.models.vidu_s3 import fingerprint as fp  # noqa: E402

PRESENTED_AS = {
    "avatar-pro": "editing-pro",
    "editing-pro": "avatar-pro",
    "avatar-mini": "editing-mini",
    "editing-mini": "avatar-mini",
    "refiner-avatar": "refiner-editing",
    "refiner-editing": "refiner-avatar",
}


def _stage(root: pathlib.Path, src: str, as_name: str, tmp: pathlib.Path) -> pathlib.Path:
    """``src`` presented under the directory of ``as_name``; shards are symlinks, json is copied."""
    dst = fp.checkpoint_dir(tmp, as_name)
    dst.mkdir(parents=True)
    for f in fp.checkpoint_dir(root, src).iterdir():
        if f.suffix == ".json":
            shutil.copy(f, dst / f.name)
        else:
            (dst / f.name).symlink_to(f)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = pathlib.Path(a.checkpoint)
    t0 = time.time()
    checks: list[dict] = []

    def add(label: str, ok: bool, **info) -> None:
        checks.append({"name": label, "pass": bool(ok), **info})
        print(f"[{'OK ' if ok else 'BAD'}] {label} {info}", flush=True)

    for name in fp.ALL_CHECKPOINTS:
        rep = fp.check_checkpoint(root, name, strict=False)
        add(
            f"accept.{name}",
            rep.ok,
            **{k: v for k, v in rep.to_json().items() if k not in ("violations", "name", "ok")},
            violations=rep.violations[:3],
        )

    def rejected(case: str, name: str, tmp: pathlib.Path) -> None:
        try:
            fp.check_checkpoint(tmp, name)
        except fp.FingerprintMismatch as e:
            add(f"reject.{case}", True, violations=len(e.violations), first=e.violations[0])
        else:
            add(f"reject.{case}", False, note="mismatch was accepted")

    for src, as_name in PRESENTED_AS.items():
        with tempfile.TemporaryDirectory() as td:
            _stage(root, src, as_name, pathlib.Path(td))
            rejected(f"{src}_as_{as_name}", as_name, pathlib.Path(td))

    mutations = {
        "num_layers": lambda c: c.update(num_layers=c["num_layers"] - 1),
        "ffn_hidden_size": lambda c: c.update(ffn_hidden_size=c["ffn_hidden_size"] + 64),
        "extra_field": lambda c: c.update(sliding_window=1),
        "top_k": lambda c: c.update(top_k=c.get("top_k", 8) + 1) if "top_k" in c else c.pop("task"),
    }
    for name in ("avatar-pro", "editing-mini"):
        for mname, fn in mutations.items():
            with tempfile.TemporaryDirectory() as td:
                d = _stage(root, name, name, pathlib.Path(td))
                cfg = json.loads((d / "config.json").read_text())
                fn(cfg)
                (d / "config.json").write_text(json.dumps(cfg))
                rejected(f"{name}.config_{mname}", name, pathlib.Path(td))

    for name in ("avatar-pro", "avatar-mini", "refiner-avatar"):
        with tempfile.TemporaryDirectory() as td:
            d = _stage(root, name, name, pathlib.Path(td))
            idx = json.loads((d / "model.safetensors.index.json").read_text())
            victim = sorted(k for k in idx["weight_map"] if k.startswith("vidu_blocks.1."))[0]
            del idx["weight_map"][victim]
            (d / "model.safetensors.index.json").write_text(json.dumps(idx))
            rejected(f"{name}.index_key_removed", name, pathlib.Path(td))

    with tempfile.TemporaryDirectory() as td:
        d = _stage(root, "avatar-pro", "avatar-pro", pathlib.Path(td))
        idx = json.loads((d / "model.safetensors.index.json").read_text())
        wm = idx["weight_map"]
        wm["vidu_blocks.0.x_mlp.experts.linear_fc1.weight"] = wm.pop(
            "vidu_blocks.0.x_mlp.linear_fc1.weight"
        )
        (d / "model.safetensors.index.json").write_text(json.dumps(idx))
        rejected("avatar-pro.moe_in_block0", "avatar-pro", pathlib.Path(td))

    report = {
        "gate": "vidu_s3.arch_fingerprint (RFC #1015 row 03)",
        "python": platform.python_version(),
        "checks": checks,
        "passed": sum(c["pass"] for c in checks),
        "total": len(checks),
        "pass": all(c["pass"] for c in checks),
        "seconds": round(time.time() - t0, 1),
    }
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"row03: {report['passed']}/{report['total']} pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
