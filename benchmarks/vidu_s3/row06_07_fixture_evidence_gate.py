# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 rows 06 + 07 gate: real-weight fixtures, capacity table and trajectory evidence.

usage: python benchmarks/vidu_s3/row06_07_fixture_evidence_gate.py --checkpoint <Vidu-S3 snapshot>
       --out row06_07.json [--pins <dir outside the repo>] [--fixtures avatar-mini-2L,...]

Row 06: the capacity table (derived bytes == export-manifest bytes, per-rank TP
footprint) and, for each fixture of ``fixtures.FIXTURES`` (Avatar Pro 2-block =
dense block 0 + MoE block 1, Pro 4-block, Mini 2- and 4-block), a build through the
TP4-unshard loader behind the row-03 fingerprint, loaded twice with identical pins
(plus one verify-on-load).  Pins are weight-derived and are written only under
``--pins`` (never into the repository); the report holds verdicts and sizes only.

Row 07: on every fixture a streaming rollout and a grad-enabled replay window are
run (golden arm) and turned into evidence documents; both validate against the
frozen schema, the replay equals the rollout (no first drift, noise ledger
equal), and a tampered digest is located to its (chunk, step, layer, stream, name).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402

from rl_engine.models.vidu_s3 import capacity as cap  # noqa: E402
from rl_engine.models.vidu_s3 import fingerprint as fp  # noqa: E402
from rl_engine.models.vidu_s3 import fixtures as fx  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.validation.models import vidu_s3_evidence as ev  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pins", default=None, help="directory (outside the repo) for pin files")
    ap.add_argument("--fixtures", default=",".join(fx.FIXTURES))
    ap.add_argument("--chunks", type=int, default=7)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"
    t0 = time.time()
    checks: list[dict] = []
    runs: list[dict] = []

    def add(label: str, ok: bool, **info) -> None:
        checks.append({"name": label, "pass": bool(ok), **info})
        print(f"[{'OK ' if ok else 'BAD'}] {label} {info}", flush=True)

    # ---- capacity (row 06)
    add(
        "capacity.derived_equals_manifest",
        cap.check_capacity() == [],
        violations=cap.check_capacity(),
    )
    table = cap.capacity_table()
    by = {r["name"]: r for r in table}
    add("capacity.pro_bf16_266gb", 265 < by["avatar-pro"]["gb"] < 267, gb=by["avatar-pro"]["gb"])
    add("capacity.mini_38gb", 38 < by["avatar-mini"]["gb"] < 39, gb=by["avatar-mini"]["gb"])
    for name, rep in fp.check_all(a.checkpoint, tuple(fp.BACKBONES)).items():
        add(f"fingerprint.{name}", rep.ok, shards=f"{rep.shards_checked}/{rep.shards_total}")

    pins = pathlib.Path(a.pins) if a.pins else None
    with S.deterministic_algorithms():
        for name in a.fixtures.split(","):
            spec = fx.FIXTURES[name]
            t1 = time.time()
            blocks, globals_ = fx.load_tensors(a.checkpoint, spec)
            pin1 = fx.compute_pin(spec, blocks, globals_)
            del blocks, globals_
            fixture, pin2 = fx.build_fixture(a.checkpoint, name, pin=pin1, device=dev)
            add(
                f"{name}.pin_reproduces",
                fx.verify_pin(pin1, pin2) == [],
                tensors=len(pin1["tensors"]),
            )
            if pins is not None:
                fx.write_pin(pin1, pins / f"{name}.pin.json")
            moe_blocks = [i for i in spec.layer_ids if spec.cfg.is_moe_layer(i)]
            add(
                f"{name}.structure",
                fixture.layer_ids == spec.layer_ids
                and (name.startswith("avatar-pro") == bool(moe_blocks))
                and (0 not in moe_blocks),
                moe_blocks=moe_blocks,
                fixture_gb=round(cap.fixture_bytes(spec.variant, spec.layer_ids) / cap.GB, 2),
            )
            load_s = time.time() - t1

            # ---- evidence (row 07): rollout + replay window on the real-weight fixture
            cfg = fixture.cfg
            inputs = S.random_inputs(
                cfg, chunks=a.chunks, grid=(2, 3), seed=11, prompt_changes=(4,), device=dev
            )
            ro = S.rollout(fixture, inputs, keep=True)
            window = (3, 5)
            rp = S.replay(fixture.trainable(), inputs, ro.trace, window, keep=True)
            report = S.parity_report(ro.ledger, rp.ledger, window)
            doc = ev.evidence_document(
                ro.ledger,
                variant=spec.variant,
                kv_window=ev.kv_window_identity(ro.cache),
                report=report,
                meta={"fixture": name, "window_a": window[0], "window_b": window[1]},
            )
            ev.validate_evidence(json.loads(json.dumps(doc)))
            add(
                f"{name}.replay_equals_rollout",
                report["pass"],
                compared=report["compared_entries"],
                noise_draws=report["noise_draws"],
            )
            cand = ev.evidence_document(rp.ledger, variant=spec.variant)
            keys = S.window_keys(ro.ledger, window)
            ref_doc = doc | {"noise": [n for n in doc["noise"] if n["key"]["chunk"] <= window[1]]}
            cmp_ok = ev.compare_documents(ref_doc, cand, keys=keys)["pass"]
            add(f"{name}.documents_compare_equal", cmp_ok)
            bad = copy.deepcopy(cand)
            victim = next(
                r
                for r in bad["entries"]
                if r["key"]["name"] == "velocity" and r["key"]["chunk"] == 4
            )
            victim["digest"] = "0" * 64
            rep_bad = ev.compare_documents(ref_doc, bad, keys=keys)
            fd = rep_bad["first_drift"] or {}
            add(
                f"{name}.tampered_digest_located",
                not rep_bad["pass"]
                and (fd.get("chunk"), fd.get("stream"), fd.get("name")) == (4, "video", "velocity"),
                located=(
                    f"chunk={fd.get('chunk')} step={fd.get('step')} "
                    f"{fd.get('stream')}.{fd.get('name')}"
                ),
            )
            runs.append(
                {
                    "fixture": name,
                    "load_seconds": round(load_s, 1),
                    "entries": len(doc["entries"]),
                    "noise_draws": len(doc["noise"]),
                    "evicted": doc["kv_window"]["evicted_chunks"],
                    "kept": doc["kv_window"]["kept_chunks"],
                }
            )
            del fixture, ro, rp
            torch.cuda.empty_cache()

    result = {
        "gate": "vidu_s3.capacity_fixture_evidence (RFC #1015 rows 06+07)",
        "schema": ev.SCHEMA_VERSION,
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "capacity": table,
        "encoders": cap.encoder_table(),
        "runs": runs,
        "checks": checks,
        "passed": sum(c["pass"] for c in checks),
        "total": len(checks),
        "pass": all(c["pass"] for c in checks),
        "seconds": round(time.time() - t0, 1),
    }
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"row06_07: {result['passed']}/{result['total']} pass={result['pass']}")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
