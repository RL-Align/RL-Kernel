# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 04 gate: operator provenance trace of strict Vidu S3 rollouts.

usage: python benchmarks/vidu_s3/row04_operator_trace_gate.py --out row04.json [--quick]

For Avatar-Pro (strict FA4 joint attention + strict MoE), Avatar-Mini and Editing-Mini
(strict FA4 joint attention) on tiny fixtures:

* tracing changes no byte: the traced rollout's ledger equals the untraced one;
* the trace validates against the frozen schema and covers every chunk, step and layer;
* every attention record is ``strict`` with backend ``fa4`` and passes the strict profile;
  every MoE record names its selected experts (replayed with the golden router);
* the same run twice gives the same trace digest;
* a golden-only run is labelled ``golden`` / ``eager`` throughout, and a Sage backend is
  refused by the strict profile.

Reports hold operator ids, shapes and counts only (no tensors, no weights).
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import traceback  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args  # noqa: E402
from benchmarks.vidu_s3.cuda_graph_gate import pro_config, strict_kernels  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402
from rl_engine.reference.vidu_s3.block import GOLDEN, Kernels  # noqa: E402
from rl_engine.validation.models import vidu_s3_operator_trace as T  # noqa: E402
from rl_engine.validation.models.vidu_s3_trajectory import first_drift  # noqa: E402


def build(variant: str, chunks: int, layers: int, device: str) -> tuple[Any, Any, Any]:
    inputs: Any
    cfg = pro_config(layers) if variant == "avatar-pro" else S.tiny_config(variant, layers)
    fx = S.random_fixture(cfg, seed=layers, device=device)
    if variant.startswith("editing"):
        inputs = S.random_editing_inputs(cfg, chunks=chunks, seed=5, device=device)
    else:
        inputs = S.random_inputs(cfg, chunks=chunks, seed=5, device=device)
    return cfg, fx, inputs


def variant_section(gate: Gate, variant: str, chunks: int) -> dict[str, Any]:
    cfg, fx, inputs = build(variant, chunks, 2, "cuda")
    moe = variant == "avatar-pro"
    tag = variant

    def run(trace: T.OperatorTrace | None):
        kernels = strict_kernels(cfg, moe=moe, gate=gate)
        if trace is not None:
            kernels = T.trace_kernels(kernels, trace, top_k=cfg.top_k)
        with S.deterministic_algorithms():
            return S.rollout(fx, inputs, kernels=kernels)

    plain = run(None)
    t1 = T.OperatorTrace(variant, profile="strict")
    traced = run(t1)
    drift = first_drift(plain.ledger, traced.ledger)
    gate.flag(f"{tag}.tracing_changes_no_byte", drift is None, entries=len(plain.ledger.entries))

    doc = t1.to_json()
    try:
        T.validate_trace(doc)
        valid = True
    except T.TraceError as exc:
        valid = False
        gate.note(f"{tag}: {exc}")
    gate.flag(f"{tag}.schema_valid", valid, records=len(t1.records))

    scopes = {(r.chunk, r.step, r.layer) for r in t1.records}
    layers = {layer for _, _, layer in scopes}
    seen = {c for c, _, _ in scopes if c >= 0}
    gate.flag(
        f"{tag}.scope_covers_chunks_and_layers",
        layers == {0, 1} and seen == set(range(inputs.num_chunks)),
        chunks=sorted(seen),
        layers=sorted(layers),
    )

    attn = [r for r in t1.records if r.op in ("joint_attention", "attention")]
    gate.flag(
        f"{tag}.attention_is_strict_fa4",
        bool(attn)
        and {r.op for r in attn} == {"joint_attention"}
        and {r.provenance for r in attn} == {"strict"}
        and {r.attention_backend for r in attn} == {"fa4"},
        calls=len(attn),
    )
    gate.flag(f"{tag}.strict_profile_clean", T.check_profile(t1.records) == [])

    if moe:
        m = [r for r in t1.records if r.op == "moe"]
        ok = bool(m) and all(
            r.experts is not None and r.experts["experts_source"] == "golden_router_replay"
            for r in m
        )
        gate.flag(f"{tag}.moe_names_selected_experts", ok, calls=len(m))
    t2 = T.OperatorTrace(variant, profile="strict")
    run(t2)
    gate.flag(
        f"{tag}.trace_digest_reproducible",
        T.trace_digest(t1) == T.trace_digest(t2),
        digest=T.trace_digest(t1)[:16],
    )
    return {"summary": t1.summary()}


def golden_section(gate: Gate) -> None:
    cfg, fx, inputs = build("avatar-mini", 2, 2, "cuda")
    tr = T.OperatorTrace("avatar-mini")
    S.rollout(fx, inputs, kernels=T.trace_kernels(GOLDEN, tr))
    gate.flag(
        "golden.labelled_golden_eager",
        {r.provenance for r in tr.records} == {"golden"}
        and {r.attention_backend for r in tr.records if r.op == "attention"} == {"eager"},
        calls=len(tr.records),
    )
    sage = T.OperatorTrace("avatar-mini")
    sage_kernels = Kernels(attention=lambda q, k, v: ops.attention(q, k, v))  # stands in for Sage
    kernels = T.trace_kernels(sage_kernels, sage, attention_backend="sage")
    q = torch.zeros(2, 2, 128, dtype=torch.bfloat16, device="cuda")
    kernels.attention(q, q, q)
    gate.flag(
        "golden.strict_profile_refuses_sage",
        any("sage" in m for m in T.check_profile(sage.records, profile="strict"))
        and T.check_profile(sage.records, profile="performance") == [],
    )


def main() -> int:
    a = parse_args(__doc__ or "")
    gate = Gate("vidu_s3_row04_operator_trace")
    results: dict[str, Any] = {}
    chunks = 2 if a.quick else 4
    for variant in ("avatar-mini", "editing-mini", "avatar-pro"):
        try:
            results[variant] = variant_section(gate, variant, chunks)
        except Exception as exc:  # noqa: BLE001
            torch.cuda.synchronize()
            traceback.print_exc()
            gate.flag(f"section.{variant}", False, error=f"{type(exc).__name__}: {exc}"[:300])
    try:
        golden_section(gate)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        gate.flag("section.golden", False, error=f"{type(exc).__name__}: {exc}"[:300])
    report = gate.report()
    report["operators"] = results
    if a.out:
        path = pathlib.Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{gate.name}: gated {report['gated_pass']}/{report['gated']} pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
