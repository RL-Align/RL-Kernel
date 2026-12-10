#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-43..53 ablation probes on the real strict Inkling 2 Mini model (one GPU).

Runs every probe of ``rl_engine.validation.ablation.inkling2.model_probes``
as a mutation of ``StrictInkling2Model`` loaded from the BF16 checkpoint, and
writes one row per probe: first drifting logical visit (``overlay``
boundaries), selected-logprob bit mismatches and magnitude.

Inputs: the checkpoint directory and a JSON file with ``samples[*].tokens``
(token IDs of recorded rollouts). Probes run on two packed documents so the
short-conv boundary and the 1024-token window are exercised.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import torch

from rl_engine.models.inkling2.strict import StrictInkling2Model, load_hf_weights, random_weights
from rl_engine.validation.ablation.inkling2.model_probes import (
    ProbeInput,
    probe_catalog,
    run_cached,
    run_cached_probe,
    run_full,
    run_full_probe,
    run_gradient_order_probe,
    run_ownership_probe,
    run_recompute_check,
)
from rl_engine.validation.ablation.inkling2.overlay import PROBES


def _docs(path: str, lengths: list[int]) -> list[torch.Tensor]:
    samples = json.load(open(path))["samples"]
    tokens = sorted((s["tokens"] for s in samples), key=len, reverse=True)
    docs = []
    for i, n in enumerate(lengths):
        doc = tokens[i % len(tokens)]
        if n > len(doc):
            raise SystemExit(f"sample {i} has {len(doc)} tokens, need {n}")
        docs.append(torch.tensor(doc[:n], dtype=torch.long))
    return docs


def _tiny_model():
    from rl_engine.models.inkling2.strict import StrictInkling2Config

    cfg = StrictInkling2Config(
        hidden=256,
        vocab_size=512,
        valid_vocab=500,
        n_heads=4,
        n_kv_heads=2,
        head_dim=128,  # real head geometry: the ARITH v2 / v3 Triton kernels pin it
        d_rel=16,
        rel_extent=1024,
        sliding_window=40,
        num_experts=16,
        moe_hidden=128,
        gate_rank=64,
    )
    return StrictInkling2Model(random_weights(cfg, device="cuda", seed=3))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", help="BF16 HF checkpoint dir (omit with --tiny)")
    p.add_argument("--samples", help="JSON with samples[*].tokens")
    p.add_argument("--tiny", action="store_true", help="tiny random-weight model (dry run)")
    p.add_argument("--out", required=True)
    p.add_argument("--full-docs", default="1125,648", help="packed document lengths")
    p.add_argument("--grad-docs", default="192,128")
    p.add_argument("--cached-doc", type=int, default=320)
    p.add_argument("--prefill", type=int, default=288)
    p.add_argument("--only", default="", help="comma-separated probe id substrings")
    p.add_argument("--skip-recompute", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.listdir(a.out):
        raise SystemExit(f"refusing to write into nonempty {a.out}")

    t0 = time.time()
    if a.tiny:
        model = _tiny_model()
        g = torch.Generator().manual_seed(0)
        full = [torch.randint(0, 500, (n,), generator=g) for n in (90, 60)]
        grad = [torch.randint(0, 500, (n,), generator=g) for n in (40, 30)]
        cached = torch.randint(0, 500, (60,), generator=g)
        prefill = 48
    else:
        model = StrictInkling2Model(load_hf_weights(a.checkpoint, device="cuda"))
        full = _docs(a.samples, [int(x) for x in a.full_docs.split(",")])
        grad = _docs(a.samples, [int(x) for x in a.grad_docs.split(",")])
        cached = _docs(a.samples, [a.cached_doc])[0]
        prefill = a.prefill
    load_s = time.time() - t0
    device = model.device
    data = ProbeInput.pack(full, device)
    grad_data = ProbeInput.pack(grad, device)

    rows: list[dict] = []
    log = open(os.path.join(a.out, "run.log"), "a")

    def note(msg: str) -> None:
        line = f"[{time.time() - t0:8.1f}s] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    note(f"loaded model in {load_s:.1f}s; full tokens {data.tokens.numel()}")
    t = time.time()
    reference = run_full(model, data)
    ref_full_s = time.time() - t
    assert reference[0].evidence["logical_visits"] == 48 and reference[0].evidence["mutated"]
    # The recorder only observes: the unmutated strict forward (fallback_free
    # evidence) must give the same bits as the recorded reference.
    with torch.no_grad():
        plain = model.forward_full(data.tokens, data.positions, targets=data.targets)
    assert plain.evidence["fallback_free"] and plain.evidence["logical_visits"] == 48
    rerun_equal = bool(
        torch.equal(reference[0].logprob.view(torch.int32), plain.logprob.view(torch.int32))
    )
    del plain
    note(f"reference forward {ref_full_s:.1f}s; unmutated rerun bitwise {rerun_equal}")
    t = time.time()
    cached_ref = run_cached(model, cached, prefill)
    cached_ref_s = time.time() - t
    full_cached_doc = run_full(model, ProbeInput.pack([cached], device))[0].logprob
    cached_vs_full = int(
        (cached_ref[0].view(torch.int32) != full_cached_doc.view(torch.int32)).sum()
    )
    note(f"cached reference {cached_ref_s:.1f}s; cached vs full mismatches {cached_vs_full}")

    only = [s for s in a.only.split(",") if s]
    for probe in probe_catalog(model):
        if only and not any(s in probe.probe_id for s in only):
            continue
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        if probe.mode == "full":
            row = run_full_probe(model, probe, data, reference)
        elif probe.mode == "cached":
            row = run_cached_probe(model, probe, cached.to(device), prefill, cached_ref[:2])
        elif probe.mode == "grad":
            row = run_gradient_order_probe(model, probe, grad_data)
        else:
            row = run_ownership_probe(model, probe)
        row["seconds"] = round(time.time() - t, 2)
        row["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        rows.append(row)
        b = row.get("boundaries", {})
        lp = row.get("logprob", {})
        note(
            f"{row['id']}: {row['status']} first_drift={b.get('first_drift')} "
            f"lp_mismatch={lp.get('mismatches')} max_abs={lp.get('max_abs')} ({row['seconds']}s)"
        )

    recompute = None
    if not a.skip_recompute and not only:
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        recompute = run_recompute_check(model, grad_data)
        recompute["seconds"] = round(time.time() - t, 2)
        recompute["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        brief = {k: v for k, v in recompute.items() if k != "recompute_order"}
        note(f"recompute check: {json.dumps(brief)}")

    covered = {(r["task"], r["row"], r["probe"]) for r in rows}
    report = {
        "schema": "inkling2-ablation-model-probes/v1",
        "model": "tiny-random" if a.tiny else "Inkling-2-Mini-bf16",
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "kernel_id": model.kernel_id,
        "full_tokens": int(data.tokens.numel()),
        "full_documents": [len(d) for d in full],
        "grad_documents": [len(d) for d in grad],
        "cached_doc": int(cached.numel()),
        "prefill": prefill,
        "reference_forward_seconds": round(ref_full_s, 2),
        "reference_rerun_bitwise": rerun_equal,
        "cached_reference_seconds": round(cached_ref_s, 2),
        "cached_vs_full_mismatches": cached_vs_full,
        "overlay_probes_covered": sorted(
            f"{pr.task}/{pr.row}/{pr.name}"
            for pr in PROBES
            if (pr.task, pr.row, pr.name) in covered
        ),
        "overlay_probes_missing": sorted(
            f"{pr.task}/{pr.row}/{pr.name}"
            for pr in PROBES
            if (pr.task, pr.row, pr.name) not in covered
        ),
        "rows": rows,
        "recompute": recompute,
        "peak_gib_total": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "seconds_total": round(time.time() - t0, 1),
    }
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    note(f"wrote {os.path.join(a.out, 'report.json')}")


if __name__ == "__main__":
    main()
