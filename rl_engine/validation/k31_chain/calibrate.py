# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Layer-by-layer routed-expert calibration and fetch for the item-27 chain.

For every MoE layer ``L`` (in order): run the chain restricted to the experts already chosen for
earlier layers up to the router input of layer ``L``, route the fixture tokens with the REAL gate
(all 896 experts, top-16), keep the ``EXPERT_SUBSET_SIZE`` most-hit experts, fetch their MXFP4
``weight_packed`` / ``weight_scale`` (w1/w2/w3) with HTTP Range reads and record hit counts and the
subset in the manifest (``expert_calibration`` / ``expert_subsets``).

    python -m rl_engine.validation.k31_chain.calibrate --index INDEX --out CACHE [--layers 4]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from rl_engine.ops.router.k31_router import k31_gate_logits
from rl_engine.validation.k31_chain.chain import K31Chain, build_fixture
from rl_engine.validation.k31_chain.config import (
    DEFAULT_LENGTHS,
    DEFAULT_SEED,
    DIMS,
    EXPERT_SUBSET_SIZE,
)
from rl_engine.validation.k31_chain.fetch_tensors import fetch_group, layer_expert_names, load_index
from rl_engine.validation.k31_chain.weights import ChainWeights


def _update_manifest(path: str, layer: int, calib: dict) -> None:
    mpath = os.path.join(path, "manifest.json")
    manifest = json.load(open(mpath))
    manifest.setdefault("expert_subsets", {})[str(layer)] = calib["subset"]
    manifest.setdefault("expert_calibration", {})[str(layer)] = calib
    json.dump(manifest, open(mpath + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(mpath + ".tmp", mpath)


def calibrate_layer(path, layer, lengths, seed, fetched):
    weights = ChainWeights(path, layers=layer + 1, experts_layers=sorted(fetched))
    chain = K31Chain(weights)
    fx = build_fixture(weights, lengths, seed)
    res = chain.run_train(fx, stop_at=(layer, "router_input"))
    x = res.extra["stopped"]
    lw = weights.layers[layer]
    logits = k31_gate_logits(x, lw["block_sparse_moe.gate.weight"].float().contiguous())
    scores = logits.sigmoid()
    choice = scores + lw["block_sparse_moe.gate.e_score_correction_bias"]
    ids = torch.topk(choice, DIMS.top_k, dim=-1).indices
    counts = torch.bincount(ids.flatten(), minlength=DIMS.experts)
    order = sorted(range(DIMS.experts), key=lambda e: (-int(counts[e]), e))
    subset = sorted(order[:EXPERT_SUBSET_SIZE])
    covered = int(counts[torch.tensor(subset, device=counts.device)].sum())
    total_slots = int(counts.sum())
    return {
        "subset": subset,
        "fixture_lengths": list(lengths),
        "fixture_seed": seed,
        "router_tokens": int(x.shape[0]),
        "distinct_experts_hit": int((counts > 0).sum()),
        "hit_counts_top64": {str(e): int(counts[e]) for e in order[:64]},
        "subset_slot_coverage": covered / total_slots,
        "subset_min_hits": int(min(counts[e] for e in subset)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--base", default="https://hf-mirror.com")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--only-calibrate", action="store_true")
    a = ap.parse_args()
    index = load_index(a.index)
    manifest = json.load(open(os.path.join(a.out, "manifest.json")))
    fetched = sorted(int(k) for k in manifest.get("expert_subsets", {}))
    for layer in range(DIMS.first_dense, a.layers):
        if layer in fetched:
            print(f"layer {layer}: subset already recorded, skipping")
            continue
        t0 = time.time()
        calib = calibrate_layer(a.out, layer, DEFAULT_LENGTHS, DEFAULT_SEED, fetched)
        print(f"layer {layer}: calibrated in {time.time() - t0:.1f}s ->", json.dumps(calib)[:400])
        if a.only_calibrate:
            continue
        names = layer_expert_names(index, layer, calib["subset"])
        dl = fetch_group(a.out, f"layer{layer}_experts", names, index, a.base, a.workers)
        calib["download"] = dl
        _update_manifest(a.out, layer, calib)
        fetched.append(layer)
        print(f"layer {layer}: fetched {dl}")


if __name__ == "__main__":
    main()
