# SPDX-License-Identifier: Apache-2.0
"""Replay indexer IO recorded inside the vLLM engine through the actor indexer.

``run_engine.py --record DIR --max-num-seqs 1`` saves, per indexer call, the
projection outputs vLLM fed the indexer (``wk``, ``wq_b`` and ``weights_proj``)
and the Top-K / candidate blocks it published. The actor functions rebuild keys,
queries, scores and selections from those projections; every published row must
match byte for byte, order and -1 padding included. The projections themselves
(GEMM parity) are not covered here.
"""

import argparse
import json
import re
from pathlib import Path

import torch

from rl_engine.backends.rocm.attention import v41_index_mxfp4 as mx
from rl_engine.backends.rocm.attention.v41_topk import candidate_mask
from rl_engine.models.deepseek_v41.attention import (
    frequencies,
    index_keys,
    index_queries,
    index_select,
)
from rl_engine.models.deepseek_v41.checkpoint import LayerCheckpoint
from rl_engine.models.deepseek_v41.config import DeepSeekV41Config


def layer_of(prefix):
    return int(re.search(r"layers\.(\d+)\.", prefix).group(1))


def padded(x, width):
    out = torch.full((x.shape[0], width), -1, dtype=torch.int32, device=x.device)
    out[:, : x.shape[1]] = x
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = DeepSeekV41Config.from_json(args.model / "config.json")
    t = config.text
    checkpoint = LayerCheckpoint(args.model)
    gains, keys, pending = {}, {}, {}
    produced = None
    stats = {}
    for path in sorted(args.record.glob("*.pt")):
        r = torch.load(path, weights_only=False)
        if r["kind"] == "keys":
            cache, ratio = r["cache"], r["ratio"]
            layer = layer_of(cache)
            if layer not in gains:
                name = f"layers.{layer}.attn.indexer.k_norm.weight"
                gains[layer] = checkpoint.tensor(name, device="cuda")
            starts = r["starts"].cuda()
            packed = index_keys(config, ratio, r["k_pre"].cuda()[None], gains[layer], starts)[0]
            j = starts // ratio
            need = int(j.max()) + 1
            rows = keys.get(cache)
            if rows is None or rows.shape[0] < need:
                grown = torch.zeros(max(need, 2 * (0 if rows is None else rows.shape[0])), 68)
                grown = grown.to(device="cuda", dtype=torch.uint8)
                if rows is not None:
                    grown[: rows.shape[0]] = rows
                keys[cache] = rows = grown
            rows[j] = packed
        elif r["kind"] == "queries":
            if r["indexer"] in pending:
                raise RuntimeError(f"{path.name}: previous {r['indexer']} queries had no selection")
            pending[r["indexer"]] = r
        else:
            q = pending.pop(r["indexer"])
            layer = layer_of(q["indexer"])
            plan = config.layer_plan(layer)
            ratio = q["ratio"]
            pos = q["positions"].cuda()
            freqs = frequencies(config, ratio, pos, 1)
            iq, w = index_queries(
                config, q["q_pre"].cuda()[None], q["weights_pre"].cuda()[None], freqs
            )
            lengths = ((pos + 1) // ratio)[:, None]
            count = int(lengths.max())
            score = mx.index_logits(iq[0], keys[q["cache"]][:count], w[0])
            produce = layer == t["candidate_source_layer_id"]
            candidates = None
            if not produce and plan.candidate_source_layer_id is not None:
                candidates = candidate_mask(produced, count, t["candidate_block_size"])
            picked, ids, _ = index_select(
                config, score, lengths, produce=produce, candidates=candidates
            )
            got = r["topk"].cuda()
            s = stats.setdefault(
                layer,
                {
                    "calls": 0,
                    "rows": 0,
                    "rows_scored_beyond_topk": 0,
                    "mismatched_rows": 0,
                    "candidate_rows": 0,
                    "candidate_mismatched_rows": 0,
                },
            )
            s["calls"] += 1
            s["rows"] += got.shape[0]
            s["rows_scored_beyond_topk"] += int((lengths[:, 0] > t["index_topk"]).sum())
            s["mismatched_rows"] += int((padded(picked, got.shape[1]) != got).any(1).sum())
            if produce:
                produced = ids
                rec = r["candidates"].cuda()
                s["candidate_rows"] += rec.shape[0]
                s["candidate_mismatched_rows"] += int(
                    (padded(ids, rec.shape[1]) != rec).any(1).sum()
                )
    if pending:
        raise RuntimeError(f"queries without a selection: {sorted(pending)}")
    total = sum(s["mismatched_rows"] + s["candidate_mismatched_rows"] for s in stats.values())
    summary = {
        "scope": "rollout indexer selection replayed through the actor indexer from the "
        "recorded wk / wq_b / weights_proj outputs",
        "status": "PASS" if stats and total == 0 else "FAIL",
        "layers": {str(k): v for k, v in sorted(stats.items())},
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
