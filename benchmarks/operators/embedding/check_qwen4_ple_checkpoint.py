# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check pinned QW4-11 weight ranges with the QW4-10 producer overlay."""

import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import torch

from rl_engine.kernels.ops.pytorch.engram.qwen4_ple import (
    PLECheckpointTable,
    PLEWeights,
    ple_forward,
)
from scripts.inspect_qwen4_ple_checkpoint import inspect


def sampled_table(ids, rows, span, height, count, total):
    """Use overlapping views, with distinct storage for every sampled address only."""
    if len(set(ids)) != len(ids) or len(ids) != len(rows) or min(ids) < 0 or max(ids) >= total:
        raise ValueError("invalid sample IDs")
    for step in range(1, 1025):
        slots = [i // span * step + i % span for i in ids]
        if len(set(slots)) == len(ids):
            break
    else:
        raise ValueError("cannot separate sampled addresses")
    buf = rows.new_full((height + step * (count - 1), rows.shape[1]), float("nan"))
    buf[slots] = rows
    return PLECheckpointTable(
        tuple(buf[i * step : i * step + height] for i in range(count)), span, total
    )


def check(report, names, fetch, device):
    from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash

    span, total = report["rows_per_shard"], report["logical_rows"]
    if (span, total, report["shard_count"], report["head_dim"], report["head_count"]) != (
        1250028,
        160003086,
        128,
        128,
        16,
    ):
        raise ValueError("unexpected Qwen4 shard geometry")
    layout = PleHashLayout.from_config(
        vocab_size=248320, eos_token_id=248044, ngram_vocab_size_base=10000000, ple_layer_index=0
    )
    for key, tensor in (
        ("head_offsets", layout.offsets),
        ("head_vocab_sizes", layout.primes),
        ("multipliers", layout.multipliers),
    ):
        if report[key] != tensor.tolist():
            raise ValueError(f"producer mismatch: {key}")
    hashed = ple_ngram_hash(
        torch.tensor([5, 7]), torch.tensor([0, 2]), torch.tensor([[248044, 248044]]), layout
    )
    ids = sorted(
        {
            0,
            total - 1,
            *report["head_offsets"],
            *hashed.flatten().tolist(),
            *(i * span + j for i in (1, 63, 64, 127) for j in (-1, 0)),
        }
    )
    specs = {
        "key_proj": [8192, 2048],
        "value_proj": [2048, 2048],
        "norm_key": [8192],
        "norm_query": [8192],
        "norm_conv": [8192],
        "conv1d": [8192, 1, 4],
    }

    def weight(name):
        key = report["layer_prefix"] + name + ".weight"
        shape = specs[name]
        if report["non_table_tensors"][key] != {"shape": shape, "dtype": "BF16"}:
            raise ValueError(f"invalid tensor: {key}")
        n = math.prod(shape) * 2
        chunk = 4194304
        data = bytearray().join(fetch(key, i, min(chunk, n - i)) for i in range(0, n, chunk))
        return torch.frombuffer(data, dtype=torch.bfloat16).reshape(shape)

    def row(i):
        return fetch(names[i // span], i % span * 256, 256)

    with ThreadPoolExecutor(4) as pool:
        rows = torch.frombuffer(bytearray().join(pool.map(row, ids)), dtype=torch.bfloat16).reshape(
            len(ids), 128
        )
        weights = dict(zip(specs, pool.map(weight, specs), strict=True))
    if not all(torch.isfinite(t).all() for t in [rows, *weights.values()]):
        raise ValueError("nonfinite checkpoint sample")

    def digest(t):
        return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def match(a, b):
        if (
            a.shape != b.shape
            or a.dtype != b.dtype
            or not torch.isfinite(a).all()
            or digest(a) != digest(b)
        ):
            raise AssertionError("placement mismatch or nonfinite output")

    forward = ple_forward
    if device == "cuda":
        from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_forward_cuda

        forward = ple_forward_cuda
    params = PLEWeights(
        table=rows.to(device),
        key=weights["key_proj"].to(device),
        value=weights["value_proj"].to(device),
        norm_key=weights["norm_key"].reshape(4, 2048).to(device),
        norm_query=weights["norm_query"].reshape(4, 2048).to(device),
        norm_conv=weights["norm_conv"].reshape(4, 2048).to(device),
        conv=weights["conv1d"].reshape(4, 2048, 4).to(device),
    )
    x = torch.randn(2, 4, 2048, generator=torch.Generator().manual_seed(92311)).to(
        device, torch.bfloat16
    )
    local = torch.searchsorted(torch.tensor(ids), hashed)
    expected = forward(x, local.to(device), params, (2,))
    for height in sorted(
        set(report["checkpoint_rows_per_shard"] + [report["runtime_padded_rows_per_shard"]])
    ):
        table = sampled_table(ids, rows, span, height, 128, total)
        match(table.lookup(torch.tensor(ids)[:, None], device=torch.device("cpu")), rows)
        try:
            table.lookup(torch.tensor([[total]]), device=torch.device("cpu"))
        except ValueError:
            pass
        else:
            raise AssertionError("global padding was accepted")
        actual = forward(x, hashed.to(device), replace(params, table=table), (2,))
        for a, b in zip(actual, expected, strict=True):
            match(a, b)
    report["sample"] = {
        "ids": ids,
        "device": device,
        "sha256": {k: digest(v) for k, v in weights.items()},
        "rows_sha256": digest(rows),
        "output_sha256": digest(expected[0]),
        "history_sha256": digest(expected[1]),
    }
    report["evidence"] = (
        "Sampled rows and six full tensors. Synthetic hidden state, local placements only."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(inspect(args.revision, sample=lambda *a: check(*a, args.device)), indent=2))
