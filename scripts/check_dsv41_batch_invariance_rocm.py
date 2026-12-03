# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check that the ROCm DSv4.1 model is batch-invariant, and locate the first op that is not.

Runs the toy model (``rl_engine.models.deepseek_v41.toy_rocm``) on a batch of requests and on
each request alone, with ``collect_trace=True``, and compares every trace point of request
``r`` bitwise. Prints one line per trace point up to the first ``--show`` differences, then a
verdict. Exit status 0 when every compared trace point and the logits are byte-equal.

Rollout, actor and training see the same request in different batches, so the M4 gates
(layerwise rollout / actor / train equality, zero log-prob mismatch) need this to pass.
See ``docs/operators/dsv41-rocm-batch-invariance.md``.

Usage (ROCm, or an NVIDIA GPU through the CUDA development path):
    python scripts/check_dsv41_batch_invariance_rocm.py [--checkpoint DIR] [--batch 2]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/dsv41_toy_rocm")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=8, help="stop after this many differences")
    args = parser.parse_args()

    import torch

    from rl_engine.models.deepseek_v41.model import DeepSeekV41TextModel
    from rl_engine.models.deepseek_v41.toy_rocm import random_checkpoint

    directory = Path(args.checkpoint)
    if not (directory / "config.json").exists():
        random_checkpoint(directory, seed=args.seed)
    model = DeepSeekV41TextModel.from_checkpoint(
        directory,
        layer_ids=tuple(range(7)),
        device="cuda",
        max_seq_len=args.tokens + 8,
        max_batch_size=args.batch,
    )
    vocab = model.config.text["vocab_size"]
    g = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(3, vocab, (args.batch, args.tokens), generator=g).cuda()
    batched = model(ids, start_pos=0, collect_trace=True)
    full = {k: v for k, v in batched.trace.items() if not k.startswith("state.")}
    full_logits = batched.logits

    differences = 0
    for r in range(args.batch):
        alone = model(ids[r : r + 1], start_pos=0, collect_trace=True)
        for name, value in full.items():
            if name not in alone.trace or value.shape[0] != args.batch:
                continue
            a, b = value[r : r + 1], alone.trace[name]
            if a.shape != b.shape:
                print(f"SHAPE request {r} {name}: {tuple(a.shape)} vs {tuple(b.shape)}")
                differences += 1
                continue
            if torch.equal(a, b):
                continue
            if a.is_floating_point():
                delta = f"max |diff| {(a.float() - b.float()).abs().max().item():.3g}"
            else:
                delta = f"{int((a != b).sum())} entries differ"
            print(f"DIFF request {r} {name} {tuple(value.shape)}: {delta}")
            differences += 1
            if differences >= args.show:
                break
        if not torch.equal(full_logits[r : r + 1], alone.logits):
            print(f"DIFF request {r} logits")
            differences += 1
        if differences >= args.show:
            break
    print("BATCH_INVARIANT" if differences == 0 else f"NOT_BATCH_INVARIANT ({differences}+)")
    return 0 if differences == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
