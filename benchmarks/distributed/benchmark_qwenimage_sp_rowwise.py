# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Cost of the gathered parameter gradients of one Qwen-Image block under SP.

torchrun --standalone --nproc-per-node=4 -m benchmarks.distributed.benchmark_qwenimage_sp_rowwise
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from unittest.mock import patch

import torch
import torch.distributed as dist

from rl_engine.distributed.algorithms.sequence_parallel import SequenceParallelLayout, SequenceShard
from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession
from rl_engine.validation.fixtures.qwenimage_sp import (
    image_positions,
    make_image_block,
    run_image_block,
)


def _now():
    torch.cuda.synchronize()
    return time.perf_counter()


def _slowest(value):
    tensor = torch.tensor(value, device="cuda", dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.item()


def _backward_ms(run, repeats):
    """Mean backward time of the slowest rank; the forward is not timed."""
    elapsed = []
    backward = torch.autograd.backward

    def timed(*args, **kwargs):
        start = _now()
        backward(*args, **kwargs)
        elapsed.append((_now() - start) * 1000)

    with patch.object(torch.autograd, "backward", timed):
        for _ in range(repeats + 1):
            dist.barrier()
            run()
    return _slowest(sum(elapsed[1:]) / repeats)


def _gather_cost(run, repeats):
    """Calls, whole-sequence bytes and synchronized time per parameter or operator."""
    cost = defaultdict(lambda: [0, 0, 0.0])
    label = [None]
    gather = SequenceShard.gather

    def timed(shard, *values):
        name = label[0] or ("modulation" if len(values) == 2 else "gate_residual")
        label[0] = None
        start = _now()
        result = gather(shard, *values)
        entry = cost[name]
        entry[0] += 1
        entry[1] += sum(value.numel() * value.element_size() for value in result)
        entry[2] += (_now() - start) * 1000
        return result

    def labelled(method):
        def call(session, parameter_id, *args):
            label[0] = parameter_id
            return method(session, parameter_id, *args)

        return call

    session = CanonicalBackwardSession
    with (
        patch.object(SequenceShard, "gather", timed),
        patch.object(session, "submit_linear", labelled(session.submit_linear)),
        patch.object(session, "submit_rows", labelled(session.submit_rows)),
    ):
        run()
        cost.clear()
        for _ in range(repeats):
            run()
    return {
        name: {
            "calls": calls // repeats,
            "mib": size / repeats / 2**20,
            "ms": _slowest(ms / repeats),
        }
        for name, (calls, size, ms) in sorted(cost.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096, choices=(4096, 6032, 6889))
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        layout = SequenceParallelLayout.from_group(args.tokens)
        own = slice(layout.start, layout.start + layout.local_length)
        case = make_image_block(args.tokens, "cuda")
        local = case | {name: case[name][:, own] for name in ("image", "grad")}
        positions = image_positions(args.tokens)
        shard = SequenceShard(layout)

        def run():
            run_image_block(local, positions[own], shard)

        report = {
            "device": torch.cuda.get_device_name(),
            "sp": layout.world_size,
            "tokens": args.tokens,
            "backward_one_gpu_ms": _backward_ms(
                lambda: run_image_block(case, positions), args.repeats
            ),
            "backward_sp_ms": _backward_ms(run, args.repeats),
            "gather": _gather_cost(run, args.repeats) if layout.world_size > 1 else {},
        }
        if dist.get_rank() == 0:
            print(json.dumps(report, indent=1))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
