# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Time and bytes of the Ulysses exchange against an all-gather of image Q/K/V.

The attention is replaced by ``q + k + v``, so the times show data movement only.
The all-gather moves no result back: each rank would compute its own rows itself.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist

from rl_engine.distributed.algorithms.sequence_parallel import (
    SequenceParallelLayout,
    gather_sequence,
)
from rl_engine.distributed.algorithms.ulysses import ulysses_joint_attention

HEADS, HEAD_DIM = 24, 128


def _measure(function, device, warmup, iterations):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize(device)
    dist.barrier()
    start = time.perf_counter()
    for _ in range(iterations):
        function()
    torch.cuda.synchronize(device)
    elapsed = torch.tensor((time.perf_counter() - start) * 1000 / iterations, device=device)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)  # the slowest rank
    return elapsed.item()


def _received_bytes(layout, batch, text_length):
    """Forward bytes that rank 0, which has the longest shard, receives from its peers."""
    token = batch * HEADS * HEAD_DIM * 2  # BF16
    peers = layout.world_size - 1
    remote = layout.sequence_length - layout.local_length
    heads_in = 3 * remote * token // layout.world_size
    rows_back = layout.local_length * token * peers // layout.world_size
    text_back = text_length * token * peers // layout.world_size
    return {
        "ulysses": heads_in + rows_back + text_back,
        "all_gather": 3 * peers * layout.shard_length * token,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--text-length", type=int, default=256)
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[4096, 6032, 6889])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        results = []
        for length in args.seq_lengths:
            layout = SequenceParallelLayout.from_group(length)

            def draw(rows):
                shape = (args.batch, rows, HEADS, HEAD_DIM)
                value = torch.randn(shape, device=device, dtype=torch.bfloat16)
                return value.requires_grad_(True)

            image = tuple(draw(layout.local_length) for _ in range(3))
            text = tuple(draw(args.text_length) for _ in range(3))
            padded = torch.empty(
                (3, layout.shard_length, args.batch, HEADS, HEAD_DIM),
                device=device,
                dtype=torch.bfloat16,
            )
            received = padded.new_empty((layout.world_size, *padded.shape))

            def ulysses():
                return ulysses_joint_attention(
                    image, text, None, lambda q, k, v, mask: q + k + v, layout
                )

            def all_gather():
                return gather_sequence(torch.stack(image), layout, dim=2)

            def raw_all_gather():
                padded[:, : layout.local_length].copy_(torch.stack(image).movedim(2, 1))
                dist.all_gather_into_tensor(received.flatten(0, 1), padded)
                return received.transpose(0, 1).flatten(1, 2)[:, :length].movedim(1, 2).contiguous()

            def backward(function):
                output = function()
                output = output if isinstance(output, tuple) else (output,)
                torch.autograd.grad(output, image, [torch.ones_like(t) for t in output])

            row = {
                "sequence_length": length,
                **_received_bytes(layout, args.batch, args.text_length),
            }
            with torch.no_grad():
                assert torch.equal(raw_all_gather(), all_gather())
                for name, function in (
                    ("ulysses_ms", ulysses),
                    ("gather_sequence_ms", all_gather),
                    ("raw_all_gather_ms", raw_all_gather),
                ):
                    row[name] = _measure(function, device, args.warmup, args.iterations)
            for name, function in (
                ("ulysses_forward_backward_ms", ulysses),
                ("gather_sequence_forward_backward_ms", all_gather),
            ):
                row[name] = _measure(
                    lambda function=function: backward(function),
                    device,
                    args.warmup,
                    args.iterations,
                )
            results.append(row)
        if dist.get_rank() == 0:
            report = {
                "device": torch.cuda.get_device_name(device),
                "torch": torch.__version__,
                "world_size": dist.get_world_size(),
                "batch": args.batch,
                "text_length": args.text_length,
                "dtype": "bf16",
                "iterations": args.iterations,
                "results": results,
            }
            print(json.dumps(report, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
