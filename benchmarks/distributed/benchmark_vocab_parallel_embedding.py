# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Measure vocabulary-parallel lookup latency and extra allocated memory per rank."""

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from rl_engine.contracts.operators.embedding import EmbeddingShardingSpec, VocabShardBounds
from rl_engine.ops.embedding.vocab_parallel_embedding import _SUPPORTED_WEIGHT_DTYPES
from rl_engine.platforms.device import is_musa_available
from rl_engine.reference.embedding.vocab_parallel_embedding import PyTorchVocabParallelEmbeddingOp
from rl_engine.runtime.registry import kernel_registry

_DTYPES = {str(dtype).removeprefix("torch."): dtype for dtype in _SUPPORTED_WEIGHT_DTYPES}
_DISTRIBUTED_BACKENDS = {"cpu": "gloo", "cuda": "nccl", "musa": "mccl"}


def _workload(op, mode, ids, weight, dy, kwargs):
    if mode == "forward":
        return lambda: op(ids, weight.detach(), **kwargs)
    if mode == "backward":
        output = op(ids, weight, **kwargs)
        return lambda: torch.autograd.grad(output, weight, dy, retain_graph=True)
    return lambda: torch.autograd.grad(op(ids, weight, **kwargs), weight, dy)


def _same_bits(expected: torch.Tensor, actual: torch.Tensor) -> bool:
    """Compare shape, dtype and every byte, including signed zeros and NaN payloads."""
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        return False
    expected_bytes = expected.contiguous().view(torch.uint8)
    actual_bytes = actual.contiguous().view(torch.uint8)
    return torch.equal(expected_bytes, actual_bytes)


def _check_parity(reference, selected, ids, weight, dy, kwargs):
    """Require matching activations and local weight gradients on every TP rank."""
    if type(reference) is type(selected):
        return "same implementation"
    reference_output = reference(ids, weight, **kwargs)
    selected_output = selected(ids, weight, **kwargs)
    (reference_grad_weight,) = torch.autograd.grad(reference_output, weight, dy)
    (selected_grad_weight,) = torch.autograd.grad(selected_output, weight, dy)
    ok = _same_bits(reference_output, selected_output) and _same_bits(
        reference_grad_weight, selected_grad_weight
    )
    passed = torch.tensor(int(ok), device=weight.device)
    if kwargs["tp_group"] is not None:
        dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=kwargs["tp_group"])
    if not passed.item():
        raise AssertionError("forward output or local weight gradient differs from PyTorch")
    return "bitwise match"


def _measure(steps, device, tp_group, warmup, iterations):
    device_api = torch.get_device_module(device)
    names = steps.keys()
    samples = {name: [] for name in names}

    def sync():
        if device.type != "cpu":
            device_api.synchronize(device)

    for i in range(warmup + iterations):
        for name in names if i % 2 == 0 else reversed(names):
            if i < warmup:
                steps[name]()
                continue
            sync()
            if tp_group is not None:
                dist.barrier(group=tp_group)
            start = time.perf_counter_ns()
            steps[name]()
            sync()
            samples[name].append((time.perf_counter_ns() - start) / 1e6)

    measurements = {}
    for name, values in samples.items():
        elapsed = torch.tensor(values, device=device, dtype=torch.float64)
        if tp_group is not None:
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=tp_group)
        values = elapsed.tolist()
        peak = None
        if device.type != "cpu":
            gc.collect()
            sync()
            baseline = device_api.memory_allocated(device)
            device_api.reset_peak_memory_stats(device)
            steps[name]()
            sync()
            extra = device_api.max_memory_allocated(device) - baseline
            drift = device_api.memory_allocated(device) != baseline
            probe = torch.tensor([extra, int(drift)], device=device, dtype=torch.int64)
            if tp_group is not None:
                dist.all_reduce(probe, op=dist.ReduceOp.MAX, group=tp_group)
            peak, drifted = probe.tolist()
            if drifted:
                raise RuntimeError(f"{name} retained a device allocation during the memory probe")
        measurements[name] = {
            "median_ms": statistics.median(values),
            "std_ms": statistics.stdev(values) if len(values) > 1 else None,
            "peak_extra_bytes": peak,
            "samples_ms": values,
        }
    return measurements


def _partition_vocab(vocab_size: int, num_shards: int) -> EmbeddingShardingSpec:
    """Split all rows across ranks, including any remainder in uneven partitions."""
    bounds = tuple(
        VocabShardBounds(
            start=index * vocab_size // num_shards,
            end=(index + 1) * vocab_size // num_shards,
        )
        for index in range(num_shards)
    )
    return EmbeddingShardingSpec(
        vocab_shard_bounds=bounds,
        real_vocab_size=vocab_size,
        padded_vocab_size=vocab_size,
    )


def _sample_ids(
    tokens: int,
    vocab_size: int,
    generator: torch.Generator,
    hot_id_fraction: float | None,
) -> torch.Tensor:
    """Optionally reserve a fixed share of positions for global ID 0 on every TP rank."""
    if hot_id_fraction is None:
        return torch.randint(vocab_size, (tokens,), generator=generator)

    hot_count = int(tokens * hot_id_fraction)
    if hot_count == tokens:
        return torch.zeros(tokens, dtype=torch.int64)
    ids = torch.randint(1, vocab_size, (tokens,), generator=generator)
    hot_positions = torch.randperm(tokens, generator=generator)[:hot_count]
    ids[hot_positions] = 0
    return ids


def _benchmark(args, device, tp_group):
    """Allocate this TP rank's weight and benchmark every provider on the same partition."""
    rank = 0 if tp_group is None else dist.get_rank(tp_group)
    world = 1 if tp_group is None else dist.get_world_size(tp_group)
    sharding = _partition_vocab(args.vocab_size, world)
    local_shard = sharding.shard_for_rank(rank)
    reference = PyTorchVocabParallelEmbeddingOp()
    selected = kernel_registry.get_op("vocab_parallel_embedding", device=device)
    if args.backend == "triton":
        from rl_engine.backends.shared.triton.embedding.vocab_parallel_embedding import (
            TritonVocabParallelEmbeddingOp,
        )

        selected = TritonVocabParallelEmbeddingOp()
    ops = {reference.family: reference, selected.family: selected}
    kwargs = {"sharding": sharding, "tp_group": tp_group}
    distribution = (
        "uniform" if args.hot_id_fraction is None else f"hot_id_fraction={args.hot_id_fraction}"
    )
    results = []
    for dtype_name in args.dtype:
        dtype = _DTYPES[dtype_name]
        torch.manual_seed(args.seed + rank)
        weight = torch.randn(
            local_shard.size,
            args.hidden_size,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        for tokens in args.tokens:
            # Keep gradients identical when shuffling the hot ID positions or
            # switching between a uniform distribution and a single repeated ID.
            id_generator = torch.Generator().manual_seed(args.seed)
            grad_generator = torch.Generator().manual_seed(args.seed + 1)
            ids = _sample_ids(tokens, args.vocab_size, id_generator, args.hot_id_fraction)
            id_zero_count = int((ids == 0).sum())
            ids = ids.to(device)
            dy = torch.randn(tokens, args.hidden_size, generator=grad_generator).to(device, dtype)
            parity = _check_parity(reference, selected, ids, weight, dy, kwargs)
            for mode in args.modes:
                steps = {
                    name: _workload(op, mode, ids, weight, dy, kwargs) for name, op in ops.items()
                }
                timings = _measure(steps, device, tp_group, args.warmup, args.iterations)
                del steps
                base = timings[reference.family]["median_ms"]
                actual = timings[selected.family]["median_ms"]
                if rank == 0:
                    results.append(
                        {
                            "dtype": dtype_name,
                            "tokens": tokens,
                            "id_zero_count": id_zero_count,
                            "mode": mode,
                            "parity": parity,
                            "providers": timings,
                            "pytorch_over_selected": base / actual,
                        }
                    )
                    print(
                        f"tp={world} {dtype_name} T={tokens} {distribution} {mode}: "
                        f"pytorch_ms={base:.3f} "
                        f"selected_ms={actual:.3f} pytorch_over_selected={base / actual:.3f}x",
                        flush=True,
                    )
    if rank == 0 and args.output:
        report = {
            "device": device.type,
            "tp": world,
            "selected": selected.family,
            "vocab_size": args.vocab_size,
            "hot_id_fraction": args.hot_id_fraction,
            "hidden_size": args.hidden_size,
            "seed": args.seed,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "rows": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=_DISTRIBUTED_BACKENDS, required=True)
    parser.add_argument("--backend", choices=("auto", "triton"), default="auto")
    parser.add_argument("--dtype", choices=_DTYPES, nargs="+", default=["bfloat16"])
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--tokens", type=int, nargs="+", default=[512])
    parser.add_argument(
        "--hot-id-fraction",
        type=float,
        help="Fraction of positions assigned to ID 0 (rounded down). Default: uniform IDs.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("forward", "backward", "forward_backward"),
        default=["forward", "forward_backward"],
    )
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--output", type=Path, help="Write per-rank-max samples and memory as JSON")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    launch_size = int(os.environ.get("WORLD_SIZE", 1))
    if min(*args.tokens, args.hidden_size, args.iterations) < 1 or args.warmup < 0:
        parser.error("tokens, hidden-size and iterations must be positive; warmup must be >= 0")
    if args.vocab_size < launch_size:
        parser.error("vocab-size must cover at least one row per rank")
    if args.hot_id_fraction is not None:
        if not 0 <= args.hot_id_fraction <= 1:
            parser.error("hot-id-fraction must be between 0 and 1")
        if args.vocab_size == 1 and args.hot_id_fraction < 1:
            parser.error("hot-id-fraction below 1 requires at least two vocabulary rows")
    if args.backend == "triton" and args.device == "cpu":
        parser.error("the Triton backend requires an accelerator")
    if args.device == "musa" and not is_musa_available():
        parser.error("MUSA device unavailable")
    device = torch.device(args.device)
    if device.type != "cpu":
        device = torch.device(args.device, int(os.environ.get("LOCAL_RANK", 0)))
        torch.get_device_module(device).set_device(device)
    if launch_size > 1:
        dist.init_process_group(_DISTRIBUTED_BACKENDS[args.device])
    try:
        _benchmark(args, device, tp_group=dist.group.WORLD if launch_size > 1 else None)
    finally:
        if launch_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
