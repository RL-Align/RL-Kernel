# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Cost of TP invariance on Nemotron-3-Nano shapes (RFC #434 ``tp_invariance``).

Two measurements, at TP 1/2/4/8 on ranks ``0..tp-1``:

* ``all_reduce``: the fixed-tree ``DeterministicCollective`` against NCCL
  ``all_reduce`` on BF16 ``[T, 2688]`` hidden states.
* Blocks: the TP building blocks the ``tp_invariance`` slices use, timed forward and
  forward + backward, with four arms: strict Triton GEMM or cuBLAS, crossed with the
  fixed-tree all-reduce or NCCL. The strict/fixed-tree arm is the TP-invariant path;
  cuBLAS/NCCL is the usual non-invariant baseline. The two mixed arms split the
  overhead between the GEMM and the collective.

  - ``mlp``: shared expert, ``2688 -> 3712 -> 2688``, ReLU^2.
  - ``mamba_proj``: ``in_proj 2688 -> 10304`` and ``out_proj 4096 -> 2688`` (unit-major
    columns; the conv/scan between them is left out).
  - ``attn_proj``: ``q_proj 2688 -> 4096``, ``kv_proj 2688 -> 512`` (owned at TP2,
    replicated at TP4/8) and ``o_proj 4096 -> 2688`` (the attention core is left out).
  - ``moe``: the full MoE layer of ``moe_tp`` (128 experts, top-6, shared expert).

The Mamba and attention cores are torch references in the TP slices and are the same
in every arm, so they are excluded: they would only dilute the difference.

Until #450 lands, the strict ``mamba_proj`` backward at TP1 fails to launch for more than
32 tokens (CUDA grid.y limit); those rows are recorded with ``ms: null``.

    torchrun --standalone --nproc-per-node=8 \\
      benchmarks/distributed/benchmark_nemotron_tp.py --output nemotron_tp.json

NCCL and cuBLAS rows are performance references only; they are not TP-invariant.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist

from rl_engine.backends.shared.triton.gemm.det_gemm import deterministic_gemm_triton
from rl_engine.distributed import create_deterministic_collective
from rl_engine.distributed.algorithms.moe_tp import moe_layer_tp
from rl_engine.distributed.algorithms.tp_linear import column_parallel_linear, row_parallel_linear

_HIDDEN = 2688
_TP_SIZES = (1, 2, 4, 8)
_BLOCKS = ("mlp", "mamba_proj", "attn_proj", "moe")
_GEMMS: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "strict": deterministic_gemm_triton,
    "cublas": torch.matmul,
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 64, 1024, 4096])
    parser.add_argument(
        "--allreduce-tokens", type=int, nargs="+", default=[1, 64, 1024, 4096, 16384]
    )
    parser.add_argument("--blocks", nargs="+", choices=_BLOCKS, default=list(_BLOCKS))
    parser.add_argument("--moe-max-tokens", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--allreduce-iterations", type=int, default=50)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


class _NcclCollective:
    """NCCL all-reduce behind the collective interface the TP slices take."""

    def __init__(self, group: Any, world_size: int) -> None:
        self.group, self.world_size = group, world_size

    def all_reduce(self, t: torch.Tensor) -> torch.Tensor:
        out = t.clone()
        dist.all_reduce(out, group=self.group)
        return out


def _randn(
    shape: Sequence[int], seed: int, device: torch.device, scale: float = 0.02
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    return (torch.randn(*shape, generator=gen, device=device) * scale).to(torch.bfloat16)


def _time(
    fn: Callable[[], Any], args: argparse.Namespace, group: Any, iterations: int = 0
) -> float:
    """Median milliseconds per call, the slowest rank of ``group``."""

    iterations = iterations or args.iterations
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(args.samples):
        dist.barrier(group=group)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    ms = torch.tensor([statistics.median(samples)], device="cuda")
    dist.all_reduce(ms, op=dist.ReduceOp.MAX, group=group)
    return float(ms.item())


def _relu2(h: torch.Tensor) -> torch.Tensor:
    r = torch.relu(h)
    return r * r


def _block_weights(block: str, tp: int, rank: int, device: torch.device) -> dict[str, Any]:
    if block == "mlp":
        w = 3712 // tp
        return {"up": _randn((_HIDDEN, w), 1, device), "down": _randn((w, _HIDDEN), 2, device)}
    if block == "mamba_proj":
        return {
            "in": _randn((_HIDDEN, 10304 // tp), 3, device),
            "out": _randn((4096 // tp, _HIDDEN), 4, device),
        }
    if block == "attn_proj":
        kv_heads = max(1, 2 // tp)
        first = rank * (32 // tp) // 16
        return {
            "q": _randn((_HIDDEN, 4096 // tp), 5, device),
            "kv": _randn((_HIDDEN, 2 * 128 * kv_heads), 6, device),
            "o": _randn((4096 // tp, _HIDDEN), 7, device),
            "kv_first": rank == 0 or first != (rank - 1) * (32 // tp) // 16,
        }
    inter, shared = 1856 // tp, 3712 // tp
    return {
        "up": [_randn((_HIDDEN, inter), 100 + e, device) for e in range(128)],
        "down": [_randn((inter, _HIDDEN), 300 + e, device) for e in range(128)],
        "shared_up": _randn((_HIDDEN, shared), 8, device),
        "shared_down": _randn((shared, _HIDDEN), 9, device),
        "router": _randn((128, _HIDDEN), 10, device).float(),
        "bias": torch.zeros(128, device=device),
    }


def _block_forward(block: str, x: torch.Tensor, w: dict[str, Any], gemm, coll) -> torch.Tensor:
    if block == "mlp":
        h = column_parallel_linear(x, w["up"], gemm, coll)
        return row_parallel_linear(_relu2(h), w["down"], gemm, coll)
    if block == "mamba_proj":
        h = column_parallel_linear(x, w["in"], gemm, coll)
        return row_parallel_linear(h[:, : w["out"].shape[0]], w["out"], gemm, coll)
    if block == "attn_proj":
        from rl_engine.distributed.algorithms.attention_tp import _KVInputGrad

        q = column_parallel_linear(x, w["q"], gemm, coll)
        kv = gemm(_KVInputGrad.apply(x, coll, w["kv_first"]), w["kv"])
        return row_parallel_linear(q, w["o"], gemm, coll) + kv.sum() * 0
    return moe_layer_tp(
        x,
        w["router"],
        w["bias"],
        w["up"],
        w["down"],
        w["shared_up"],
        w["shared_down"],
        gemm,
        coll,
        top_k=6,
    )


def _leaves(w: dict[str, Any]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for v in w.values():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out.append(v)
        elif isinstance(v, list):
            out.extend(v)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group("nccl")
    rows: list[dict[str, Any]] = []
    groups = {tp: dist.new_group(ranks=list(range(tp))) for tp in _TP_SIZES if tp <= world}
    for tp, group in groups.items():
        if rank >= tp:
            dist.barrier()
            continue
        fixed_ctx = (
            create_deterministic_collective(group=group, device=device, max_size_bytes=256 << 20)
            if tp > 1
            else contextlib.nullcontext()
        )
        with fixed_ctx as fixed:
            colls = {"fixed_tree": fixed, "nccl": _NcclCollective(group, tp) if tp > 1 else None}
            if tp > 1:
                for t in args.allreduce_tokens:
                    x = _randn((t, _HIDDEN), 11, device)
                    for name, coll in colls.items():

                        def reduce(c: Any = coll, xs: torch.Tensor = x) -> torch.Tensor:
                            return c.all_reduce(xs)

                        ar_ms = _time(reduce, args, group, args.allreduce_iterations)
                        rows.append(
                            {"kind": "all_reduce", "tp": tp, "tokens": t, "coll": name, "ms": ar_ms}
                        )
            for block in args.blocks:
                w = _block_weights(block, tp, rank, device)
                for t in args.tokens:
                    if block == "moe" and t > args.moe_max_tokens:
                        continue
                    x = _randn((t, _HIDDEN), 12, device)
                    dy = _randn((t, _HIDDEN), 13, device)
                    for gname, gemm in _GEMMS.items():
                        for cname, coll in colls.items():
                            if tp == 1 and cname == "nccl":
                                continue

                            def fwd(g=gemm, c=coll) -> None:
                                with torch.no_grad():
                                    _block_forward(block, x, w, g, c)

                            def fwd_bwd(g=gemm, c=coll) -> None:
                                xs = x.detach().requires_grad_()
                                for p in _leaves(w):
                                    p.requires_grad_(True)
                                    p.grad = None
                                _block_forward(block, xs, w, g, c).backward(dy)

                            for mode, fn in (("fwd", fwd), ("fwd_bwd", fwd_bwd)):
                                try:
                                    ms: float | None = _time(fn, args, group)
                                except RuntimeError as exc:
                                    # Without the grid-stride fix of #450, the strict GEMM's
                                    # TP1 weight gradient of in_proj (2688 x 10304) exceeds
                                    # CUDA's grid.y limit. Only TP1 runs on one rank, so
                                    # skipping cannot desynchronize a collective.
                                    if tp > 1 or "invalid argument" not in str(exc):
                                        raise
                                    torch.cuda.synchronize()
                                    print(f"[bench] skip {block} tp=1 T={t} {gname} {mode}: {exc}")
                                    ms = None
                                rows.append(
                                    {
                                        "kind": block,
                                        "tp": tp,
                                        "tokens": t,
                                        "gemm": gname,
                                        "coll": cname if tp > 1 else "none",
                                        "mode": mode,
                                        "ms": ms,
                                    }
                                )
                    if rank == 0:
                        print(f"[bench] {block} tp={tp} T={t} done", flush=True)
                w = {}  # free the block weights before the next block
                torch.cuda.empty_cache()
        dist.barrier()
    if rank == 0:
        meta = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "world": world}
        if args.output:
            args.output.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
        print(json.dumps(meta))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
