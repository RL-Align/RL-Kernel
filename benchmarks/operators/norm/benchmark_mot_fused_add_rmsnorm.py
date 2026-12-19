# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""BAGEL eager versus Triton. Validate against FP64 before timing each pack."""

import argparse
import statistics

import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.mot_fused_add_rmsnorm import HIDDEN
from rl_engine.ops.norm import MotRMSNormRoutes, mot_fused_add_rmsnorm
from rl_engine.reference.norm.mot_fused_add_rmsnorm import (
    MotFusedAddRMSNormReferenceOp,
    NativeMotFusedAddRMSNormOp,
)


def _measure(run, warmup, iters):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(iters)
    ]
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for start, end in pairs:
        start.record()
        run()
        end.record()
    torch.cuda.synchronize()
    ms = statistics.median(start.elapsed_time(end) for start, end in pairs)
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    return ms * 1000, peak


def _check(inputs, und, gen, routes, upstream):
    gold_args = tuple(t.detach().double().requires_grad_(t.requires_grad) for t in inputs)
    gold = MotFusedAddRMSNormReferenceOp()(*gold_args, und, gen)
    actual = mot_fused_add_rmsnorm(*inputs, routes=routes)
    eager = NativeMotFusedAddRMSNormOp()(*inputs, routes=routes)
    contract = load_contract()

    def compare(values, expected, judgment):
        tol = resolve_tolerance(
            contract, judgment=judgment, op_class="reduction", dtype=torch.bfloat16
        )
        for val, ref in zip(values, expected, strict=True):
            torch.testing.assert_close(val.double(), ref, atol=tol.atol, rtol=tol.rtol)

    compare(actual, gold, "forward_accuracy")
    compare(eager, gold, "forward_accuracy")
    grads = torch.autograd.grad(actual, [v for v in inputs if v.requires_grad], upstream)
    gold_grads = torch.autograd.grad(
        gold, [v for v in gold_args if v.requires_grad], [v.double() for v in upstream]
    )
    compare(grads, gold_grads, "gradient_accuracy")


def _bench(args, latents):
    # Prompt + image start, VAE latents, image end. Both markers use the und weights.
    n = args.prompt + latents + 2
    ids = torch.arange(n, device="cuda")
    und = torch.cat((ids[: args.prompt + 1], ids[-1:]))
    gen = ids[args.prompt + 1 : -1]
    routes = MotRMSNormRoutes(und, gen)
    rng = torch.Generator(device="cuda").manual_seed(args.seed)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    inputs = (
        rand(n, HIDDEN).requires_grad_(),
        rand(n, HIDDEN).requires_grad_(),
        rand(HIDDEN).requires_grad_(args.train_und),
        rand(HIDDEN).requires_grad_(),
    )
    upstream = (rand(n, HIDDEN), rand(n, HIDDEN))
    leaves = [t for t in inputs if t.requires_grad]
    _check(inputs, und, gen, routes, upstream)

    def measure(op, train):
        def run():
            if train:
                torch.autograd.grad(op(*inputs, routes=routes), leaves, upstream)
            else:
                with torch.no_grad():
                    op(*inputs, routes=routes)

        return _measure(run, args.warmup, args.iters)

    for train in (False, True):
        native, peak_n = measure(NativeMotFusedAddRMSNormOp(), train)
        fused, peak_f = measure(mot_fused_add_rmsnorm, train)
        mode = "fwd+bwd" if train else "fwd"
        print(
            f"{und.numel():5} {gen.numel():5} {mode:8} {native:10.2f} {fused:10.2f} "
            f"{native/fused:8.2f}x {peak_n:10.2f} {peak_f:10.2f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", nargs="+", type=int, default=[256, 1024, 4096])
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--train-und", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=435)
    args = parser.parse_args()
    if min(*args.latents, args.prompt, args.warmup) < 0 or args.iters < 1:
        parser.error("counts must be nonnegative and iters must be positive")
    if not torch.cuda.is_available():
        parser.error("requires a CUDA or ROCm GPU")
    import triton

    print(
        f"{torch.cuda.get_device_name()} torch={torch.__version__} triton={triton.__version__} "
        f"cuda={torch.version.cuda} hip={torch.version.hip} BF16 H={HIDDEN} {args}"
    )
    print("  und   gen mode       eager_us  triton_us  speedup  eager_MiB triton_MiB")
    for latents in args.latents:
        _bench(args, latents)


if __name__ == "__main__":
    main()
