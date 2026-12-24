# SPDX-License-Identifier: Apache-2.0
"""Run this file against each checkout with PYTHONPATH set to that checkout."""

import argparse
import json
import statistics
import subprocess

import torch


def measure(fn, warmup, steps, repeats):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    baseline = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    result = fn()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated()
    live = torch.npu.memory_allocated()
    del result
    times = []
    for _ in range(repeats):
        begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        begin.record()
        for _ in range(steps):
            fn()
        end.record()
        torch.npu.synchronize()
        times.append(begin.elapsed_time(end) / steps)
    return {
        "ms": statistics.median(times),
        "peak_allocated_bytes": peak,
        "peak_delta_bytes": peak - baseline,
        "temporary_bytes_above_live_result": peak - live,
    }


def profile(forward, params, args):
    out = forward()
    grad = torch.ones_like(out)

    def backward(out=out):
        return torch.autograd.grad(out, params, grad, retain_graph=True)

    def train():
        return torch.autograd.grad(forward(), params, grad)

    options = (args.warmup, args.steps, args.repeats)
    bwd = measure(backward, *options)
    del backward, out
    fwd = measure(torch.no_grad()(forward), *options)
    both = measure(train, *options)
    return {
        "forward": fwd,
        "backward": bwd,
        "train": both,
        "tokens_per_second": params[0].size(0) * 1000 / both["ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("lm_head", "linear_logp", "logp"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 7, 16, 128])
    parser.add_argument("--vocab", nargs="+", type=int, default=[257, 151936])
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--dtype", choices=["bfloat16", "float32", "float16"], default="bfloat16")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    from rl_engine.backends.ascend.embedding.lm_head import AscendLMHeadOp
    from rl_engine.backends.ascend.logprob.linear_logp import FusedLinearLogpAscendOp
    from rl_engine.backends.ascend.logprob.logp import FusedLogpAscendOp

    candidate = {
        "lm_head": AscendLMHeadOp,
        "linear_logp": FusedLinearLogpAscendOp,
        "logp": FusedLogpAscendOp,
    }[args.op]()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for vocab in args.vocab:
        for rows in args.tokens:
            torch.manual_seed(1234)

            def param(*shape):
                return (
                    (torch.randn(shape, dtype=getattr(torch, args.dtype)) * 0.02)
                    .to("npu")
                    .requires_grad_()
                )

            if args.op == "logp":
                params = (param(rows, vocab),)
            else:
                params = (param(rows, args.hidden), param(vocab, args.hidden))
            ids = torch.arange(rows, device="npu") % vocab

            def native(params=params, ids=ids):
                if args.op == "lm_head":
                    return torch.nn.functional.linear(*params)
                logits = params[0] if args.op == "logp" else params[0].float() @ params[1].float().T
                return logits.float().log_softmax(-1).gather(1, ids[:, None]).squeeze(1)

            def kernel(params=params, ids=ids):
                return candidate(*params) if args.op == "lm_head" else candidate(*params, ids)

            ref = profile(native, params, args)
            actual = profile(kernel, params, args)
            record = dict(
                revision=revision,
                op=args.op,
                dtype=args.dtype,
                tokens=rows,
                vocab=vocab,
                hidden=args.hidden,
                native=ref,
                kernel=actual,
                speedup=ref["train"]["ms"] / actual["train"]["ms"],
            )
            print(json.dumps(record), flush=True)
            del native, kernel, params


if __name__ == "__main__":
    main()
