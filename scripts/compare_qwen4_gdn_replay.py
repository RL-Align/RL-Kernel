# SPDX-License-Identifier: Apache-2.0
"""Compare backward schedules on the exact same saved tensors and cotangents."""

import argparse
import json
import statistics

import torch

from rl_engine.ops.linear_attn.qwen4_gdn_backward import checkpoint_plan, supports_ordered_replay
from scripts.benchmark_qwen4_gdn_backward import NAMES, C, inputs


def time_backward(call):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(10):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        result = call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del result
    peak = torch.cuda.max_memory_allocated() - baseline
    return samples, peak


@torch.no_grad()
def compare(lengths, interval, *, fp32_trial=False):
    from rl_engine.backends.shared.triton.linear_attn import qwen4_gdn_backward as backend

    args, seeds = inputs(lengths, torch.float32, "cuda")
    # Keep the qualified hardware, version and geometry in experimental mode.
    if not supports_ordered_replay(
        args[0].dtype,
        C,
        torch.cuda.get_device_capability(args[0].device),
        backend.triton.__version__,
    ):
        print(
            json.dumps(
                dict(skipped="Unqualified replay configuration", lengths=lengths, interval=interval)
            )
        )
        return False
    if fp32_trial:
        # Widen the fixture just as the composition does. This is an isolated
        # schedule comparison, not the latency of the convolution wrapper.
        args = [x.float() for x in args]
        seeds = tuple(g.float() for g in seeds)
    bounds = torch.tensor([0, *lengths]).cumsum(0)
    offsets, count = checkpoint_plan(bounds.tolist(), interval)
    metadata = (
        torch.arange(len(lengths), device="cuda").flip(0),
        bounds.cuda(),
        torch.tensor(offsets, device="cuda"),
    )
    _, _, saved = backend.forward(args, *metadata, count, C, interval)
    failed = False
    reference = None
    for ordered, midpoint in ((False, False), (False, True), (True, False), (True, True)):

        def call(ordered=ordered, midpoint=midpoint):
            return backend.backward(
                args, metadata, saved, *seeds, C, interval, ordered=ordered, midpoint=midpoint
            )

        result = [g.cpu() for g in call()]
        if reference is None:
            reference = result
        diffs = {}
        for name, x, y in zip(NAMES[2:], result, reference, strict=True):
            if x.shape != y.shape or x.dtype != y.dtype or not torch.isfinite(x).all():
                raise ValueError(f"invalid {name} gradient")
            diffs[name] = int(
                (x.contiguous().view(torch.uint8) != y.contiguous().view(torch.uint8)).sum()
            )
        failed |= any(diffs.values())
        samples, peak = time_backward(call)
        print(
            json.dumps(
                dict(
                    activation=str(args[0].dtype),
                    lengths=lengths,
                    interval=interval,
                    ordered=ordered,
                    midpoint=midpoint,
                    bytes_different=diffs,
                    backward_ms=statistics.median(samples),
                    samples_ms=samples,
                    incremental_mib=peak / 2**20,
                )
            ),
            flush=True,
        )
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fp32-trial",
        action="store_true",
        help="Compare experimental FP32 replay schedules without changing production dispatch",
    )
    opts = parser.parse_args()
    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise SystemExit("NVIDIA CUDA required")
    import triton

    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                triton=triton.__version__,
            )
        ),
        flush=True,
    )
    failed = False
    for lengths, interval in [
        ((0, 1, 3, 4, 5, 7, 8, 9, 17), 8),
        ((9, 0, 19), 7),
        ((2048,), 8),
        ((2048,), 32),
        ((128, 384, 512, 1024), 8),
        ((4096,), 8),
    ]:
        failed |= compare(lengths, interval, fp32_trial=opts.fp32_trial)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
