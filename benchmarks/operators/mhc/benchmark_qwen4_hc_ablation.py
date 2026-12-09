# SPDX-License-Identifier: Apache-2.0
"""Measure Qwen4 HC PDL, cast and combine/norm ablations."""

import argparse
import json
from functools import partial

import torch
import triton

from rl_engine.validation.ablation.qwen4_hc import (
    CAST_POINTS,
    first_drift,
    lowrank_trace,
    write_back_trace,
)


def _check(reference, variant, names):
    drift = first_drift(
        dict(zip(names, reference, strict=True)), dict(zip(names, variant, strict=True))
    )
    if drift is not None:
        raise AssertionError(drift)


def _combine_benchmark(inputs, backend, vllm, median_us, stream):
    residual, block, weight, injection = inputs
    fused = partial(backend, *inputs, 1e-6)
    split = partial(backend, *inputs, 1e-6, fused=False)
    left, right = fused(), split()
    _check(left, right, ("residual", "normalized"))
    cotangents = tuple(torch.sin(t.detach().float()).bfloat16() for t in left)
    grads = (torch.autograd.grad(output, inputs, cotangents) for output in (left, right))
    _check(*grads, ("d_residual", "d_block", "d_weight", "d_injection"))

    runs = {"rlkernel_split": split, "rlkernel_fused": fused}
    if vllm is not None:
        native = partial(vllm.hc_combine_norm, residual, block, injection, weight, 1e-6, 4)
        runs["vllm_fused"] = native
        runs["vllm_split"] = lambda: vllm.grouped_gemma_rmsnorm(
            vllm.hc_combine(residual, block, injection, 4), weight, 1e-6, 4
        )
        native_drift = first_drift(
            {"residual": left[0], "normalized": left[1]},
            dict(zip(("residual", "normalized"), native(), strict=True)),
        )
    else:
        native_drift = None
    with torch.no_grad():
        return {"forward_us": median_us(runs, stream), "vllm_first_drift": native_drift}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 33, 1024])
    parser.add_argument(
        "--vllm", action="store_true", help="time vLLM's generic inference operators"
    )
    parser.add_argument("--combine-norm", action="store_true", help="enable the QW4-12 dependency")
    args = parser.parse_args()
    if min(args.tokens) <= 0 or torch.version.hip is not None or not torch.cuda.is_available():
        parser.error("positive token counts and an NVIDIA GPU are required")

    from benchmarks.operators.mhc.benchmark_qwen4_hc import CALLS_PER_REPLAY, TRIALS, _median_us
    from rl_engine.backends.cuda.mhc.qwen4_hc import linear_cuda
    from rl_engine.ops.mhc.qwen4_hc import qwen4_hc_lowrank_mix, qwen4_hc_write_back
    from rl_engine.reference.mhc.qwen4_hc import HIDDEN, RANK, STREAMS, WIDTH

    backend = vllm = None
    if args.combine_norm:
        from rl_engine.backends.cuda.norm.qwen4_hc import hc_combine_norm_cuda as backend
    if args.vllm:
        from vllm.models.qwen4_exp.nvidia.ops import hc as vllm

    def rand(shape, scale=1.0):
        return (torch.randn(shape, device="cuda") * scale).bfloat16()

    torch.manual_seed(26)
    torch.set_float32_matmul_precision("highest")
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "pytorch": torch.__version__,
                "triton": triton.__version__,
                "trials": TRIALS,
                "calls_per_replay": CALLS_PER_REPLAY,
            }
        ),
        flush=True,
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        down, up = rand((RANK + 16, WIDTH), WIDTH**-0.5), rand((WIDTH, RANK), RANK**-0.5)
        for tokens in args.tokens:
            x, block, injection = (
                rand((tokens, WIDTH)),
                rand((tokens, HIDDEN)),
                rand((tokens, STREAMS)),
            )
            mix = {"pdl_off": partial(qwen4_hc_lowrank_mix, x, down, up)}
            mix["pdl_on"] = partial(mix["pdl_off"], launch_pdl=True)
            write = {"pdl_off": partial(qwen4_hc_write_back, x, block, injection)}
            write["pdl_on"] = partial(write["pdl_off"], launch_pdl=True)
            _check(mix["pdl_off"](), mix["pdl_on"](), ("mixed", "injection"))
            _check((write["pdl_off"](),), (write["pdl_on"](),), ("residual",))

            if vllm is not None:

                def native_mix(x=x):
                    projection = linear_cuda(x, down)
                    rank = vllm.hc_silu(projection[:, :RANK], STREAMS)
                    return (
                        vllm.hc_gate_mix(x, linear_cuda(rank, up), STREAMS),
                        projection[:, RANK : RANK + STREAMS],
                    )

                mix["vllm_generic"] = native_mix
                write["vllm_generic"] = partial(vllm.hc_combine, x, block, injection, STREAMS)
                expected = dict(zip(("mixed", "injection"), mix["pdl_on"](), strict=True))
                native = dict(zip(("mixed", "injection"), native_mix(), strict=True))
                expected["residual"] = write["pdl_on"]()
                native["residual"] = write["vllm_generic"]()
                native_drift = first_drift(expected, native)
            else:
                native_drift = None

            trace = lowrank_trace(x, down, up)
            drift = {
                name: first_drift(trace, lowrank_trace(x, down, up, omit_cast=name))
                for name in CAST_POINTS
            }
            drift["stream_order"] = first_drift(
                trace, lowrank_trace(x, down, up, stream_order=(3, 2, 1, 0))
            )
            row = {
                "tokens": tokens,
                "first_drift": drift,
                "vllm_first_drift": native_drift,
                "early_write_back_rounding": first_drift(
                    {"residual": write_back_trace(x, block, injection)},
                    {"residual": write_back_trace(x, block, injection, round_product=True)},
                ),
                "mix_us": _median_us(mix, stream),
                "write_back_us": _median_us(write, stream),
            }
            if backend is not None:
                inputs = tuple(
                    t.detach().requires_grad_() for t in (x, block, rand((WIDTH,), 0.1), injection)
                )
                row["combine_norm"] = _combine_benchmark(inputs, backend, vllm, _median_us, stream)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
