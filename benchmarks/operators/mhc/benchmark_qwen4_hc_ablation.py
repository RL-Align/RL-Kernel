# SPDX-License-Identifier: Apache-2.0
"""Measure Qwen4 HC PDL, cast and combine/norm ablations."""

import argparse
import json
from functools import partial
from statistics import median

import torch
import torch.nn.functional as F
import triton

from rl_engine.validation.ablation.qwen4_hc import (
    CAST_POINTS,
    HIDDEN,
    RANK,
    STREAMS,
    WIDTH,
    first_drift,
    lowrank_trace,
    write_back_trace,
)

CALLS_PER_REPLAY = 8
WARMUP_REPLAYS = 5
TRIALS = 36


def _median_us(variants, stream):
    with torch.cuda.stream(stream):
        graphs = {}
        for name, run in variants.items():
            run()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(CALLS_PER_REPLAY):
                    run()
            graphs[name] = graph

        # Warm up the captured graphs themselves before recording any samples.
        for _ in range(WARMUP_REPLAYS):
            for graph in graphs.values():
                graph.replay()
        stream.synchronize()

        names = tuple(graphs)
        events = {name: [torch.cuda.Event(enable_timing=True) for _ in range(2)] for name in names}
        samples = {name: [] for name in names}
        for trial in range(TRIALS):
            shift = trial % len(names)
            for name in names[shift:] + names[:shift]:
                start, end = events[name]
                start.record()
                graphs[name].replay()
                end.record()
            stream.synchronize()
            for name, (start, end) in events.items():
                samples[name].append(start.elapsed_time(end) * 1000 / CALLS_PER_REPLAY)
    return {name: round(median(times), 3) for name, times in samples.items()}


def _check(reference, variant, names):
    if not names or any(t.numel() == 0 for t in reference):
        raise ValueError(f"empty benchmark comparison for {names}")
    drift = first_drift(
        dict(zip(names, reference, strict=True)), dict(zip(names, variant, strict=True))
    )
    if drift is not None:
        raise AssertionError(drift)


def _combine_benchmark(inputs, backend, vllm, stream):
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
        native = partial(vllm.hc_combine_norm, residual, block, injection, weight, 1e-6, STREAMS)
        runs["vllm_fused"] = native

        def native_split():
            updated = vllm.hc_combine(residual, block, injection, STREAMS)
            return updated, vllm.grouped_gemma_rmsnorm(updated, weight, 1e-6, STREAMS)

        runs["vllm_split"] = native_split
        names = ("residual", "normalized")
        with torch.no_grad():
            original = residual.clone()
            fused_trace = dict(zip(names, native(), strict=True))
            split_trace = dict(zip(names, native_split(), strict=True))
            _check((original,), (residual,), ("residual",))
        native_drift = first_drift(dict(zip(names, left, strict=True)), fused_trace)
        split_drift = first_drift(fused_trace, split_trace)
    else:
        native_drift = split_drift = None
    with torch.no_grad():
        return {
            "forward_us": _median_us(runs, stream),
            "vllm_first_drift": native_drift,
            "vllm_split_vs_fused": {"measured": vllm is not None, "drift": split_drift},
        }


def _load_optional_qw4_13(parser, *, required: bool):
    try:
        from rl_engine.backends.cuda.mhc.qwen4_hc import linear_cuda
        from rl_engine.ops.mhc.qwen4_hc import qwen4_hc_lowrank_mix, qwen4_hc_write_back

        return linear_cuda, qwen4_hc_lowrank_mix, qwen4_hc_write_back
    except (ImportError, OSError) as exc:
        if required:
            parser.error(f"QW4-13 CUDA HC operators unavailable ({exc})")
        return None, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 33, 1024])
    parser.add_argument(
        "--qw4-13",
        action="store_true",
        help="require QW4-13 CUDA HC operators (auto-used when installed)",
    )
    parser.add_argument(
        "--vllm",
        action="store_true",
        help="compare vLLM HC operators (native cuBLAS projections, plus shared-GEMM epilogue)",
    )
    parser.add_argument("--combine-norm", action="store_true", help="enable the QW4-12 dependency")
    args = parser.parse_args()
    if min(args.tokens) <= 0 or torch.version.hip is not None or not torch.cuda.is_available():
        parser.error("positive token counts and an NVIDIA GPU are required")

    linear_cuda, qwen4_hc_lowrank_mix, qwen4_hc_write_back = _load_optional_qw4_13(
        parser, required=args.qw4_13
    )
    has_qw4_13 = qwen4_hc_lowrank_mix is not None

    backend = vllm = None
    if args.combine_norm:
        try:
            from rl_engine.backends.cuda.norm.qwen4_hc import hc_combine_norm_cuda as backend
        except (ImportError, OSError) as exc:
            parser.error(f"QW4-12 hc_combine_norm_cuda unavailable ({exc})")
    if args.vllm:
        try:
            from vllm.models.qwen4_exp.nvidia.ops import hc as vllm
        except (ImportError, OSError) as exc:
            parser.error(f"vLLM Qwen4 HC operators unavailable ({exc})")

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
                "qw4_13_available": has_qw4_13,
                "trials": TRIALS,
                "warmup_replays": WARMUP_REPLAYS,
                "calls_per_replay": CALLS_PER_REPLAY,
            }
        ),
        flush=True,
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        down, up = rand((RANK + 16, WIDTH), WIDTH**-0.5), rand((WIDTH, RANK), RANK**-0.5)
        for tokens in args.tokens:
            x, block, injection, norm_weight = (
                rand((tokens, WIDTH)),
                rand((tokens, HIDDEN)),
                rand((tokens, STREAMS)),
                rand((WIDTH,), 0.1),
            )
            trace = lowrank_trace(x, down, up)
            strict_wb = write_back_trace(x, block, injection)

            drift = {
                name: first_drift(trace, lowrank_trace(x, down, up, omit_cast=name))
                for name in CAST_POINTS
            }
            drift["stream_order"] = first_drift(
                trace, lowrank_trace(x, down, up, stream_order=(3, 2, 1, 0))
            )
            early_rounding = first_drift(
                {"residual": strict_wb},
                {"residual": write_back_trace(x, block, injection, round_product=True)},
            )
            # Keep the snapshots outside graph capture and all timed regions.
            shared = (x, block, injection, down, up, norm_weight)
            names = ("x", "block", "injection", "down", "up", "norm_weight")
            snapshots = tuple(t.clone() for t in shared)
            mix = {}
            write = {}
            if has_qw4_13:
                mix["pdl_off"] = partial(qwen4_hc_lowrank_mix, x, down, up)
                mix["pdl_on"] = partial(mix["pdl_off"], launch_pdl=True)
                write["pdl_off"] = partial(qwen4_hc_write_back, x, block, injection)
                write["pdl_on"] = partial(write["pdl_off"], launch_pdl=True)
                _check(mix["pdl_off"](), mix["pdl_on"](), ("mixed", "injection"))
                _check((write["pdl_off"](),), (write["pdl_on"](),), ("residual",))
            else:
                mix["torch_trace"] = partial(lowrank_trace, x, down, up)
                write["torch_trace"] = partial(write_back_trace, x, block, injection)

            vllm_shared_gemm_drift = None
            vllm_cublas_drift = None
            if vllm is not None:

                def vllm_cublas_mix(x=x):
                    projection = F.linear(x, down)
                    rank = vllm.hc_silu(projection[:, :RANK], STREAMS)
                    return (
                        vllm.hc_gate_mix(x, F.linear(rank, up), STREAMS),
                        projection[:, RANK : RANK + STREAMS],
                    )

                mix["vllm_cublas"] = vllm_cublas_mix
                write["vllm_generic"] = partial(vllm.hc_combine, x, block, injection, STREAMS)
                if has_qw4_13:
                    ref_mixed, ref_injection = mix["pdl_on"]()
                    ref_residual = write["pdl_on"]()
                else:
                    ref_mixed, ref_injection = trace["mixed"], trace["injection"]
                    ref_residual = strict_wb
                reference_outputs = {
                    "injection": ref_injection,
                    "mixed": ref_mixed,
                    "residual": ref_residual,
                }

                cublas_mixed, cublas_injection = vllm_cublas_mix()
                cublas_outputs = {
                    "injection": cublas_injection,
                    "mixed": cublas_mixed,
                    "residual": write["vllm_generic"](),
                }
                vllm_cublas_drift = first_drift(reference_outputs, cublas_outputs)

                if has_qw4_13:

                    def vllm_shared_gemm_mix(x=x):
                        projection = linear_cuda(x, down)
                        rank = vllm.hc_silu(projection[:, :RANK], STREAMS)
                        return (
                            vllm.hc_gate_mix(x, linear_cuda(rank, up), STREAMS),
                            projection[:, RANK : RANK + STREAMS],
                        )

                    mix["vllm_shared_gemm"] = vllm_shared_gemm_mix
                    shared_mixed, shared_injection = vllm_shared_gemm_mix()
                    shared_outputs = {
                        "injection": shared_injection,
                        "mixed": shared_mixed,
                        "residual": write["vllm_generic"](),
                    }
                    vllm_shared_gemm_drift = first_drift(reference_outputs, shared_outputs)

            _check(snapshots, shared, names)
            with torch.no_grad():
                mix_us = _median_us(mix, stream)
                write_back_us = _median_us(write, stream)
            row = {
                "tokens": tokens,
                "first_drift": drift,
                "vllm_shared_gemm_first_drift": {
                    "measured": has_qw4_13 and vllm is not None,
                    "drift": vllm_shared_gemm_drift,
                },
                "vllm_cublas_first_drift": {
                    "measured": vllm is not None,
                    "drift": vllm_cublas_drift,
                },
                "early_write_back_rounding": early_rounding,
                "mix_us": mix_us,
                "write_back_us": write_back_us,
            }
            if backend is not None:
                inputs = tuple(
                    t.detach().requires_grad_() for t in (x, block, norm_weight, injection)
                )
                row["combine_norm"] = _combine_benchmark(inputs, backend, vllm, stream)
            # Never publish numbers if a warmup, capture, replay or combine mutated inputs.
            _check(snapshots, shared, names)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
