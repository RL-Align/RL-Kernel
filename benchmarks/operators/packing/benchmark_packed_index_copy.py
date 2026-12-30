# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare the public native and CUDA packed-index-copy wrappers."""

from __future__ import annotations

import argparse
from functools import partial

import torch

from benchmarks.common import native_vs_cuda as harness

DEFAULT_SHAPES = ("1x257x5376", "1x1025x5376", "1x8193x5376", "2x257x5376")
DTYPES = {
    "bf16": (torch.bfloat16,) * 3,
    "fp16": (torch.float16,) * 3,
    "fp32": (torch.float32,) * 3,
    "mixed": (torch.bfloat16, torch.float32, torch.float32),
}


def _make_workload(op, sources, indices, sequence_length, grad_y, mode):
    """Discard outputs and use autograd.grad so repeated calls never accumulate .grad."""
    if mode == "forward":

        @torch.no_grad()
        def forward():
            op(*sources, *indices, sequence_length)

        return forward
    if mode == "backward":
        leaves = tuple(source.detach().requires_grad_(True) for source in sources)
        y = op(*leaves, *indices, sequence_length)

        def backward():
            torch.autograd.grad(y, leaves, grad_outputs=grad_y, retain_graph=True)

        return backward
    if mode == "forward_backward":

        def forward_backward():
            leaves = tuple(source.detach().requires_grad_(True) for source in sources)
            y = op(*leaves, *indices, sequence_length)
            torch.autograd.grad(y, leaves, grad_outputs=grad_y)

        return forward_backward
    raise ValueError(f"unknown mode: {mode}")


def _check_accuracy(native, candidate, sources, indices, sequence_length, grad_y):
    def evaluate(op):
        leaves = tuple(source.detach().requires_grad_(True) for source in sources)
        y = op(*leaves, *indices, sequence_length)
        gradients = torch.autograd.grad(y, leaves, grad_outputs=grad_y)
        with torch.no_grad():
            inference = op(*sources, *indices, sequence_length)
        return (y.detach(), *gradients, inference)

    expected, actual = evaluate(native), evaluate(candidate)
    labels = ("output", "d_text", "d_video", "d_audio", "inference_output")
    return harness.compare_bitwise(labels, expected, actual)


def build_arg_parser() -> argparse.ArgumentParser:
    return harness.add_arguments(
        argparse.ArgumentParser(description=__doc__),
        dtypes=DTYPES,
        default_dtypes=list(DTYPES),
        shape=partial(harness.parse_shape, expected="BxSxD dimensions, e.g. 1x257x5376", ndim=3),
        default_shapes=DEFAULT_SHAPES,
        warmup=25,
        repeat=100,
        name="packed-index-copy",
    )


def _make_ops():
    from rl_engine.backends.cuda.packing.packed_index_copy import PackedIndexCopyCudaOp
    from rl_engine.reference.packing.packed_index_copy import NativePackedIndexCopyOp

    return NativePackedIndexCopyOp(), PackedIndexCopyCudaOp()


def _make_case(native, candidate, dtype_name, shape, generator):
    device, dtypes = generator.device, DTYPES[dtype_name]
    batch_size, sequence_length, hidden_size = shape
    positions = torch.arange(sequence_length, device=device)
    positions = positions[positions.remainder(17) != 16]
    indices = tuple(positions[offset::3].flip(0) for offset in range(3))
    sources = tuple(
        torch.randn(
            batch_size, index.numel(), hidden_size, device=device, dtype=dtype, generator=generator
        )
        for index, dtype in zip(indices, dtypes, strict=True)
    )
    grad_y = torch.randn(shape, device=device, dtype=dtypes[0], generator=generator)
    inputs = (sources, indices, sequence_length, grad_y)
    accuracy = _check_accuracy(native, candidate, *inputs)
    lengths = [index.numel() for index in indices]
    fields = {
        "modality_lengths": lengths,
        "source_dtypes": [str(source.dtype) for source in sources],
        "zero_rows": sequence_length - sum(lengths),
    }
    return accuracy, grad_y.numel(), lambda op, mode: _make_workload(op, *inputs, mode), fields


def run_benchmark(args):
    return harness.run(
        args,
        module="benchmarks.operators.packing.benchmark_packed_index_copy",
        make_ops=_make_ops,
        native_method="_copy",
        kernels="rl_engine._C.packed_index_copy_forward+rl_engine._C.packed_index_copy_backward",
        methodology={
            "cast_policy": "sources cast to text dtype before indexed copy; gradients cast back",
            "copy_policy": "aligned wide rows use 16-byte vector tiles; scalar fallback",
            "index_policy": "disjoint int64 indices shared across batch; each modality reversed",
            "index_validation": "CUDA integer bitset and host status check in both passes",
            "layout": "contiguous",
            "mixed_dtypes": ["bf16", "fp32", "fp32"],
            "output_dtype": "text dtype",
            "reduction_order": "none; globally unique destination rows",
            "split_policy": "interleaved text/video/audio with every 17th row omitted",
            "validation_timed": True,
        },
        make_case=_make_case,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    report = run_benchmark(args)
    text = harness.markdown(
        report,
        title="Packed index copy benchmark",
        shape_header="BxSxD",
        inputs=". Outputs, all three input gradients, and inference outputs pass bitwise checks "
        "against eager PyTorch before timing.\n\n"
        "Sequence rows interleave text/video/audio and omit every 17th row as a zero hole. "
        "Each modality's shared int64 indices are reversed to exercise unsorted indices. "
        "The mixed profile uses BF16 text and FP32 video/audio; output dtype follows text.",
        timing="Public wrappers are timed, including index validation and its host "
        "synchronization, allocation, and autograd dispatch as applicable to each mode. Forward "
        "uses no_grad; backward reuses a prebuilt retained graph; forward+backward creates fresh "
        "leaves and a fresh graph. All three input gradients are computed without .grad "
        "accumulation.",
        extra_note=" Elements/s counts B*S*D output elements in every mode; it is not memory "
        "bandwidth.",
        contents="backend symbols, dtype and index policies",
    )
    harness.write_report(args, report, text)


if __name__ == "__main__":
    main()
