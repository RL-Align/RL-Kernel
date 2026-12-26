# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""QW4-67: one routed expert, separate weight storage and P5 kernel comparisons."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor
from torch.nn.functional import silu

from rl_engine.moe.contract import ExpertBatch
from rl_engine.moe.mx_format import mx_dequantize, mx_quantize
from rl_engine.moe.oracle import routed_expert_forward


def _check_inputs(x: Tensor, gate_up: Tensor, down: Tensor) -> None:
    for tensor in (x, gate_up, down):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cpu"
            or tensor.dtype != torch.bfloat16
        ):
            raise TypeError("expected CPU BF16 inputs")
        if tensor.ndim != 2 or not tensor.numel():
            raise ValueError("expected nonempty matrices")
        if not torch.isfinite(tensor).all():
            raise ValueError("non-finite expert input")
    _, hidden = x.shape
    ffn = down.shape[1]
    if gate_up.shape != (2 * ffn, hidden) or down.shape != (hidden, ffn):
        raise ValueError("expected x [M,H], gate_up [2F,H] and down [H,F]")


def _output_drift(actual: Tensor, reference: Tensor) -> dict:
    delta = actual.double() - reference.double()
    if not torch.isfinite(delta).all():
        raise ValueError("non-finite expert output")
    changed = actual.contiguous().view(torch.int16) != reference.contiguous().view(torch.int16)
    return {
        "changed_bf16_words": changed.sum().item(),
        "max_abs_error": delta.abs().max().item(),
        "rmse": delta.square().mean().sqrt().item(),
    }


def _expert(x: Tensor, gate_up: Tensor, down: Tensor) -> Tensor:
    # Unit route, no shared expert. Use the same FP32 products and BF16
    # intermediate/output rounding for all three weight formats.
    gate, up = (x.float() @ gate_up.float().T).chunk(2, dim=1)
    hidden = (silu(gate) * up).bfloat16()
    return (hidden.float() @ down.float().T).bfloat16()


@torch.no_grad()
@torch.autocast("cpu", enabled=False)
def compare_expert_weights(x: Tensor, gate_up: Tensor, down: Tensor) -> dict:
    """Measure MXFP8 and MXFP4 storage against identical BF16 source weights on CPU.

    Use post-dispatch inputs [M,H], concatenated gate and up [2F,H], and down
    [H,F]. Counts include MX scales and exclude workspace, activations and caches.
    """
    _check_inputs(x, gate_up, down)
    rows, hidden = x.shape
    ffn = down.shape[1]
    reference = _expert(x, gate_up, down)
    report = {
        "comparison_only": True,
        "backend": "cpu",
        "rows": rows,
        "hidden": hidden,
        "ffn": ffn,
        "output_elements": reference.numel(),
        "bf16_weight_bytes": gate_up.nbytes + down.nbytes,
    }
    for name, fmt in (("mxfp8", "e4m3"), ("mxfp4", "e2m1")):
        w1, w2 = mx_quantize(gate_up, fmt), mx_quantize(down, fmt)
        candidate = _expert(x, mx_dequantize(w1), mx_dequantize(w2))
        report[name] = {
            "weight_bytes": sum(w.codes.nbytes + w.scales.nbytes for w in (w1, w2)),
            **_output_drift(candidate, reference),
        }
    return report


def _prepare_expert(x: Tensor, gate_up: Tensor, down: Tensor) -> ExpertBatch:
    _check_inputs(x, gate_up, down)
    rows, hidden = x.shape
    ffn = down.shape[1]
    if hidden % 128 or ffn % 128:
        raise ValueError("SM90 requires H and F to be multiples of 128")
    return ExpertBatch(
        # Quantization can preserve strides, but the kernel requires packed rows.
        x=x.contiguous(),
        expert_offsets=torch.tensor([0, rows], dtype=torch.int32, device=x.device),
        p_s=torch.ones(rows, dtype=torch.float32, device=x.device),
        w1=mx_quantize(gate_up.contiguous().unsqueeze(0), "e2m1"),
        w2=mx_quantize(down.contiguous().unsqueeze(0), "e2m1"),
        lora=None,
        output_slot=torch.arange(rows, dtype=torch.int32, device=x.device),
    )


@torch.inference_mode()
def compare_sm90_expert(x: Tensor, gate_up: Tensor, down: Tensor) -> dict:
    """Compare MXFP8 activations × MXFP4 weights on a single unit-weight route.

    Supply CPU BF16 matrices [M,H], [2F,H] and [H,F]. Both paths use the P5
    clamped SwiGLU and re-quantize its BF16 output. This measures kernel drift
    against the serial P5 oracle, independently of Qwen4 rollout accuracy.
    """
    from rl_engine.moe.backends.sm90_fused_mlp import Sm90FusedMoeMlp

    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        raise RuntimeError("an SM90 CUDA device is required")
    backend = Sm90FusedMoeMlp()
    batch = _prepare_expert(x, gate_up, down)
    reference, _ = routed_expert_forward(batch)
    candidate = replace(batch, numeric_profile=backend.numeric_profile).to("cuda")
    output = backend.forward(candidate, mx_quantize(batch.x, "e4m3").to("cuda"))
    if not output.is_cuda or output.dtype != torch.bfloat16 or output.shape != x.shape:
        raise RuntimeError("expected a CUDA BF16 expert output of shape [M,H]")
    actual = output.cpu()
    return {
        "comparison_only": True,
        "path": "P5 MXFP8 x MXFP4 clamped SwiGLU, unit route",
        "reference_profile": batch.numeric_profile,
        "candidate_profile": candidate.numeric_profile,
        "backend": backend.name,
        "output_elements": actual.numel(),
        **_output_drift(actual, reference),
    }
