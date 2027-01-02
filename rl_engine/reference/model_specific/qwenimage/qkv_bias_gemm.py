# SPDX-License-Identifier: Apache-2.0
"""Single-stream Qwen-Image QKV projection, RFC #386."""

import torch

from rl_engine.reference.model_specific.qwenimage.adaln_mod_projection import (
    HIDDEN,
    _ReferenceLinear,
)


def validate_qkv(x, weight, bias):
    if not all(
        isinstance(t, torch.Tensor) and t.layout == torch.strided for t in (x, weight, bias)
    ):
        raise TypeError("expected dense x, weight and bias")
    if x.ndim != 2 or not x.size(0) or x.size(1) != HIDDEN:
        raise ValueError("x must be nonempty [M,3072]")
    if weight.shape != (3 * HIDDEN, HIDDEN) or bias.shape != (3 * HIDDEN,):
        raise ValueError("expected packed weight [9216,3072] and bias [9216]")
    if x.dtype not in (torch.float32, torch.bfloat16) or not x.dtype == weight.dtype == bias.dtype:
        raise TypeError("expected matching float32 or bfloat16 tensors")
    if not x.device == weight.device == bias.device:
        raise ValueError("expected a single device")


class QwenImageQKVBiasGemmReference:
    """CPU accuracy oracle. Evaluate three independent FP32 projections."""

    op_class = "reduction"
    kernel_id = "pytorch.qwenimage.qkv_bias_gemm.reference"

    def forward_fp32(self, x, weight, bias):
        validate_qkv(x, weight, bias)
        if x.device.type != "cpu":
            raise ValueError("reference requires CPU tensors")
        with torch.autocast("cpu", enabled=False):
            rows = x.float()
            # Cast before splitting so dX combines all three branches in FP32.
            weights = weight.float().chunk(3)
            biases = bias.float().chunk(3)
            return torch.cat(
                [_ReferenceLinear.apply(rows, w, b) for w, b in zip(weights, biases, strict=True)],
                dim=-1,
            )

    def forward(self, x, weight, bias):
        return self.forward_fp32(x, weight, bias).to(x.dtype)

    __call__ = forward
