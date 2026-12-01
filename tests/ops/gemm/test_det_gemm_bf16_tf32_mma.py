# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The pinned TF32 MMA of the FP32 GEMM on BF16 operands (``bf16_tf32_mma``).

Triton 3.7 lowers the default IEEE dot on promoted BF16 operands to ``tcgen05.mma kind::tf32``
on sm_100 and Triton 3.8 to an FP32 FMA chain. The pin names the MMA, so both emit it.
"""

import re

import pytest
import torch

from rl_engine.backends.shared.triton.gemm import det_gemm


def test_pin_refuses_operands_that_are_not_bf16():
    a = torch.zeros(4, 8, dtype=torch.float32)
    b = torch.zeros(8, 4, dtype=torch.float32)
    with pytest.raises(TypeError, match="BF16"):
        det_gemm._bf16_tf32_mma_applies(a, b)


def test_pin_does_not_apply_off_cuda():
    a = torch.zeros(4, 8, dtype=torch.bfloat16)
    b = torch.zeros(8, 4, dtype=torch.bfloat16)
    assert det_gemm._bf16_tf32_mma_applies(a, b) is False


def _sm100() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability()[0] == 10
        and det_gemm._TRITON_AVAILABLE
    )


@pytest.mark.skipif(not _sm100(), reason="needs an sm_100 NVIDIA GPU and Triton")
def test_pinned_gemm_is_the_tf32_mma_and_repeats_bitwise(monkeypatch):
    kernel = det_gemm._det_gemm_fp32_kernel
    compiled = []

    class Observed:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                handle = kernel[grid](*args, **kwargs)
                compiled.append((kwargs.get("TF32_MMA"), handle.asm["ptx"]))
                return handle

            return launch

    monkeypatch.setattr(det_gemm, "_det_gemm_fp32_kernel", Observed())
    gen = torch.Generator(device="cpu").manual_seed(0)
    a = torch.randn(300, 512, generator=gen).to(torch.bfloat16).cuda()
    w = torch.randn(256, 512, generator=gen).to(torch.bfloat16).cuda()
    first = det_gemm._triton_gemm_fp32(a, w.t(), bf16_tf32_mma=True)
    again = det_gemm._triton_gemm_fp32(a, w.t(), bf16_tf32_mma=True)
    assert torch.equal(first, again)
    pinned, ptx = compiled[0]
    assert pinned is True
    assert "kind::tf32" in ptx
    assert not re.search(r"fma\.rn\.f32", ptx)
    exact = a.double() @ w.double().t()
    assert float((first.double() - exact).norm() / exact.norm()) < 1e-4
