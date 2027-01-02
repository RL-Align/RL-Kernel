# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The deterministic FFN input gradient must route through the naive det_gemm.

Regression for the review finding on #1078: `ffn.py::_linear_da` previously
passed `_C.det_gemm_fwd` (which can take the tensor-core/TMA path for aligned
shapes), bypassing the naive deterministic dX route that `_DetLinearFn.backward`
relies on.
"""

import torch

import rl_engine.backends.cuda.ffn.ffn as ffn


def test_linear_da_routes_through_naive_det_gemm(monkeypatch):
    seen = {}

    def fake_input_gradient(grad_output, weight, *, native_op=None):
        seen["native_op"] = native_op
        seen["shapes"] = (tuple(grad_output.shape), tuple(weight.shape))
        return grad_output

    monkeypatch.setattr(ffn, "det_gemm_linear_input_gradient", fake_input_gradient)

    grad = torch.zeros(2, 4)
    weight = torch.zeros(4, 3)
    out = ffn._linear_da(grad, weight, disable_split_k=True)

    assert out is grad
    # The input gradient must use the naive kernel, not the TC-capable fwd.
    assert seen["native_op"] is ffn._C.det_gemm_fwd_naive
    assert seen["native_op"] is not getattr(ffn._C, "det_gemm_fwd", None)
