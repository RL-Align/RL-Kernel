# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The FP32-output LM-head backward must accumulate in FP32.

Regression for the #1084 review finding: casting the upstream gradient to BF16
before the reduction drops small terms, so a cancellation like [1 + 2**-9, -1]
yielded dX = 0 instead of 2**-9.
"""

from types import SimpleNamespace

import torch

from rl_engine.backends.cuda.embedding import lm_head as m


def test_fp32_backward_preserves_cancellation(monkeypatch):
    monkeypatch.setattr(m, "record_backward", lambda *a, **k: None)

    hidden = torch.ones(1, 4, dtype=torch.bfloat16)
    weight = torch.ones(2, 4, dtype=torch.bfloat16)  # [N=2, K=4]
    # Upstream gradient arrives in FP32 (output_fp32=True).
    grad_output = torch.tensor([[1.0 + 2 ** -9, -1.0]], dtype=torch.float32)
    ctx = SimpleNamespace(
        output_fp32=True,
        has_bias=False,
        needs_input_grad=(True, True, False),
        saved_tensors=(hidden, weight, torch.empty(0)),
    )

    grad_hidden, grad_weight, grad_bias, _ = m._SM90LMHeadFunction.backward(ctx, grad_output)

    # dX = grad @ weight = (1 + 2**-9) - 1 = 2**-9, per hidden column.
    expect = torch.full((1, 4), 2.0 ** -9, dtype=torch.float32)
    assert torch.allclose(grad_hidden.float(), expect, rtol=1e-3, atol=0)
    # dWeight = grad^T @ hidden, also nonzero.
    assert grad_weight is not None and torch.isfinite(grad_weight).all()
    assert grad_bias is None
