# SPDX-License-Identifier: Apache-2.0
"""ARITH=v2 dense linears with the cast in the GEMM epilogue (INK-56 O1.1).

``det_linear`` under the ``tc`` backend uses ink56-moe-kernels'
``FAST_LINEAR_OPS``: BF16 (or FP32) straight from the kernel instead of an
FP32 GEMM result cast by PyTorch. Same accumulation, rounded once, so the
model's bits must not change: checked end to end on the tiny config, forward
and backward.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="bitwise across tile widths is an SM100 property",
)


def _model():
    from rl_engine.models.inkling2.strict import (
        StrictInkling2Config,
        StrictInkling2Model,
        random_weights,
    )

    config = StrictInkling2Config(
        hidden=256,
        vocab_size=512,
        valid_vocab=500,
        n_heads=4,
        n_kv_heads=2,
        head_dim=128,
        d_rel=16,
        rel_extent=1024,
        sliding_window=40,
        num_experts=16,
        moe_hidden=128,
        gate_rank=16,
    )
    return StrictInkling2Model(random_weights(config, device="cuda", seed=7))


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32)


def _run(model, doc, grad_params):
    targets = torch.cat((doc[1:], doc.new_full((1,), -100)))
    for p in grad_params:
        p.grad = None
        p.requires_grad_(True)
    try:
        out = model.forward_full(doc, torch.arange(len(doc), device="cuda"), targets=targets)
        out.logprob.sum().backward()
        return out, [p.grad.clone() for p in grad_params]
    finally:
        for p in grad_params:
            p.requires_grad_(False)
            p.grad = None


def test_epilogue_cast_keeps_v2_bits(monkeypatch):
    from rl_engine.models.inkling2.dense_linear import (
        FAST_GEMM_KERNEL_ID,
        FAST_LINEAR_KERNEL_ID,
        fast_gemm_fp32,
    )
    from rl_engine.models.inkling2.strict import ops

    monkeypatch.setenv("RL_KERNEL_INKLING2_ARITH", "v2")
    model = _model()
    gen = torch.Generator().manual_seed(11)
    doc = torch.randint(0, 500, (90,), generator=gen).cuda()
    layer = model.weights.layers[3]
    params = [layer.wq, layer.wo, layer.router]
    try:
        ops._register_tc()  # with the fused-cast linear ops
        fused, fused_grads = _run(model, doc, params)
        assert "gemm=" + FAST_LINEAR_KERNEL_ID in fused.evidence["records"][0]["kernel"]
        ops.register_gemm_backend("tc", fast_gemm_fp32, FAST_GEMM_KERNEL_ID)  # FP32 + cast
        plain, plain_grads = _run(model, doc, params)
        assert "gemm=" + FAST_GEMM_KERNEL_ID in plain.evidence["records"][0]["kernel"]
    finally:
        ops._register_tc()
    assert torch.equal(_bits(fused.logprob), _bits(plain.logprob))
    for a, b in zip(fused_grads, plain_grads, strict=True):
        assert torch.equal(a, b)
