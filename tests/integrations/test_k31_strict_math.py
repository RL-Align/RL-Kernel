# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 shared strict math: the invariances the trainer/rollout equality relies on.

CPU tests cover the PyTorch parts (trees, indexer logits, sparse attention, MXFP4 dequant, slot
combine). The det-GEMM and the CUDA kernels are checked by the CUDA-only tests at the end.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.integrations.common import kimi_k31_strict_env as env
from rl_engine.integrations.common import kimi_k31_strict_math as sm


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16)
    return t


def test_v4_contract_binds_every_full_group_and_v3_leaves_them_native():
    v3 = env.backend_names({env.STRICT: "1", env.ARITH: "v3"})
    v4 = env.backend_names({env.STRICT: "1", env.ARITH: "v4"})
    for op in env.FULL_GROUPS:
        assert v3[op] == "native"
        assert v4[op] == "cuda"
        assert env.profile_id(op, "cuda", "v4")
    for op in set(env.OP_GROUPS) - set(env.FULL_GROUPS):
        assert v3[op] == v4[op]


def test_fixed_tree_matches_pairwise_rank_order():
    g = torch.Generator().manual_seed(0)
    parts = [torch.randn(5, 64, generator=g).to(torch.bfloat16) for _ in range(8)]
    level = [((parts[i].float() + parts[i + 1].float()).to(torch.bfloat16)) for i in range(0, 8, 2)]
    level = [((level[i].float() + level[i + 1].float()).to(torch.bfloat16)) for i in range(0, 4, 2)]
    want = (level[0].float() + level[1].float()).to(torch.bfloat16)
    assert torch.equal(_bits(sm.fixed_tree(parts)), _bits(want))
    with pytest.raises(ValueError):
        sm.fixed_tree(parts[:3])


def test_indexer_logits_are_row_and_key_chunk_invariant():
    g = torch.Generator().manual_seed(1)
    t, h, d, s = 13, 4, 16, 37
    q, k = torch.randn(t, h, d, generator=g), torch.randn(s, d, generator=g)
    w = torch.randn(t, h, generator=g).abs()
    q8, w_eff = sm.indexer_quantize_q(q, w)
    k8, ksc = sm.indexer_quantize_k(k)
    ks = torch.zeros(t, dtype=torch.int64)
    ke = torch.arange(s - t + 1, s + 1)
    full = sm.indexer_logits_tree(q8, w_eff, k8, ksc, ks, ke, row_chunk=8, key_chunk=4096)
    other = sm.indexer_logits_tree(q8, w_eff, k8, ksc, ks, ke, row_chunk=3, key_chunk=5)
    assert torch.equal(_bits(full), _bits(other))
    # one row alone (a decode step) gives the same bits as inside the packed table
    one = sm.indexer_logits_tree(q8[6:7], w_eff[6:7], k8, ksc, ks[6:7], ke[6:7])
    assert torch.equal(_bits(one[0]), _bits(full[6]))


def test_sparse_attention_is_row_and_chunk_invariant():
    g = torch.Generator().manual_seed(2)
    t, s, h, dq, dv = 9, 21, 3, 8, 4
    q = torch.randn(t, h, dq, generator=g)
    k = torch.randn(s, h, dq, generator=g)
    v = torch.randn(s, h, dv, generator=g)
    idx = torch.full((t, 16), -1, dtype=torch.int32)
    for i in range(t):
        n = 1 + (i * 5) % 16
        idx[i, :n] = torch.randperm(s, generator=g)[:n].to(torch.int32)
    a = sm.sparse_attention(q, k, v, idx, scale=0.3, chunk=1)
    b = sm.sparse_attention(q, k, v, idx, scale=0.3, chunk=8)
    assert torch.equal(_bits(a), _bits(b))
    # a decode row over a gathered history equals the packed row
    one = sm.sparse_attention(q[4:5], k, v, idx[4:5], scale=0.3)
    assert torch.equal(_bits(one[0]), _bits(a[4]))


def test_sparse_attention_autograd_matches_forward_and_has_grads():
    g = torch.Generator().manual_seed(3)
    q = torch.randn(5, 2, 8, generator=g, requires_grad=True)
    k = torch.randn(7, 2, 8, generator=g, requires_grad=True)
    v = torch.randn(7, 2, 4, generator=g, requires_grad=True)
    idx = torch.tensor([[0, -1], [1, 0], [2, 1], [3, 0], [4, 2]], dtype=torch.int32)
    o = sm.sparse_attention_autograd(q, k, v, idx, scale=0.5)
    assert torch.equal(_bits(o.detach()), _bits(sm.sparse_attention(q, k, v, idx, scale=0.5)))
    o.sum().backward()
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert torch.all(k.grad[5:] == 0)


def test_mxfp4_dequant_values():
    # byte 0x21: low nibble 1 (0.5), high nibble 2 (1.0); scale 127 -> 2^0, 128 -> 2^1
    packed = torch.full((2, 16), 0x21, dtype=torch.uint8)
    scale = torch.tensor([[127], [128]], dtype=torch.uint8)
    w = sm.dequant_mxfp4(packed, scale, 32)
    assert w.dtype == torch.bfloat16 and w.shape == (2, 32)
    assert w[0, 0] == 0.5 and w[0, 1] == 1.0 and w[1, 0] == 1.0 and w[1, 1] == 2.0
    neg = sm.dequant_mxfp4(
        torch.full((1, 16), 0x9F, dtype=torch.uint8), torch.tensor([[127]], dtype=torch.uint8), 32
    )
    assert neg[0, 0] == -6.0 and neg[0, 1] == -0.5


def test_combine_slots_is_sequential_fp32_with_one_rounding():
    g = torch.Generator().manual_seed(4)
    out = torch.randn(3, 16, 8, generator=g).to(torch.bfloat16)
    w = torch.rand(3, 16, generator=g)
    acc = out[:, 0].float() * w[:, :1]
    for s in range(1, 16):
        acc = acc + out[:, s].float() * w[:, s : s + 1]
    assert torch.equal(_bits(sm.combine_slots(out, w)), _bits(acc.to(torch.bfloat16)))


def test_expert_plan_orders_rows_by_expert_then_token_slot():
    ids = torch.tensor([[3, 1], [1, 3], [5, 1]])
    plan = sm.expert_plan(ids, 0, 4)
    assert [e for e, _, _ in plan] == [1, 3]
    e1 = plan[0]
    assert e1[1].tolist() == [0, 1, 2] and e1[2].tolist() == [1, 0, 1]


def _ext():
    from rl_engine.backends.extension import _C

    return _C


def _has_det_gemm() -> bool:
    try:
        from rl_engine.backends.extension import _C
    except Exception:  # pragma: no cover
        return False
    return torch.cuda.is_available() and hasattr(_C, "det_gemm_fwd_rhs_transposed")


@pytest.mark.skipif(not _has_det_gemm(), reason="needs CUDA and rl_engine._C")
def test_det_tree_linear_is_row_invariant_and_tp_subtree_consistent():
    torch.manual_seed(0)
    x = torch.randn(37, 3072, device="cuda").to(torch.bfloat16)
    w = torch.randn(64, 3072, device="cuda").to(torch.bfloat16)
    full = sm.det_tree_linear(x, w)
    assert torch.equal(_bits(sm.det_tree_linear(x[5:6], w)[0]), _bits(full[5]))
    # TP8 row-parallel: K slices of 384 are subtrees of the 96-leaf midpoint tree
    parts = [
        sm.det_tree_linear(
            x[:, i * 384 : (i + 1) * 384].contiguous(), w[:, i * 384 : (i + 1) * 384].contiguous()
        )
        for i in range(8)
    ]
    assert torch.equal(_bits(sm.fixed_tree(parts)), _bits(full))


def _all_mxfp4_codes():
    """Every nibble under every valid E8M0 code (255 is NaN): ``[255, 16]`` bytes, a block a row."""
    lo = torch.arange(16, dtype=torch.uint8)
    return (lo | (lo.flip(0) << 4)).expand(255, 16).contiguous(), torch.arange(
        255, dtype=torch.uint8
    )[:, None]


def test_mxfp4_reference_equals_the_weight_operator_reference():
    from rl_engine.reference.moe.mxfp4_weight_dequant import mxfp4_dequant_bf16

    packed, scales = _all_mxfp4_codes()
    got = sm.dequant_mxfp4_reference(packed, scales, 32)
    want = mxfp4_dequant_bf16(packed, scales)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(_ext(), "k31_mxfp4_dequant_indexed"),
    reason="needs CUDA and the K3.1 MXFP4 operators",
)
def test_mxfp4_indexed_kernel_equals_both_references():
    packed, scales = _all_mxfp4_codes()
    rows = 255
    packed = torch.stack([packed, packed.roll(1, 0), packed.flip(1)])
    scales = torch.stack([scales, scales.roll(1, 0), scales])
    index = torch.tensor([2, -1, 0, 1])
    out = torch.full((4, rows, 32), 7.0, dtype=torch.bfloat16, device="cuda")
    got = _ext().k31_mxfp4_dequant_indexed(packed.cuda(), scales.cuda(), index.cuda(), out)
    assert got.data_ptr() == out.data_ptr()
    assert bool((got[1] == 7).all())  # a negative index leaves its block unwritten
    for g, e in ((0, 2), (2, 0), (3, 1)):
        want = sm.dequant_mxfp4_reference(packed[e], scales[e], 32)
        assert torch.equal(got[g].cpu().view(torch.int16), want.view(torch.int16))
    if torch.cuda.get_device_capability() == (9, 0):  # the weight operator serves SM90 only
        want = _ext().k31_mxfp4_dequant_bf16(packed.cuda(), scales.cuda())
        assert torch.equal(got[0].view(torch.int16), want[2].view(torch.int16))
