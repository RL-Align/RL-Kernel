# SPDX-License-Identifier: Apache-2.0
"""gfx942 midpoint trees must support non-power-of-two token reductions."""

import pytest
import torch

from rl_engine.backends.rocm.gemm.det_gemm import det_gemm_backend_id
from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
from rl_engine.backends.shared.triton.gemm import det_gemm
from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_tree_gemm

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm GPU"
)


def tree(a, b):
    def dot(lo, hi):
        if hi - lo <= 32:
            return (a[:, lo:hi].float() @ b[lo:hi].float()).bfloat16()
        mid = lo + (hi - lo) // 2
        return dot(lo, mid) + dot(mid, hi)

    return dot(0, a.shape[1])


def bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("k", [65, 131, 1537])
def test_ragged_forward_inference_and_lm_head_wgrad(k):
    torch.manual_seed(131)
    a = torch.randn(5, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, 17, device="cuda", dtype=torch.bfloat16)
    expected = tree(a, b)
    bits(_triton_tree_gemm(a, b), expected)
    with torch.inference_mode():
        bits(_triton_tree_gemm(a, b), expected)
    hidden = torch.randn(k, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(k, 32, device="cuda", dtype=torch.bfloat16)
    TritonLMHeadOp()(hidden, weight).backward(grad)
    bits(weight.grad, tree(grad.t(), hidden.detach()))


@pytest.fixture
def gfx950():
    if det_gemm._device_arch(torch.cuda.current_device()) != "gfx950":
        pytest.skip("only gfx950 evaluates the tree in one launch")
    torch.manual_seed(131)


def test_one_launch_equals_the_launches_per_level(gfx950, monkeypatch):
    # Large tiles, strided views, and a K with nodes of 32 values, which the tree does not split.
    a = torch.randn(2081, 1296, device="cuda", dtype=torch.bfloat16).t()
    b = torch.randn(2048, 2081, device="cuda", dtype=torch.bfloat16).t()
    expected = _triton_tree_gemm(a, b, fused=False)
    monkeypatch.setattr(det_gemm, "_tree_leaf_config", None)  # the launches per level need it
    bits(_triton_tree_gemm(a, b), expected)
    bits(_triton_tree_gemm(a, b, transpose_output=True), expected.t())
    assert det_gemm_backend_id() == "rlkernel.det_gemm.triton_tree_gfx950.v1"


# products of about 2**-150, 2**-134 and 2**126
@pytest.mark.parametrize("scale", (2.0**-75, 2.0**-67, 2.0**63))
def test_a_leaf_is_a_chain_of_fused_multiply_adds(gfx950, scale):
    a, b = ((torch.randn(shape) * scale).bfloat16() for shape in ((256, 32), (32, 256)))
    a[0], b[:, 0] = -0.0, 1.0
    total = torch.zeros(256, 256, dtype=torch.float64)
    for k in range(32):  # FP64 holds each product, and its sums round to FP32 like one operation
        total = (total + a[:, k, None].double() * b[k].double()).float().double()
    bits(_triton_tree_gemm(a.cuda(), b.cuda()), total.float().bfloat16().cuda())


def test_out_is_written_directly_unless_it_overlaps_an_input(gfx950):
    a = torch.randn(1296, 1296, device="cuda", dtype=torch.bfloat16)
    expected, out = _triton_tree_gemm(a, a), torch.empty_like(a)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    _triton_tree_gemm(a, a, out=out)
    assert torch.cuda.max_memory_allocated() == before
    bits(out, expected)
    _triton_tree_gemm(a, a, out=a)
    bits(a, expected)
