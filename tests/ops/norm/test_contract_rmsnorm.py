# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 RMSNorm contract (RFC #924 item 08): cast order, accuracy, batch invariance.

CPU tests run the golden path. CUDA tests qualify the existing kernels for every K3.1 norm width
and both cast orders; they skip without a GPU and the compiled extension.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators.embedding_norm import RMSNormContract
from rl_engine.ops.norm.contract_rmsnorm import contract_rms_norm

ORDERS = ("round_then_weight", "fp32_epilogue")
# (width, eps) of every in-scope K3.1 norm site.
K31_NORMS = {
    "hidden": (7168, 1e-5),
    "q_a_layernorm": (1536, 1e-6),
    "kv_a_layernorm": (512, 1e-6),
    "routed_expert_norm": (3584, 1e-5),
}


def _has_cuda_rmsnorm() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except ImportError:  # pragma: no cover
        return False
    return _EXT_AVAILABLE and all(
        hasattr(_C, n) for n in ("rmsnorm_forward", "rmsnorm_backward_dx")
    )


needs_cuda = pytest.mark.skipif(not _has_cuda_rmsnorm(), reason="needs CUDA + rmsnorm kernels")


def _has_k31_kernel() -> bool:
    if not _has_cuda_rmsnorm():
        return False
    from rl_engine.backends.extension import _C

    return hasattr(_C, "k31_rmsnorm_forward") and hasattr(_C, "k31_rmsnorm_backward_dx")


needs_k31 = pytest.mark.skipif(not _has_k31_kernel(), reason="needs the k31_rmsnorm kernels")
# Both CUDA implementations: the existing row-tree kernel (chain stand-in) and k31-rmsnorm-v1.
CUDA_IMPLS = [
    pytest.param("cuda", marks=needs_cuda, id="row_tree"),
    pytest.param("k31", marks=needs_k31, id="k31"),
]


def _inputs(rows, hidden, *, seed=0, device="cpu", outliers=True):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, hidden, generator=gen) * 3.0
    if outliers:  # residual streams have a few large channels
        x[:, :: max(1, hidden // 16)] *= 40.0
    w = 1.0 + 0.25 * torch.randn(hidden, generator=gen)
    return x.to(torch.bfloat16).to(device), w.to(torch.bfloat16).to(device)


def _ordered(t: torch.Tensor) -> torch.Tensor:
    bits = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def ulp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance in BF16 ulps (sign-magnitude bit patterns mapped to a total order)."""
    return (_ordered(a.cpu()) - _ordered(b.cpu())).abs()


def _ref64(x, w, eps):
    x64 = x.double()
    r = torch.rsqrt(x64.square().mean(-1, keepdim=True) + eps)
    return x64 * r * w.double()


def _nemo_kimi_rmsnorm(x, w, eps):
    """NeMo AutoModel ``kimi_k3.situ._rms_norm_core`` verbatim (the trainer reference)."""
    input_dtype = x.dtype
    h = x.to(torch.float32)
    variance = h.pow(2).mean(-1, keepdim=True)
    h = h * torch.rsqrt(variance + eps)
    return w * h.to(input_dtype)


def _contract(hidden, eps, order):
    return RMSNormContract(hidden=hidden, eps=eps, cast_order=order)


# --------------------------------------------------------------------------- CPU / golden


def test_golden_round_then_weight_matches_nemo_reference():
    x, w = _inputs(64, 7168)
    y = contract_rms_norm(x, w, contract=_contract(7168, 1e-5, "round_then_weight"), impl="golden")
    d = ulp(y, _nemo_kimi_rmsnorm(x, w, 1e-5))
    # Only the FP32 reduction order of mean(x^2) differs (fixed 32-wide chunks vs torch.mean).
    assert int(d.max()) <= 1
    assert float((d > 0).float().mean()) < 0.01


def test_cast_orders_are_distinct_contracts():
    x, w = _inputs(256, 7168, seed=1)
    a = contract_rms_norm(x, w, contract=_contract(7168, 1e-5, ORDERS[0]), impl="golden")
    b = contract_rms_norm(x, w, contract=_contract(7168, 1e-5, ORDERS[1]), impl="golden")
    d = ulp(a, b)
    assert int(d.max()) == 1  # never more than one ulp apart ...
    assert float((d > 0).float().mean()) > 0.01  # ... but they disagree on many elements


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("site", sorted(K31_NORMS))
def test_golden_accuracy_vs_fp64(site, order):
    hidden, eps = K31_NORMS[site]
    x, w = _inputs(32, hidden, seed=2)
    y = contract_rms_norm(x, w, contract=_contract(hidden, eps, order), impl="golden")
    d = ulp(y, _ref64(x, w, eps).to(torch.bfloat16))
    # fp32_epilogue rounds once (<= 1 ulp from the correctly rounded value);
    # round_then_weight rounds twice.
    assert int(d.max()) <= (1 if order == "fp32_epilogue" else 2)


@pytest.mark.parametrize("order", ORDERS)
def test_golden_rows_are_batch_invariant(order):
    c = _contract(7168, 1e-5, order)
    x, w = _inputs(48, 7168, seed=3)
    full = contract_rms_norm(x, w, contract=c, impl="golden")
    single = torch.cat(
        [contract_rms_norm(x[i : i + 1], w, contract=c, impl="golden") for i in range(48)]
    )
    packed = contract_rms_norm(x.view(2, 24, 7168), w, contract=c, impl="golden").view(48, 7168)
    assert torch.equal(full, single) and torch.equal(full, packed)


@pytest.mark.parametrize("order", ORDERS)
def test_golden_backward_vs_fp64(order):
    hidden, eps = 512, 1e-6
    x, w = _inputs(16, hidden, seed=4, outliers=False)
    gen = torch.Generator().manual_seed(5)
    dy = torch.randn(16, hidden, generator=gen).to(torch.bfloat16)
    x1, w1 = x.clone().requires_grad_(), w.clone().requires_grad_()
    contract_rms_norm(x1, w1, contract=_contract(hidden, eps, order), impl="golden").backward(dy)
    x2, w2 = x.double().requires_grad_(), w.double().requires_grad_()
    _ref64(x2, w2, eps).backward(dy.double())
    torch.testing.assert_close(x1.grad.double(), x2.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w1.grad.double(), w2.grad, rtol=2e-2, atol=2e-1)


def test_impl_selection_fails_closed():
    c = _contract(8, 1e-5, "fp32_epilogue")
    x, w = _inputs(2, 8)
    with pytest.raises(ValueError, match="impl"):
        contract_rms_norm(x, w, contract=c, impl="triton")
    with pytest.raises(RuntimeError, match="CUDA"):
        contract_rms_norm(x, w, contract=c, impl="cuda")
    with pytest.raises(ValueError, match="x must be"):
        contract_rms_norm(x.float(), w, contract=c, impl="golden")


# --------------------------------------------------------------------------- CUDA


@pytest.mark.parametrize("impl", CUDA_IMPLS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("site", sorted(K31_NORMS))
def test_cuda_matches_golden_and_fp64(site, order, impl):
    hidden, eps = K31_NORMS[site]
    c = _contract(hidden, eps, order)
    other = "fp32_epilogue" if order == "round_then_weight" else "round_then_weight"
    x, w = _inputs(512, hidden, seed=6, device="cuda")
    y = contract_rms_norm(x, w, contract=c, impl=impl)
    g = contract_rms_norm(x, w, contract=c, impl="golden")
    g_other = contract_rms_norm(x, w, contract=_contract(hidden, eps, other), impl="golden")
    assert y.dtype == torch.bfloat16 and y.shape == x.shape
    # Same formula; only the FP32 reduction tree and the rstd rounding differ from the golden.
    # One FP32 ulp of rstd can move bf16(x * rstd) by one ulp, which the second rounding of
    # round_then_weight can turn into two.
    d_same = ulp(y, g)
    assert int(d_same.max()) <= (1 if order == "fp32_epilogue" else 2)
    # Pin cast-order separation: a max-ulp bound of <=2 alone would not catch an ignored or
    # swapped cast_order because the two orders differ by at most 1 ulp per element, but they
    # disagree on ~25% of elements while the matching order agrees on >99%.
    assert float((d_same > 0).float().mean()) < 0.01
    assert float((ulp(y, g_other) > 0).float().mean()) > 0.1
    assert int(ulp(y, _ref64(x, w, eps).to(torch.bfloat16)).max()) <= (
        1 if order == "fp32_epilogue" else 2
    )


@pytest.mark.parametrize("impl", CUDA_IMPLS)
def test_cuda_cast_orders_are_distinct(impl):
    """Both CUDA impls separate round_then_weight from fp32_epilogue (same rstd, <=1 ulp)."""
    x, w = _inputs(256, 7168, seed=1, device="cuda")
    a = contract_rms_norm(x, w, contract=_contract(7168, 1e-5, ORDERS[0]), impl=impl)
    b = contract_rms_norm(x, w, contract=_contract(7168, 1e-5, ORDERS[1]), impl=impl)
    d = ulp(a, b)
    assert int(d.max()) == 1
    assert float((d > 0).float().mean()) > 0.1


@needs_cuda
def test_cuda_fp32_epilogue_is_the_existing_kernel():
    from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_cuda

    x, w = _inputs(300, 7168, seed=7, device="cuda")
    y = contract_rms_norm(x, w, contract=_contract(7168, 1e-5, "fp32_epilogue"), impl="cuda")
    assert torch.equal(y, rmsnorm_cuda(x, w, eps=1e-5))


@pytest.mark.parametrize("impl", CUDA_IMPLS)
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("site", sorted(K31_NORMS))
def test_cuda_forward_and_dx_batch_invariant(site, order, impl):
    """Decode (one row), prefill, packed and padded layouts give the same bytes per token."""
    hidden, eps = K31_NORMS[site]
    c = _contract(hidden, eps, order)
    x, w = _inputs(96, hidden, seed=8, device="cuda")
    dy, _ = _inputs(96, hidden, seed=9, device="cuda", outliers=False)

    def run(xs, dys):
        xs = xs.clone().requires_grad_()
        y = contract_rms_norm(xs, w, contract=c, impl=impl)
        (dx,) = torch.autograd.grad(y, xs, dys)
        return y, dx

    y_full, dx_full = run(x, dy)
    rows = [run(x[i : i + 1], dy[i : i + 1]) for i in (0, 17, 95)]
    for k, i in enumerate((0, 17, 95)):
        assert torch.equal(rows[k][0], y_full[i : i + 1])
        assert torch.equal(rows[k][1], dx_full[i : i + 1])
    # Packed [1, 96, H] vs padded [2, 64, H] (two docs of 40 and 56 tokens, junk padding).
    junk, _ = _inputs(128, hidden, seed=10, device="cuda")
    padded = junk.clone().view(2, 64, hidden)
    padded[0, :40], padded[1, :56] = x[:40], x[40:]
    dy_pad = torch.zeros_like(padded)
    dy_pad[0, :40], dy_pad[1, :56] = dy[:40], dy[40:]
    y_pad, dx_pad = run(padded, dy_pad)
    assert torch.equal(torch.cat([y_pad[0, :40], y_pad[1, :56]]), y_full)
    assert torch.equal(torch.cat([dx_pad[0, :40], dx_pad[1, :56]]), dx_full)


@pytest.mark.parametrize("impl", CUDA_IMPLS)
@pytest.mark.parametrize("order", ORDERS)
def test_cuda_weight_grad_deterministic_and_padding_invariant(order, impl):
    hidden, eps = 7168, 1e-5
    c = _contract(hidden, eps, order)
    x, w = _inputs(96, hidden, seed=11, device="cuda")
    dy, _ = _inputs(96, hidden, seed=12, device="cuda", outliers=False)

    def dw(xs, dys):
        wr = w.clone().requires_grad_()
        y = contract_rms_norm(xs, wr, contract=c, impl=impl)
        (g,) = torch.autograd.grad(y, wr, dys)
        return g

    ref = dw(x, dy)
    assert torch.equal(ref, dw(x, dy))  # run-to-run
    junk, _ = _inputs(32, hidden, seed=13, device="cuda")
    # Padding rows carry zero upstream gradient; the token-order FP32 fold is unchanged.
    xs = torch.cat([x[:40], junk[:24], x[40:], junk[24:]])
    dys = torch.cat([dy[:40], torch.zeros_like(junk[:24]), dy[40:], torch.zeros_like(junk[24:])])
    assert torch.equal(ref, dw(xs, dys))
    g = w.clone().requires_grad_()
    contract_rms_norm(x, g, contract=c, impl="golden").backward(dy)
    # Both sum FP32 products and round once; only the FP32 summation order differs.
    torch.testing.assert_close(ref.float(), g.grad.float(), rtol=8e-3, atol=1e-3)
    # FP64 definition: sum(dy * n), n = x * rstd (fp32_epilogue) or bf16(x * rstd).
    x64 = x.double()
    n = x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + eps)
    if order == "round_then_weight":
        n = n.to(torch.bfloat16).double()
    expected = (dy.double() * n).sum(0)
    torch.testing.assert_close(ref.double(), expected, rtol=8e-3, atol=1e-3)


def test_golden_round_then_weight_backward_is_fp32_product_sum():
    """The golden dW is an FP32 sum of products, not a sum of BF16-rounded products."""
    c = _contract(512, 1e-6, "round_then_weight")
    x, w = _inputs(64, 512, seed=14)
    dy, _ = _inputs(64, 512, seed=15, outliers=False)
    g = w.clone().requires_grad_()
    y = contract_rms_norm(x, g, contract=c, impl="golden")
    assert torch.equal(y, _nemo_kimi_rmsnorm_with_rstd(x, w, c))  # forward bytes unchanged
    y.backward(dy)
    x32 = x.float()
    rstd = x32.square().reshape(64, -1, 32).sum(-1).sum(-1, keepdim=True) / 512
    n = (x32 * torch.rsqrt(rstd + 1e-6)).to(torch.bfloat16)
    expected = (dy.double() * n.double()).sum(0)
    torch.testing.assert_close(g.grad.double(), expected, rtol=8e-3, atol=1e-4)


def _nemo_kimi_rmsnorm_with_rstd(x, w, c):
    """NeMo formula with the contract's shape-invariant FP32 statistic.

    The statistic is shared with ``impl="golden"`` on purpose: this isolates the cast-order
    algebra (``bf16(w.float() * n.float())`` vs NeMo's BF16 ``w * n``). The statistic itself is
    checked independently by ``test_golden_round_then_weight_matches_nemo_reference`` (verbatim
    NeMo with ``torch.mean``) and ``test_golden_accuracy_vs_fp64``.
    """
    # Pre-existing module (rl_engine/reference/norm/rms_norm.py), not part of this change.
    from rl_engine.reference.norm.rms_norm import shape_invariant_rstd

    x32 = x.float()
    n = (x32 * shape_invariant_rstd(x32, c.eps).unsqueeze(-1)).to(x.dtype)
    return w * n


def test_golden_empty_input():
    c = _contract(512, 1e-6, "round_then_weight")
    x = torch.empty(0, 512, dtype=torch.bfloat16)
    w = torch.ones(512, dtype=torch.bfloat16)
    assert contract_rms_norm(x, w, contract=c, impl="golden").shape == (0, 512)


@pytest.mark.parametrize("impl", ["k31", "cuda"])
def test_cuda_impl_rejects_empty_cpu_input(impl):
    """The empty fast path must not bypass the CUDA-tensor guard."""
    c = _contract(512, 1e-6, "round_then_weight")
    x = torch.empty(0, 512, dtype=torch.bfloat16)
    w = torch.ones(512, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="needs a CUDA tensor"):
        contract_rms_norm(x, w, contract=c, impl=impl)


@pytest.mark.parametrize("impl", CUDA_IMPLS)
def test_cuda_empty_input(impl):
    c = _contract(512, 1e-6, "round_then_weight")
    x = torch.empty(0, 512, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    assert contract_rms_norm(x, w, contract=c, impl=impl).shape == (0, 512)


# --------------------------------------------------------------------------- k31-rmsnorm-v1


def _fwd_bwd(x, w, dy, c, impl):
    xg, wg = x.clone().requires_grad_(), w.clone().requires_grad_()
    y = contract_rms_norm(xg, wg, contract=c, impl=impl)
    dx, dw = torch.autograd.grad(y, (xg, wg), dy)
    return y, dx, dw


@needs_k31
@pytest.mark.parametrize("rows", [1, 7, 8, 257, 4096])
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("site", sorted(K31_NORMS))
def test_k31_kernel_is_byte_equal_to_its_golden(site, order, rows):
    """CUDA y and dx equal the PyTorch replay on GPU and CPU; dW matches the CPU left fold.

    ``_K31RMSNorm`` has dedicated CUDA kernels for forward (``y``, ``rstd``) and ``dx``, while
    ``dW`` has no dedicated ``k31`` CUDA kernel: both ``impl="k31"`` and ``impl="k31_golden"``
    share ``k31_ref.weight_grad_rows`` followed by ``reduce_rows_fp32``. GPU-vs-GPU therefore
    compares only ``y`` and ``dx`` (avoiding a self-comparison on ``dw``), while GPU-vs-CPU
    compares ``y``, ``dx`` and ``dw`` (exercising CUDA ``rstd`` + ``_C.reduce_rows_fp32_left_fold``
    against the pure-PyTorch CPU left fold).
    """
    hidden, eps = K31_NORMS[site]
    c = _contract(hidden, eps, order)
    x, w = _inputs(rows, hidden, seed=rows + hidden, device="cuda")
    dy, _ = _inputs(rows, hidden, seed=rows + 1, device="cuda", outliers=False)
    y_cuda, dx_cuda, dw_cuda = _fwd_bwd(x, w, dy, c, "k31")
    y_gpu, dx_gpu, _ = _fwd_bwd(x, w, dy, c, "k31_golden")
    assert torch.equal(y_cuda, y_gpu), "y differs from the GPU golden"
    assert torch.equal(dx_cuda, dx_gpu), "dx differs from the GPU golden"
    # Standalone CPU replay (no _C calls): checks CUDA y/dx kernels and CUDA rstd +
    # _C.reduce_rows_fp32_left_fold against pure-PyTorch CPU arithmetic at every row count.
    y_cpu, dx_cpu, dw_cpu = _fwd_bwd(x.cpu(), w.cpu(), dy.cpu(), c, "k31_golden")
    assert torch.equal(y_cuda.cpu(), y_cpu), "y differs from the CPU golden"
    assert torch.equal(dx_cuda.cpu(), dx_cpu), "dx differs from the CPU golden"
    assert torch.equal(dw_cuda.cpu(), dw_cpu), "dw differs from the CPU golden"


@needs_k31
@pytest.mark.parametrize("hidden", [8, 256, 1024, 2048, 2056, 8192, 8200, 16384])
def test_k31_kernel_other_widths(hidden):
    """Every thread-count bucket and ragged vector counts, both orders (CUDA y and dx)."""
    for order in ORDERS:
        c = _contract(hidden, 1e-5, order)
        x, w = _inputs(33, hidden, seed=hidden, device="cuda")
        dy, _ = _inputs(33, hidden, seed=hidden + 1, device="cuda", outliers=False)
        y_cuda, dx_cuda, _ = _fwd_bwd(x, w, dy, c, "k31")
        y_gpu, dx_gpu, _ = _fwd_bwd(x, w, dy, c, "k31_golden")
        assert torch.equal(y_cuda, y_gpu)
        assert torch.equal(dx_cuda, dx_gpu)


@needs_k31
@pytest.mark.parametrize("order", ORDERS)
def test_k31_kernel_within_one_ulp_of_row_tree(order):
    """A different profile: same contract, different reduction tree and rstd rounding."""
    c = _contract(7168, 1e-5, order)
    x, w = _inputs(1024, 7168, seed=21, device="cuda")
    a = contract_rms_norm(x, w, contract=c, impl="k31")
    b = contract_rms_norm(x, w, contract=c, impl="cuda")
    assert int(ulp(a, b).max()) <= (1 if order == "fp32_epilogue" else 2)


@needs_k31
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_k31_backward_rejects_cross_device_inputs():
    from rl_engine.backends.extension import _C

    x = torch.zeros(4, 512, dtype=torch.bfloat16, device="cuda:0")
    w = torch.ones(512, dtype=torch.bfloat16, device="cuda:0")
    _, rstd = _C.k31_rmsnorm_forward(x, w, 1e-6, False)
    # (dy, x, weight, rstd); each case moves exactly one tensor to cuda:1.
    with pytest.raises(RuntimeError, match="dy and rstd must be on the device of x"):
        _C.k31_rmsnorm_backward_dx(x.to("cuda:1"), x, w, rstd, False)
    with pytest.raises(RuntimeError, match="dy and rstd must be on the device of x"):
        _C.k31_rmsnorm_backward_dx(x, x, w, rstd.to("cuda:1"), False)
    with pytest.raises(RuntimeError, match="weight must be on the device of x"):
        _C.k31_rmsnorm_backward_dx(x, x, w.to("cuda:1"), rstd, False)


@needs_k31
@pytest.mark.parametrize("order", ORDERS)
def test_k31_inference_fast_path_is_byte_equal(order):
    """No-grad (rollout) calls skip autograd but run the same kernel."""
    c = _contract(1536, 1e-6, order)
    x, w = _inputs(64, 1536, seed=41, device="cuda")
    with torch.no_grad():
        fast = contract_rms_norm(x, w, contract=c, impl="k31")
    slow = contract_rms_norm(x.clone().requires_grad_(), w, contract=c, impl="k31")
    assert not fast.requires_grad and slow.requires_grad
    assert torch.equal(fast, slow.detach())


@needs_k31
def test_k31_kernel_fails_closed():
    from rl_engine.backends.extension import _C

    x = torch.zeros(4, 7168, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(7168, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="bfloat16"):
        _C.k31_rmsnorm_forward(x.float(), w, 1e-5, False)
    with pytest.raises(RuntimeError, match="multiple of 8"):
        _C.k31_rmsnorm_forward(x[:, :7].contiguous(), w[:7].contiguous(), 1e-5, False)
    with pytest.raises(RuntimeError, match="aligned"):
        _C.k31_rmsnorm_forward(x.view(-1)[1:7169].view(1, 7168), w, 1e-5, False)
    # The contract accepts H=12; the k31 profile rejects it in Python before any launch.
    c12 = RMSNormContract(hidden=12, eps=1e-5)
    with pytest.raises(ValueError, match="multiple of 8"):
        contract_rms_norm(
            torch.zeros(1, 12, dtype=torch.bfloat16, device="cuda"),
            torch.ones(12, dtype=torch.bfloat16, device="cuda"),
            contract=c12,
            impl="k31",
        )


# --------------------------------------------------------------------------- golden (CPU)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("site", sorted(K31_NORMS))
def test_k31_golden_accuracy_and_invariance(site, order):
    hidden, eps = K31_NORMS[site]
    c = _contract(hidden, eps, order)
    x, w = _inputs(48, hidden, seed=31)
    y = contract_rms_norm(x, w, contract=c, impl="k31_golden")
    assert int(ulp(y, _ref64(x, w, eps).to(torch.bfloat16)).max()) <= (
        1 if order == "fp32_epilogue" else 2
    )
    assert int(ulp(y, contract_rms_norm(x, w, contract=c, impl="golden")).max()) <= 1
    single = torch.cat(
        [contract_rms_norm(x[i : i + 1], w, contract=c, impl="k31_golden") for i in range(48)]
    )
    assert torch.equal(y, single)


@pytest.mark.parametrize("order", ORDERS)
def test_k31_golden_backward_vs_fp64(order):
    hidden, eps = 1536, 1e-6
    c = _contract(hidden, eps, order)
    x, w = _inputs(16, hidden, seed=32, outliers=False)
    dy, _ = _inputs(16, hidden, seed=33, outliers=False)
    _, dx, dw = _fwd_bwd(x, w, dy, c, "k31_golden")
    x2, w2 = x.double().requires_grad_(), w.double().requires_grad_()
    _ref64(x2, w2, eps).backward(dy.double())
    torch.testing.assert_close(dx.double(), x2.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dw.double(), w2.grad, rtol=2e-2, atol=2e-1)


def test_k31_tree_sum_matches_fsum():
    import math

    from rl_engine.reference.norm import k31_rmsnorm as ref

    assert [ref.row_threads(n) for n in (64, 192, 448, 896, 2048)] == [32, 64, 128, 128, 256]
    gen = torch.Generator().manual_seed(0)
    for hidden in (512, 1536, 3584, 7168):
        v = torch.randn(4, hidden, generator=gen)
        got = ref.tree_sum(v)
        for r in range(4):
            exact = math.fsum(v[r].double().tolist())
            assert abs(float(got[r]) - exact) <= 1e-4 * max(1.0, abs(exact))
    with pytest.raises(ValueError, match="multiple of 8"):
        ref.check_hidden(12)
