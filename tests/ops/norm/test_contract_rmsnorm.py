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


@needs_cuda
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("site", sorted(K31_NORMS))
def test_cuda_matches_golden_and_fp64(site, order):
    hidden, eps = K31_NORMS[site]
    c = _contract(hidden, eps, order)
    x, w = _inputs(512, hidden, seed=6, device="cuda")
    y = contract_rms_norm(x, w, contract=c, impl="cuda")
    g = contract_rms_norm(x, w, contract=c, impl="golden")
    assert y.dtype == torch.bfloat16 and y.shape == x.shape
    # Same formula; only the FP32 reduction tree and rsqrtf differ from the golden.
    assert int(ulp(y, g).max()) <= 1
    assert int(ulp(y, _ref64(x, w, eps).to(torch.bfloat16)).max()) <= (
        1 if order == "fp32_epilogue" else 2
    )


@needs_cuda
def test_cuda_fp32_epilogue_is_the_existing_kernel():
    from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_cuda

    x, w = _inputs(300, 7168, seed=7, device="cuda")
    y = contract_rms_norm(x, w, contract=_contract(7168, 1e-5, "fp32_epilogue"), impl="cuda")
    assert torch.equal(y, rmsnorm_cuda(x, w, eps=1e-5))


@needs_cuda
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("site", sorted(K31_NORMS))
def test_cuda_forward_and_dx_batch_invariant(site, order):
    """Decode (one row), prefill, packed and padded layouts give the same bytes per token."""
    hidden, eps = K31_NORMS[site]
    c = _contract(hidden, eps, order)
    x, w = _inputs(96, hidden, seed=8, device="cuda")
    dy, _ = _inputs(96, hidden, seed=9, device="cuda", outliers=False)

    def run(xs, dys):
        xs = xs.clone().requires_grad_()
        y = contract_rms_norm(xs, w, contract=c, impl="cuda")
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


@needs_cuda
@pytest.mark.parametrize("order", ORDERS)
def test_cuda_weight_grad_deterministic_and_padding_invariant(order):
    hidden, eps = 7168, 1e-5
    c = _contract(hidden, eps, order)
    x, w = _inputs(96, hidden, seed=11, device="cuda")
    dy, _ = _inputs(96, hidden, seed=12, device="cuda", outliers=False)

    def dw(xs, dys):
        wr = w.clone().requires_grad_()
        y = contract_rms_norm(xs, wr, contract=c, impl="cuda")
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
    """NeMo formula with the contract's shape-invariant FP32 statistic."""
    from rl_engine.reference.norm.rms_norm import shape_invariant_rstd

    x32 = x.float()
    n = (x32 * shape_invariant_rstd(x32, c.eps).unsqueeze(-1)).to(x.dtype)
    return w * n


def test_golden_empty_input():
    c = _contract(512, 1e-6, "round_then_weight")
    x = torch.empty(0, 512, dtype=torch.bfloat16)
    w = torch.ones(512, dtype=torch.bfloat16)
    assert contract_rms_norm(x, w, contract=c, impl="golden").shape == (0, 512)


@needs_cuda
def test_cuda_empty_input():
    c = _contract(512, 1e-6, "round_then_weight")
    x = torch.empty(0, 512, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(512, dtype=torch.bfloat16, device="cuda")
    assert contract_rms_norm(x, w, contract=c, impl="cuda").shape == (0, 512)
