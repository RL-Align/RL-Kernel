# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Hy4.1-flash deterministic projections and dense/shared MLPs (RFC #1408 row 08)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from rl_engine.models.hy41_flash.projections import (
    HY41_PROJECTION_SPECS,
    HYV4FlashDenseMLP,
    HYV4FlashSharedExpertMLP,
    HYV4FlashStrictLinear,
    ProjectionSpec,
    hy41_strict_linear,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("spec", HY41_PROJECTION_SPECS[:10], ids=lambda s: s.name)
def test_all_attention_projection_shapes_parity_and_perm_invariance(
    spec: ProjectionSpec,
) -> None:
    g = torch.Generator(device="cuda").manual_seed(800 + hash(spec.name) % 1000)
    tokens = 17  # ragged non-multiple of tile size
    x = (torch.randn(tokens, spec.in_features, generator=g, device="cuda") * 0.05).bfloat16()
    w = (
        torch.randn(spec.out_features, spec.in_features, generator=g, device="cuda") * 0.05
    ).bfloat16()
    dy = (torch.randn(tokens, spec.out_features, generator=g, device="cuda") * 0.05).bfloat16()
    row_ids = torch.arange(tokens, device="cuda", dtype=torch.long)
    perm = torch.randperm(tokens, generator=g, device="cuda")
    inv_perm = torch.argsort(perm)

    x1 = x.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    y1 = hy41_strict_linear(x1, w1, logical_row_ids=row_ids)
    y1.backward(dy)

    x2 = x[perm].clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    y2 = hy41_strict_linear(x2, w2, logical_row_ids=row_ids[perm])
    y2.backward(dy[perm])

    assert torch.equal(y1, y2[inv_perm])
    assert torch.equal(x1.grad, x2.grad[inv_perm])
    assert torch.equal(w1.grad, w2.grad)

    # Check FP32 reference parity (BF16 K-tree rounding tolerance).
    xr = x.float().detach().requires_grad_(True)
    wr = w.float().detach().requires_grad_(True)
    yr = F.linear(xr, wr)
    yr.backward(dy.float())
    assert (y1.float() - yr).abs().max().item() < 5e-2
    assert (x1.grad.float() - xr.grad).abs().max().item() < 5e-2
    assert (w1.grad.float() - wr.grad).abs().max().item() < 5e-2


@pytest.mark.parametrize("tokens", [1, 7, 17, 33, 65, 129])
def test_ragged_tile_invariance_fp32_and_bf16(tokens: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(808 + tokens)
    in_f, out_f = 512, 256
    x_bf16 = (torch.randn(tokens, in_f, generator=g, device="cuda") * 0.1).bfloat16()
    w_bf16 = (torch.randn(out_f, in_f, generator=g, device="cuda") * 0.1).bfloat16()
    dy_bf16 = (torch.randn(tokens, out_f, generator=g, device="cuda") * 0.1).bfloat16()

    y_batch = hy41_strict_linear(x_bf16, w_bf16)
    y_single = hy41_strict_linear(x_bf16[:1], w_bf16)
    assert torch.equal(y_batch[:1], y_single)

    # FP32 strict path parity and single-row invariance.
    x_fp32 = x_bf16.float().requires_grad_(True)
    w_fp32 = w_bf16.float().requires_grad_(True)
    y_fp32 = hy41_strict_linear(x_fp32, w_fp32)
    y_fp32.backward(dy_bf16.float())
    ref = F.linear(x_fp32.detach(), w_fp32.detach())
    assert (y_fp32.detach() - ref).abs().max().item() < 1e-4

    ys_fp32 = hy41_strict_linear(x_fp32.detach()[:1], w_fp32.detach())
    assert torch.equal(y_fp32.detach()[:1], ys_fp32)


def test_full_batch_dense_gate_proj_bitwise_determinism() -> None:
    g = torch.Generator(device="cuda").manual_seed(1024)
    tokens = 1024
    x = (torch.randn(tokens, 3072, generator=g, device="cuda") * 0.05).bfloat16()
    w = (torch.randn(13824, 3072, generator=g, device="cuda") * 0.05).bfloat16()
    perm = torch.randperm(tokens, generator=g, device="cuda")
    inv_perm = torch.argsort(perm)

    y_full = hy41_strict_linear(x, w)
    y_one = hy41_strict_linear(x[:1], w)
    y_perm = hy41_strict_linear(x[perm], w)
    assert torch.equal(y_full[:1], y_one)
    assert torch.equal(y_full, y_perm[inv_perm])


@pytest.mark.parametrize("mlp_cls", [HYV4FlashDenseMLP, HYV4FlashSharedExpertMLP])
def test_dense_and_shared_expert_mlp_end_to_end(mlp_cls) -> None:
    g = torch.Generator(device="cuda").manual_seed(818)
    tokens = 19
    mlp = mlp_cls(dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        for p in mlp.parameters():
            p.copy_((torch.randn(p.shape, generator=g, device="cuda") * 0.02).bfloat16())

    x = (torch.randn(tokens, mlp.hidden_size, generator=g, device="cuda") * 0.1).bfloat16()
    dy = (torch.randn(tokens, mlp.hidden_size, generator=g, device="cuda") * 0.1).bfloat16()
    row_ids = torch.arange(tokens, device="cuda", dtype=torch.long)
    perm = torch.randperm(tokens, generator=g, device="cuda")
    inv_perm = torch.argsort(perm)

    mlp.zero_grad(set_to_none=True)
    x1 = x.clone().requires_grad_(True)
    y1 = mlp(x1, logical_row_ids=row_ids)
    y1.backward(dy)
    g1 = {n: p.grad.detach().clone() for n, p in mlp.named_parameters()}
    dx1 = x1.grad.detach().clone()

    mlp.zero_grad(set_to_none=True)
    x2 = x[perm].clone().requires_grad_(True)
    y2 = mlp(x2, logical_row_ids=row_ids[perm])
    y2.backward(dy[perm])
    g2 = {n: p.grad.detach().clone() for n, p in mlp.named_parameters()}
    dx2 = x2.grad.detach().clone()

    assert torch.equal(y1, y2[inv_perm])
    assert torch.equal(dx1, dx2[inv_perm])
    for name in g1:
        assert torch.equal(g1[name], g2[name]), f"weight grad mismatch on {name}"

    # Verify against independent FP32 reference.
    xr = x.float().detach().requires_grad_(True)
    yr = F.linear(
        F.silu(F.linear(xr, mlp.gate_proj.weight.detach().float()))
        * F.linear(xr, mlp.up_proj.weight.detach().float()),
        mlp.down_proj.weight.detach().float(),
    )
    yr.backward(dy.float())
    assert (y1.float() - yr).abs().max().item() < 5e-2
    assert (dx1.float() - xr.grad).abs().max().item() < 5e-2


def test_negative_controls_fail_closed() -> None:
    x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    layer = HYV4FlashStrictLinear(64, 32, dtype=torch.bfloat16).cuda()

    with pytest.raises(ValueError, match="allow_fallback"):
        hy41_strict_linear(x, w, allow_fallback=True)
    with pytest.raises(ValueError, match="allow_low_precision_accum"):
        hy41_strict_linear(x, w, allow_low_precision_accum=True)
    with pytest.raises(ValueError, match="allow_fallback"):
        layer(x, allow_fallback=True)
    with pytest.raises(ValueError, match="in_features mismatch"):
        hy41_strict_linear(x[:, :32], w)
    with pytest.raises(TypeError, match="Dtype mismatch"):
        hy41_strict_linear(x.float(), w)
    with pytest.raises(RuntimeError, match="CUDA"):
        hy41_strict_linear(x.cpu(), w.cpu())

    # Simulated low-precision BF16 K-accumulation provably diverges from strict FP32 accum.
    g = torch.Generator(device="cuda").manual_seed(908)
    xa = (torch.randn(4, 1024, generator=g, device="cuda") * 0.5).bfloat16()
    wb = (torch.randn(64, 1024, generator=g, device="cuda") * 0.5).bfloat16()
    y_strict = hy41_strict_linear(xa, wb)
    acc_bf16 = torch.zeros(4, 64, device="cuda", dtype=torch.bfloat16)
    for k in range(1024):
        acc_bf16 = acc_bf16 + (xa[:, k : k + 1] * wb[:, k : k + 1].t())
    assert not torch.equal(y_strict, acc_bf16)
    assert (y_strict.float() - acc_bf16.float()).abs().max().item() > 0.1
