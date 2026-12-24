# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for Wan 2.1/2.2 AdaLN, gated residual & final output norm (RFC #1352 row 11).

WS1 accuracy tier: ``elementwise`` (BF16: atol=2e-2, rtol=1.6e-2; FP32: atol=1e-5, rtol=1e-5).
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.norm import wan_adaln_gate as wag
from rl_engine.backends.shared.triton.norm import wan_adaln_gate as wag_triton
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.norm.wan_adaln_gate import (
    validate_wan_adaln_modulate,
    validate_wan_gated_residual,
    wan_adaln_modulate_reference_fp32,
    wan_block_modulation_reference_fp32,
    wan_final_adaln_norm_reference_fp32,
)

# WS1 elementwise tolerances (rl_engine/contracts/profiles/precision/ws1.json).
WS1_EW_BF16 = dict(atol=2.0e-2, rtol=1.6e-2)
WS1_EW_FP32 = dict(atol=1.0e-5, rtol=1.0e-5)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


class TestStrictValidationAndA02:
    def test_accepts_bf16_or_fp32_block_modulation_and_rejects_other_dtypes(self) -> None:
        x = torch.zeros(2, 8, 1536, dtype=torch.bfloat16)
        tp_f32 = torch.zeros(2, 6, 1536, dtype=torch.float32)
        tbl_f32 = torch.zeros(1, 6, 1536, dtype=torch.float32)
        assert validate_wan_adaln_modulate(x, tp_f32, tbl_f32) == (False, False, 0)
        assert validate_wan_adaln_modulate(x, tp_f32.bfloat16(), tbl_f32) == (False, False, 0)
        assert validate_wan_adaln_modulate(x, tp_f32, tbl_f32.bfloat16()) == (False, False, 0)
        assert validate_wan_adaln_modulate(x, tp_f32.bfloat16(), tbl_f32.bfloat16()) == (
            False,
            False,
            0,
        )

        with pytest.raises(TypeError, match="time_proj"):
            validate_wan_adaln_modulate(x, tp_f32.half(), tbl_f32)
        with pytest.raises(TypeError, match="scale_shift_table"):
            validate_wan_adaln_modulate(x, tp_f32, tbl_f32.half())

        gate_f32 = torch.zeros(2, 1, 1536, dtype=torch.float32)
        assert validate_wan_gated_residual(x, x, gate_f32) == (False, False)
        with pytest.raises(TypeError, match="float32 gate"):
            validate_wan_gated_residual(x, x, gate_f32.bfloat16())

    def test_rejects_invalid_indices_and_slots(self) -> None:
        x = torch.zeros(2, 8, 1536, dtype=torch.bfloat16)
        tp_idx = torch.zeros(2, 2, 3, 1536, dtype=torch.float32)
        tbl = torch.zeros(1, 3, 1536, dtype=torch.float32)
        bad_idx = torch.tensor([[0, 2, 0, 1, 0, 0, 1, 0]], dtype=torch.int64)
        with pytest.raises(ValueError, match="strictly in"):
            validate_wan_adaln_modulate(x, tp_idx, tbl, index=bad_idx)
        with pytest.raises(ValueError, match="C=6"):
            validate_wan_adaln_modulate(
                x, tp_idx, tbl, slot=1, index=torch.zeros(1, 8, dtype=torch.int64)
            )
        with pytest.raises(TypeError, match="int32 or int64"):
            validate_wan_adaln_modulate(
                x, tp_idx, tbl, index=torch.zeros(1, 8, dtype=torch.float32)
            )


@pytest.mark.parametrize("hidden", [1536, 3072, 5120])
@pytest.mark.parametrize("slot", [0, 1])
def test_block_adaln_standard_accuracy_and_backward(hidden: int, slot: int) -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(hidden + slot)
    b, s = 2, 300  # > CHUNK_S=256 to exercise 2-stage reduction
    x0 = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    tp0 = torch.randn((b, 6, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl0 = torch.randn((1, 6, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    dy = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    dg = torch.randn((b, 1, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.25

    x_ref = x0.float().clone().requires_grad_(True)
    tp_ref = tp0.clone().requires_grad_(True)
    tbl_ref = tbl0.clone().requires_grad_(True)
    norm_r = torch.nn.functional.layer_norm(x_ref, (hidden,), eps=1e-6)
    mod_r = tbl_ref + tp_ref
    off = slot * 3
    y_ref = norm_r * (1.0 + mod_r[:, off + 1 : off + 2, :]) + mod_r[:, off : off + 1, :]
    g_ref = mod_r[:, off + 2 : off + 3, :]
    (y_ref * dy.float()).sum().add((g_ref * dg).sum()).backward()

    reset_backward_runtime()
    x = x0.clone().requires_grad_(True)
    tp = tp0.clone().requires_grad_(True)
    tbl = tbl0.clone().requires_grad_(True)
    y, g = wag.wan_adaln_modulate(x, tp, tbl, slot=slot)
    assert y.dtype == torch.bfloat16 and g.dtype == torch.float32
    assert g.shape == (b, 1, hidden)
    torch.autograd.backward([y, g], [dy, dg])

    # Pre-rounding FP32 check against WS1 FP32 elementwise tier + single-cast bit equality.
    yf, gf = wag.wan_adaln_modulate(x0, tp0, tbl0, slot=slot, out_dtype=torch.float32)
    assert yf.dtype == torch.float32 and gf.dtype == torch.float32
    dxf_pre, _, _ = wag_triton.block_adaln_bwd(
        x0.contiguous(),
        tp0.contiguous(),
        tbl0.contiguous(),
        None,
        dy.contiguous(),
        offset=slot * 3,
        indexed=False,
        broadcast=False,
        eps=1e-6,
        need_mod=False,
        dx_dtype=torch.float32,
    )
    assert dxf_pre.dtype == torch.float32
    torch.testing.assert_close(yf.detach(), y_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(dxf_pre, x_ref.grad, **WS1_EW_FP32)
    assert torch.equal(_bits(y.detach()), _bits(yf.detach().to(torch.bfloat16)))
    assert torch.equal(_bits(x.grad), _bits(dxf_pre.to(torch.bfloat16)))

    torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_EW_BF16)
    torch.testing.assert_close(g.detach(), g_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, **WS1_EW_BF16)
    # Parameter reductions accumulate over S=300 tokens (RMS ~ sqrt(300)); compare scaled to RMS~1.
    scale = s**0.5
    torch.testing.assert_close(tp.grad / scale, tp_ref.grad / scale, **WS1_EW_FP32)
    torch.testing.assert_close(
        tbl.grad / (scale * b**0.5), tbl_ref.grad / (scale * b**0.5), **WS1_EW_FP32
    )
    assert "wan_adaln_modulate" in snapshot_backward_runtime()


@pytest.mark.parametrize("hidden", [1536, 3072])
@pytest.mark.parametrize("mode", ["broadcast", "persample", "all_zero_bank1_unused"])
def test_block_adaln_indexed_two_banks(hidden: int, mode: str) -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(hidden + len(mode))
    b, s = 2, 320
    if mode == "broadcast":
        index = (torch.arange(s, device="cuda") >= 40).to(torch.int64).unsqueeze(0)
    elif mode == "persample":
        index = torch.stack(
            [
                (torch.arange(s, device="cuda") >= 30).to(torch.int64),
                (torch.arange(s, device="cuda") >= 180).to(torch.int64),
            ],
            dim=0,
        )
    else:
        index = torch.zeros((b, s), device="cuda", dtype=torch.int32)

    x0 = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    tp0 = torch.randn((b, 2, 6, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl0 = torch.randn((1, 6, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    dy = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    dg = torch.zeros((b, 2, hidden), device="cuda", dtype=torch.float32)

    x_ref = x0.float().clone().requires_grad_(True)
    tp_ref = tp0.clone().requires_grad_(True)
    tbl_ref = tbl0.clone().requires_grad_(True)
    norm_r = torch.nn.functional.layer_norm(x_ref, (hidden,), eps=1e-6)
    mod_r = tbl_ref.unsqueeze(0) + tp_ref
    idx_e = (
        (index.long().expand(b, s) if index.shape[0] == 1 else index.long())
        .unsqueeze(-1)
        .expand(b, s, hidden)
    )
    shift_r = torch.gather(mod_r[:, :, 0, :], 1, idx_e)
    scale_r = torch.gather(mod_r[:, :, 1, :], 1, idx_e)
    y_ref = norm_r * (1.0 + scale_r) + shift_r
    g_ref = mod_r[:, :, 2, :]
    (y_ref * dy.float()).sum().add((g_ref * dg).sum()).backward()

    x = x0.clone().requires_grad_(True)
    tp = tp0.clone().requires_grad_(True)
    tbl = tbl0.clone().requires_grad_(True)
    y, g = wag.wan_adaln_modulate(x, tp, tbl, slot=0, index=index)
    torch.autograd.backward([y, g], [dy, dg])

    torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_EW_BF16)
    torch.testing.assert_close(g.detach(), g_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, **WS1_EW_BF16)
    scale = s**0.5
    torch.testing.assert_close(tp.grad / scale, tp_ref.grad / scale, **WS1_EW_FP32)
    torch.testing.assert_close(
        tbl.grad / (scale * b**0.5), tbl_ref.grad / (scale * b**0.5), **WS1_EW_FP32
    )
    if mode == "all_zero_bank1_unused":
        assert torch.all(tp.grad[:, 1, 0:2, :] == 0.0)


@pytest.mark.parametrize("hidden", [1536, 3072, 5120])
@pytest.mark.parametrize("indexed", [False, True])
def test_gated_residual_accuracy_and_backward(hidden: int, indexed: bool) -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(hidden + int(indexed))
    b, s = 2, 300
    index = (torch.arange(s, device="cuda") >= 64).to(torch.int64).unsqueeze(0) if indexed else None
    g_rows = 2 if indexed else 1

    res0 = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.7
    br0 = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.7
    gate0 = (
        torch.randn((b, g_rows, hidden), generator=gen, device="cuda", dtype=torch.float32) * 0.7
    )
    dy = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)

    res_ref = res0.float().clone().requires_grad_(True)
    br_ref = br0.float().clone().requires_grad_(True)
    gate_ref = gate0.clone().requires_grad_(True)
    if indexed:
        idx_e = index.long().expand(b, s).unsqueeze(-1).expand(b, s, hidden)
        g_tok = torch.gather(gate_ref, 1, idx_e)
    else:
        g_tok = gate_ref
    out_ref = res_ref + br_ref * g_tok
    out_ref.backward(dy.float())

    res = res0.clone().requires_grad_(True)
    br = br0.clone().requires_grad_(True)
    gate = gate0.clone().requires_grad_(True)
    out = wag.wan_gated_residual(res, br, gate, index=index)
    out.backward(dy)

    # Pre-rounding FP32 check + single-cast bit equality.
    outf = wag.wan_gated_residual(res0, br0, gate0, index=index, out_dtype=torch.float32)
    assert outf.dtype == torch.float32
    d_br_pre, _ = wag_triton.gated_residual_bwd(
        br0.contiguous(),
        gate0.contiguous(),
        index.contiguous() if index is not None else None,
        dy.contiguous(),
        indexed=indexed,
        broadcast=indexed,
        need_branch=True,
        need_gate=False,
        dbranch_dtype=torch.float32,
    )
    assert d_br_pre.dtype == torch.float32
    torch.testing.assert_close(outf.detach(), out_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(d_br_pre, br_ref.grad, **WS1_EW_FP32)
    assert torch.equal(_bits(out.detach()), _bits(outf.detach().to(torch.bfloat16)))
    assert torch.equal(_bits(br.grad), _bits(d_br_pre.to(torch.bfloat16)))

    assert out.dtype == torch.bfloat16
    assert torch.equal(_bits(res.grad), _bits(dy))
    torch.testing.assert_close(out.float(), out_ref.detach(), **WS1_EW_BF16)
    torch.testing.assert_close(br.grad.float(), br_ref.grad, **WS1_EW_BF16)
    torch.testing.assert_close(gate.grad / (s**0.5), gate_ref.grad / (s**0.5), **WS1_EW_FP32)


@pytest.mark.parametrize("hidden", [1536, 3072])
@pytest.mark.parametrize("indexed", [False, True])
def test_final_adaln_norm_matches_diffusers_and_negative_control(
    hidden: int, indexed: bool
) -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(hidden + 10 * int(indexed))
    b, s = 2, 300
    index = (torch.arange(s, device="cuda") >= 50).to(torch.int64).unsqueeze(0) if indexed else None

    x0 = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    t_shape = (b, 2, hidden) if indexed else (b, hidden)
    temb0 = torch.randn(t_shape, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    tbl0 = torch.randn((1, 2, hidden), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    dy = torch.randn((b, s, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)

    x_ref = x0.float().clone().requires_grad_(True)
    t_ref = temb0.float().clone().requires_grad_(True)
    tbl_ref = tbl0.float().clone().requires_grad_(True)
    norm_r = torch.nn.functional.layer_norm(x_ref, (hidden,), eps=1e-6)
    if indexed:
        mod_f = tbl_ref.unsqueeze(0) + t_ref.unsqueeze(2)
        mod_b = mod_f.to(torch.bfloat16)
        sh_t = mod_b[:, :, 0, :].float()
        sc_t = (torch.ones((), dtype=torch.bfloat16, device="cuda") + mod_b[:, :, 1, :]).float()
        idx_e = index.long().expand(b, s).unsqueeze(-1).expand(b, s, hidden)
        sh_r = torch.gather(sh_t, 1, idx_e)
        op_r = torch.gather(sc_t, 1, idx_e)
        y_ref = norm_r * op_r + sh_r
    else:
        mod_b = (tbl_ref + t_ref.unsqueeze(1)).to(torch.bfloat16)
        sh_r = mod_b[:, 0:1, :].float()
        op_r = (torch.ones((), dtype=torch.bfloat16, device="cuda") + mod_b[:, 1:2, :]).float()
        y_ref = norm_r * op_r + sh_r
    y_ref.backward(dy.float())
    # Also verify standalone FP32 reference forward matches y_ref
    torch.testing.assert_close(
        wan_final_adaln_norm_reference_fp32(x0, temb0, tbl0, index=index, bf16_modulation=True),
        y_ref.detach(),
        **WS1_EW_FP32,
    )

    x = x0.clone().requires_grad_(True)
    t = temb0.clone().requires_grad_(True)
    tbl = tbl0.clone().requires_grad_(True)
    y = wag.wan_final_adaln_norm(x, t, tbl, index=index)
    y.backward(dy)

    # Pre-rounding FP32 check + single-cast bit equality.
    yf = wag.wan_final_adaln_norm(x0, temb0, tbl0, index=index, out_dtype=torch.float32)
    assert yf.dtype == torch.float32
    dxf_pre, _, _ = wag_triton.final_adaln_bwd(
        x0.contiguous(),
        temb0.contiguous(),
        tbl0.contiguous(),
        index.contiguous() if index is not None else None,
        dy.contiguous(),
        indexed=indexed,
        broadcast=indexed,
        eps=1e-6,
        bf16_modulation=True,
        need_mod=False,
        dx_dtype=torch.float32,
    )
    assert dxf_pre.dtype == torch.float32
    torch.testing.assert_close(yf.detach(), y_ref.detach(), **WS1_EW_FP32)
    torch.testing.assert_close(dxf_pre, x_ref.grad, **WS1_EW_FP32)
    assert torch.equal(_bits(y.detach()), _bits(yf.detach().to(torch.bfloat16)))
    assert torch.equal(_bits(x.grad), _bits(dxf_pre.to(torch.bfloat16)))

    torch.testing.assert_close(y.float(), y_ref.detach(), **WS1_EW_BF16)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, **WS1_EW_BF16)
    # Parameter grads cast back to BF16 after FP32 reduction.
    assert t.grad.dtype == torch.bfloat16 and tbl.grad.dtype == torch.bfloat16
    scale = s**0.5
    torch.testing.assert_close(t.grad.float() / scale, t_ref.grad / scale, **WS1_EW_BF16)
    torch.testing.assert_close(
        tbl.grad.float() / (scale * b**0.5), tbl_ref.grad / (scale * b**0.5), **WS1_EW_BF16
    )

    # Negative control: keeping final norm shift and 1+scale in FP32 fails WS1 FP32 tier
    # against the Diffusers BF16-modulation reference.
    y_fp32_mod = wag_triton.final_adaln_fwd(
        x0.contiguous(),
        temb0.contiguous(),
        tbl0.contiguous(),
        index.contiguous() if index is not None else None,
        indexed=indexed,
        broadcast=indexed,
        eps=1e-6,
        bf16_modulation=False,
        out_dtype=torch.float32,
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_fp32_mod, y_ref.detach(), **WS1_EW_FP32)
    assert not torch.equal(_bits(y.detach()), _bits(y_fp32_mod.to(torch.bfloat16)))


def test_block_modulation_helper_and_a02_negative_control() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(42)
    b, s, h = 2, 128, 1536
    x = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    tp = torch.randn((b, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl = torch.randn((1, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25

    tbl_r = tbl.clone().requires_grad_(True)
    tp_r = tp.clone().requires_grad_(True)
    mod_ref = wan_block_modulation_reference_fp32(tbl_r, tp_r)
    mod_got = wag.wan_block_modulation(
        tbl.clone().requires_grad_(True), tp.clone().requires_grad_(True)
    )
    torch.testing.assert_close(mod_got, mod_ref, **WS1_EW_FP32)

    # BF16 table/time_proj widened inside the kernel still matches the FP32-sum reference
    # (single-cast BF16 equality + WS1 FP32 elementwise tier).
    tp_b = tp.bfloat16()
    tbl_b = tbl.bfloat16()
    y_bf16_in_ref, g_bf16_in_ref = wan_adaln_modulate_reference_fp32(x, tp_b.float(), tbl_b.float())
    y_bf16_in, g_bf16_in = wag.wan_adaln_modulate(x, tp_b, tbl_b)
    y_bf16_in_f, g_bf16_in_f = wag.wan_adaln_modulate(x, tp_b, tbl_b, out_dtype=torch.float32)
    torch.testing.assert_close(y_bf16_in_f, y_bf16_in_ref, **WS1_EW_FP32)
    torch.testing.assert_close(g_bf16_in, g_bf16_in_ref, **WS1_EW_FP32)
    torch.testing.assert_close(g_bf16_in_f, g_bf16_in_ref, **WS1_EW_FP32)
    assert torch.equal(_bits(y_bf16_in), _bits(y_bf16_in_f.to(torch.bfloat16)))

    # BF16 grads returned in stored dtype for BF16 table/time_proj.
    tp_bg = tp_b.clone().requires_grad_(True)
    tbl_bg = tbl_b.clone().requires_grad_(True)
    yg, gg = wag.wan_adaln_modulate(x.clone().requires_grad_(True), tp_bg, tbl_bg)
    torch.autograd.backward([yg, gg], [torch.ones_like(yg), torch.ones_like(gg)])
    assert tp_bg.grad.dtype == torch.bfloat16 and tbl_bg.grad.dtype == torch.bfloat16

    # Real ablation A02: rounding the block modulation sum (tbl.float() + tp.float()).bfloat16()
    # fails WS1 FP32 elementwise tier against the FP32-sum reference.
    rounded_sum = (tbl_b.float() + tp_b.float()).bfloat16().float()
    y_a02, _ = wan_adaln_modulate_reference_fp32(
        x, rounded_sum, torch.zeros_like(tbl_b, dtype=torch.float32)
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_a02, y_bf16_in_ref, **WS1_EW_FP32)
    assert not torch.equal(_bits(y_bf16_in_ref.bfloat16()), _bits(y_a02.bfloat16()))


def test_low_variance_epsilon_sensitivity() -> None:
    """Catch accidental eps changes (e.g. eps=1e-5 instead of Wan's eps=1e-6)."""
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(77)
    x = torch.randn((2, 16, 1536), generator=gen, device="cuda", dtype=torch.bfloat16) * 1e-3
    tp = torch.randn((2, 6, 1536), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    tbl = torch.randn((1, 6, 1536), generator=gen, device="cuda", dtype=torch.float32) * 0.1

    y_ref, _ = wan_adaln_modulate_reference_fp32(x, tp, tbl, eps=1e-6)
    y_got, _ = wag.wan_adaln_modulate(x, tp, tbl, eps=1e-6, out_dtype=torch.float32)
    y_wrong_eps, _ = wag.wan_adaln_modulate(x, tp, tbl, eps=1e-5, out_dtype=torch.float32)
    torch.testing.assert_close(y_got, y_ref, **WS1_EW_FP32)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y_wrong_eps, y_ref, **WS1_EW_FP32)


def test_batch_invariance_and_long_seq_32760() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(123)
    b, s, h = 4, 260, 1536
    x_full = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    tp_full = torch.randn((b, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    tbl = torch.randn((1, 6, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25
    dy_full = torch.randn((b, s, h), generator=gen, device="cuda", dtype=torch.bfloat16)
    dg_full = torch.randn((b, 1, h), generator=gen, device="cuda", dtype=torch.float32) * 0.25

    xf = x_full.clone().requires_grad_(True)
    tpf = tp_full.clone().requires_grad_(True)
    yf, gf = wag.wan_adaln_modulate(xf, tpf, tbl.clone(), slot=0)
    torch.autograd.backward([yf, gf], [dy_full, dg_full])

    x1 = x_full[2:3].clone().requires_grad_(True)
    tp1 = tp_full[2:3].clone().requires_grad_(True)
    y1, g1 = wag.wan_adaln_modulate(x1, tp1, tbl.clone(), slot=0)
    torch.autograd.backward([y1, g1], [dy_full[2:3], dg_full[2:3]])

    assert torch.equal(_bits(yf[2:3].detach()), _bits(y1.detach()))
    assert torch.equal(_bits(gf[2:3].detach()), _bits(g1.detach()))
    assert torch.equal(_bits(xf.grad[2:3]), _bits(x1.grad))
    assert torch.equal(_bits(tpf.grad[2:3]), _bits(tp1.grad))

    # wan13-long token count smoke (S=32,760, B=1, H=1536) for both AdaLN and gated residual.
    xl = torch.randn((1, 32760, 1536), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    tpl = torch.randn((1, 6, 1536), device="cuda", dtype=torch.float32, requires_grad=True)
    tbll = torch.randn((1, 6, 1536), device="cuda", dtype=torch.float32, requires_grad=True)
    yl, gl = wag.wan_adaln_modulate(xl, tpl, tbll, slot=0)
    ol = wag.wan_gated_residual(xl, yl, gl)
    ol.backward(torch.ones_like(ol))
    assert torch.isfinite(ol).all() and torch.isfinite(xl.grad).all()
