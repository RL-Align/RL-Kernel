# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 routed expert SwiGLU7 (RFC #1114 row 15)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.cuda.model_specific.magi2 import routed_expert_swiglu7 as re_ops
from rl_engine.backends.shared.triton.model_specific.magi2 import routed_expert_swiglu7 as re_triton
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.model_specific.magi2.routed_expert_swiglu7 import (
    MAGI2_EXPERT_HIDDEN,
    MAGI2_EXPERT_INTER,
    SWIGLU7_ALPHA,
    SWIGLU7_LIMIT,
    routed_expert_swiglu7_reference_fp32,
    swiglu7_split_reference_fp32,
    validate_routed_expert_inputs,
)

WS1_EW_FP32 = dict(atol=1.0e-5, rtol=1.0e-5)
WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _make_inputs(counts: list[int], hidden: int, inter: int, seed: int = 15):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    num_e = len(counts)
    total = sum(counts)
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + c)
    offsets = torch.tensor(offs, device="cuda", dtype=torch.int64)
    x = torch.randn((total, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    wg = (
        torch.randn((num_e, hidden, inter), generator=gen, device="cuda", dtype=torch.float32)
        * (hidden**-0.5)
    ).to(torch.bfloat16)
    wu = (
        torch.randn((num_e, hidden, inter), generator=gen, device="cuda", dtype=torch.float32)
        * (hidden**-0.5)
    ).to(torch.bfloat16)
    wd = (
        torch.randn((num_e, inter, hidden), generator=gen, device="cuda", dtype=torch.float32)
        * (inter**-0.5)
    ).to(torch.bfloat16)
    dy = torch.randn((total, hidden), generator=gen, device="cuda", dtype=torch.bfloat16)
    return x, offsets, wg, wu, wd, dy


def _assert_ws1_grads_rms_normalized(
    x0: torch.Tensor,
    offs: torch.Tensor,
    wg0: torch.Tensor,
    wu0: torch.Tensor,
    wd0: torch.Tensor,
    dy: torch.Tensor,
) -> None:
    """Scale ``dy`` per gradient so every reference gradient has RMS ~= 1 before WS1 BF16 check."""
    xr0 = x0.detach().clone().requires_grad_(True)
    wgr0 = wg0.detach().clone().requires_grad_(True)
    wur0 = wu0.detach().clone().requires_grad_(True)
    wdr0 = wd0.detach().clone().requires_grad_(True)
    routed_expert_swiglu7_reference_fp32(xr0, offs, wgr0, wur0, wdr0).backward(dy.float())

    for name, ref_base in (
        ("dx", xr0.grad),
        ("dw_gate", wgr0.grad),
        ("dw_up", wur0.grad),
        ("dw_down", wdr0.grad),
    ):
        rms = _rms(ref_base)
        assert rms > 0.0, f"{name} reference gradient must be non-trivial"
        dy_scaled = (dy.float() / rms).to(torch.bfloat16)

        xr = x0.detach().clone().requires_grad_(True)
        wgr = wg0.detach().clone().requires_grad_(True)
        wur = wu0.detach().clone().requires_grad_(True)
        wdr = wd0.detach().clone().requires_grad_(True)
        routed_expert_swiglu7_reference_fp32(xr, offs, wgr, wur, wdr).backward(dy_scaled.float())

        xg = x0.detach().clone().requires_grad_(True)
        wgg = wg0.detach().clone().requires_grad_(True)
        wug = wu0.detach().clone().requires_grad_(True)
        wdg = wd0.detach().clone().requires_grad_(True)
        re_ops.magi2_routed_expert_swiglu7(xg, offs, wgg, wug, wdg).backward(dy_scaled)

        got_map = {"dx": xg.grad, "dw_gate": wgg.grad, "dw_up": wug.grad, "dw_down": wdg.grad}
        ref_map = {"dx": xr.grad, "dw_gate": wgr.grad, "dw_up": wur.grad, "dw_down": wdr.grad}
        torch.testing.assert_close(got_map[name].float(), ref_map[name].float(), **WS1_RED_BF16)


def test_validation_rejects_bad_offsets_shapes_and_dtypes() -> None:
    x = torch.zeros(4, 16, dtype=torch.bfloat16)
    wg = torch.zeros(2, 16, 8, dtype=torch.bfloat16)
    wu = torch.zeros(2, 16, 8, dtype=torch.bfloat16)
    wd = torch.zeros(2, 8, 16, dtype=torch.bfloat16)
    offs = torch.tensor([0, 2, 4], dtype=torch.int64)
    assert validate_routed_expert_inputs(x, offs, wg, wu, wd) == (4, 2, 16, 8)
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_routed_expert_inputs(x, torch.tensor([0, 5, 4], dtype=torch.int64), wg, wu, wd)
    with pytest.raises(ValueError, match="start at 0 and end at 4"):
        validate_routed_expert_inputs(x, torch.tensor([0, 2, 5], dtype=torch.int64), wg, wu, wd)
    with pytest.raises(TypeError, match="bfloat16"):
        validate_routed_expert_inputs(x, offs, wg.float(), wu, wd)
    with pytest.raises(ValueError, match="w_down"):
        validate_routed_expert_inputs(x, offs, wg, wu, torch.zeros(2, 16, 8, dtype=torch.bfloat16))


def test_swiglu7_split_exact_pm7_boundary_gradients() -> None:
    """Inclusive ±7 boundaries must pass gradient through on both PyTorch 2.13 and 2.14.x."""
    _require_cuda()
    g = torch.tensor(
        [SWIGLU7_LIMIT, SWIGLU7_LIMIT, -SWIGLU7_LIMIT, SWIGLU7_LIMIT + 0.5, 0.25, -1.5],
        device="cuda",
        dtype=torch.float32,
    )
    u = torch.tensor(
        [
            SWIGLU7_LIMIT,
            -SWIGLU7_LIMIT,
            SWIGLU7_LIMIT,
            0.0,
            SWIGLU7_LIMIT + 0.5,
            -SWIGLU7_LIMIT - 0.5,
        ],
        device="cuda",
        dtype=torch.float32,
    )
    dy = torch.tensor([1.0, -1.25, 0.75, 1.0, 1.0, 1.0], device="cuda", dtype=torch.float32)

    gr = g.clone().requires_grad_(True)
    ur = u.clone().requires_grad_(True)
    swiglu7_split_reference_fp32(gr, ur).backward(dy)

    dg, du = re_triton.swiglu7_split_bwd_fp32(g, u, dy, alpha=SWIGLU7_ALPHA, limit=SWIGLU7_LIMIT)
    torch.testing.assert_close(dg, gr.grad, **WS1_EW_FP32)
    torch.testing.assert_close(du, ur.grad, **WS1_EW_FP32)
    # Exact boundary slots must be strictly non-zero; strictly outside must be zero.
    assert dg[0].abs().item() > 0.0
    assert du[0].abs().item() > 0.0
    assert du[1].abs().item() > 0.0
    assert dg[3].item() == 0.0
    assert du[4].item() == 0.0
    assert du[5].item() == 0.0


def test_routed_experts_real_shape_ws1_accuracy_and_empty_experts() -> None:
    """Native MAGI-2 dimensions (H=256, I=1280) with leading/middle/trailing empty experts."""
    _require_cuda()
    counts = [0, 96, 0, 143, 64, 0, 128, 0]
    x0, offs, wg0, wu0, wd0, dy = _make_inputs(
        counts, hidden=MAGI2_EXPERT_HIDDEN, inter=MAGI2_EXPERT_INTER, seed=42
    )

    reset_backward_runtime()
    y_ref = routed_expert_swiglu7_reference_fp32(x0, offs, wg0, wu0, wd0)
    y_f32 = re_ops.magi2_routed_expert_swiglu7(x0, offs, wg0, wu0, wd0, out_dtype=torch.float32)
    y_bf16 = re_ops.magi2_routed_expert_swiglu7(x0, offs, wg0, wu0, wd0, out_dtype=torch.bfloat16)
    torch.testing.assert_close(y_f32, y_ref, **WS1_RED_BF16)
    torch.testing.assert_close(y_bf16.float(), y_ref, **WS1_RED_BF16)
    assert torch.equal(_bits(y_bf16), _bits(y_f32.to(torch.bfloat16)))

    # RMS-normalized WS1 BF16 elementwise checks on dx, dw_gate, dw_up, dw_down.
    _assert_ws1_grads_rms_normalized(x0, offs, wg0, wu0, wd0, dy)

    snap = snapshot_backward_runtime()
    assert "routed_expert_swiglu7" in snap
    assert snap["routed_expert_swiglu7"]["family"] == "triton"

    # Empty experts must have strictly zero weight gradients.
    xg = x0.detach().clone().requires_grad_(True)
    wgg = wg0.detach().clone().requires_grad_(True)
    wug = wu0.detach().clone().requires_grad_(True)
    wdg = wd0.detach().clone().requires_grad_(True)
    re_ops.magi2_routed_expert_swiglu7(xg, offs, wgg, wug, wdg).backward(dy)
    for empty_e in (0, 2, 5, 7):
        assert torch.count_nonzero(wgg.grad[empty_e]).item() == 0
        assert torch.count_nonzero(wug.grad[empty_e]).item() == 0
        assert torch.count_nonzero(wdg.grad[empty_e]).item() == 0

    # Repeated backward calls must produce bit-identical dx (guards B200 Triton pipelining bug).
    ref_dx_bits = _bits(xg.grad.detach()).clone()
    for _ in range(7):
        xr_det = x0.detach().clone().requires_grad_(True)
        wgr_det = wg0.detach().clone().requires_grad_(True)
        wur_det = wu0.detach().clone().requires_grad_(True)
        wdr_det = wd0.detach().clone().requires_grad_(True)
        re_ops.magi2_routed_expert_swiglu7(xr_det, offs, wgr_det, wur_det, wdr_det).backward(dy)
        assert torch.equal(_bits(xr_det.grad.detach()), ref_dx_bits)

    # Zero-routed fast path returns empty output with zero parameter grads.
    x_e = torch.empty(
        (0, MAGI2_EXPERT_HIDDEN), device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    wge = wg0.detach().clone().requires_grad_(True)
    wue = wu0.detach().clone().requires_grad_(True)
    wde = wd0.detach().clone().requires_grad_(True)
    offs_e = torch.zeros((len(counts) + 1,), device="cuda", dtype=torch.int64)
    y_e = re_ops.magi2_routed_expert_swiglu7(x_e, offs_e, wge, wue, wde)
    assert y_e.shape == (0, MAGI2_EXPERT_HIDDEN)
    y_e.sum().backward()
    assert torch.count_nonzero(wge.grad).item() == 0
    assert torch.count_nonzero(wue.grad).item() == 0
    assert torch.count_nonzero(wde.grad).item() == 0


def test_non_divisible_dimensions_and_expert_reordering_bitwise_invariance() -> None:
    _require_cuda()
    counts_a = [24, 0, 130, 17, 65]
    x_a, offs_a, wg0, wu0, wd0, dy_a = _make_inputs(counts_a, hidden=192, inter=300, seed=99)

    y_ref = routed_expert_swiglu7_reference_fp32(x_a, offs_a, wg0, wu0, wd0)
    y_a_f32 = re_ops.magi2_routed_expert_swiglu7(
        x_a, offs_a, wg0, wu0, wd0, out_dtype=torch.float32
    )
    torch.testing.assert_close(y_a_f32, y_ref, **WS1_RED_BF16)

    perm = [3, 0, 4, 1, 2]
    offs_list = offs_a.tolist()
    x_chunks, dy_chunks, counts_b = [], [], []
    for e in perm:
        s, t = offs_list[e], offs_list[e + 1]
        x_chunks.append(x_a[s:t])
        dy_chunks.append(dy_a[s:t])
        counts_b.append(t - s)
    x_b = torch.cat(x_chunks, dim=0).detach().clone().requires_grad_(True)
    dy_b = torch.cat(dy_chunks, dim=0).detach().clone()
    offs_b_list = [0]
    for c in counts_b:
        offs_b_list.append(offs_b_list[-1] + c)
    offs_b = torch.tensor(offs_b_list, device="cuda", dtype=torch.int64)
    wg_b = wg0[perm].detach().clone().requires_grad_(True)
    wu_b = wu0[perm].detach().clone().requires_grad_(True)
    wd_b = wd0[perm].detach().clone().requires_grad_(True)

    xa = x_a.detach().clone().requires_grad_(True)
    wga = wg0.detach().clone().requires_grad_(True)
    wua = wu0.detach().clone().requires_grad_(True)
    wda = wd0.detach().clone().requires_grad_(True)
    ya = re_ops.magi2_routed_expert_swiglu7(xa, offs_a, wga, wua, wda)
    ya.backward(dy_a)

    yb = re_ops.magi2_routed_expert_swiglu7(x_b, offs_b, wg_b, wu_b, wd_b)
    yb.backward(dy_b)

    for b_idx, orig_e in enumerate(perm):
        sa, ta = offs_list[orig_e], offs_list[orig_e + 1]
        sb, tb = offs_b_list[b_idx], offs_b_list[b_idx + 1]
        assert torch.equal(_bits(yb[sb:tb].detach()), _bits(ya[sa:ta].detach()))
        assert torch.equal(_bits(x_b.grad[sb:tb]), _bits(xa.grad[sa:ta]))
        assert torch.equal(_bits(wg_b.grad[b_idx]), _bits(wga.grad[orig_e]))
        assert torch.equal(_bits(wu_b.grad[b_idx]), _bits(wua.grad[orig_e]))
        assert torch.equal(_bits(wd_b.grad[b_idx]), _bits(wda.grad[orig_e]))


def test_live_row03_official_layer2_routed_experts_fwd_and_bwd() -> None:
    """Compare layer-2 routed experts against published Row 03 (rev 1b863543) fixtures."""
    import json
    import os
    from pathlib import Path

    fixtures_env = os.environ.get("MAGI2_ROW03_FIXTURES_DIR")
    if not fixtures_env:
        pytest.skip("set MAGI2_ROW03_FIXTURES_DIR to run live row 03 official check")
    _require_cuda()

    root = Path(fixtures_env)
    needed = (
        root / "manifest.json",
        root / "weights/layer_0_2_and_adapters.pt",
        root / "raw/released_bf16/run1/seed17/rank_0000/taps/layers.2.mlp.moe_mlp/call_0000.pt",
        root
        / "raw/released_bf16/run1/seed17/rank_0000/taps/layers.2.mlp.moe_mlp._route/call_0000.pt",
    )
    if not all(p.is_file() for p in needed):
        pytest.skip("required row 03 layer-2 MoE fixture files missing")

    manifest = json.loads(needed[0].read_text(encoding="utf-8"))
    lim = manifest["limits"]["layers.2.mlp.moe_mlp.output"]
    w = torch.load(needed[1], map_location="cpu", weights_only=True)["tensors"]
    moe_tap = torch.load(needed[2], map_location="cpu", weights_only=True)["tensors"]
    rt_tap = torch.load(needed[3], map_location="cpu", weights_only=True)["tensors"]

    w_gate = w["block.layers.2.mlp.moe_mlp.W_gate"]
    w_up = w["block.layers.2.mlp.moe_mlp.W_up"]
    w_down = w["block.layers.2.mlp.moe_mlp.W_down"]
    x_all = moe_tap["input.0"]
    y_ref_all = moe_tap["output"]
    ew_all = rt_tap["return.0"]
    ei_all = rt_tap["return.1"]

    t_sub = 512
    x_sub = x_all[:t_sub].view(t_sub, 12, MAGI2_EXPERT_HIDDEN).cuda()
    y_sub = torch.empty((t_sub, 12, MAGI2_EXPERT_HIDDEN), device="cuda", dtype=torch.float32)
    for h in range(12):
        e_off = h * 256
        ids_h = ei_all[h, :t_sub].cuda()
        wts_h = ew_all[h, :t_sub].cuda()
        flat_tok = torch.arange(t_sub, device="cuda").unsqueeze(1).expand(-1, 6).reshape(-1)
        order = torch.argsort(ids_h.reshape(-1), stable=True)
        sorted_eid = ids_h.reshape(-1)[order]
        sorted_tok = flat_tok[order]
        sorted_w = wts_h.reshape(-1)[order]
        counts = torch.bincount(sorted_eid, minlength=256)
        offs = torch.zeros(257, device="cuda", dtype=torch.int64)
        offs[1:] = torch.cumsum(counts, dim=0)
        x_in = x_sub[:, h, :].index_select(0, sorted_tok)
        y_e = re_ops.magi2_routed_expert_swiglu7(
            x_in,
            offs,
            w_gate[e_off : e_off + 256].cuda(),
            w_up[e_off : e_off + 256].cuda(),
            w_down[e_off : e_off + 256].cuda(),
            out_dtype=torch.float32,
        )
        out_h = torch.zeros((t_sub, MAGI2_EXPERT_HIDDEN), device="cuda", dtype=torch.float32)
        out_h.index_add_(0, sorted_tok, y_e * sorted_w.unsqueeze(-1))
        y_sub[:, h, :] = out_h

    ref_sub = y_ref_all[:t_sub].cuda().float()
    diff = y_sub.reshape(t_sub, 3072) - ref_sub
    rms = ref_sub.pow(2).mean().sqrt().item()
    rel_l2 = (diff.norm() / ref_sub.norm()).item()
    max_over_rms = diff.abs().max().item() / rms
    print(
        f"[row03 layer2.moe_mlp T={t_sub} vs bf16] rel_l2={rel_l2:.6f} max/rms={max_over_rms:.4f}"
    )
    assert rel_l2 <= lim["rel_l2_limit"]
    assert max_over_rms <= lim["max_abs_over_ref_rms_limit"]

    # Backward + 2-run determinism on head 0's real routed rows (T=256) and layer-2 weights.
    t_bwd = 256
    ids_0 = ei_all[0, :t_bwd].cuda()
    flat_tok0 = torch.arange(t_bwd, device="cuda").unsqueeze(1).expand(-1, 6).reshape(-1)
    order0 = torch.argsort(ids_0.reshape(-1), stable=True)
    sorted_eid0 = ids_0.reshape(-1)[order0]
    sorted_tok0 = flat_tok0[order0]
    counts0 = torch.bincount(sorted_eid0, minlength=256)
    offs0 = torch.zeros(257, device="cuda", dtype=torch.int64)
    offs0[1:] = torch.cumsum(counts0, dim=0)
    x0 = x_sub[:t_bwd, 0, :].index_select(0, sorted_tok0).detach().contiguous()
    wg0 = w_gate[:256].cuda().detach().contiguous()
    wu0 = w_up[:256].cuda().detach().contiguous()
    wd0 = w_down[:256].cuda().detach().contiguous()
    dy0 = torch.randn(
        x0.shape,
        generator=torch.Generator(device="cuda").manual_seed(1398),
        device="cuda",
        dtype=torch.bfloat16,
    )
    xr0, wgr0, wur0, wdr0 = [t.clone().requires_grad_(True) for t in (x0, wg0, wu0, wd0)]
    routed_expert_swiglu7_reference_fp32(xr0, offs0, wgr0, wur0, wdr0).backward(dy0.float())

    grads = []
    for _ in range(2):
        xg = x0.clone().requires_grad_(True)
        wgg = wg0.clone().requires_grad_(True)
        wug = wu0.clone().requires_grad_(True)
        wdg = wd0.clone().requires_grad_(True)
        re_ops.magi2_routed_expert_swiglu7(xg, offs0, wgg, wug, wdg).backward(dy0)
        grads.append((xg.grad, wgg.grad, wug.grad, wdg.grad))
    for name, g, r in zip(
        ("dx", "dw_gate", "dw_up", "dw_down"),
        grads[0],
        (xr0.grad, wgr0.grad, wur0.grad, wdr0.grad),
        strict=True,
    ):
        d = g.float() - r.float()
        rms = _rms(r)
        rel_l2 = (d.norm() / r.float().norm()).item()
        max_over_rms = d.abs().max().item() / rms
        print(f"[row03 layer2.moe bwd {name}] rel_l2={rel_l2:.6f} max/rms={max_over_rms:.4f}")
        assert rel_l2 <= 0.01
    for g0, g1 in zip(grads[0], grads[1], strict=True):
        assert torch.equal(_bits(g0), _bits(g1))
