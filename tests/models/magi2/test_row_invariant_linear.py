# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 RFC #1654 row 09 row-invariant linear."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from rl_engine.backends.cuda.model_specific.magi2 import modal_dense_swiglu7 as mds
from rl_engine.backends.cuda.model_specific.magi2 import row_invariant_linear as ops
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.model_specific.magi2 import row_invariant_linear as ref

WS1_EW_BF16 = dict(atol=2.0e-2, rtol=1.6e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)
WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_GRAD_BF16 = dict(atol=1.0e-1, rtol=2.0e-2)


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _make_modality_ids(
    t_len: int,
    *,
    pattern: tuple[int, ...] = (0, 1, 2, 0, 2, 1),
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    return torch.tensor(
        [pattern[i % len(pattern)] for i in range(t_len)], dtype=torch.int64, device=device
    )


def _naive_fp64(
    x: torch.Tensor,
    weight: torch.Tensor,
    grad_y: torch.Tensor,
    modality_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xd = x.double()
    wd = weight.double()
    # The candidate rounds grad_y to BF16 before backward.
    dyd = grad_y.to(torch.bfloat16).double()
    if weight.ndim == 2:
        y = xd @ wd.t()
        dx = dyd @ wd
        dw = dyd.t() @ xd
        return y, dx, dw
    assert modality_ids is not None
    t_len, k = xd.shape
    num_m, n, k_w = wd.shape
    assert k == k_w
    y = torch.zeros((t_len, n), dtype=torch.float64)
    dx = torch.zeros((t_len, k), dtype=torch.float64)
    dw = torch.zeros((num_m, n, k), dtype=torch.float64)
    for m in range(num_m):
        idx = (modality_ids == m).nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        xm = xd.index_select(0, idx)
        dym = dyd.index_select(0, idx)
        y[idx] = xm @ wd[m].t()
        dx[idx] = dym @ wd[m]
        dw[m] = dym.t() @ xm
    return y, dx, dw


def test_validate_inputs_rejects_invalid_shape_dtype_layout_and_modality() -> None:
    x = torch.randn((4, 8), dtype=torch.bfloat16)
    w = torch.randn((3, 8), dtype=torch.bfloat16)
    w3 = torch.randn((3, 3, 8), dtype=torch.bfloat16)
    mod = torch.tensor([0, 1, 2, 0], dtype=torch.int64)

    with pytest.raises(TypeError, match="x must be a torch.Tensor"):
        ops.magi2_row_invariant_linear("x", w)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="x must be 2-D"):
        ops.magi2_row_invariant_linear(x.unsqueeze(0), w)
    with pytest.raises(TypeError, match="x must be bfloat16"):
        ops.magi2_row_invariant_linear(x.float(), w)
    x_nc = torch.randn((4, 16), dtype=torch.bfloat16)[:, ::2]
    assert not x_nc.is_contiguous()
    with pytest.raises(ValueError, match="x must be contiguous"):
        ops.magi2_row_invariant_linear(x_nc, w)
    with pytest.raises(TypeError, match="weight must be bfloat16"):
        ops.magi2_row_invariant_linear(x, w.float())
    with pytest.raises(ValueError, match="weight must be 2-D"):
        ops.magi2_row_invariant_linear(x, w.unsqueeze(0).unsqueeze(0))
    with pytest.raises(ValueError, match=r"shape \(3, N, K\)"):
        ops.magi2_row_invariant_linear(x, torch.randn((2, 3, 8), dtype=torch.bfloat16), mod)
    with pytest.raises(ValueError, match="weight must be non-empty"):
        ops.magi2_row_invariant_linear(x, torch.empty((0, 8), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="does not match weight in_features"):
        ops.magi2_row_invariant_linear(torch.randn((4, 7), dtype=torch.bfloat16), w)
    w_nc = torch.randn((16, 3), dtype=torch.bfloat16).t()
    assert not w_nc.is_contiguous()
    with pytest.raises(ValueError, match="weight must be contiguous"):
        ops.magi2_row_invariant_linear(x, w_nc)

    with pytest.raises(ValueError, match="modality_ids are required"):
        ops.magi2_row_invariant_linear(x, w3)
    with pytest.raises(TypeError, match="modality_ids must be a torch.Tensor"):
        ops.magi2_row_invariant_linear(x, w3, [0, 1, 2, 0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="modality_ids must have shape"):
        ops.magi2_row_invariant_linear(x, w3, mod[:3])
    with pytest.raises(TypeError, match="modality_ids must be int32 or int64"):
        ops.magi2_row_invariant_linear(x, w3, mod.bfloat16())
    mod_nc = torch.arange(8, dtype=torch.int64)[::2]
    assert not mod_nc.is_contiguous()
    with pytest.raises(ValueError, match="modality_ids must be contiguous"):
        ops.magi2_row_invariant_linear(x, w3, mod_nc)
    with pytest.raises(ValueError, match=r"must be in \[0, 3\)"):
        ops.magi2_row_invariant_linear(x, w3, torch.tensor([0, 1, 3, 0]))
    with pytest.raises(ValueError, match=r"must be in \[0, 3\)"):
        ops.magi2_row_invariant_linear(x, w3, torch.tensor([0, 1, -1, 0]))
    with pytest.raises(TypeError, match="out_dtype must be bfloat16 or float32"):
        ops.magi2_row_invariant_linear(x, w, out_dtype=torch.float16)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        ops.magi2_row_invariant_linear(x, w)
    with pytest.raises(ValueError, match="same device"):
        ops.magi2_row_invariant_linear(x, torch.empty((3, 8), dtype=torch.bfloat16, device="meta"))

    # Valid contracts (reference accepts CPU).
    spec_one = ref.validate_row_invariant_linear_inputs(x, w)
    assert (spec_one.t_len, spec_one.out_features, spec_one.in_features) == (4, 3, 8)
    assert spec_one.num_weights == 1 and spec_one.out_dtype == torch.bfloat16
    spec_three = ref.validate_row_invariant_linear_inputs(x, w3, mod)
    assert (spec_three.t_len, spec_three.out_features, spec_three.in_features) == (4, 3, 8)
    assert spec_three.num_weights == 3
    # One weight accepts optional modality_ids and still validates them.
    ref.validate_row_invariant_linear_inputs(x, w, mod)
    empty = torch.empty((0, 8), dtype=torch.bfloat16)
    empty_mod = torch.empty((0,), dtype=torch.int64)
    spec_empty = ref.validate_row_invariant_linear_inputs(empty, w3, empty_mod)
    assert spec_empty.t_len == 0 and spec_empty.num_weights == 3


@pytest.mark.parametrize("num_weights", [1, 3])
def test_reference_fwd_bwd_matches_fp64_naive(num_weights: int) -> None:
    gen = torch.Generator().manual_seed(9000 + num_weights)
    t_len, k, n = 11, 20, 7
    x = torch.randn((t_len, k), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    if num_weights == 1:
        weight = torch.randn((n, k), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        mod = None
    else:
        weight = torch.randn((3, n, k), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        mod = _make_modality_ids(t_len)
    dy = torch.randn((t_len, n), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    y_ref = ref.row_invariant_linear_reference_fp32(x, weight, mod)
    dx_ref, dw_ref = ref.row_invariant_linear_backward_reference_fp32(x, weight, dy, mod)
    y64, dx64, dw64 = _naive_fp64(x, weight, dy, mod)
    assert y_ref.dtype == torch.float32 and dx_ref.dtype == torch.float32
    assert dw_ref.dtype == torch.float32
    torch.testing.assert_close(y_ref, y64.float(), **WS1_RED_FP32)
    torch.testing.assert_close(dx_ref, dx64.float(), **WS1_RED_FP32)
    torch.testing.assert_close(dw_ref, dw64.float(), **WS1_RED_FP32)

    # BF16 out_dtype rounds exactly once at the end.
    y_bf16 = ref.row_invariant_linear_reference_fp32(x, weight, mod, out_dtype=torch.bfloat16)
    assert y_bf16.dtype == torch.bfloat16
    assert torch.equal(ref.raw_bits(y_bf16), ref.raw_bits(y_ref.to(torch.bfloat16)))

    # A one-weight call ignores modality_ids while still validating them.
    if num_weights == 1:
        assert ref.raw_bits_equal(ref.row_invariant_linear_reference_fp32(x, weight, mod), y_ref)
        dx2, dw2 = ref.row_invariant_linear_backward_reference_fp32(x, weight, dy, mod)
        assert ref.raw_bits_equal(dx2, dx_ref) and ref.raw_bits_equal(dw2, dw_ref)


def test_reference_missing_modality_empty_input_and_modality_isolation() -> None:
    gen = torch.Generator().manual_seed(9010)
    t_len, k, n = 9, 16, 6
    x = torch.randn((t_len, k), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w3 = torch.randn((3, n, k), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    mod = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int64)
    dy = torch.randn((t_len, n), generator=gen, dtype=torch.float32).to(torch.bfloat16)

    dx, dw = ref.row_invariant_linear_backward_reference_fp32(x, w3, dy, mod)
    zeros = torch.zeros((n, k), dtype=torch.float32)
    assert torch.equal(ref.raw_bits(dw[0]), ref.raw_bits(zeros))
    assert torch.equal(ref.raw_bits(dw[2]), ref.raw_bits(zeros))
    assert _rms(dw[1]) > 0.0
    assert dx.shape == (t_len, k)

    # Modality isolation: changing tokens of modality 1 leaves modality 0/2
    # outputs, input grads, and weight grads bitwise identical.
    mod_mixed = _make_modality_ids(t_len, pattern=(0, 1, 2, 0, 1, 2, 0, 1, 2))
    y0 = ref.row_invariant_linear_reference_fp32(x, w3, mod_mixed)
    dx0, dw0 = ref.row_invariant_linear_backward_reference_fp32(x, w3, dy, mod_mixed)
    x_alt = x.clone()
    dy_alt = dy.clone()
    rows_m1 = (mod_mixed == 1).nonzero(as_tuple=False).flatten()
    x_alt[rows_m1] = -x_alt[rows_m1]
    dy_alt[rows_m1] = -dy_alt[rows_m1]
    y1 = ref.row_invariant_linear_reference_fp32(x_alt, w3, mod_mixed)
    dx1, dw1 = ref.row_invariant_linear_backward_reference_fp32(x_alt, w3, dy_alt, mod_mixed)
    rows_other = torch.cat([(mod_mixed == m).nonzero(as_tuple=False).flatten() for m in (0, 2)])
    assert torch.equal(
        ref.raw_bits(y0.index_select(0, rows_other)), ref.raw_bits(y1.index_select(0, rows_other))
    )
    assert torch.equal(
        ref.raw_bits(dx0.index_select(0, rows_other)), ref.raw_bits(dx1.index_select(0, rows_other))
    )
    for m in (0, 2):
        assert torch.equal(ref.raw_bits(dw0[m]), ref.raw_bits(dw1[m]))

    # Swapping modality weights changes the selected token's result.
    w3_swapped = w3.clone()
    w3_swapped[0], w3_swapped[2] = w3[2], w3[0]
    y_swapped = ref.row_invariant_linear_reference_fp32(x, w3_swapped, mod_mixed)
    rows_m0 = (mod_mixed == 0).nonzero(as_tuple=False).flatten()
    expected = ref.row_invariant_linear_reference_fp32(x, w3, mod_mixed)
    assert not ref.raw_bits_equal(
        y_swapped.index_select(0, rows_m0), expected.index_select(0, rows_m0)
    )

    # Empty input: forward/backward shapes and zero weight gradients.
    empty_x = torch.empty((0, k), dtype=torch.bfloat16)
    empty_dy = torch.empty((0, n), dtype=torch.bfloat16)
    empty_mod = torch.empty((0,), dtype=torch.int64)
    y_empty = ref.row_invariant_linear_reference_fp32(empty_x, w3, empty_mod)
    assert y_empty.shape == (0, n) and y_empty.dtype == torch.float32
    dx_empty, dw_empty = ref.row_invariant_linear_backward_reference_fp32(
        empty_x, w3, empty_dy, empty_mod
    )
    assert dx_empty.shape == (0, k)
    assert dw_empty.shape == (3, n, k)
    assert torch.equal(ref.raw_bits(dw_empty), ref.raw_bits(torch.zeros_like(dw_empty)))
    w_one = w3[0].contiguous()
    y_empty_one = ref.row_invariant_linear_reference_fp32(empty_x, w_one)
    assert y_empty_one.shape == (0, n)
    dx_empty_one, dw_empty_one = ref.row_invariant_linear_backward_reference_fp32(
        empty_x, w_one, empty_dy
    )
    assert dx_empty_one.shape == (0, k)
    assert torch.equal(ref.raw_bits(dw_empty_one), ref.raw_bits(torch.zeros_like(dw_empty_one)))


def test_raw_bits_helpers_distinguish_signed_zero_and_nan_payloads() -> None:
    pos_zero = torch.tensor([0.0], dtype=torch.bfloat16)
    neg_zero = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert not ref.raw_bits_equal(pos_zero, neg_zero)
    with pytest.raises(AssertionError, match="differ in raw bits"):
        ref.assert_same_bits(pos_zero, neg_zero, label="signed zero")
    assert ref.raw_bits_equal(pos_zero, pos_zero.clone())
    ref.assert_same_bits(pos_zero, pos_zero.clone())

    nan_a = torch.tensor([float("nan")], dtype=torch.bfloat16)
    nan_bits = ref.raw_bits(nan_a).clone()
    assert nan_bits.item() == 0x7FC0
    assert ref.raw_bits_equal(nan_a, nan_a.clone())
    nan_bits[0] = 0x7FC1
    nan_other = nan_bits.view(torch.bfloat16)
    assert not ref.raw_bits_equal(nan_a, nan_other)
    assert torch.all(torch.isnan(nan_other))

    f32_zero = torch.tensor([0.0], dtype=torch.float32)
    f32_neg = torch.tensor([-0.0], dtype=torch.float32)
    assert not ref.raw_bits_equal(f32_zero, f32_neg)
    assert not ref.raw_bits_equal(pos_zero, f32_zero)
    assert not ref.raw_bits_equal(
        torch.zeros((2,), dtype=torch.bfloat16), torch.zeros((3,), dtype=torch.bfloat16)
    )
    with pytest.raises(TypeError, match="unsupported dtype"):
        ref.raw_bits(torch.tensor([1], dtype=torch.int64))


def test_row09_shape_catalogue_matches_rfc_1654() -> None:
    assert ref.HIDDEN_SIZE == 6144
    by_name = {shape.name: shape for shape in ref.ROW09_LINEAR_SHAPES}
    expected = {
        "qkv_moe": (10240, 6144, 1),
        "qkv_dense": (10240, 6144, 3),
        "attn_out_moe": (6144, 8192, 1),
        "attn_out_dense": (6144, 8192, 3),
        "dense_mlp_gate_up": (32768, 6144, 3),
        "dense_mlp_down": (6144, 16384, 3),
        "split": (8192, 6144, 1),
        "merge": (6144, 8192, 1),
        "shared_expert_gate_up": (4096, 6144, 1),
        "shared_expert_down": (6144, 2048, 1),
        "modality_expert_gate_up": (4096, 6144, 3),
        "modality_expert_down": (6144, 2048, 3),
    }
    assert set(by_name) == set(expected)
    for name, (out_f, in_f, num_w) in expected.items():
        shape = by_name[name]
        assert (shape.out_features, shape.in_features, shape.num_weights) == (
            out_f,
            in_f,
            num_w,
        )
        assert shape.fused_checkpoint_shape == (out_f * num_w, in_f)
        assert shape.weight_shape == ((out_f, in_f) if num_w == 1 else (num_w, out_f, in_f))


def test_scan_row_invariance_and_native_detector_self_test() -> None:
    gen = torch.Generator().manual_seed(9020)
    x = torch.randn((16, 8), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    w = torch.randn((4, 8), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    wf32 = w.float()
    wf32_t = wf32.t()

    def row_invariant_linear(z: torch.Tensor) -> torch.Tensor:
        products = z.float()[:, :, None] * wf32_t[None, :, :]
        return products.sum(dim=1).to(torch.bfloat16)

    good = ops.scan_row_invariance(
        row_invariant_linear, x, (1, 2, 4, 8, 16), name="row_invariant_linear"
    )
    assert good["token_dependent"] is False
    assert good["total_differing_rows"] == 0
    assert good["baseline_tokens"] == 16
    assert [entry["tokens"] for entry in good["per_count"]] == [1, 2, 4, 8, 16]

    def row_dependent(z: torch.Tensor) -> torch.Tensor:
        return (row_invariant_linear(z).float() + z.shape[0] * 0.01).to(torch.bfloat16)

    bad = ops.scan_row_invariance(row_dependent, x, (1, 2, 4, 8, 16))
    assert bad["token_dependent"] is True
    assert bad["total_differing_rows"] > 0
    assert bad["per_count"][0]["tokens"] == 1
    assert bad["per_count"][0]["differing_rows"] == 1

    # probe_rows restricts the compared rows.
    probed = ops.scan_row_invariance(row_dependent, x, (4, 16), probe_rows=(0, 2))
    assert probed["probe_rows"] == [0, 2]
    assert probed["total_differing_rows"] == 2

    with pytest.raises(ValueError, match="must be within"):
        ops.scan_row_invariance(row_invariant_linear, x, (1, 17))
    with pytest.raises(ValueError, match="probe_rows must be within"):
        ops.scan_row_invariance(row_invariant_linear, x, (4, 16), probe_rows=(16,))

    # Native detector harness runs end-to-end on CPU and reports structured data.
    grad_y = torch.randn((16, 4), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    report = ops.detect_native_linear_token_dependence(
        x, w, token_counts=(1, 4, 8, 16), grad_y=grad_y
    )
    assert report["device_name"] == "cpu"
    assert report["input_shape"] == [16, 8]
    assert report["weight_shape"] == [4, 8]
    assert report["token_counts"] == [1, 4, 8, 16]
    assert set(report["probes"]) == {
        "F.linear",
        "torch.mm",
        "dx.torch.mm",
        "dx.F.linear",
    }
    assert report["token_dependent"] == any(p["token_dependent"] for p in report["probes"].values())

    with pytest.raises(ValueError, match="K dims differ"):
        ops.detect_native_linear_token_dependence(x, torch.zeros((4, 7), dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="dtypes differ"):
        ops.detect_native_linear_token_dependence(x, w.float())
    with pytest.raises(ValueError, match="grad_y must be"):
        ops.detect_native_linear_token_dependence(x, w, grad_y=grad_y[:4])


def test_preview_det_linear_forwarding_structure_is_single_implementation() -> None:
    assert mds.linear_ops is ops
    assert not hasattr(mds, "_det_gemm")
    source = inspect.getsource(mds._DetLinearNoBiasFn.forward)
    assert "det_linear_no_bias_forward" in source
    source_bwd = inspect.getsource(mds._DetLinearNoBiasFn.backward)
    assert "det_linear_no_bias_backward" in source_bwd
    assert "record_backward" in source_bwd
    # Strict row-invariant API never exposes a QuACK environment switch.
    assert not hasattr(ops, "ENV")


def test_quack_path_calls_gemm_tuned_with_fixed_config(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import sys
    import types

    calls: dict[str, Any] = {}
    sentinel_config = object()

    def default_config(device: torch.device):
        calls["config_device"] = device
        return sentinel_config

    def gemm_tuned_fn(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, **kwargs: object):
        calls["args"] = (a, b, out)
        calls["kwargs"] = kwargs
        out.fill_(1.0)

    def unexpected_gemm(*args: object, **kwargs: object):
        raise AssertionError("gemm() must not be called directly; use gemm_tuned.fn")

    quack_pkg = types.ModuleType("quack")
    gemm_iface = types.ModuleType("quack.gemm_interface")
    gemm_iface.default_config = default_config  # type: ignore[attr-defined]
    gemm_iface.gemm_tuned = types.SimpleNamespace(fn=gemm_tuned_fn)  # type: ignore[attr-defined]
    gemm_iface.gemm = unexpected_gemm  # type: ignore[attr-defined]
    quack_pkg.gemm_interface = gemm_iface  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "quack", quack_pkg)
    monkeypatch.setitem(sys.modules, "quack.gemm_interface", gemm_iface)
    monkeypatch.setattr(ops.torch.cuda, "device", lambda device: contextlib.nullcontext())

    a = torch.randn((4, 16), dtype=torch.bfloat16)
    w = torch.randn((8, 16), dtype=torch.bfloat16)
    out, kernel_id = ops._det_gemm(a, w, out_dtype=torch.bfloat16, b_t=True, impl="quack")

    assert kernel_id == ops.QUACK_KERNEL_ID
    assert out.shape == (4, 8)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, torch.ones_like(out))
    assert calls["config_device"] == a.device
    assert calls["kwargs"] == {"split_k": 1, "config": sentinel_config}
    arg_a, arg_b, arg_out = calls["args"]
    assert arg_a is a and arg_out is out
    assert arg_b.shape == (16, 8) and arg_b.stride() == (1, 16)

    # Ineligible layouts still fall back to the fixed Triton kernel.
    triton_calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def fake_triton(a_: torch.Tensor, b_: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        triton_calls.append((a_, b_))
        return torch.zeros((a_.shape[0], b_.shape[1]), dtype=torch.bfloat16)

    monkeypatch.setattr(ops.triton_ops, "bf16_det_gemm", fake_triton)
    calls.clear()
    a_odd = torch.randn((4, 16), dtype=torch.bfloat16)
    b_odd = torch.randn((16, 7), dtype=torch.bfloat16)
    out_odd, kernel_id_odd = ops._det_gemm(a_odd, b_odd, out_dtype=torch.bfloat16, impl="quack")
    assert kernel_id_odd == ops.TRITON_KERNEL_ID
    assert out_odd.shape == (4, 7)
    assert len(triton_calls) == 1
    assert calls == {}

    # A missing QuACK install fails loudly instead of silently calling gemm().
    monkeypatch.setitem(sys.modules, "quack", None)
    monkeypatch.setitem(sys.modules, "quack.gemm_interface", None)
    with pytest.raises(RuntimeError, match="quack is not importable"):
        ops._quack_gemm_fixed_config(a, w.t(), torch.bfloat16)


# ---------------------------------------------------------------------------
# CUDA / H20 tests (skip on CPU-only machines)
# ---------------------------------------------------------------------------


def _cuda_inputs(
    *,
    out_features: int,
    in_features: int,
    num_weights: int,
    t_len: int,
    seed: int,
    pattern: tuple[int, ...] = (0, 1, 2, 0, 2, 1),
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scale = in_features**-0.5
    if num_weights == 1:
        weight = (
            torch.randn(
                (out_features, in_features),
                generator=gen,
                device="cuda",
                dtype=torch.float32,
            )
            * scale
        ).to(torch.bfloat16)
        modality_ids = None
    else:
        weight = (
            torch.randn(
                (num_weights, out_features, in_features),
                generator=gen,
                device="cuda",
                dtype=torch.float32,
            )
            * scale
        ).to(torch.bfloat16)
        modality_ids = torch.tensor(
            [pattern[i % len(pattern)] for i in range(t_len)],
            device="cuda",
            dtype=torch.int64,
        )
    x = torch.randn((t_len, in_features), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    grad_y = torch.randn(
        (t_len, out_features), generator=gen, device="cuda", dtype=torch.float32
    ).to(torch.bfloat16)
    return x, weight, modality_ids, grad_y


def _run_once(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    grad_y: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    need_x_grad: bool = True,
    need_w_grad: bool = True,
):
    x_in = x.detach().clone().requires_grad_(True) if need_x_grad else x.detach()
    w_in = weight.detach().clone().requires_grad_(True) if need_w_grad else weight.detach()
    y = ops.magi2_row_invariant_linear(x_in, w_in, modality_ids, out_dtype=out_dtype)
    y.backward(grad_y)
    return y.detach(), x_in.grad, w_in.grad


def _check_against_reference(
    y: torch.Tensor,
    dx: torch.Tensor | None,
    dw: torch.Tensor | None,
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    grad_y: torch.Tensor,
    *,
    label: str,
) -> None:
    y_ref = ref.row_invariant_linear_reference_fp32(x, weight, modality_ids)
    torch.testing.assert_close(y.float(), y_ref, **WS1_RED_BF16)
    dx_ref = dw_ref = None
    if dx is not None or dw is not None:
        dx_ref, dw_ref = ref.row_invariant_linear_backward_reference_fp32(
            x, weight, grad_y, modality_ids
        )
    if dx is not None:
        assert dx_ref is not None
        torch.testing.assert_close(dx.float(), dx_ref, **WS1_GRAD_BF16)
    if dw is not None:
        assert dw_ref is not None
        if weight.ndim == 2:
            s = _rms(dw_ref)
            assert s > 0.0, label
            torch.testing.assert_close(dw.float() / s, dw_ref / s, **WS1_GRAD_BF16)
        else:
            assert modality_ids is not None
            present = torch.bincount(modality_ids.to(torch.int64), minlength=weight.shape[0]) > 0
            for m in range(weight.shape[0]):
                if not bool(present[m]):
                    assert torch.equal(ref.raw_bits(dw[m]), ref.raw_bits(torch.zeros_like(dw[m])))
                    continue
                s = _rms(dw_ref[m])
                if s == 0.0:
                    torch.testing.assert_close(dw[m].float(), dw_ref[m], **WS1_GRAD_BF16)
                    continue
                torch.testing.assert_close(dw[m].float() / s, dw_ref[m] / s, **WS1_GRAD_BF16)


@pytest.mark.parametrize("shape", ref.ROW09_LINEAR_SHAPES, ids=lambda shape: shape.name)
def test_row09_all_shapes_probe_token_invariance_and_reference(
    shape: ref.Row09LinearShape,
) -> None:
    """All 6144-wide shapes: token bits at M=1/257/2049 and reference accuracy."""
    _require_cuda()
    torch.cuda.manual_seed(1654)
    token_counts = (1, 257, 2049)
    t_max = max(token_counts)
    x_full, weight, mod_full, dy_full = _cuda_inputs(
        out_features=shape.out_features,
        in_features=shape.in_features,
        num_weights=shape.num_weights,
        t_len=t_max,
        seed=1654 + shape.out_features + shape.in_features,
    )
    probe_rows = (0, 1, 2, 6) if shape.num_weights == 3 else (0, 3)
    if mod_full is not None:
        assert {int(mod_full[r]) for r in probe_rows} == set(range(ref.NUM_MODALITIES))

    seen_probe: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    batch_probe: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for token_count in token_counts:
        rows = [r for r in probe_rows if r < token_count]
        assert 0 in rows, f"{shape.name} M={token_count} must compare at least token 0"
        x_m = x_full[:token_count]
        mod_m = None if mod_full is None else mod_full[:token_count]
        dy_m = dy_full[:token_count]
        y_m, dx_m, _ = _run_once(
            x_m,
            weight,
            mod_m,
            dy_m,
            need_w_grad=False,
        )
        assert y_m.dtype == torch.bfloat16
        assert dx_m is not None and dx_m.dtype == torch.bfloat16
        for row in rows:
            entry = seen_probe.get(row)
            y_row = y_m[row : row + 1].clone()
            dx_row = dx_m[row : row + 1].clone()
            batch_probe[(row, token_count)] = (y_row, dx_row)
            if entry is None:
                seen_probe[row] = (y_row, dx_row)
            else:
                ref.assert_same_bits(
                    y_row, entry[0], label=f"{shape.name} y row={row} M={token_count}"
                )
                ref.assert_same_bits(
                    dx_row, entry[1], label=f"{shape.name} dx row={row} M={token_count}"
                )
        del y_m, dx_m

    expected_probes = {(r, c) for c in token_counts for r in probe_rows if r < c}
    assert set(batch_probe) == expected_probes

    # Token alone (M=1) vs the packed batch, for every probe modality.
    for row in probe_rows:
        x_one = x_full[row : row + 1]
        mod_one = None if mod_full is None else mod_full[row : row + 1]
        dy_one = dy_full[row : row + 1]
        y_one, dx_one, _ = _run_once(x_one, weight, mod_one, dy_one, need_w_grad=False)
        for token_count in token_counts:
            if row >= token_count:
                continue
            y_ref_row, dx_ref_row = batch_probe[(row, token_count)]
            ref.assert_same_bits(
                y_one[0],
                y_ref_row[0],
                label=f"{shape.name} y single row={row} M={token_count}",
            )
            ref.assert_same_bits(
                dx_one[0],
                dx_ref_row[0],
                label=f"{shape.name} dx single row={row} M={token_count}",
            )

    # Reference accuracy and dW determinism at a moderate token count.
    check_count = 257
    x_c = x_full[:check_count]
    mod_c = None if mod_full is None else mod_full[:check_count]
    dy_c = dy_full[:check_count]
    y_c, dx_c, dw_c = _run_once(x_c, weight, mod_c, dy_c)
    assert dw_c is not None and dw_c.dtype == torch.bfloat16
    assert tuple(dw_c.shape) == tuple(weight.shape)
    _check_against_reference(y_c, dx_c, dw_c, x_c, weight, mod_c, dy_c, label=shape.name)
    y_c2, dx_c2, dw_c2 = _run_once(x_c, weight, mod_c, dy_c)
    ref.assert_same_bits(y_c2, y_c, label=f"{shape.name} repeat y")
    ref.assert_same_bits(dx_c2, dx_c, label=f"{shape.name} repeat dx")
    ref.assert_same_bits(dw_c2, dw_c, label=f"{shape.name} repeat dW")


@pytest.mark.parametrize(
    "name,out_features,in_features,num_weights",
    [
        ("qkv_moe", 10240, 6144, 1),
        ("merge", 6144, 8192, 1),
        ("shared_expert_down", 6144, 2048, 1),
        ("dense_mlp_down", 6144, 16384, 3),
    ],
)
def test_row09_splitk_boundary_token_counts_2048_2049_4500(
    name: str, out_features: int, in_features: int, num_weights: int
) -> None:
    _require_cuda()
    token_counts = (2048, 2049, 4500)
    t_max = max(token_counts)
    x_full, weight, mod_full, dy_full = _cuda_inputs(
        out_features=out_features,
        in_features=in_features,
        num_weights=num_weights,
        t_len=t_max,
        seed=2049 + out_features,
    )
    probe_rows = (0, 1, 2, 2047)
    for token_count in token_counts:
        x_m = x_full[:token_count]
        mod_m = None if mod_full is None else mod_full[:token_count]
        dy_m = dy_full[:token_count]
        y_m, dx_m, _ = _run_once(x_m, weight, mod_m, dy_m, need_w_grad=False)
        if token_count == token_counts[0]:
            base_y = y_m.index_select(0, torch.tensor(probe_rows, device="cuda"))
            base_dx = dx_m.index_select(0, torch.tensor(probe_rows, device="cuda"))
            del y_m, dx_m
            continue
        idx = torch.tensor(probe_rows, device="cuda")
        ref.assert_same_bits(y_m.index_select(0, idx), base_y, label=f"{name} y M={token_count}")
        ref.assert_same_bits(dx_m.index_select(0, idx), base_dx, label=f"{name} dx M={token_count}")
        del y_m, dx_m


def test_modal_linear_dw_isolation_chunked_order_and_determinism() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(9030)
    t_len, k, n = 211, 256, 512
    x = torch.randn((t_len, k), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    w = (
        torch.randn((3, n, k), generator=gen, device="cuda", dtype=torch.float32) * (k**-0.5)
    ).to(torch.bfloat16)
    mod = _make_modality_ids(t_len, device="cuda")
    dy = torch.randn((t_len, n), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )

    y0, dx0, dw0 = _run_once(x, w, mod, dy)
    assert y0.dtype == torch.bfloat16
    assert dx0.dtype == torch.bfloat16
    assert dw0.dtype == torch.bfloat16 and tuple(dw0.shape) == (3, n, k)
    _check_against_reference(y0, dx0, dw0, x, w, mod, dy, label="modal base")

    # Determinism across repeated runs.
    y1, dx1, dw1 = _run_once(x, w, mod, dy)
    ref.assert_same_bits(y1, y0, label="repeat y")
    ref.assert_same_bits(dx1, dx0, label="repeat dx")
    ref.assert_same_bits(dw1, dw0, label="repeat dW")

    # Re-grouping tokens by modality (same within-modality order) preserves y,
    # dx per token and every modality's dW bytes.
    perm = torch.cat([(mod == m).nonzero(as_tuple=False).flatten() for m in range(3)])
    x_perm = x.index_select(0, perm)
    mod_perm = mod.index_select(0, perm)
    dy_perm = dy.index_select(0, perm)
    y_p, dx_p, dw_p = _run_once(x_perm, w, mod_perm, dy_perm)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(t_len, device="cuda")
    ref.assert_same_bits(y_p.index_select(0, inv), y0, label="block-reorder y")
    ref.assert_same_bits(dx_p.index_select(0, inv), dx0, label="block-reorder dx")
    for m in range(3):
        ref.assert_same_bits(dw_p[m], dw0[m], label=f"block-reorder dW[{m}]")

    # Reordering tokens inside a modality changes dW summation order but keeps
    # every token's output/input-gradient bits identical.
    shuffle_gen = torch.Generator(device="cuda").manual_seed(9031)
    perm2 = torch.randperm(t_len, generator=shuffle_gen, device="cuda")
    x_perm2 = x.index_select(0, perm2)
    mod_perm2 = mod.index_select(0, perm2)
    dy_perm2 = dy.index_select(0, perm2)
    y_p2, dx_p2, dw_p2 = _run_once(x_perm2, w, mod_perm2, dy_perm2)
    inv2 = torch.empty_like(perm2)
    inv2[perm2] = torch.arange(t_len, device="cuda")
    ref.assert_same_bits(y_p2.index_select(0, inv2), y0, label="shuffle y")
    ref.assert_same_bits(dx_p2.index_select(0, inv2), dx0, label="shuffle dx")
    _check_against_reference(y_p2, dx_p2, dw_p2, x_perm2, w, mod_perm2, dy_perm2, label="shuffle")

    # Changing tokens of modality 1 leaves other modalities' y, dx, and dW
    # byte-identical, and absent modalities have exact +0 dW.
    rows_m1 = (mod == 1).nonzero(as_tuple=False).flatten()
    x_alt = x.clone()
    dy_alt = dy.clone()
    x_alt[rows_m1] = -x_alt[rows_m1]
    dy_alt[rows_m1] = -dy_alt[rows_m1]
    y_alt, dx_alt, dw_alt = _run_once(x_alt, w, mod, dy_alt)
    rows_other = torch.cat([(mod == m).nonzero(as_tuple=False).flatten() for m in (0, 2)])
    ref.assert_same_bits(
        y_alt.index_select(0, rows_other), y0.index_select(0, rows_other), label="isolation y"
    )
    ref.assert_same_bits(
        dx_alt.index_select(0, rows_other), dx0.index_select(0, rows_other), label="isolation dx"
    )
    for m in (0, 2):
        ref.assert_same_bits(dw_alt[m], dw0[m], label=f"isolation dW[{m}]")

    # Missing modality: exact zero dW with +0 bits.
    mod_no1 = torch.where(mod == 1, torch.tensor(0, device="cuda", dtype=torch.int64), mod)
    y_n1, dx_n1, dw_n1 = _run_once(x, w, mod_no1, dy)
    zero = torch.zeros((n, k), device="cuda", dtype=torch.bfloat16)
    assert torch.equal(ref.raw_bits(dw_n1[1]), ref.raw_bits(zero))
    assert _rms(dw_n1[0]) > 0.0 and _rms(dw_n1[2]) > 0.0

    # FP32 output dtype still rounds grad_y to BF16 and returns BF16 dx/dW.
    y_f32, dx_f32, dw_f32 = _run_once(x, w, mod, dy.float(), out_dtype=torch.float32)
    assert y_f32.dtype == torch.float32
    assert dx_f32.dtype == torch.bfloat16 and dw_f32.dtype == torch.bfloat16
    y_f32_ref = ref.row_invariant_linear_reference_fp32(x, w, mod)
    torch.testing.assert_close(y_f32, y_f32_ref, **WS1_RED_BF16)
    dx_f32_ref, dw_f32_ref = ref.row_invariant_linear_backward_reference_fp32(x, w, dy.float(), mod)
    torch.testing.assert_close(dx_f32.float(), dx_f32_ref, **WS1_GRAD_BF16)
    for m in range(3):
        s = _rms(dw_f32_ref[m])
        torch.testing.assert_close(dw_f32[m].float() / s, dw_f32_ref[m] / s, **WS1_GRAD_BF16)


def test_modal_linear_dw_reduces_tokens_in_original_order() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(9035)
    t_len, k, n = 211, 256, 128
    x = torch.randn((t_len, k), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    w = (
        torch.randn((3, n, k), generator=gen, device="cuda", dtype=torch.float32) * (k**-0.5)
    ).to(torch.bfloat16)
    mod = _make_modality_ids(t_len, device="cuda")
    dy = torch.randn((t_len, n), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )

    # Make the per-modality reduction order observable in dW[0, 0]: two huge
    # opposing products cancel, and the small terms survive only in original order.
    big = float(2**25)
    for m in range(3):
        ids = (mod == m).nonzero(as_tuple=False).flatten()
        x[ids, 0] = 1.0
        dy[ids, 0] = 1.0
        dy[ids[0], 0] = big
        dy[ids[1], 0] = -big

    *_, dw = _run_once(x, w, mod, dy)
    assert dw is not None
    for m in range(3):
        ids = (mod == m).nonzero(as_tuple=False).flatten()
        x_m = x.index_select(0, ids)
        dy_m = dy.index_select(0, ids)
        _, _, dw_m = _run_once(x_m, w[m], None, dy_m)
        assert dw_m is not None
        ref.assert_same_bits(dw[m], dw_m, label=f"three-weight vs single-weight dW[{m}]")

        # Sanity check that this data makes the reduction order observable.
        ids_rev = ids.flip(0)
        _, _, dw_rev = _run_once(
            x.index_select(0, ids_rev), w[m], None, dy.index_select(0, ids_rev)
        )
        assert dw_rev is not None
        assert not ref.raw_bits_equal(
            dw_m, dw_rev
        ), f"test data must make dW order-sensitive for modality {m}"


def test_one_weight_linear_reference_and_requires_grad_flags() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(9040)
    t_len, k, n = 65, 384, 512
    x = torch.randn((t_len, k), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    w = (torch.randn((n, k), generator=gen, device="cuda", dtype=torch.float32) * (k**-0.5)).to(
        torch.bfloat16
    )
    dy = torch.randn((t_len, n), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    y, dx, dw = _run_once(x, w, None, dy)
    _check_against_reference(y, dx, dw, x, w, None, dy, label="one weight")

    # Only requested gradients are computed.
    _, dx_only, dw_none = _run_once(x, w, None, dy, need_w_grad=False)
    assert dx_only is not None and dw_none is None
    _, dx_none, dw_only = _run_once(x, w, None, dy, need_x_grad=False)
    assert dx_none is None and dw_only is not None
    ref.assert_same_bits(dx_only, dx, label="dx-only")
    ref.assert_same_bits(dw_only, dw, label="dw-only")

    # Empty input.
    empty_x = torch.empty((0, k), device="cuda", dtype=torch.bfloat16)
    empty_dy = torch.empty((0, n), device="cuda", dtype=torch.bfloat16)
    y_e, dx_e, dw_e = _run_once(empty_x, w, None, empty_dy)
    assert y_e.shape == (0, n) and y_e.dtype == torch.bfloat16
    assert dx_e.shape == (0, k)
    assert torch.equal(ref.raw_bits(dw_e), ref.raw_bits(torch.zeros_like(dw_e)))

    # Empty three-weight input.
    w3 = torch.stack([w, w, w])
    empty_mod = torch.empty((0,), device="cuda", dtype=torch.int64)
    y_e3, dx_e3, dw_e3 = _run_once(empty_x, w3, empty_mod, empty_dy)
    assert y_e3.shape == (0, n)
    assert dx_e3.shape == (0, k)
    assert dw_e3.shape == (3, n, k)
    assert torch.equal(ref.raw_bits(dw_e3), ref.raw_bits(torch.zeros_like(dw_e3)))


def test_env_numerics_toggles_do_not_change_result_bits() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(9050)
    t_len, k, n = 48, 256, 384
    x = torch.randn((t_len, k), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    w = (
        torch.randn((3, n, k), generator=gen, device="cuda", dtype=torch.float32) * (k**-0.5)
    ).to(torch.bfloat16)
    mod = _make_modality_ids(t_len, device="cuda")
    dy = torch.randn((t_len, n), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    y0, dx0, dw0 = _run_once(x, w, mod, dy)

    saved = {
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "reduced": getattr(
            torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", None
        ),
        "cudnn_det": torch.backends.cudnn.deterministic,
        "cudnn_bench": torch.backends.cudnn.benchmark,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        if saved["reduced"] is not None:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("medium")
        torch.use_deterministic_algorithms(False)
        y1, dx1, dw1 = _run_once(x, w, mod, dy)
        ref.assert_same_bits(y1, y0, label="flags on y")
        ref.assert_same_bits(dx1, dx0, label="flags on dx")
        ref.assert_same_bits(dw1, dw0, label="flags on dW")

        torch.use_deterministic_algorithms(True)
        y2, dx2, dw2 = _run_once(x, w, mod, dy)
        ref.assert_same_bits(y2, y0, label="deterministic y")
        ref.assert_same_bits(dx2, dx0, label="deterministic dx")
        ref.assert_same_bits(dw2, dw0, label="deterministic dW")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved["tf32"]
        if saved["reduced"] is not None:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved["reduced"]
        torch.backends.cudnn.deterministic = saved["cudnn_det"]
        torch.backends.cudnn.benchmark = saved["cudnn_bench"]
        torch.set_float32_matmul_precision(saved["matmul_precision"])
        torch.use_deterministic_algorithms(False)


def test_strict_linear_never_calls_torch_linear_or_mm_and_records_triton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(9060)
    t_len, k, n = 32, 128, 256
    x = torch.randn((t_len, k), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )
    w = (
        torch.randn((3, n, k), generator=gen, device="cuda", dtype=torch.float32) * (k**-0.5)
    ).to(torch.bfloat16)
    mod = _make_modality_ids(t_len, device="cuda")
    dy = torch.randn((t_len, n), generator=gen, device="cuda", dtype=torch.float32).to(
        torch.bfloat16
    )

    def _forbidden(*args, **kwargs):
        raise AssertionError("strict row_invariant_linear must not call cuBLAS/torch matmul")

    monkeypatch.setattr(F, "linear", _forbidden)
    monkeypatch.setattr(torch, "mm", _forbidden)
    monkeypatch.setattr(torch, "matmul", _forbidden)
    reset_backward_runtime()
    try:
        _run_once(x, w, mod, dy)
        events = snapshot_backward_runtime()
    finally:
        reset_backward_runtime()
    assert "row_invariant_linear" in events
    event = events["row_invariant_linear"]
    assert event["kernel_ids"] == [ops.TRITON_KERNEL_ID]
    assert all("cublas" not in kid and "quack" not in kid for kid in event["kernel_ids"])
    assert event["family"] == "cuda"


def test_preview_det_linear_forwarding_matches_row_invariant_linear() -> None:
    _require_cuda()
    gen = torch.Generator(device="cuda").manual_seed(9070)
    monkeypatch_env = {"RL_KERNEL_MAGI2_DENSE_BACKEND": "triton"}
    import os

    previous = os.environ.get(mds.ENV)
    os.environ[mds.ENV] = monkeypatch_env["RL_KERNEL_MAGI2_DENSE_BACKEND"]
    mds._resolve_backend.cache_clear()
    try:
        for out_dtype in (torch.bfloat16, torch.float32):
            x = torch.randn((37, 256), generator=gen, device="cuda", dtype=torch.float32).to(
                torch.bfloat16
            )
            w = (
                torch.randn((512, 256), generator=gen, device="cuda", dtype=torch.float32)
                * (256**-0.5)
            ).to(torch.bfloat16)
            dy = torch.randn((37, 512), generator=gen, device="cuda", dtype=torch.float32).to(
                torch.bfloat16
            )

            xp = x.clone().requires_grad_(True)
            wp = w.clone().requires_grad_(True)
            yp = mds._DetLinearNoBiasFn.apply(xp, wp, out_dtype)
            reset_backward_runtime()
            yp.backward(dy)
            preview_events = snapshot_backward_runtime()
            reset_backward_runtime()

            xr = x.clone().requires_grad_(True)
            wr = w.clone().requires_grad_(True)
            yr = ops.row_invariant_linear(xr, wr, out_dtype=out_dtype)
            yr.backward(dy)

            assert yp.dtype == out_dtype and yr.dtype == out_dtype
            ref.assert_same_bits(yp, yr, label=f"preview y {out_dtype}")
            ref.assert_same_bits(xp.grad, xr.grad, label=f"preview dx {out_dtype}")
            ref.assert_same_bits(wp.grad, wr.grad, label=f"preview dW {out_dtype}")
            assert "modal_dense_swiglu7" in preview_events
            event = preview_events["modal_dense_swiglu7"]
            assert event["kernel_ids"] == [ops.TRITON_KERNEL_ID]
            assert event["impl"] == "det_bf16_fp32_accum_gemm_bwd"
    finally:
        if previous is None:
            os.environ.pop(mds.ENV, None)
        else:
            os.environ[mds.ENV] = previous
        mds._resolve_backend.cache_clear()


def test_cublas_negative_control_detects_token_dependence() -> None:
    """Native F.linear/torch.mm must be caught if their bits change with M."""
    _require_cuda()
    device_name = torch.cuda.get_device_name(0)
    candidates = (
        # Dense MLP shape (preferred by RFC #1654 / fusheng-ji B200 observation).
        ("dense_mlp_gate_up", 32768, 6144, 2049, (1, 257, 2049), False),
        ("dense_mlp_down", 6144, 16384, 2049, (1, 257, 1024, 2049), True),
        ("qkv_dense", 10240, 6144, 2049, (1, 257, 2049), False),
        # Non-6144 fallback observed in RFC #1654 (down 2048->512, 3/8/64 tokens).
        ("fallback_down_2048_512", 512, 2048, 9688, (1, 3, 8, 64, 257, 1024, 4844, 9688), True),
    )
    reports = []
    for name, out_f, in_f, t_len, token_counts, with_grad in candidates:
        gen = torch.Generator(device="cuda").manual_seed(9080 + out_f + in_f)
        scale = in_f**-0.5
        x = torch.randn((t_len, in_f), generator=gen, device="cuda", dtype=torch.float32).to(
            torch.bfloat16
        )
        weight = (
            torch.randn((out_f, in_f), generator=gen, device="cuda", dtype=torch.float32) * scale
        ).to(torch.bfloat16)
        grad_y = None
        if with_grad:
            grad_y = torch.randn(
                (t_len, out_f), generator=gen, device="cuda", dtype=torch.float32
            ).to(torch.bfloat16)
        report = ops.detect_native_linear_token_dependence(
            x, weight, token_counts=token_counts, grad_y=grad_y
        )
        reports.append((name, report))
        summary = ", ".join(
            f"{probe}:{info['total_differing_rows']}" for probe, info in report["probes"].items()
        )
        print(
            f"[row09 cublas negative] gpu={device_name} shape={name} "
            f"weight=({out_f},{in_f}) M={report['token_counts']} differing_rows=({summary})"
        )

    assert any(report["token_dependent"] for _, report in reports), (
        "native cuBLAS/torch linear showed no token-count drift on "
        f"{device_name} for any tested shape; tested: "
        + "; ".join(
            f"{name} weight=({r['weight_shape']}) counts={r['token_counts']} "
            f"probes={r['probes']}"
            for name, r in reports
        )
    )
