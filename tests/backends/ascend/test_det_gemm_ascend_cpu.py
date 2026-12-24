# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU logic verification for Ascend deterministic GEMM (#563 Task 4).

Uses an exact CPU simulator of the seven `_C_npu` GEMM entry points so that
validation rules, registry/semantic-catalog separation, Qwen3.6 MoE shapes,
empty inputs, ND leading dims, bias/cast semantics, autograd VJPs, and
bitwise invariance contracts are verified locally without an NPU host.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.ascend.gemm import (
    ASCEND_DET_GEMM_BF16_BACKEND_ID,
    ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID,
    DetGemmAscendFP32AccumOp,
    DetGemmAscendOp,
    det_gemm_linear,
    det_gemm_linear_fp32_accum,
    deterministic_gemm_ascend,
    deterministic_gemm_ascend_fp32_accum,
)
from rl_engine.backends.ascend.gemm import det_gemm as det_gemm_mod
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)
from rl_engine.reference.gemm.det_gemm import (
    DetGemmRowwiseFP32ReferenceOp,
    DetGemmTreeReferenceOp,
)
from rl_engine.runtime.registry import KernelRegistry, OpBackend
from rl_engine.runtime.semantic_registry import (
    OperatorRequirements,
    OperatorResolutionError,
    OperatorResolutionPolicy,
)

_TREE_LEAF = 32
_MAX_REDUCTION_LEN = 32 << 20
_ROWWISE_TILE = 4096
_BF16_ATOL = 5.0e-2
_BF16_RTOL = 2.0e-2
_FP32_ATOL = 1.0e-4
_FP32_RTOL = 1.0e-4


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    view_dtype = torch.int32 if actual.dtype == torch.float32 else torch.int16
    assert torch.equal(
        actual.contiguous().view(view_dtype),
        expected.contiguous().view(view_dtype),
    )


def _mid_tree_merge_count(leaf: int, n_leaves: int) -> int:
    lo = 0
    hi = n_leaves
    count = 0
    while hi - lo > 1:
        mid = lo + (hi - lo) // 2
        if leaf < mid:
            hi = mid
            count = 0
        else:
            lo = mid
            count += 1
    return count


def _simulate_bf16_tree(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    rhs_transposed: bool,
    out_transposed: bool,
    out_fp32: bool,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    assert lhs.dtype == torch.bfloat16 and rhs.dtype == torch.bfloat16
    assert lhs.ndim == 2 and rhs.ndim == 2
    m, r = lhs.shape
    n = rhs.shape[0] if rhs_transposed else rhs.shape[1]
    rhs_r = rhs.shape[1] if rhs_transposed else rhs.shape[0]
    assert rhs_r == r, "reduction dim mismatch"
    assert 0 <= r <= _MAX_REDUCTION_LEN
    if bias is not None:
        assert bias.ndim == 1 and bias.numel() == n
        assert bias.dtype in (torch.bfloat16, torch.float32)

    out_dtype = torch.float32 if out_fp32 else torch.bfloat16
    if m == 0 or n == 0:
        return torch.empty((n, m) if out_transposed else (m, n), dtype=out_dtype)
    if r == 0:
        if bias is not None:
            out = bias.float().unsqueeze(0).expand(m, n).to(out_dtype).contiguous()
        else:
            out = torch.zeros((m, n), dtype=out_dtype)
        return out.t().contiguous() if out_transposed else out

    rhs_kn = rhs.t().contiguous() if rhs_transposed else rhs.contiguous()
    lhs_f = lhs.contiguous().float()
    rhs_f = rhs_kn.float()
    num_leaves = (r + _TREE_LEAF - 1) // _TREE_LEAF
    stack: list[torch.Tensor] = []

    for leaf in range(num_leaves):
        start = leaf * _TREE_LEAF
        end = min(start + _TREE_LEAF, r)
        acc = (lhs_f[:, start:end] @ rhs_f[start:end, :]).to(torch.bfloat16).float()
        for _ in range(_mid_tree_merge_count(leaf, num_leaves)):
            left = stack.pop()
            acc = (acc + left).to(torch.bfloat16).float()
        if leaf + 1 < num_leaves:
            stack.append(acc)

    assert len(stack) == 0
    if bias is not None:
        acc = acc + bias.float().unsqueeze(0)
    out = acc if out_fp32 else acc.to(torch.bfloat16)
    return out.t().contiguous() if out_transposed else out.contiguous()


class _FakeCnpuDetGemm:
    """Exact CPU simulator mirroring the C++ validation and kernel math."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def det_gemm_ascend_fwd(self, a, b, bias=None):
        self.calls.append("det_gemm_ascend_fwd")
        return _simulate_bf16_tree(
            a, b, rhs_transposed=False, out_transposed=False, out_fp32=False, bias=bias
        )

    def det_gemm_ascend_fwd_rhs_transposed(self, a, bt, bias=None):
        self.calls.append("det_gemm_ascend_fwd_rhs_transposed")
        return _simulate_bf16_tree(
            a, bt, rhs_transposed=True, out_transposed=False, out_fp32=False, bias=bias
        )

    def det_gemm_ascend_fwd_fp32(self, a, b, bias=None):
        self.calls.append("det_gemm_ascend_fwd_fp32")
        return _simulate_bf16_tree(
            a, b, rhs_transposed=False, out_transposed=False, out_fp32=True, bias=bias
        )

    def det_gemm_ascend_da(self, dc, b):
        self.calls.append("det_gemm_ascend_da")
        assert dc.ndim == 2 and b.ndim == 2 and b.shape[1] == dc.shape[1]
        return _simulate_bf16_tree(
            dc, b, rhs_transposed=True, out_transposed=False, out_fp32=False
        )

    def det_gemm_ascend_db(self, a, dc):
        self.calls.append("det_gemm_ascend_db")
        assert a.ndim == 2 and dc.ndim == 2 and dc.shape[0] == a.shape[0]
        return _simulate_bf16_tree(
            a.t().contiguous(), dc, rhs_transposed=False, out_transposed=False, out_fp32=False
        )

    def det_gemm_ascend_db_transposed(self, a, dc):
        self.calls.append("det_gemm_ascend_db_transposed")
        assert a.ndim == 2 and dc.ndim == 2 and dc.shape[0] == a.shape[0]
        return _simulate_bf16_tree(
            a.t().contiguous(), dc, rhs_transposed=False, out_transposed=True, out_fp32=False
        )

    def det_gemm_rowwise_ascend_fwd_fp32(self, a, b, bias=None, rhs_transposed=False):
        self.calls.append("det_gemm_rowwise_ascend_fwd_fp32")
        assert a.ndim == 2 and b.ndim == 2
        allowed = (torch.float32, torch.bfloat16, torch.float16)
        assert a.dtype in allowed and b.dtype in allowed
        m, k = a.shape
        n = b.shape[0] if rhs_transposed else b.shape[1]
        rhs_k = b.shape[1] if rhs_transposed else b.shape[0]
        assert rhs_k == k
        if bias is not None:
            assert bias.ndim == 1 and bias.numel() == n and bias.dtype in allowed
        if m == 0 or n == 0:
            return torch.empty((m, n), dtype=torch.float32)
        if k == 0:
            if bias is not None:
                return bias.float().unsqueeze(0).expand(m, n).contiguous()
            return torch.zeros((m, n), dtype=torch.float32)
        a_f32 = a.float().contiguous()
        b_f32 = (b.t() if rhs_transposed else b).float().contiguous()
        acc = torch.zeros((m, n), dtype=torch.float32)
        for row in range(m):
            row_acc = torch.zeros((n,), dtype=torch.float32)
            for start in range(0, k, _ROWWISE_TILE):
                end = min(start + _ROWWISE_TILE, k)
                row_acc = row_acc + (a_f32[row : row + 1, start:end] @ b_f32[start:end, :]).squeeze(0)
            acc[row] = row_acc
        if bias is not None:
            acc = acc + bias.float().unsqueeze(0)
        return acc


@pytest.fixture
def fake_cnpu(monkeypatch):
    fake = _FakeCnpuDetGemm()
    monkeypatch.setattr(det_gemm_mod, "_C_npu", fake)
    monkeypatch.setattr(det_gemm_mod, "_NPU_EXT_AVAILABLE", True)
    monkeypatch.setattr(det_gemm_mod, "_EXPECTED_DEVICE_TYPE", "cpu")
    return fake


def _rand(*shape, seed=0, dtype=torch.bfloat16):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=gen, dtype=dtype)


# ---------------------------------------------------------------------------
# Registration & fail-closed validation
# ---------------------------------------------------------------------------


def test_registry_and_semantic_catalog_register_separate_ascend_entries():
    registry = KernelRegistry()
    assert registry._priority_map["npu"]["det_gemm"] == [OpBackend.ASCEND_DET_GEMM]
    assert registry._priority_map["npu"]["det_gemm_fp32_accum"] == [
        OpBackend.ASCEND_DET_GEMM_FP32_ACCUM
    ]

    session = registry.semantic.session(policy=OperatorResolutionPolicy(strict=True))
    bf16_res = session.resolve(
        semantic_op="det_gemm",
        requested_backend=ASCEND_DET_GEMM_BF16_BACKEND_ID,
        target="training",
        requirements=OperatorRequirements(
            device="npu",
            dtype="bfloat16",
            alignment_properties={"accumulation_dtype": "float32_leaf_bf16_node"},
        ),
    )
    assert bf16_res.descriptor.backend_id == ASCEND_DET_GEMM_BF16_BACKEND_ID
    assert (
        bf16_res.descriptor.implementation_class_or_factory
        == "rl_engine.backends.ascend.gemm.det_gemm.DetGemmAscendOp"
    )

    fp32_res = session.resolve(
        semantic_op="det_gemm",
        requested_backend=ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID,
        target="training",
        requirements=OperatorRequirements(
            device="npu",
            dtype="float32",
            alignment_properties={"accumulation_dtype": "float32"},
        ),
    )
    assert fp32_res.descriptor.backend_id == ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID
    assert (
        fp32_res.descriptor.implementation_class_or_factory
        == "rl_engine.backends.ascend.gemm.det_gemm.DetGemmAscendFP32AccumOp"
    )

    # Strict semantic catalog must reject mismatched dtype / device / accumulation rules.
    for bad_req in (
        OperatorRequirements(device="npu", dtype="float32"),
        OperatorRequirements(device="cuda", dtype="bfloat16"),
        OperatorRequirements(
            device="npu",
            dtype="bfloat16",
            alignment_properties={"accumulation_dtype": "float32"},
        ),
    ):
        with pytest.raises(OperatorResolutionError):
            session.resolve(
                semantic_op="det_gemm",
                requested_backend=ASCEND_DET_GEMM_BF16_BACKEND_ID,
                target="training",
                requirements=bad_req,
            )


def test_fail_closed_without_npu_device_or_extension(monkeypatch):
    fake = _FakeCnpuDetGemm()
    monkeypatch.setattr(det_gemm_mod, "_C_npu", fake)
    monkeypatch.setattr(det_gemm_mod, "_NPU_EXT_AVAILABLE", True)
    monkeypatch.setattr(det_gemm_mod, "_EXPECTED_DEVICE_TYPE", "npu")

    bf16_op = DetGemmAscendOp()
    fp32_op = DetGemmAscendFP32AccumOp()
    a, b = _rand(2, 32), _rand(32, 16)
    with pytest.raises(ValueError, match="npu"):
        bf16_op(a, b)
    with pytest.raises(ValueError, match="npu"):
        fp32_op(a, b)

    monkeypatch.setattr(det_gemm_mod, "_C_npu", object())
    with pytest.raises(RuntimeError, match="missing"):
        DetGemmAscendOp()
    with pytest.raises(RuntimeError, match="FP32 rowwise deterministic GEMM"):
        DetGemmAscendFP32AccumOp()

    monkeypatch.setattr(det_gemm_mod, "_NPU_EXT_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="_C_npu"):
        DetGemmAscendOp()
    with pytest.raises(RuntimeError, match="_C_npu"):
        DetGemmAscendFP32AccumOp()


def test_capability_metadata_and_validation_errors(fake_cnpu):
    bf16_op = DetGemmAscendOp()
    fp32_op = DetGemmAscendFP32AccumOp()

    bf16_cap = bf16_op.capability_metadata()
    fp32_cap = fp32_op.capability_metadata()
    assert bf16_cap["backend_id"] == ASCEND_DET_GEMM_BF16_BACKEND_ID
    assert bf16_cap["k_chunk_size"] == 32
    assert bf16_cap["max_reduction_len"] == 33_554_432
    assert bf16_cap["accumulation_dtype"] == "float32_leaf_bf16_node"
    assert bf16_cap["fallback_allowed"] is False

    assert fp32_cap["backend_id"] == ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID
    assert fp32_cap["k_chunk_size"] == 64
    assert fp32_cap["accumulation_dtype"] == "float32"
    assert fp32_cap["fallback_allowed"] is False

    # Dtype mismatch on BF16 tree op.
    with pytest.raises(TypeError, match="unsupported input dtypes"):
        bf16_op(_rand(2, 32, dtype=torch.float32), _rand(32, 16, dtype=torch.float32))
    # Invalid bias shape / dtype even when M == 0.
    with pytest.raises(ValueError, match="bias must be 1D"):
        bf16_op(_rand(0, 32), _rand(32, 16), bias=_rand(15))
    with pytest.raises(TypeError, match="unsupported bias dtype"):
        bf16_op(_rand(0, 32), _rand(32, 16), bias=_rand(16, dtype=torch.float16))
    # K mismatch.
    with pytest.raises(ValueError, match="reduction dim mismatch"):
        bf16_op(_rand(2, 32), _rand(31, 16))
    with pytest.raises(ValueError, match="reduction dim mismatch"):
        fp32_op.linear(_rand(2, 32), _rand(16, 31))
    # R > 33,554,432 exceeds TREE_DEPTH=20 cap.
    with pytest.raises(ValueError, match="exceeds max supported"):
        bf16_op(
            torch.empty((0, _MAX_REDUCTION_LEN + 1), dtype=torch.bfloat16),
            torch.empty((_MAX_REDUCTION_LEN + 1, 8), dtype=torch.bfloat16),
        )
    # Invalid output dtype on FP32-accum op.
    with pytest.raises(TypeError, match="unsupported output_dtype"):
        fp32_op(_rand(2, 32), _rand(32, 16), output_dtype=torch.float64)


# ---------------------------------------------------------------------------
# Reference operator checks (including K=0 regression)
# ---------------------------------------------------------------------------


def test_reference_ops_handle_empty_nd_bias_and_stack_tree_parity():
    tree_ref = DetGemmTreeReferenceOp()
    row_ref = DetGemmRowwiseFP32ReferenceOp()

    for n_leaves in (1, 2, 3, 5, 7, 15, 16, 17, 65, 96, 128, 129):
        k = n_leaves * 32 - 3
        a, b = _rand(2, k, seed=1), _rand(k, 8, seed=2)
        sim = _simulate_bf16_tree(
            a, b, rhs_transposed=False, out_transposed=False, out_fp32=False
        )
        ref = tree_ref(a, b)
        _assert_bitwise_equal(sim, ref)

    # K=0 regression check: must not recurse infinitely.
    bias = _rand(6, seed=9, dtype=torch.float32)
    out_tree_k0 = tree_ref(_rand(2, 3, 0), _rand(0, 6), bias=bias, output_fp32=True)
    assert out_tree_k0.shape == (2, 3, 6) and out_tree_k0.dtype == torch.float32
    _assert_bitwise_equal(out_tree_k0, bias.unsqueeze(0).unsqueeze(0).expand(2, 3, 6))

    out_row_k0 = row_ref(_rand(2, 3, 0), _rand(0, 6), bias=bias, output_dtype=torch.bfloat16)
    assert out_row_k0.shape == (2, 3, 6) and out_row_k0.dtype == torch.bfloat16
    _assert_bitwise_equal(
        out_row_k0, bias.to(torch.bfloat16).unsqueeze(0).unsqueeze(0).expand(2, 3, 6)
    )

    # K=4097 tile boundary check for rowwise reference.
    a = _rand(2, 4097, seed=11)
    w = _rand(13, 4097, seed=12)
    row_lin = row_ref.linear(a, w, bias=_rand(13, seed=13, dtype=torch.float32))
    row_mm = row_ref(a, w.t().contiguous(), bias=_rand(13, seed=13, dtype=torch.float32))
    _assert_bitwise_equal(row_lin, row_mm)


# ---------------------------------------------------------------------------
# Qwen3.6-35B-A3B target shapes & long reductions
# ---------------------------------------------------------------------------


_QWEN36_PROJECTION_SHAPES = [
    ("q_proj", 2, 2048, 8192),
    ("kv_proj", 2, 2048, 512),
    ("o_proj", 2, 4096, 2048),
    ("in_proj_qkv", 2, 2048, 8192),
    ("in_proj_z", 2, 2048, 4096),
    ("in_proj_ab", 2, 2048, 32),
    ("router_gate", 2, 2048, 256),
    ("shared_expert_gate", 2, 2048, 1),
    ("expert_gate_up_m0", 0, 2048, 1024),
    ("expert_gate_up_m1", 1, 2048, 1024),
    ("expert_gate_up_m3", 3, 2048, 1024),
    ("expert_gate_up_m7", 7, 2048, 1024),
    ("expert_gate_up_m16", 16, 2048, 1024),
    ("expert_down_m3", 3, 512, 2048),
    ("expert_down_m16", 16, 512, 2048),
]


@pytest.mark.parametrize("name,m,k,n", _QWEN36_PROJECTION_SHAPES)
def test_qwen36_shapes_bf16_tree_and_fp32_accum(fake_cnpu, name, m, k, n):
    del name
    bf16_op = DetGemmAscendOp()
    fp32_op = DetGemmAscendFP32AccumOp()
    tree_ref = DetGemmTreeReferenceOp()
    row_ref = DetGemmRowwiseFP32ReferenceOp()

    a = _rand(m, k, seed=10)
    weight = _rand(n, k, seed=11)
    bias = _rand(n, seed=12, dtype=torch.float32)

    out_bf16 = bf16_op.linear(a, weight, bias=bias)
    ref_bf16 = tree_ref.linear(a, weight, bias=bias)
    assert out_bf16.dtype == torch.bfloat16 and out_bf16.shape == (m, n)
    _assert_bitwise_equal(out_bf16, ref_bf16)

    out_fp32 = fp32_op.linear(a, weight, bias=bias)
    ref_fp32 = row_ref.linear(a, weight, bias=bias)
    assert out_fp32.dtype == torch.float32 and out_fp32.shape == (m, n)
    _assert_bitwise_equal(out_fp32, ref_fp32)
    if m > 0 and n > 0:
        fp64_ref = (a.double() @ weight.double().t()) + bias.double().unsqueeze(0)
        torch.testing.assert_close(
            out_fp32.double(), fp64_ref, atol=_FP32_ATOL, rtol=_FP32_RTOL
        )


def test_long_reduction_above_32768_and_rowwise_tile_boundary(fake_cnpu):
    bf16_op = DetGemmAscendOp()
    fp32_op = DetGemmAscendFP32AccumOp()
    tree_ref = DetGemmTreeReferenceOp()
    row_ref = DetGemmRowwiseFP32ReferenceOp()

    # R=32769 exceeds the previous 32768 TREE_DEPTH=10 limit.
    a = _rand(1, 32769, seed=20)
    b = _rand(32769, 8, seed=21)
    out = bf16_op(a, b)
    ref = tree_ref(a, b)
    _assert_bitwise_equal(out, ref)

    # K=4097 crosses the 4096-element rowwise tile boundary.
    a2 = _rand(2, 4097, seed=22)
    b2 = _rand(4097, 17, seed=23)
    out_f32 = fp32_op(a2, b2)
    ref_f32 = row_ref(a2, b2)
    _assert_bitwise_equal(out_f32, ref_f32)
    fp64_ref = a2.double() @ b2.double()
    torch.testing.assert_close(out_f32.double(), fp64_ref, atol=_FP32_ATOL, rtol=_FP32_RTOL)


# ---------------------------------------------------------------------------
# Empty inputs, ND leading dims, bias & output cast, backward & invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lead_shape,k,n",
    [
        ((0,), 64, 32),
        ((2, 0), 64, 32),
        ((4,), 64, 0),
        ((2, 3), 0, 16),
        ((2, 3), 96, 17),
    ],
)
def test_empty_and_nd_inputs_forward_and_backward(fake_cnpu, lead_shape, k, n):
    bf16_op = DetGemmAscendOp()
    fp32_op = DetGemmAscendFP32AccumOp()

    for op, out_dtype in ((bf16_op, torch.bfloat16), (fp32_op, torch.float32)):
        a = _rand(*lead_shape, k, seed=30).requires_grad_(True)
        b = _rand(k, n, seed=31).requires_grad_(True)
        bias = _rand(n, seed=32, dtype=torch.bfloat16).requires_grad_(True)
        reset_backward_runtime()
        out = op(a, b, bias=bias)
        assert out.shape == (*lead_shape, n) and out.dtype == out_dtype
        g = _rand(*lead_shape, n, seed=33, dtype=out_dtype)
        out.backward(g)
        rec = snapshot_backward_runtime()
        assert rec.get("det_gemm") is not None
        assert a.grad.shape == a.shape and a.grad.dtype == a.dtype
        assert b.grad.shape == b.shape and b.grad.dtype == b.dtype
        assert bias.grad.shape == bias.shape and bias.grad.dtype == bias.dtype

        if a.numel() > 0 and k > 0 and n > 0:
            exp_da = (g.double() @ b.detach().double().t()).to(a.dtype)
            exp_db = (a.detach().reshape(-1, k).double().t() @ g.reshape(-1, n).double()).to(
                b.dtype
            )
            exp_dbias = g.reshape(-1, n).double().sum(dim=0).to(bias.dtype)
            torch.testing.assert_close(a.grad.float(), exp_da.float(), atol=_BF16_ATOL, rtol=_BF16_RTOL)
            torch.testing.assert_close(b.grad.float(), exp_db.float(), atol=_BF16_ATOL, rtol=_BF16_RTOL)
            torch.testing.assert_close(
                bias.grad.float(), exp_dbias.float(), atol=_BF16_ATOL, rtol=_BF16_RTOL
            )
        elif k == 0 and a.numel() > 0 and n > 0:
            exp_dbias = g.reshape(-1, n).double().sum(dim=0).to(bias.dtype)
            torch.testing.assert_close(
                bias.grad.float(), exp_dbias.float(), atol=_BF16_ATOL, rtol=_BF16_RTOL
            )

        # Native [N, K] linear path with optional bias.
        a_lin = _rand(*lead_shape, k, seed=34).requires_grad_(True)
        w_lin = _rand(n, k, seed=35).requires_grad_(True)
        bias_lin = _rand(n, seed=36, dtype=torch.float32).requires_grad_(True)
        out_lin = op.linear(a_lin, w_lin, bias=bias_lin)
        assert out_lin.shape == (*lead_shape, n) and out_lin.dtype == out_dtype
        out_lin.backward(_rand(*lead_shape, n, seed=37, dtype=out_dtype))
        assert a_lin.grad.shape == a_lin.shape
        assert w_lin.grad.shape == w_lin.shape
        assert bias_lin.grad.shape == bias_lin.shape


@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
def test_bias_and_output_cast_semantics(fake_cnpu, bias_dtype):
    bf16_op = DetGemmAscendOp()
    fp32_op = DetGemmAscendFP32AccumOp()
    tree_ref = DetGemmTreeReferenceOp()
    row_ref = DetGemmRowwiseFP32ReferenceOp()

    a = _rand(5, 96, seed=40)
    b = _rand(96, 33, seed=41)
    bias = _rand(33, seed=42, dtype=bias_dtype)

    out_tree_bf16 = bf16_op(a, b, bias=bias)
    out_tree_fp32 = bf16_op.forward_fp32(a, b, bias=bias)
    out_tree_lin = bf16_op.linear(a, b.t().contiguous(), bias=bias)
    _assert_bitwise_equal(out_tree_bf16, tree_ref(a, b, bias=bias, output_fp32=False))
    _assert_bitwise_equal(out_tree_fp32, tree_ref(a, b, bias=bias, output_fp32=True))
    _assert_bitwise_equal(out_tree_lin, out_tree_bf16)

    for out_dt in (torch.float32, torch.bfloat16, torch.float16):
        out_accum = fp32_op(a, b, bias=bias, output_dtype=out_dt)
        out_accum_lin = fp32_op.linear(a, b.t().contiguous(), bias=bias, output_dtype=out_dt)
        ref_accum = row_ref(a, b, bias=bias, output_dtype=out_dt)
        assert out_accum.dtype == out_dt
        _assert_bitwise_equal(out_accum, ref_accum)
        _assert_bitwise_equal(out_accum_lin, out_accum)

    # Functional helpers match class methods bitwise.
    _assert_bitwise_equal(deterministic_gemm_ascend(a, b, bias=bias), out_tree_bf16)
    _assert_bitwise_equal(
        det_gemm_linear(a, b.t().contiguous(), bias=bias), out_tree_bf16
    )
    _assert_bitwise_equal(
        deterministic_gemm_ascend_fp32_accum(a, b, bias=bias, output_dtype=torch.bfloat16),
        fp32_op(a, b, bias=bias, output_dtype=torch.bfloat16),
    )
    _assert_bitwise_equal(
        det_gemm_linear_fp32_accum(
            a, b.t().contiguous(), bias=bias, output_dtype=torch.float32
        ),
        fp32_op.linear(a, b.t().contiguous(), bias=bias, output_dtype=torch.float32),
    )


def test_bitwise_batch_padding_permutation_repeated_tp2_and_layouts(fake_cnpu):
    bf16_op = DetGemmAscendOp()
    fp32_op = DetGemmAscendFP32AccumOp()

    k, n = 2048, 256
    b = _rand(k, n, seed=50)
    bias = _rand(n, seed=51, dtype=torch.float32)
    rows = _rand(17, k, seed=52)
    big = _rand(64, k, seed=53)
    big[:17] = rows
    perm = torch.tensor([16, 0, 5, 1, 12, 3, 7, 2, 15, 4, 8, 6, 14, 9, 13, 10, 11])
    repeated = rows[0:1].expand(19, k).contiguous()

    for op in (bf16_op, fp32_op):
        out1 = op(rows[0:1], b, bias=bias)
        out17 = op(rows, b, bias=bias)
        out64 = op(big, b, bias=bias)
        _assert_bitwise_equal(out1[0], out17[0])
        _assert_bitwise_equal(out17, out64[:17])

        # Row permutation invariance.
        out_perm = op(rows[perm], b, bias=bias)
        _assert_bitwise_equal(out_perm, out17[perm])

        # Repeated tokens yield bitwise-identical output rows.
        out_rep = op(repeated, b, bias=bias)
        for idx in range(out_rep.shape[0]):
            _assert_bitwise_equal(out_rep[idx], out1[0])

    # Backward dA batch invariance.
    row_g = rows[0:1].clone().requires_grad_(True)
    bf16_op(row_g, b, bias=bias).sum().backward()
    g1 = row_g.grad.clone()
    big_g = big.clone().requires_grad_(True)
    bf16_op(big_g, b, bias=bias).sum().backward()
    _assert_bitwise_equal(g1[0], big_g.grad[0])

    # TP=2 contiguous half-K bitwise invariance for BF16 mid-split tree.
    for tp_k in (2048, 4096):
        a_tp = _rand(4, tp_k, seed=60)
        b_tp = _rand(tp_k, 64, seed=61)
        half = tp_k // 2
        full = bf16_op(a_tp, b_tp)
        part0 = bf16_op(a_tp[:, :half].contiguous(), b_tp[:half].contiguous())
        part1 = bf16_op(a_tp[:, half:].contiguous(), b_tp[half:].contiguous())
        _assert_bitwise_equal(full, part0 + part1)

    # dB transposed layout matches dB.T bitwise.
    a_db = _rand(31, 70, seed=70)
    dc_db = _rand(31, 65, seed=71)
    db = fake_cnpu.det_gemm_ascend_db(a_db, dc_db).t().contiguous()
    db_t = fake_cnpu.det_gemm_ascend_db_transposed(a_db, dc_db)
    _assert_bitwise_equal(db_t, db)
    assert db_t.is_contiguous() and db_t.shape == (65, 70)

    # Linear backward records expected metadata.
    reset_backward_runtime()
    a_l = _rand(4, 64, seed=80).requires_grad_(True)
    w_l = _rand(32, 64, seed=81).requires_grad_(True)
    bf16_op.linear(a_l, w_l).sum().backward()
    rec = snapshot_backward_runtime()
    assert rec["det_gemm"]["impl"] == "ascend_det_gemm_linear"
