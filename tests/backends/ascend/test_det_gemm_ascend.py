# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU batch-invariant deterministic GEMM (WS1 #146).

Validates the same properties as the CUDA deterministic op:
1. **Correctness** - output matches the canonical FP32-leaf / BF16-node
   midpoint tree reference within the reduction tolerances.
2. **Batch-invariance** - a row's output (and gradient) is bitwise identical
   regardless of batch size, batch position, or how many AI-core blocks were
   launched (every output row-tile is reduced end-to-end by one block with a
   fixed leaf order; no split-K merge exists).
3. **TP-shard invariance** - contiguous half-K shards combined with one BF16
   add reproduce the full GEMM bitwise (the tree's "one child" property).
"""

import pytest
import torch

from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

# Accuracy tolerance from the gtest contract, "reduction" op class, bf16.
_ATOL = 5.0e-2
_RTOL = 2.0e-2

_K_TREE_LEAF = 32


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine.backends.ascend.gemm.det_gemm import _NPU_EXT_AVAILABLE, _C_npu
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "det_gemm_ascend_fwd")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="det_gemm_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    return DetGemmAscendOp()


def _rand(*shape, seed=0):
    # Independent generator per call: batch size must not shift the operand
    # content (a shared generator would make b[0] differ between batch sizes,
    # breaking the batch-invariance comparisons below).
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.bfloat16).to("npu")


def _k_tree_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Canonical FP32-leaf / BF16-node midpoint tree (the CUDA/Triton reference).

    The tree splits in LEAF space (32-element leaves, the kernel's fixed
    reduction granularity), matching the kernel's MidTreeMergeCount exactly.
    Splitting in element space would produce sub-32-element leaves whenever
    K is not 32 * 2**j (e.g. K=12288 -> 24-element leaves), which is a
    different tree than the kernel evaluates.
    """

    a = a.detach().contiguous()
    b = b.detach().contiguous()
    k = a.size(1)
    num_leaves = (k + _K_TREE_LEAF - 1) // _K_TREE_LEAF

    def reduce_range(lo: int, hi: int) -> torch.Tensor:
        # [lo, hi) is a range of LEAF indices.
        if hi - lo == 1:
            start = lo * _K_TREE_LEAF
            end = min(start + _K_TREE_LEAF, k)
            return (a[:, start:end].float() @ b[start:end, :].float()).to(torch.bfloat16)
        midpoint = lo + (hi - lo) // 2
        return reduce_range(lo, midpoint) + reduce_range(midpoint, hi)

    return reduce_range(0, num_leaves)


# ---------------------------------------------------------------------------
# Forward correctness
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendDetGemmCorrectness:
    @pytest.mark.parametrize(
        "shape",
        [
            (128, 128, 128),  # aligned, single-tile
            (128, 2048, 2048),
            (31, 70, 65),  # ragged scalar-fallback shape
            (1, 32, 32),  # single leaf, no tree merges
            (4, 12288, 64),  # non-power-of-two midpoint tree (Qwen down-proj K)
            # Regression sweep: tail-leaf padding, partial-column tiles, and
            # the DataCopyPad gap-stride fast paths (both layouts).
            (2, 1, 128),  # R=1 tail leaf
            (2, 17, 32),  # R=17 tail leaf, pad < 32 B
            (2, 33, 64),  # R=33 tail leaf, pad == 32 B boundary
            (2, 65, 128),  # R=65 non-power-of-two leaf count
            (2, 96, 128),  # R=96 three full leaves
            (2, 32, 129),  # N=129 partial last tile
            (2, 32, 257),  # N=257 three tiles, partial last tile
            (1, 32768, 32),  # R=32768 old cap boundary
            (1, 65536, 32),  # R>32768: deeper mid-split stack
            (1, 151936, 32),  # R=vocab (Qwen3-8B LM-head backward, issue #761)
        ],
    )
    def test_forward_matches_tree_reference(self, shape):
        m, k, n = shape
        op = _get_op()
        a, b = _rand(m, k, seed=3), _rand(k, n, seed=4)
        out = op(a, b)
        ref = _k_tree_gemm(a, b)
        assert out.dtype == torch.bfloat16
        assert tuple(out.shape) == (m, n)
        torch.testing.assert_close(out.float(), ref.float(), atol=_ATOL, rtol=_RTOL)

    @pytest.mark.parametrize(
        "shape",
        [
            (128, 128, 128),
            (31, 70, 65),
        ],
    )
    def test_forward_fp32_matches_tree_reference(self, shape):
        m, k, n = shape
        op = _get_op()
        a, b = _rand(m, k, seed=5), _rand(k, n, seed=6)
        out = op.forward_fp32(a, b)
        ref = _k_tree_gemm(a, b)
        assert out.dtype == torch.float32
        # FP32 output carries the exact BF16-rounded root; loose bf16-scale
        # tolerance suffices against the reference.
        torch.testing.assert_close(out, ref.float(), atol=_ATOL, rtol=_RTOL)

    @pytest.mark.parametrize("shape", [(128, 128, 128), (31, 70, 65), (2, 17, 32), (2, 32, 129)])
    def test_rhs_transposed_layout_matches_forward_bitwise(self, shape):
        m, k, n = shape
        op = _get_op()
        a = _rand(m, k, seed=7)
        bt = _rand(n, k, seed=8)
        expected = op(a, bt.t().contiguous())
        actual = _DetGemmAscendFn_rhs_transposed(a, bt)
        assert actual.is_contiguous()
        assert tuple(actual.shape) == (m, n)
        assert torch.equal(actual, expected)


def _DetGemmAscendFn_rhs_transposed(a, bt):
    from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

    return _C_npu.det_gemm_ascend_fwd_rhs_transposed(a, bt)


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendDetGemmInvariance:
    @pytest.mark.parametrize(
        "shape",
        [
            (4096, 4096, 12288),  # qkv
            (4096, 4096, 4096),  # o_proj
            (4096, 4096, 14336),  # mlp_up
            (4096, 14336, 4096),  # mlp_dn
            (4096, 4096, 32000),  # lm_head
        ],
    )
    def test_forward_batch_invariance(self, shape):
        # A row's output must not change when other rows join the batch.
        _, k, n = shape
        op = _get_op()
        b = _rand(k, n, seed=0)
        row = _rand(1, k, seed=1)
        out1 = op(row, b)
        big = _rand(64, k, seed=2)
        big[0] = row[0]
        outN = op(big, b)
        assert torch.equal(out1[0], outN[0])

    def test_forward_padding_invariance(self):
        # Padding rows must not affect valid rows' output.
        op = _get_op()
        m, k, n = 100, 4096, 4096
        a, b = _rand(m, k, seed=3), _rand(k, n, seed=4)
        base = op(a, b)
        a_pad = torch.cat([a, _rand(28, k, seed=5)], dim=0)
        padded = op(a_pad, b)
        assert torch.equal(base, padded[:m])

    def test_backward_batch_invariance(self):
        # dA for a row must be invariant to the surrounding batch.
        op = _get_op()
        k, n = 2048, 2048
        b = _rand(k, n, seed=6)
        row = _rand(1, k, seed=7).requires_grad_(True)
        op(row, b).sum().backward()
        g1 = row.grad.clone()
        big = _rand(256, k, seed=8)
        big[0] = row.detach()[0]
        big.requires_grad_(True)
        op(big, b).sum().backward()
        assert torch.equal(g1[0], big.grad[0])

    def test_tp2_contiguous_k_shards_match_full_bitwise(self):
        # The GEMM tree and the TP collective rank tree must be the same graph:
        # TP=2 (a+b) over contiguous half-K shards matches TP=1 bitwise.
        op = _get_op()
        m, k, n = 4, 12288, 64
        a, b = _rand(m, k, seed=9), _rand(k, n, seed=10)
        half = k // 2
        full = op(a, b)
        part0 = op(a[:, :half].contiguous(), b[:half].contiguous())
        part1 = op(a[:, half:].contiguous(), b[half:].contiguous())
        sharded = part0 + part1
        assert torch.equal(full, sharded), (
            f"full GEMM differed from TP=2 shards at "
            f"{int((full != sharded).sum().item())} elements"
        )


# ---------------------------------------------------------------------------
# Backward correctness
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendDetGemmBackward:
    def test_backward_matches_tree_reference(self):
        op = _get_op()
        m, k, n = 64, 1024, 1024
        a = _rand(m, k, seed=11).requires_grad_(True)
        b = _rand(k, n, seed=12).requires_grad_(True)
        g = _rand(m, n, seed=13)
        op(a, b).backward(g)
        # The op's autograd backward is the canonical FP32-accumulation
        # rowwise VJP (batch-invariant, matches the gradient-accuracy gold);
        # the reference is therefore the FP32 matmul VJP, not the BF16 tree
        # (whose per-node rounding differs structurally).
        expected_da = (g.float() @ b.detach().float().t()).to(torch.bfloat16)
        expected_db = (a.detach().float().t() @ g.float()).to(torch.bfloat16)
        torch.testing.assert_close(a.grad.float(), expected_da.float(), atol=_ATOL, rtol=_RTOL)
        torch.testing.assert_close(b.grad.float(), expected_db.float(), atol=_ATOL, rtol=_RTOL)

    @pytest.mark.parametrize(
        "shape",
        [
            (1, 128, 128),  # short-K weight gradient
            (8, 128, 128),
            (128, 128, 128),
            (128, 96, 64),
            (31, 70, 65),
        ],
    )
    def test_transposed_db_is_canonical_contiguous_and_matches_db(self, shape):
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        tokens, in_features, out_features = shape
        a = _rand(tokens, in_features, seed=14)
        dc = _rand(tokens, out_features, seed=15)

        expected = _C_npu.det_gemm_ascend_db(a, dc).t().contiguous()
        actual = _C_npu.det_gemm_ascend_db_transposed(a, dc)

        assert tuple(actual.shape) == (out_features, in_features)
        assert tuple(actual.stride()) == (in_features, 1)
        assert actual.is_contiguous()
        assert torch.equal(actual, expected)

    def test_da_physical_transpose_contract_matches_fwd_bitwise(self):
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        op = _get_op()
        m, k, n = 128, 128, 128
        dc = _rand(m, n, seed=16)
        b = _rand(k, n, seed=17)

        expected = op(dc, b.t().contiguous())
        actual = _C_npu.det_gemm_ascend_da(dc, b)

        assert torch.equal(actual, expected)

    def test_linear_backward_large_vocab_reduction_matches_reference(self):
        # #761: DetGemmAscendOp.linear backward computes dA = grad @ weight,
        # i.e. a reduction over the vocab-sized N (=151936) that the old
        # TREE_DEPTH=10 cap rejected. Small M/K keep the tree reference cheap.
        # weight has no grad, so only dA is produced.
        op = _get_op()
        m, k, n = 2, 64, 151936
        a = _rand(m, k, seed=20).requires_grad_(True)
        weight = _rand(n, k, seed=21)  # physical [N, K]
        g = _rand(m, n, seed=22)
        op.linear(a, weight).backward(g)
        ref = _k_tree_gemm(g, weight)  # dA = grad[M,N] @ weight[N,K], R=N=151936
        assert tuple(a.grad.shape) == (m, k)
        torch.testing.assert_close(a.grad.float(), ref.float(), atol=_ATOL, rtol=_RTOL)

    def test_reduction_above_max_r_raises(self):
        # MAX_REDUCTION_LEN = TREE_LEAF << TREE_DEPTH = 32 * 2^20 = 33,554,432.
        # One past the widened boundary must fail closed in both DetGemmAscendOp
        # and the C++ host dispatch (#761, #563) without allocating large buffers.
        from rl_engine import _C_npu
        from rl_engine.backends.ascend.gemm.det_gemm import ASCEND_DET_GEMM_MAX_REDUCTION_LEN

        op = _get_op()
        r = ASCEND_DET_GEMM_MAX_REDUCTION_LEN + 1  # 33554433
        assert r == (32 << 20) + 1
        a = torch.empty((0, r), dtype=torch.bfloat16, device="npu")
        b = torch.empty((r, 1), dtype=torch.bfloat16, device="npu")
        with pytest.raises(ValueError, match=r"exceeds max supported 33554432"):
            op(a, b)
        with pytest.raises(RuntimeError, match=r"R must be <= 33554432"):
            _C_npu.det_gemm_ascend_fwd(a, b)


# ---------------------------------------------------------------------------
# Task 4 (#563): Qwen3.6 MoE shapes, empty inputs, bias, R>32768, FP32-accum
# ---------------------------------------------------------------------------


def _assert_same_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    view_dtype = torch.int32 if actual.dtype == torch.float32 else torch.int16
    assert torch.equal(
        actual.cpu().contiguous().view(view_dtype),
        expected.cpu().contiguous().view(view_dtype),
    )


def _rand_dtype(*shape, seed=0, dtype=torch.bfloat16):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=dtype).to("npu")


def _get_fp32_accum_op():
    from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendFP32AccumOp

    return DetGemmAscendFP32AccumOp()


@requires_ascend
class TestAscendDetGemmQwen36AndEdges:
    @pytest.mark.parametrize(
        "shape",
        [
            (4, 2048, 8192),  # full_attn q_proj / GDN in_proj_qkv
            (4, 2048, 512),  # full_attn k_proj / v_proj
            (4, 4096, 2048),  # full_attn o_proj / GDN out_proj
            (4, 2048, 4096),  # GDN in_proj_z
            (4, 2048, 32),  # GDN in_proj_a / in_proj_b
            (4, 2048, 256),  # router gate
            (4, 2048, 1),  # shared_expert_gate
            (1, 2048, 1024),  # expert gate_up (M=1)
            (3, 2048, 1024),  # expert gate_up (M=3)
            (7, 2048, 1024),  # expert gate_up (M=7)
            (16, 2048, 1024),  # expert gate_up (M=16)
            (3, 512, 2048),  # expert down (M=3)
            (16, 512, 2048),  # expert down (M=16)
        ],
    )
    def test_qwen36_target_shapes_batch_invariant(self, shape):
        m, k, n = shape
        op = _get_op()
        weight = _rand(n, k, seed=20)
        row = _rand(1, k, seed=21)
        out1 = op.linear(row, weight)
        batch = _rand(m, k, seed=22)
        batch[0] = row[0]
        out_m = op.linear(batch, weight)
        _assert_same_bits(out1[0], out_m[0])

    @pytest.mark.parametrize(
        "lead_shape,k,n",
        [
            ((0,), 64, 32),
            ((2, 0), 64, 32),
            ((4,), 64, 0),
            ((2, 3), 0, 16),
        ],
    )
    def test_empty_inputs_forward_and_backward(self, lead_shape, k, n):
        op = _get_op()
        a = _rand(*lead_shape, k, seed=30).requires_grad_(True)
        b = _rand(k, n, seed=31).requires_grad_(True)
        bias = _rand(n, seed=32).requires_grad_(True)
        out = op(a, b, bias=bias)
        assert tuple(out.shape) == (*lead_shape, n)
        out.backward(_rand(*lead_shape, n, seed=33))
        assert tuple(a.grad.shape) == tuple(a.shape)
        assert tuple(b.grad.shape) == tuple(b.shape)
        assert tuple(bias.grad.shape) == tuple(bias.shape)

    def test_repeated_tokens_bitwise_invariant(self):
        op = _get_op()
        row = _rand(1, 2048, seed=40)
        repeated = row.expand(19, 2048).contiguous()
        b = _rand(2048, 256, seed=41)
        out1 = op(row, b)
        out_rep = op(repeated, b)
        for i in range(out_rep.shape[0]):
            _assert_same_bits(out_rep[i], out1[0])

    @pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
    def test_bias_accuracy_invariance_and_backward(self, bias_dtype):
        from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp

        op = _get_op()
        ref_op = DetGemmTreeReferenceOp()
        a = _rand(5, 96, seed=50).requires_grad_(True)
        w = _rand(129, 96, seed=51).requires_grad_(True)
        bias = _rand_dtype(129, seed=52, dtype=bias_dtype).requires_grad_(True)
        out = op.linear(a, w, bias=bias)
        ref = ref_op.linear(a.detach(), w.detach(), bias=bias.detach())
        torch.testing.assert_close(out.float(), ref.float(), atol=_ATOL, rtol=_RTOL)
        _assert_same_bits(
            op(a.detach(), w.detach().t().contiguous(), bias=bias.detach()),
            out.detach(),
        )
        g = _rand(5, 129, seed=53)
        out.backward(g)
        exp_dbias = g.float().sum(dim=0).to(bias_dtype)
        torch.testing.assert_close(bias.grad.float(), exp_dbias.float(), atol=_ATOL, rtol=_RTOL)

    def test_long_reduction_above_32768(self):
        from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp

        op = _get_op()
        ref_op = DetGemmTreeReferenceOp()
        a = _rand(1, 32769, seed=60)
        b = _rand(32769, 32, seed=61)
        out = op(a, b)
        ref = ref_op(a, b)
        assert tuple(out.shape) == (1, 32)
        torch.testing.assert_close(out.float(), ref.float(), atol=_ATOL, rtol=_RTOL)

        a_tp = _rand(1, 32768, seed=62)
        b_tp = _rand(32768, 32, seed=63)
        half = 16384
        full = op(a_tp, b_tp)
        sharded = op(a_tp[:, :half].contiguous(), b_tp[:half].contiguous()) + op(
            a_tp[:, half:].contiguous(), b_tp[half:].contiguous()
        )
        _assert_same_bits(full, sharded)


@requires_ascend
class TestAscendDetGemmFP32Accum:
    @pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
    def test_forward_accuracy_linear_parity_and_tile_crossing(self, out_dtype):
        op = _get_fp32_accum_op()
        a = _rand(4, 4097, seed=70)
        w = _rand(65, 4097, seed=71)
        bias = _rand_dtype(65, seed=72, dtype=torch.float32)

        out = op(a, w.t().contiguous(), bias=bias, output_dtype=out_dtype)
        out_lin = op.linear(a, w, bias=bias, output_dtype=out_dtype)
        _assert_same_bits(out, out_lin)

        fp64_ref = (a.cpu().double() @ w.cpu().double().t()) + bias.cpu().double().unsqueeze(0)
        tol = 1.0e-3 if out_dtype == torch.float32 else _ATOL
        rtol = 1.0e-3 if out_dtype == torch.float32 else _RTOL
        torch.testing.assert_close(
            out.cpu().double(), fp64_ref.to(out_dtype).double(), atol=tol, rtol=rtol
        )

    def test_batch_padding_repeated_invariance_and_backward(self):
        op = _get_fp32_accum_op()
        k, n = 2048, 64
        w = _rand(n, k, seed=80).requires_grad_(True)
        bias = _rand_dtype(n, seed=81, dtype=torch.float32).requires_grad_(True)
        row = _rand(1, k, seed=82)
        out1 = op.linear(row, w.detach(), bias=bias.detach())

        big = _rand(17, k, seed=83)
        big[0] = row[0]
        big.requires_grad_(True)
        out_big = op.linear(big, w, bias=bias)
        _assert_same_bits(out1[0], out_big[0])

        repeated = row.expand(7, k).contiguous()
        out_rep = op.linear(repeated, w.detach(), bias=bias.detach())
        for i in range(out_rep.shape[0]):
            _assert_same_bits(out_rep[i], out1[0])

        g = _rand_dtype(17, n, seed=84, dtype=torch.float32)
        out_big.backward(g)
        exp_da = (g.cpu().double() @ w.detach().cpu().double()).to(torch.bfloat16)
        exp_dw = (g.cpu().double().t() @ big.detach().cpu().double()).to(torch.bfloat16)
        exp_dbias = g.cpu().double().sum(dim=0).to(torch.float32)
        torch.testing.assert_close(big.grad.cpu().float(), exp_da.float(), atol=_ATOL, rtol=_RTOL)
        torch.testing.assert_close(w.grad.cpu().float(), exp_dw.float(), atol=_ATOL, rtol=_RTOL)
        torch.testing.assert_close(
            bias.grad.cpu().float(), exp_dbias.float(), atol=1.0e-3, rtol=1.0e-3
        )

        # dA batch invariance on FP32-accumulation linear path.
        row_g = row.clone().requires_grad_(True)
        op.linear(row_g, w.detach(), bias=bias.detach()).backward(g[0:1])
        _assert_same_bits(row_g.grad[0], big.grad[0])

    def test_registry_instantiates_separate_entries_on_npu(self):
        from rl_engine.backends.ascend.gemm.det_gemm import (
            ASCEND_DET_GEMM_BF16_BACKEND_ID,
            ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID,
            DetGemmAscendFP32AccumOp,
        )
        from rl_engine.runtime.registry import KernelRegistry
        from rl_engine.runtime.semantic_registry import (
            OperatorRequirements,
            OperatorResolutionPolicy,
        )

        registry = KernelRegistry()
        session = registry.semantic.session(policy=OperatorResolutionPolicy(strict=True))
        bf16_res = session.resolve(
            semantic_op="det_gemm",
            requested_backend=ASCEND_DET_GEMM_BF16_BACKEND_ID,
            target="training",
            requirements=OperatorRequirements(device="npu", dtype="bfloat16"),
        )
        fp32_res = session.resolve(
            semantic_op="det_gemm",
            requested_backend=ASCEND_DET_GEMM_FP32_ACCUM_BACKEND_ID,
            target="training",
            requirements=OperatorRequirements(device="npu", dtype="float32"),
        )
        assert isinstance(DetGemmAscendOp(), DetGemmAscendOp)
        assert isinstance(DetGemmAscendFP32AccumOp(), DetGemmAscendFP32AccumOp)
        assert bf16_res.descriptor.backend_id != fp32_res.descriptor.backend_id


@requires_ascend
def test_det_gemm_dispatch_rejects_unknown_mode(monkeypatch):
    # Also detects a stale extension that silently ignores the selector.
    from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

    monkeypatch.setenv("RL_KERNEL_ASCEND_DETGEMM", "unknown")
    with pytest.raises(RuntimeError, match="RL_KERNEL_ASCEND_DETGEMM"):
        _C_npu.det_gemm_ascend_fwd(_rand(1, 32), _rand(32, 128))


@requires_ascend
@pytest.mark.parametrize(
    "shape",
    [
        (1, 32, 6272),  # 49 one-leaf tiles, some groups get two tiles
        (1, 32, 65665),  # wrap the ring across one-leaf tiles
        (17, 97, 4097),  # four leaves, N padding, and a final partial row tile
        (33, 256, 512),  # eight K leaves in a single KN stripe on 950DT
        (33, 129, 8192),  # five leaves per tile, wrap within and across tiles
        (1, 32, 3201),  # 26 tiles, one leaf per tile, last AIV has no valid columns
        (17, 65, 1665),  # odd leaf count across a ring wrap, M and N tails
        (33, 280, 193),  # token-length reduction and two partial column halves
        (3, 33, 65537),  # physical KN pitch exceeds uint16
    ],
)
def test_det_gemm_leaf_layout_and_ring_reuse(shape):
    from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

    m, k, n = shape
    # Small integer products are exact in FP32 for each leaf. This isolates
    # fractal layout, slot reuse and node rounding from MMAD summation order.
    rng = torch.Generator().manual_seed(2026)
    a = torch.randint(-7, 8, (m, k), generator=rng).bfloat16()
    b = torch.randint(-7, 8, (k, n), generator=rng).bfloat16()
    expected = _k_tree_gemm(a, b)
    x, w = a.to("npu"), b.to("npu")
    plain = _C_npu.det_gemm_ascend_fwd(x, w)
    assert torch.equal(plain.cpu(), expected)
    assert torch.equal(_C_npu.det_gemm_ascend_fwd_rhs_transposed(x, w.t().contiguous()), plain)
    assert torch.equal(_C_npu.det_gemm_ascend_fwd_fp32(x, w), plain.float())
    dw = _C_npu.det_gemm_ascend_db_transposed(x.t().contiguous(), w)
    assert dw.is_contiguous()
    assert torch.equal(dw.cpu(), expected.t())


@requires_ascend
def test_det_gemm_decode_matches_prefill_tail_and_full_tile():
    op = _get_op()
    a, weight = _rand(33, 4096, seed=113), _rand(257, 4096, seed=114)
    a[16] = a[0]
    a[32] = a[0]
    single = op.linear(a[:1], weight)
    for _ in range(3):
        full = op.linear(a, weight)
        for row in (0, 16, 32):
            assert torch.equal(full[row], single[0])


def _require_cube_vector_device():
    if not torch.npu.get_device_name(0).startswith(("Ascend910B", "Ascend910_93", "Ascend950")):
        pytest.skip("requires a dav-2201 or dav-3510 Cube/Vector build")


@requires_ascend
@pytest.mark.parametrize(
    "shape",
    [
        (17, 65, 1665),
        (3, 33, 65537),
        (1, 512, 6144),  # 192 columns, one 16-leaf NK stripe
        (32, 257, 255),  # 256 columns, padded K/N and a different single-row tile
        (3, 512, 24575),  # 384 columns, two NK stripes and a partial last tile
    ],
)
def test_det_gemm_cube_vector_exact_leaf_parity(monkeypatch, shape):
    from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

    _require_cube_vector_device()
    m, k, n = shape
    # Exact leaf sums isolate layout and reduction-tree differences from MMAD rounding.
    rng = torch.Generator().manual_seed(1669)
    a = torch.randint(-7, 8, (m, k), generator=rng).bfloat16().to("npu")
    b = torch.randint(-7, 8, (k, n), generator=rng).bfloat16().to("npu")
    at, bt = a.t().contiguous(), b.t().contiguous()

    def run(mode):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETGEMM", mode)
        return (
            _C_npu.det_gemm_ascend_fwd(a, b),
            _C_npu.det_gemm_ascend_fwd_rhs_transposed(a, bt),
            _C_npu.det_gemm_ascend_fwd_fp32(a, b),
            _C_npu.det_gemm_ascend_db_transposed(at, b),
            _C_npu.det_gemm_ascend_fwd(a[:1], b),
        )

    cube, vector = run("cube"), run("vector")
    for actual, expected in zip(cube, vector, strict=True):
        _assert_same_bits(actual, expected)
    _assert_same_bits(cube[0][:1], cube[-1])


@requires_ascend
def test_det_gemm_cube_vector_random_wide_pitch(monkeypatch):
    from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

    _require_cube_vector_device()
    a, b = _rand(3, 33, seed=13), _rand(33, 65537, seed=12)
    outputs = []
    for mode in ("cube", "vector"):
        monkeypatch.setenv("RL_KERNEL_ASCEND_DETGEMM", mode)
        out = _C_npu.det_gemm_ascend_fwd(a, b)
        _assert_same_bits(out[:1], _C_npu.det_gemm_ascend_fwd(a[:1], b))
        _assert_same_bits(out, _C_npu.det_gemm_ascend_fwd_rhs_transposed(a, b.t().contiguous()))
        outputs.append(out.cpu().float())
    # MMAD and Vector can round an inexact FP32 leaf differently. Layout and
    # batch invariance above are bitwise within each mode.
    torch.testing.assert_close(*outputs, atol=_ATOL, rtol=_RTOL)
