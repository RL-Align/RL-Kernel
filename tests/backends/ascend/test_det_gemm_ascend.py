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


# A handful of outputs can sit exactly on a BF16 leaf-rounding boundary: the
# Cube unit and torch_npu's FP32 matmul may round the same 32-product sum to
# adjacent BF16 leaves.  The fixtures put at most seven elements there (4 in
# 1.57M, 3 in 524K), so keep the contract tolerance as the primary gate and
# allow the bounded envelope below for at most one output in 50K.
_MAX_LEAF_ROUNDING_OUTLIER_FRACTION = 2.0e-5
# Regardless of fixture size, never let more than this many outputs lean on the
# leaf-rounding envelope. Without an absolute cap the proportional budget grows
# with the tensor (~10 for a 128x4096 output, more for the big FFN fixtures), so
# a localized kernel regression corrupting one tile edge could hide behind it.
# The real suite has zero such outliers, so a small fixed cap is safe.
_MAX_LEAF_ROUNDING_OUTLIER_ABS = 8


def _k_tree_gemm_with_bound(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Canonical tree reference plus a per-element BF16 leaf-rounding bound.

    The tree splits in LEAF space (32-element leaves, the kernel's fixed
    reduction granularity), matching the kernel's MidTreeMergeCount exactly.
    Splitting in element space would produce sub-32-element leaves whenever
    K is not 32 * 2**j (e.g. K=12288 -> 24-element leaves), which is a
    different tree than the kernel evaluates.

    The returned ``rounding_bound`` (per output element) upper-bounds how far a
    **single** BF16 leaf rounding difference can move that output through the
    fixed BF16 reduction tree.  A 1-ULP leaf difference propagates up the tree
    and at each BF16 add the worst case grows by one ULP of *that node's*
    magnitude (the rounding of the add), so::

        sens(leaf) = ULP(|leaf|)
        sens(node) = max(sens(left), sens(right)) + ULP(|node value|)

    This is the correct per-node scale.  A naive ``depth * ULP(max_leaf)`` is
    *not* a valid worst case: when large partial sums cancel (e.g. a
    ``+16.125 / -16.125`` split collapsing to 0) a node whose magnitude is far
    above ``max_leaf`` can round by a much larger ULP, so the naive bound both
    rejects valid leaf rounding and fails to be an upper bound.  The extra
    ``depth * ULP(max_leaf)`` floor is kept so no result the old envelope
    accepted is now rejected.
    """

    a = a.detach().contiguous()
    b = b.detach().contiguous()
    k = a.size(1)
    num_leaves = (k + _K_TREE_LEAF - 1) // _K_TREE_LEAF
    max_leaf = torch.zeros(a.size(0), b.size(1), dtype=torch.float32, device=a.device)

    def reduce_range(lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
        # [lo, hi) is a range of LEAF indices. Returns (value, single-leaf sens).
        nonlocal max_leaf
        if hi - lo == 1:
            start = lo * _K_TREE_LEAF
            end = min(start + _K_TREE_LEAF, k)
            leaf = (a[:, start:end].float() @ b[start:end, :].float()).to(torch.bfloat16)
            absf = leaf.float().abs()
            max_leaf = torch.maximum(max_leaf, absf)
            return leaf, _bf16_storage_ulp(absf)
        midpoint = lo + (hi - lo) // 2
        lval, lsens = reduce_range(lo, midpoint)
        rval, rsens = reduce_range(midpoint, hi)
        node = lval + rval
        sens = torch.maximum(lsens, rsens) + _bf16_storage_ulp(node.float().abs())
        return node, sens

    ref, sens = reduce_range(0, num_leaves)
    depth = max(0, (num_leaves - 1).bit_length())
    rounding_bound = torch.maximum(sens, depth * _bf16_storage_ulp(max_leaf))
    return ref, rounding_bound, num_leaves


def _k_tree_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _k_tree_gemm_with_bound(a, b)[0]


def _bf16_storage_ulp(x: torch.Tensor) -> torch.Tensor:
    """One BF16 storage ULP at ``|x|`` (the 8-bit significand spacing)."""
    min_subnormal = 2.0**-133
    log2 = torch.floor(torch.log2(x.clamp_min(torch.finfo(torch.float32).tiny)))
    ulp = torch.pow(2.0, log2 - 7.0)
    return torch.where(x > 0, ulp, torch.full_like(ulp, min_subnormal))


def _assert_tree_close(
    out: torch.Tensor, ref: torch.Tensor, rounding_bound: torch.Tensor, num_leaves: int
) -> None:
    """Contract tolerance, with a bounded BF16 leaf-rounding envelope.

    Cube and torch_npu's FP32 matmul can round one 32-product leaf to adjacent
    BF16 values.  A single-ULP leaf difference propagates through at most
    ``ceil(log2(num_leaves))`` BF16 tree adds; each add rounds to BF16, so the
    worst case grows by one ULP of *that node's* magnitude, which can be far
    larger than ``ULP(max_leaf)`` when large partial sums cancel.  The
    per-element, data-dependent ``rounding_bound`` from
    ``_k_tree_gemm_with_bound`` carries this, so the envelope is a valid
    worst-case cap for one differing leaf rather than an underestimate.

    The count of beyond-tolerance (but within-envelope) outputs is bounded two
    ways: proportionally to the output size (never rounded up to one, so a small
    output demands zero outliers) and by a small absolute cap independent of the
    fixture size.  Without the absolute cap the proportional budget grows with
    the tensor, so a localized corruption of one tile edge could hide behind it
    on the large FFN fixtures; the cap keeps the count low enough that the gate
    remains a real bug detector.
    """
    out_f, ref_f = out.float(), ref.float()
    assert (
        torch.isfinite(out_f).all() and torch.isfinite(ref_f).all()
    ), "NaN/Inf in output or reference; the tolerance checks below would mask it"
    diff = (out_f - ref_f).abs()
    tolerance = _ATOL + _RTOL * ref_f.abs()
    envelope = tolerance + rounding_bound
    beyond = diff > envelope
    assert not beyond.any(), (
        f"{int(beyond.sum())} element(s) exceed the contract tolerance plus the "
        f"BF16 leaf-rounding envelope; worst diff {float(diff.max()):.6g}"
    )
    strict = int((diff > tolerance).sum())
    # Proportional with an absolute cap: a small output demands zero outliers
    # (numel * fraction < 1), and however large the fixture only up to
    # _MAX_LEAF_ROUNDING_OUTLIER_ABS boundary elements may exceed the contract
    # tolerance, so a localized (tile-edge) corruption is still caught.
    allowed = min(
        int(out.numel() * _MAX_LEAF_ROUNDING_OUTLIER_FRACTION),
        _MAX_LEAF_ROUNDING_OUTLIER_ABS,
    )
    assert strict <= allowed, (
        f"{strict} elements exceed the contract tolerance; expected at most "
        f"{allowed} BF16 leaf-rounding boundary cases for {out.numel()} outputs"
    )


class TestAssertTreeCloseContract:
    """Self-tests for the ``_assert_tree_close`` oracle helper (CPU only).

    The NPU suites lean on this helper as their accuracy gate, so pin down that
    it actually rejects non-finite values and single-element deviations instead
    of silently passing them.
    """

    @staticmethod
    def _leaf(max_abs: float = 1.0) -> torch.Tensor:
        # A fixed absolute rounding bound of 1.0 (larger than any realistic
        # leaf envelope) so these self-tests exercise the contract tolerance and
        # the outlier-fraction gate, not the per-element cap.
        return torch.tensor(max_abs, dtype=torch.float32)

    def test_accepts_in_tolerance_output(self):
        ref = torch.zeros(4, 8)
        out = ref + _ATOL * 0.5  # within atol
        _assert_tree_close(out, ref, self._leaf(), num_leaves=4)

    def test_rejects_nan_output(self):
        ref = torch.zeros(2, 2)
        out = ref.clone()
        out[0, 0] = float("nan")
        with pytest.raises(AssertionError, match="NaN/Inf"):
            _assert_tree_close(out, ref, self._leaf(), num_leaves=4)

    def test_rejects_single_element_beyond_envelope(self):
        # One element far outside the leaf-rounding envelope must fail even
        # though every other element matches exactly.
        ref = torch.zeros(1, 32)
        out = ref.clone()
        out[0, 3] = 10.0
        with pytest.raises(AssertionError, match="BF16 leaf-rounding envelope"):
            _assert_tree_close(out, ref, self._leaf(), num_leaves=4)

    def test_small_output_has_zero_outlier_allowance(self):
        # A single element just above the contract tolerance (but inside the
        # envelope) must now fail on a small tensor: no `max(1, ...)` floor.
        ref = torch.zeros(1, 32)  # numel=32 -> proportional allowance 0
        out = ref.clone()
        out[0, 5] = _ATOL + 1e-3  # > tolerance, well within depth*ulp(1.0)
        assert int(out.numel() * _MAX_LEAF_ROUNDING_OUTLIER_FRACTION) == 0
        with pytest.raises(AssertionError, match="expected at most 0"):
            _assert_tree_close(out, ref, self._leaf(), num_leaves=4)

    def test_large_output_allows_proportional_outliers(self):
        # Many outputs -> a couple of within-envelope boundary cases are allowed.
        n = 100_000
        ref = torch.zeros(1, n)
        out = ref.clone()
        out[0, 0] = _ATOL + 1e-3
        out[0, 1] = _ATOL + 1e-3
        assert int(n * _MAX_LEAF_ROUNDING_OUTLIER_FRACTION) == 2
        _assert_tree_close(out, ref, self._leaf(), num_leaves=4)

    def test_rejects_localized_corruption_on_large_output(self):
        # A localized regression (e.g. one 16-column tile edge) that corrupts a
        # handful of elements beyond the contract tolerance -- but still inside
        # the leaf-rounding envelope -- must NOT slip through on a large fixture:
        # the absolute cap keeps the outlier budget small no matter the size.
        n = 1_000_000  # proportional budget would be 20; the abs cap clamps to 8
        ref = torch.zeros(1, n)
        out = ref.clone()
        out[0, : _MAX_LEAF_ROUNDING_OUTLIER_ABS + 1] = _ATOL + 0.5  # 9, inside 1.0 envelope
        assert int(n * _MAX_LEAF_ROUNDING_OUTLIER_FRACTION) > _MAX_LEAF_ROUNDING_OUTLIER_ABS
        with pytest.raises(
            AssertionError, match=f"expected at most {_MAX_LEAF_ROUNDING_OUTLIER_ABS}"
        ):
            _assert_tree_close(out, ref, self._leaf(), num_leaves=4)

    def test_accepts_outliers_up_to_absolute_cap(self):
        # Up to the absolute cap of within-envelope boundary elements is still
        # accepted, even on a fixture large enough to hit the proportional cap.
        n = 1_000_000
        ref = torch.zeros(1, n)
        out = ref.clone()
        out[0, : _MAX_LEAF_ROUNDING_OUTLIER_ABS] = _ATOL + 0.5
        _assert_tree_close(out, ref, self._leaf(), num_leaves=4)

    def test_accepts_single_leaf_ulp_cancellation(self):
        # Regression for the error-bound counterexample: a 1-ULP shift in one
        # leaf of a 32-leaf ``+16.125 / -16.125`` cancellation moves the BF16
        # tree output 0.0 -> 0.125.  The naive ``depth * ULP(max_leaf)``
        # envelope (~0.089) rejects this *valid* leaf rounding, so the bound
        # must instead scale with the intermediate partial-sum magnitudes.
        n = 100_000
        ref = torch.zeros(1, n)
        out = ref.clone()
        out[0, 0] = 0.125  # propagated 1-ULP leaf shift
        naive = _ATOL + 5 * float(_bf16_storage_ulp(torch.tensor(1.015625)))
        assert naive < 0.125  # the old bound would have rejected a valid result
        # Node-magnitude bound: a partial sum of 16.125 has ULP 0.125, and a
        # path of ~6 BF16 adds upper-bounds the single-leaf response (~0.75).
        bound = 6 * float(_bf16_storage_ulp(torch.tensor(16.125)))
        _assert_tree_close(out, ref, torch.full((1, n), bound), num_leaves=32)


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
            (1, 32768, 32),  # R=32768 previous contract boundary
            (1, 65536, 32),  # R>32768: deeper mid-split stack
            (1, 151936, 32),  # R=vocab (Qwen3-8B LM-head backward, issue #761)
            (2, 40960, 32),  # R > 32768 (verifies lifted TREE_DEPTH=20 cap)
            (128, 4096, 12288),  # Qwen3-8B FFN gate/up
            (128, 12288, 4096),  # Qwen3-8B FFN down
        ],
    )
    def test_forward_matches_tree_reference(self, shape):
        m, k, n = shape
        op = _get_op()
        a, b = _rand(m, k, seed=3), _rand(k, n, seed=4)
        out = op(a, b)
        ref, rounding_bound, num_leaves = _k_tree_gemm_with_bound(a, b)
        assert out.dtype == torch.bfloat16
        assert tuple(out.shape) == (m, n)
        _assert_tree_close(out, ref, rounding_bound, num_leaves)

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

    @pytest.mark.parametrize(
        "shape",
        [
            (128, 128, 128),
            (31, 70, 65),
            (2, 17, 32),
            (2, 32, 129),
            (128, 4096, 12288),  # Qwen3-8B FFN gate/up
            (128, 12288, 4096),  # Qwen3-8B FFN down
        ],
    )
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

    def test_linear_qwen3_ffn_chunk_and_tp2_invariance(self):
        # Verify linear() (rhs_transposed Cube path) is bitwise batch-invariant
        # across ragged chunking and TP=2 half-K sharding on Qwen3-8B FFN shape.
        op = _get_op()
        m, k, n = 129, 4096, 12288
        x = _rand(m, k, seed=18)
        w = _rand(n, k, seed=19)
        full = op.linear(x, w)
        chunked = torch.cat([op.linear(part.contiguous(), w) for part in x.split(17)], dim=0)
        assert torch.equal(full, chunked)

        half = k // 2
        part0 = op.linear(x[:, :half].contiguous(), w[:, :half].contiguous())
        part1 = op.linear(x[:, half:].contiguous(), w[:, half:].contiguous())
        assert torch.equal(full, part0 + part1)

    @pytest.mark.parametrize(
        ("tokens", "n", "k", "expect_direct"),
        [
            (1, 12288, 4096, True),
            (128, 12288, 4096, True),
            (128, 4096, 12288, False),  # N < K keeps db_transposed
        ],
    )
    def test_linear_backward_weight_grad_matches_db_transposed(self, tokens, n, k, expect_direct):
        # dW must be bitwise identical whichever layout the dispatch picks.
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu, _use_direct_weight_grad
        from rl_engine.ops.autograd.backward_runtime import (
            reset_backward_runtime,
            snapshot_backward_runtime,
        )

        op = _get_op()
        x = _rand(tokens, k, seed=50).requires_grad_(True)
        w = _rand(n, k, seed=51).requires_grad_(True)
        g = _rand(tokens, n, seed=52)
        reset_backward_runtime()
        op.linear(x, w).backward(g)

        expected = _C_npu.det_gemm_ascend_db_transposed(x.detach(), g)
        expected_da = _C_npu.det_gemm_ascend_fwd(g, w.detach())
        assert tuple(x.grad.shape) == (tokens, k)
        assert torch.equal(x.grad, expected_da)
        assert w.grad.shape == (n, k)
        assert torch.equal(w.grad, expected)

        assert _use_direct_weight_grad(w, tokens) is expect_direct
        fwd = "rl_engine._C_npu.det_gemm_ascend_fwd"
        expected_kernels = (
            [fwd, fwd]
            if expect_direct
            else [
                fwd,
                "rl_engine._C_npu.det_gemm_ascend_db_transposed",
            ]
        )
        assert snapshot_backward_runtime()["det_gemm"]["kernel_ids"] == expected_kernels

    @pytest.mark.parametrize(
        ("n", "k", "tokens", "expected"),
        [
            (12288, 4096, 1, True),
            (12288, 4096, 4096, True),  # 50M <= 64M copy budget
            (4096, 4096, 128, True),
            (4096, 12288, 128, False),  # tall-skinny weight
            (32768, 64, 4096, False),  # 134M copy exceeds the budget
            (151936, 4096, 512, False),  # 78M copy exceeds the budget
            (151936, 4096, 256, True),  # 39M copy fits
        ],
    )
    def test_direct_weight_grad_dispatch(self, n, k, tokens, expected):
        from rl_engine.backends.ascend.gemm.det_gemm import _use_direct_weight_grad

        weight = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
        assert _use_direct_weight_grad(weight, tokens) is expected

    def test_direct_weight_grad_budget_forces_fallback(self, monkeypatch):
        import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
        from rl_engine.ops.autograd.backward_runtime import (
            reset_backward_runtime,
            snapshot_backward_runtime,
        )

        monkeypatch.setattr(det_gemm, "_DIRECT_DW_MAX_COPY_ELEMS", 1)
        op = _get_op()
        x = _rand(128, 4096, seed=53).requires_grad_(True)
        w = _rand(12288, 4096, seed=54).requires_grad_(True)
        g = _rand(128, 12288, seed=55)
        reset_backward_runtime()
        op.linear(x, w).backward(g)

        fwd = "rl_engine._C_npu.det_gemm_ascend_fwd"
        assert snapshot_backward_runtime()["det_gemm"]["kernel_ids"] == [
            fwd,
            "rl_engine._C_npu.det_gemm_ascend_db_transposed",
        ]

    def test_db_transposed_large_reduction_over_32768(self):
        # Long-context weight gradient: R = M > 32768 must succeed and match db.t().
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        tokens, in_features, out_features = 33000, 32, 32
        a = _rand(tokens, in_features, seed=20)
        dc = _rand(tokens, out_features, seed=21)

        expected = _C_npu.det_gemm_ascend_db(a, dc).t().contiguous()
        actual = _C_npu.det_gemm_ascend_db_transposed(a, dc)

        assert tuple(actual.shape) == (out_features, in_features)
        assert actual.is_contiguous()
        assert torch.equal(actual, expected)

    @pytest.mark.parametrize("num_leaves", [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 24, 128, 384, 4748])
    def test_mid_split_tree_leaf_counts(self, num_leaves):
        # Covers power-of-two and non-power-of-two leaf counts (incl. R=12288 -> 384
        # and LM-head R=151936 -> 4748) across single- and multi-batch tree merges.
        op = _get_op()
        k = num_leaves * _K_TREE_LEAF
        a = _rand(2, k, seed=30)
        b = _rand(k, 32, seed=31)
        out = op(a, b)
        ref, rounding_bound, _ = _k_tree_gemm_with_bound(a, b)
        # Same BF16-leaf contract as test_forward_matches_tree_reference, so the
        # accuracy bar is identical for equal reduction lengths (no strict-vs-
        # relaxed mismatch between suites).
        _assert_tree_close(out, ref, rounding_bound, num_leaves)
        if num_leaves % 2 == 0:
            half = k // 2
            sharded = op(a[:, :half].contiguous(), b[:half].contiguous()) + op(
                a[:, half:].contiguous(), b[half:].contiguous()
            )
            assert torch.equal(out, sharded)

    @pytest.mark.parametrize("tokens", [1, 4, 17])
    def test_lm_head_da_issue_761_r151936(self, tokens):
        # Issue #761: LM head input gradient has R = vocab = 151936 (> 32768 and > 65535).
        from rl_engine.backends.ascend.gemm.det_gemm import _C_npu

        vocab, hidden = 151936, 4096
        dc = _rand(tokens, vocab, seed=40)
        w_nk = _rand(vocab, hidden, seed=41)
        w_kn = w_nk.t().contiguous()

        # Path 1: _C_npu.det_gemm_ascend_da (rhsTransposed=True, both strides > 65535).
        da_nk = _C_npu.det_gemm_ascend_da(dc, w_kn)
        # Path 2: _DetLinearAscendFn.backward uses det_gemm_ascend_fwd(grad_out, weight).
        da_kn = _C_npu.det_gemm_ascend_fwd(dc, w_nk)

        assert tuple(da_nk.shape) == (tokens, hidden)
        assert tuple(da_kn.shape) == (tokens, hidden)
        assert da_nk.isfinite().all() and da_kn.isfinite().all()
        # Both entry points hand identical BF16 leaves to the same fixed-order
        # Cube+Vector tree (rhs-transposed strided view vs materialized
        # contiguous transposed operand); the physical layout does not change
        # leaf tiling or reduction order, so the outputs are bitwise identical.
        # Confirmed here for tokens in {1, 4, 17}.
        assert torch.equal(da_nk, da_kn)

        # Spot-check first 64 columns against the canonical tree reference.
        ref = _k_tree_gemm(dc, w_nk[:, :64].contiguous())
        torch.testing.assert_close(da_kn[:, :64].float(), ref.float(), atol=_ATOL, rtol=_RTOL)

        # Batch-invariance: row 0 at `tokens` must match single-token dA bitwise.
        da_1 = _C_npu.det_gemm_ascend_da(dc[:1].contiguous(), w_kn)
        assert torch.equal(da_nk[0], da_1[0])

    def test_linear_backward_large_vocab_reduction_matches_reference(self):
        # #761: DetGemmAscendOp.linear backward computes dA = grad @ weight,
        # i.e. a reduction over the vocab-sized N (=151936). Small M/K keep the
        # tree reference cheap. weight has no grad, so only dA is produced.
        op = _get_op()
        m, k, n = 2, 64, 151936
        a = _rand(m, k, seed=20).requires_grad_(True)
        weight = _rand(n, k, seed=21)  # physical [N, K]
        g = _rand(m, n, seed=22)
        op.linear(a, weight).backward(g)
        ref, rounding_bound, num_leaves = _k_tree_gemm_with_bound(g, weight)
        assert tuple(a.grad.shape) == (m, k)
        _assert_tree_close(a.grad, ref, rounding_bound, num_leaves)

    def test_reduction_above_max_r_raises(self):
        # TREE_DEPTH = 20 supports R <= 32 * 2^20 = 33,554,432. One past the
        # boundary must fail closed in the host dispatch (#761). Use N=1 to keep
        # the allocated operands small.
        op = _get_op()
        r = (32 << 20) + 1
        a = _rand(1, r, seed=23)
        b = _rand(r, 1, seed=24)
        with pytest.raises(RuntimeError, match=r"TREE_DEPTH=20 capacity"):
            op(a, b)
