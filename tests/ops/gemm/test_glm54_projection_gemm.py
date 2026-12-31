# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU contract / reference / negative tests for GLM-5.4 projection qualification.

RFC #1388 work item 13.  The heavy GPU qualification matrix lives in
``tools/validation/operators/check_glm54_projection_gemm.py``; the GPU tests
here are a focused SM90 smoke set and skip without the compiled extension.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.backends.shared.triton.gemm.det_gemm import _build_tree_plan
from rl_engine.contracts.numerical import load_contract
from rl_engine.reference.embedding.lm_head import NativeLMHeadOp
from rl_engine.reference.gemm.det_gemm import (
    DetGemmTreeReferenceOp,
    ElementSplitTreeReferenceOp,
    element_split_leaf_ranges,
)
from rl_engine.validation.common.batch_invariance import bits_equal
from rl_engine.validation.operators import glm54_projection as glm


def _chunked_gold(gold_fn, a, b, *, chunk_rows=64, full_vocab=True):
    with glm.strict_fp32_context(a.device.type):
        if not full_vocab or a.size(0) <= chunk_rows:
            return gold_fn(a, b)
        chunks = [
            gold_fn(a[start : start + chunk_rows], b) for start in range(0, a.size(0), chunk_rows)
        ]
        return torch.cat(chunks, dim=0)


def _chunked_fp32_reference(a, b, *, chunk_rows):
    """FP32 reference computed with the same row chunks as ``fp32_diagnostic``."""

    with glm.strict_fp32_context(a.device.type):
        b_fp32 = b.float()
        chunks = [
            a[start : start + chunk_rows].float() @ b_fp32
            for start in range(0, a.size(0), chunk_rows)
        ]
    return torch.cat(chunks, dim=0)


def _tiny_projection(
    *,
    name: str = "tiny",
    k: int = 256,
    n: int = 256,
    padded_vocab: bool = False,
    padded_n: int | None = None,
) -> glm.Glm54Projection:
    return glm.Glm54Projection(
        name=name,
        k=k,
        n=n,
        lora_target=False,
        frozen=False,
        notes="synthetic test projection",
        padded_vocab=padded_vocab,
        padded_n=padded_n,
    )


# --------------------------------------------------------------------------- #
# Dimension table and frozen matrices
# --------------------------------------------------------------------------- #


def test_glm54_dimension_table_is_valid_and_matches_design():
    assert glm.validate_projection_dimensions() == []
    projections = {projection.name: projection for projection in glm.GLM54_PROJECTIONS}
    assert set(projections) == {"q_a", "q_b", "kv_a", "kv_b", "o_proj", "lm_head"}
    expected = {
        "q_a": (6144, 2048),
        "q_b": (2048, 16384),
        "kv_a": (6144, 576),
        "kv_b": (512, 28672),
        "o_proj": (16384, 6144),
        "lm_head": (6144, 154880),
    }
    for name, (k, n) in expected.items():
        projection = projections[name]
        assert (projection.k, projection.n) == (k, n)
        assert projection.weight_shape == (n, k)
        assert projection.input_shape(3) == (3, k)
        assert projection.output_shape(3) == (3, n)
        assert projection.dx_shape(3) == (3, k)
        assert projection.bias is False
    assert projections["lm_head"].padded_vocab
    assert projections["lm_head"].output_shape(2, padded_vocab=True) == (2, 155648)
    assert {p.name for p in glm.GLM54_PROJECTIONS if p.lora_target} == {
        "q_a",
        "q_b",
        "kv_a",
        "o_proj",
    }
    assert {p.name for p in glm.GLM54_PROJECTIONS if p.frozen} == {"kv_b", "lm_head"}
    assert glm.GLM54_HEADS == 64
    assert glm.GLM54_HIDDEN == 6144
    assert glm.GLM54_HEADS * (glm.GLM54_QK_HEAD_DIM + glm.GLM54_QK_ROPE_DIM) == 16384
    assert glm.GLM54_KV_LORA_RANK + glm.GLM54_QK_ROPE_DIM == 576
    assert glm.GLM54_HEADS * (glm.GLM54_QK_HEAD_DIM + glm.GLM54_V_HEAD_DIM) == 28672
    assert glm.GLM54_HEADS * glm.GLM54_V_HEAD_DIM == 16384
    assert glm.GLM54_PADDED_VOCAB - glm.GLM54_VOCAB == 768
    assert glm.GLM54_LORA_RANK == 16 and glm.GLM54_LORA_ALPHA == 32
    assert "96842d30a508c2afd5846a1f8bc94f969e3c0eac" in glm.GLM54_DIMENSION_SOURCE


def test_glm54_dimension_table_flags_mutated_contract():
    mutated = list(glm.GLM54_PROJECTIONS)
    mutated[2] = glm.Glm54Projection(
        name="kv_a",
        k=6144,
        n=577,
        lora_target=True,
        frozen=False,
        notes="mutated",
    )
    failures = glm.validate_projection_dimensions(mutated)
    assert any("kv_a" in failure for failure in failures)
    assert any("32-aligned" in failure or "64-aligned" in failure for failure in failures)


def test_glm54_matrix_constants_match_frozen_design():
    assert glm.M_DECODE_ROWS == (1, 2, 8, 16, 31, 32, 64, 127, 128, 129)
    assert glm.M_PREFILL_ROWS == (256, 512, 1024, 2048, 4096)
    assert glm.BOUNDARY_M == (1, 8, 129)
    assert glm.BOUNDARY_SECOND_SEED == 20261224
    assert glm.ACCURACY_M_P1_P5 == (1, 8, 64, 129, 256, 1024)
    assert glm.ACCURACY_M_P6_CUDA_FWD == (1, 8, 64, 256, 512)
    assert glm.ACCURACY_M_P6_CUDA_DX == (1, 8, 64, 256)
    assert glm.ACCURACY_M_P6_TRITON == (1, 8, 32, 64)
    assert glm.ACCURACY_M_LMHEAD_SM90 == (1, 8, 64, 256)
    assert glm.ACCURACY_M_TRITON_LMHEAD_BF16 == (1, 8, 32, 64)
    assert glm.ACCURACY_M_TRITON_LMHEAD_FP32 == (1, 8, 64, 256)
    assert glm.ACCURACY_M_TRITON_LMHEAD_DX == (1, 8, 64, 256)
    assert glm.ROW_INVARIANCE_M_P1_P5 == glm.M_DECODE_ROWS + glm.M_PREFILL_ROWS
    assert glm.ROW_INVARIANCE_M_P6_CUDA_DX == glm.M_DECODE_ROWS + (256,)
    assert glm.ROW_INVARIANCE_M_LM_SM90 == glm.M_DECODE_ROWS + (256,)
    assert glm.ROW_INVARIANCE_M_TRITON == (1, 2, 8, 16, 31, 32, 64)
    assert glm.CHUNK_REORDER_M_P1_P5 == (257, 1024)
    assert glm.CHUNK_REORDER_M_P6_CUDA_FWD == (257, 1024)
    assert glm.CHUNK_REORDER_M_P6_CUDA_DX == (64, 257)
    assert glm.CHUNK_REORDER_M_LM_HEAD == (64, 257)
    assert glm.CHUNK_REORDER_M_TRITON == (32, 64)
    assert glm.RESTRIDE_REPEAT_M == (64,)
    assert (glm.SPECIAL_VALUES_M, glm.SPECIAL_VALUES_K, glm.SPECIAL_VALUES_N) == (5, 64, 64)
    assert set(glm.T2_LEAF_CONFIGS) == {
        (16, 32, 1, False),
        (32, 128, 2, True),
        (64, 64, 4, False),
        (128, 64, 2, True),
    }
    assert glm.T2_LEAF_K_SET == (512, 576, 2048, 6144, 16384, 28672, 154880)
    assert glm.T1_M_P1_P5 == (1, 8, 64, 256)
    assert glm.T1_M_P6_LM == (1, 8, 64)
    assert glm.T4_M_P1_P5 == (1, 8, 64)
    assert glm.T4_M_LM_HEAD == (1, 8)
    assert glm.T5_M_FORWARD_P1_P5 == (1, 8, 64)
    assert glm.T5_M_FORWARD_P6 == (1, 8)
    assert glm.T5_M_DX_LM_NAIVE == (1, 8, 32)
    assert glm.T5_M_DX_OTHER == (1, 8, 64)
    assert glm.T5_TP_SIZES == (2, 4, 8)


# --------------------------------------------------------------------------- #
# Reference operator and tree topology
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("k_size", (32, 64, 512, 576, 2048, 6144, 16384, 28672, 154880))
def test_element_split_leaf_ranges_match_triton_tree_plan(k_size):
    ranges = element_split_leaf_ranges(k_size)
    plan = _build_tree_plan(k_size)
    plan_ranges = tuple(
        (start, start + length)
        for start, length in zip(plan.leaf_starts, plan.leaf_lengths, strict=True)
    )
    assert ranges == plan_ranges
    assert all(0 < end - start <= 32 for start, end in ranges)
    assert ranges[0][0] == 0 and ranges[-1][1] == k_size


def test_element_split_leaf_widths_match_design_examples():
    assert {end - start for start, end in element_split_leaf_ranges(576)} == {18}
    assert {end - start for start, end in element_split_leaf_ranges(6144)} == {24}
    assert {end - start for start, end in element_split_leaf_ranges(28672)} == {28}
    assert {end - start for start, end in element_split_leaf_ranges(154880)} == {18, 19}
    assert len(element_split_leaf_ranges(512)) == 16
    assert len(element_split_leaf_ranges(576)) == 32
    assert len(element_split_leaf_ranges(6144)) == 256
    assert len(element_split_leaf_ranges(154880)) == 8192


@pytest.mark.parametrize("k_size", (64, 512, 2048))
def test_element_split_reference_matches_leaf_space_gold_on_power_of_two_k(k_size):
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        generator = torch.Generator().manual_seed(7)
        a = torch.randn(2, k_size, generator=generator, dtype=torch.bfloat16)
        b = torch.randn(k_size, 3, generator=generator, dtype=torch.bfloat16)
        leaf_gold = DetGemmTreeReferenceOp()(a, b)
        element_gold = ElementSplitTreeReferenceOp()(a, b)
        assert bits_equal(leaf_gold, element_gold)
        leaf_space_ranges = tuple(
            (start, min(start + 32, k_size)) for start in range(0, k_size, 32)
        )
        assert element_split_leaf_ranges(k_size) == leaf_space_ranges
    finally:
        torch.set_num_threads(prev_threads)


def test_element_split_reference_differs_from_leaf_space_on_non_power_of_two_k():
    for k_size in (576, 6144):
        element_ranges = element_split_leaf_ranges(k_size)
        leaf_space_ranges = tuple(
            (start, min(start + 32, k_size)) for start in range(0, k_size, 32)
        )
        assert element_ranges != leaf_space_ranges
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        generator = torch.Generator().manual_seed(11)
        a = torch.randn(3, 576, generator=generator, dtype=torch.bfloat16)
        b = torch.randn(576, 5, generator=generator, dtype=torch.bfloat16)
        assert not bits_equal(
            DetGemmTreeReferenceOp()(a, b),
            ElementSplitTreeReferenceOp()(a, b),
        )
    finally:
        torch.set_num_threads(prev_threads)


def test_element_split_reference_validation_and_empty_rows():
    op = ElementSplitTreeReferenceOp()
    a = torch.zeros(2, 64, dtype=torch.bfloat16)
    b = torch.zeros(64, 3, dtype=torch.bfloat16)
    out = op(a, b)
    assert out.shape == (2, 3) and out.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="K mismatch"):
        op(torch.zeros(2, 64, dtype=torch.bfloat16), torch.zeros(65, 3, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="two 2-D"):
        op(torch.zeros(64, dtype=torch.bfloat16), b)
    with pytest.raises(ValueError, match="K must be positive"):
        op(torch.zeros(2, 0, dtype=torch.bfloat16), torch.zeros(0, 3, dtype=torch.bfloat16))
    empty = op(torch.empty(0, 64, dtype=torch.bfloat16), b)
    assert empty.shape == (0, 3) and empty.dtype == torch.bfloat16


def test_element_split_reference_is_differentiable():
    generator = torch.Generator().manual_seed(3)
    a = torch.randn(2, 64, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(64, 3, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    out = ElementSplitTreeReferenceOp()(a, b)
    out.float().sum().backward()
    assert a.grad is not None and a.grad.shape == a.shape
    assert b.grad is not None and b.grad.shape == b.shape
    assert torch.isfinite(a.grad.float()).all()
    assert torch.isfinite(b.grad.float()).all()


# --------------------------------------------------------------------------- #
# Gold selection and path prediction
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("path_id", "operation", "gold_name", "judgment", "dtype", "is_tree"),
    (
        (
            glm.PATH_C_SM90_TREE,
            "forward",
            "DetGemmTreeReferenceOp",
            "forward_accuracy",
            "bfloat16",
            True,
        ),
        (
            glm.PATH_C_SM90_TREE,
            "dx",
            "DetGemmTreeReferenceOp",
            "gradient_accuracy",
            "bfloat16",
            True,
        ),
        (
            glm.PATH_C_NAIVE_TREE,
            "dx",
            "ElementSplitTreeReferenceOp",
            "gradient_accuracy",
            "bfloat16",
            True,
        ),
        (
            glm.PATH_T_TREE,
            "forward",
            "ElementSplitTreeReferenceOp",
            "forward_accuracy",
            "bfloat16",
            True,
        ),
        (
            glm.PATH_C_LMHEAD_BLOCK,
            "forward",
            "NativeLMHeadOp.forward_fp32",
            "forward_accuracy",
            "bfloat16",
            False,
        ),
        (
            glm.PATH_T_LMHEAD_FP32,
            "forward",
            "NativeLMHeadOp.forward_fp32",
            "forward_accuracy",
            "float32",
            False,
        ),
        (
            glm.PATH_T_LMHEAD_BWD_FP32,
            "dx",
            "fp32_single_rounding_vjp",
            "gradient_accuracy",
            "bfloat16",
            False,
        ),
        (
            glm.PATH_C_CUBLASLT,
            "forward",
            "fp32_single_rounding_reference",
            "forward_accuracy",
            "bfloat16",
            False,
        ),
    ),
)
def test_tree_gold_for_path_matches_design_table(
    path_id, operation, gold_name, judgment, dtype, is_tree
):
    spec = glm.tree_gold_for_path(path_id, operation=operation)
    assert spec.path_id == path_id
    assert spec.gold_name == gold_name
    assert spec.judgment == judgment
    assert spec.tolerance_dtype == dtype
    assert spec.is_tree_gold is is_tree
    assert spec.arithmetic_role


def test_gold_selection_rejects_wrong_operation_and_unknown_path():
    with pytest.raises(ValueError, match="no 'dx' gold"):
        glm.tree_gold_for_path(glm.PATH_C_LMHEAD_BLOCK, operation="dx")
    with pytest.raises(ValueError, match="no 'dx' gold"):
        glm.tree_gold_for_path(glm.PATH_T_LMHEAD_FP32, operation="dx")
    with pytest.raises(ValueError, match="no 'forward' gold"):
        glm.tree_gold_for_path(glm.PATH_T_LMHEAD_BWD_FP32, operation="forward")
    with pytest.raises(ValueError, match="unknown path id"):
        glm.tree_gold_for_path("C-UNKNOWN", operation="forward")
    with pytest.raises(ValueError, match="unsupported operation"):
        glm.tree_gold_for_path(glm.PATH_T_TREE, operation="both")


def test_gold_functions_use_expected_formulas():
    generator = torch.Generator().manual_seed(5)
    a = torch.randn(2, 8, generator=generator, dtype=torch.bfloat16)
    weight = torch.randn(6, 8, generator=generator, dtype=torch.bfloat16)
    native = glm.tree_gold_for_path(glm.PATH_C_LMHEAD_BLOCK, operation="forward")
    native_out = native.fn(a, weight.t())
    assert torch.equal(native_out, NativeLMHeadOp().forward_fp32(a, weight))
    fp32_dtype = glm.tree_gold_for_path(glm.PATH_T_LMHEAD_FP32, operation="forward")
    assert fp32_dtype.fn(a, weight.t()).dtype == torch.float32
    vjp = glm.tree_gold_for_path(glm.PATH_T_LMHEAD_BWD_FP32, operation="dx")
    vjp_out = vjp.fn(a, torch.randn(8, 6, generator=generator, dtype=torch.bfloat16))
    assert vjp_out.dtype == torch.bfloat16
    cublas = glm.tree_gold_for_path(glm.PATH_C_CUBLASLT, operation="forward")
    b = torch.randn(8, 6, generator=generator, dtype=torch.bfloat16)
    cublas_out = cublas.fn(a, b)
    assert cublas_out.dtype == torch.float32
    assert torch.equal(cublas_out, glm.fp32_reference(a, b))


def test_cuda_det_gemm_path_prediction_matches_design_table():
    for projection in glm.GLM54_PROJECTIONS:
        assert (
            glm.cuda_det_gemm_path_id(
                projection.k,
                projection.n,
                operation="forward",
                backend_id=glm.SM90_BACKEND_ID,
            )
            == glm.PATH_C_SM90_TREE
        )
        expected_dx = (
            glm.PATH_C_NAIVE_TREE if projection.name == "lm_head" else glm.PATH_C_SM90_TREE
        )
        assert (
            glm.cuda_det_gemm_path_id(
                projection.n,
                projection.k,
                operation="dx",
                backend_id=glm.SM90_BACKEND_ID,
            )
            == expected_dx
        )
    assert (
        glm.cuda_det_gemm_path_id(
            glm.GLM54_PADDED_VOCAB,
            glm.GLM54_HIDDEN,
            operation="dx",
            backend_id=glm.SM90_BACKEND_ID,
        )
        == glm.PATH_C_NAIVE_TREE
    )
    for operation in ("forward", "dx"):
        assert (
            glm.cuda_det_gemm_path_id(
                6144, 2048, operation=operation, backend_id=glm.CUBLASLT_BACKEND_ID
            )
            == glm.PATH_C_CUBLASLT
        )
    assert (
        glm.cuda_det_gemm_path_id(
            6144, 2048, operation="forward", backend_id=glm.SM90_BACKEND_ID, sm_major=8
        )
        == glm.PATH_C_NAIVE_TREE
    )
    with pytest.raises(ValueError, match="unknown CUDA det_gemm backend id"):
        glm.cuda_det_gemm_path_id(
            6144, 2048, operation="forward", backend_id="rlkernel.det_gemm.splitk.v1"
        )
    with pytest.raises(ValueError, match="unsupported operation"):
        glm.cuda_det_gemm_path_id(6144, 2048, operation="both", backend_id=glm.SM90_BACKEND_ID)


def test_lm_head_path_prediction_matches_design_table():
    assert (
        glm.lm_head_op_path_id("cuda", "lm_head", vocab=glm.GLM54_VOCAB, hidden=glm.GLM54_HIDDEN)
        == glm.PATH_C_LMHEAD_BLOCK
    )
    assert (
        glm.lm_head_op_path_id("cuda", "lm_head_dx", vocab=glm.GLM54_VOCAB, hidden=glm.GLM54_HIDDEN)
        == glm.PATH_C_NAIVE_TREE
    )
    assert (
        glm.lm_head_op_path_id(
            "cuda",
            "lm_head_dx",
            vocab=glm.GLM54_PADDED_VOCAB,
            hidden=glm.GLM54_HIDDEN,
        )
        == glm.PATH_C_NAIVE_TREE
    )
    expected_triton = {
        "lm_head": glm.PATH_T_TREE,
        "lm_head_fp32": glm.PATH_T_LMHEAD_FP32,
        "lm_head_fp32_prepared": glm.PATH_T_LMHEAD_FP32,
        "lm_head_dx": glm.PATH_T_LMHEAD_BWD_FP32,
    }
    for entry_point, expected in expected_triton.items():
        assert (
            glm.lm_head_op_path_id(
                "triton", entry_point, vocab=glm.GLM54_VOCAB, hidden=glm.GLM54_HIDDEN
            )
            == expected
        )
    with pytest.raises(ValueError, match="unsupported lm_head path"):
        glm.lm_head_op_path_id(
            "cuda", "lm_head_fp32", vocab=glm.GLM54_VOCAB, hidden=glm.GLM54_HIDDEN
        )


def test_split_applicability_tables_match_design():
    for projection in glm.GLM54_PROJECTIONS:
        for tp in (2, 4, 8):
            assert glm.sm90_forward_split_applicable(projection.k, projection.n, tp)
            assert glm.triton_tree_split_applicable(projection.k, tp)
            assert glm.triton_tree_split_applicable(projection.n, tp)
    kv_a = glm.GLM54_PROJECTIONS_BY_NAME["kv_a"]
    assert [glm.sm90_dx_split_applicable(kv_a.n, kv_a.k, tp) for tp in (2, 4, 8)] == [
        True,
        False,
        False,
    ]
    for projection in glm.GLM54_PROJECTIONS[:2] + glm.GLM54_PROJECTIONS[3:5]:
        assert all(glm.sm90_dx_split_applicable(projection.n, projection.k, tp) for tp in (2, 4, 8))
    for vocab in (glm.GLM54_VOCAB, glm.GLM54_PADDED_VOCAB):
        assert [glm.naive_dx_split_applicable(vocab, glm.GLM54_HIDDEN, tp) for tp in (2, 4, 8)] == [
            True,
            True,
            False,
        ]
    assert glm.triton_tree_split_applicable(64, 2)
    assert not glm.triton_tree_split_applicable(64, 4)
    assert not glm.triton_tree_split_applicable(64, 8)
    assert not glm.triton_tree_split_applicable(576, 3)
    assert not glm.sm90_forward_split_applicable(6144, 576, 3)


# --------------------------------------------------------------------------- #
# Splits, merge orders, inputs, comparisons
# --------------------------------------------------------------------------- #


def test_split_helpers_match_design_examples():
    assert glm.aligned_split_lengths(576, 2) == (256, 320)
    assert glm.aligned_split_lengths(576, 4) == (128, 128, 128, 192)
    assert glm.aligned_split_lengths(154880, 2) == (77440, 77440)
    assert glm.aligned_split_lengths(154880, 4) == (38720, 38720, 38720, 38720)
    assert glm.aligned_split_lengths(155648, 2) == (77824, 77824)
    assert glm.aligned_split_lengths(155648, 4) == (38912, 38912, 38912, 38912)
    assert glm.aligned_split_lengths(6144, 4) == (1536, 1536, 1536, 1536)
    assert glm.equal_split_lengths(6144, 8) == (768,) * 8
    assert glm.split_ranges((256, 320)) == ((0, 256), (256, 576))
    with pytest.raises(ValueError, match="not 64-aligned"):
        glm.aligned_split_lengths(577, 2)
    with pytest.raises(ValueError, match="cannot split"):
        glm.aligned_split_lengths(128, 4)
    with pytest.raises(ValueError, match="cannot equally split"):
        glm.equal_split_lengths(10, 4)
    with pytest.raises(ValueError, match="positive"):
        glm.split_ranges((0, 8))


def test_balanced_tree_merge_and_left_fold_negative_control():
    values = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625]
    parts = [torch.full((2, 2), value, dtype=torch.bfloat16) for value in values]
    balanced = glm.balanced_tree_sum(parts)
    expected8 = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + (
        (parts[4] + parts[5]) + (parts[6] + parts[7])
    )
    assert torch.equal(balanced, expected8)
    assert torch.equal(glm.balanced_tree_sum(parts[:2]), parts[0] + parts[1])
    with pytest.raises(ValueError, match="power-of-two"):
        glm.balanced_tree_sum(parts[:3])
    with pytest.raises(ValueError, match="at least one"):
        glm.balanced_tree_sum([])
    with pytest.raises(ValueError, match="shape mismatch"):
        glm.tree_add(torch.zeros(2, 2), torch.zeros(3, 2))

    negative = glm.left_fold_negative_partials((2, 3))
    balanced_neg = glm.balanced_tree_sum(negative)
    folded_neg = glm.left_fold_sum(negative)
    assert not bits_equal(balanced_neg, folded_neg)
    assert torch.equal(
        balanced_neg,
        torch.full((2, 3), 1.0078125, dtype=torch.bfloat16),
    )
    assert torch.equal(folded_neg, torch.full((2, 3), 1.0, dtype=torch.bfloat16))


def test_make_glm54_inputs_shapes_seed_and_padding():
    projection = _tiny_projection(name="lm_head", k=64, n=80, padded_vocab=True, padded_n=96)
    first = glm.make_glm54_inputs(projection, 3, seed=17)
    second = glm.make_glm54_inputs(projection, 3, seed=17)
    assert first.x.shape == (3, 64) and first.x.dtype == torch.bfloat16
    assert first.weight.shape == (80, 64) and first.weight.dtype == torch.bfloat16
    assert first.dy is not None and first.dy.shape == (3, 80)
    assert torch.equal(first.x, second.x)
    assert torch.equal(first.weight, second.weight)
    assert torch.equal(first.dy, second.dy)
    other = glm.make_glm54_inputs(projection, 3, seed=18)
    assert not torch.equal(first.x, other.x)

    padded = glm.make_glm54_inputs(projection, 3, seed=17, padded_vocab=True)
    assert padded.weight.shape == (96, 64)
    assert padded.dy is not None and padded.dy.shape == (3, 96)
    assert torch.equal(padded.x, first.x)
    assert torch.equal(padded.weight[:80], first.weight)
    assert torch.equal(padded.dy[:, :80], first.dy)
    assert torch.equal(
        padded.weight[80:],
        torch.zeros_like(padded.weight[80:]),
    )
    assert torch.equal(padded.dy[:, 80:], torch.zeros_like(padded.dy[:, 80:]))

    override = glm.make_glm54_inputs(projection, 2, seed=17, k=32, n=16, include_dy=False)
    assert override.x.shape == (2, 32)
    assert override.weight.shape == (16, 32)
    assert override.dy is None
    tiny = _tiny_projection(k=32, n=16)
    assert glm.make_glm54_inputs(tiny, 2, padded_vocab=False).dy.shape == (2, 16)
    with pytest.raises(ValueError, match="no padded vocab default"):
        glm.make_glm54_inputs(tiny, 2, padded_vocab=True)
    with pytest.raises(ValueError, match="padded output width"):
        glm.make_glm54_inputs(projection, 2, padded_vocab=True, n=40)
    with pytest.raises(ValueError):
        glm.make_glm54_inputs(projection, -1)
    with pytest.raises(ValueError, match="unknown GLM-5.4 projection"):
        glm.make_glm54_inputs("not_a_projection", 1)


def test_make_glm54_rows_is_deterministic_and_rejects_bad_shapes():
    first = glm.make_glm54_rows(4, 32, seed=5, scale=0.02)
    second = glm.make_glm54_rows(4, 32, seed=5, scale=0.02)
    assert first.shape == (4, 32) and first.dtype == torch.bfloat16
    assert torch.equal(first, second)
    assert not torch.equal(first, glm.make_glm54_rows(4, 32, seed=6, scale=0.02))
    with pytest.raises(ValueError, match="invalid row shape"):
        glm.make_glm54_rows(0, 32)
    with pytest.raises(ValueError, match="invalid row shape"):
        glm.make_glm54_rows(2, 0)


def test_compare_accuracy_uses_contract_thresholds_and_n_positive():
    contract = load_contract()
    gold = torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.bfloat16)
    forward = glm.compare_accuracy(
        gold,
        gold,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="g",
        gold_arithmetic_role="r",
        contract=contract,
    )
    assert forward["passed"] and forward["N"] == 4
    assert forward["judgment"] == "forward_accuracy"
    assert forward["comparison_lhs_role"] == "bf16_candidate"
    assert forward["comparison_rhs_role"] == "fp32_reference"
    assert forward["thresholds"] == {"atol": 0.05, "rtol": 0.02, "mode": "tolerance"}
    assert forward["tolerance_resolution"]["atol"] == 0.05
    assert forward["gold"] == "g" and forward["gold_arithmetic_role"] == "r"
    assert forward["max_abs"] == 0.0 and forward["mean_abs"] == 0.0

    gradient = glm.compare_accuracy(
        gold,
        gold,
        judgment="gradient_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="g",
        gold_arithmetic_role="r",
        contract=contract,
    )
    assert gradient["thresholds"]["atol"] == 0.1
    assert gradient["thresholds"]["rtol"] == 0.02
    fp32 = glm.compare_accuracy(
        gold.float(),
        gold.float(),
        judgment="forward_accuracy",
        tolerance_dtype="float32",
        gold_name="g",
        gold_arithmetic_role="r",
        contract=contract,
    )
    assert fp32["thresholds"] == {"atol": 1e-4, "rtol": 1e-4, "mode": "tolerance"}

    perturbed = gold + 1.0
    failed = glm.compare_accuracy(
        perturbed,
        gold,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="g",
        gold_arithmetic_role="r",
        contract=contract,
    )
    assert not failed["passed"] and failed["max_abs"] > 0.05
    empty = torch.empty(0, 2, dtype=torch.bfloat16)
    empty_row = glm.compare_accuracy(
        empty,
        empty,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="g",
        gold_arithmetic_role="r",
        contract=contract,
    )
    assert empty_row["N"] == 0 and not empty_row["passed"]
    rectangular = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.bfloat16)
    shape_row = glm.compare_accuracy(
        rectangular,
        rectangular[:, :2],
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="g",
        gold_arithmetic_role="r",
        contract=contract,
    )
    assert not shape_row["passed"] and shape_row["message"].startswith("shape mismatch")


def test_compare_raw_bits_invariance_rows_and_controls():
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
    same = glm.compare_raw_bits(value, value.clone())
    assert same["equal"] and same["mismatch_count"] == 0 and same["N"] == 4
    assert same["mean_abs_diff"] == 0.0 and same["max_abs_diff"] == 0.0
    flipped = value.clone()
    flipped.view(torch.int16)[1, 0] += 1
    stats = glm.compare_raw_bits(flipped, value)
    assert not stats["equal"] and stats["mismatch_count"] == 1
    assert stats["first_mismatch_row_col"] == [1, 0]
    assert stats["max_abs_diff"] > 0

    zero = torch.zeros(2, dtype=torch.bfloat16)
    signed = glm.compare_raw_bits(-zero, zero)
    assert not signed["equal"] and signed["mismatch_count"] == 2
    assert signed["mean_abs_diff"] == 0.0 and signed["max_abs_diff"] == 0.0

    nan = torch.full((2,), float("nan"), dtype=torch.bfloat16)
    nan_other = torch.tensor([0x7FC1, 0x7FC2], dtype=torch.uint16).view(torch.bfloat16)
    assert bits_equal(nan, nan.clone())
    assert not bits_equal(nan, nan_other)
    assert not glm.compare_raw_bits(nan, nan_other)["equal"]

    shape_mismatch = glm.compare_raw_bits(torch.zeros(2, 2), torch.zeros(4))
    assert not shape_mismatch["equal"] and shape_mismatch["shape_mismatch"]
    empty = glm.compare_raw_bits(
        torch.empty(0, 2, dtype=torch.bfloat16), torch.empty(0, 2, dtype=torch.bfloat16)
    )
    assert empty["N"] == 0 and empty["equal"]

    pass_row = glm.compare_invariance_tensors(
        value,
        value.clone(),
        variant="control",
        m=2,
        seed=1,
        extra={"projection": "tiny"},
    )
    assert pass_row["passed"] and pass_row["N"] == 4 and pass_row["mismatches"] == 0
    assert pass_row["mismatch_count"] == 0 and pass_row["projection"] == "tiny"
    fail_row = glm.compare_invariance_tensors(
        flipped,
        value,
        variant="control",
        m=2,
        seed=1,
    )
    assert not fail_row["passed"]
    assert fail_row["mismatches"] == 1 and fail_row["mismatch_count"] == 1
    empty_row = glm.compare_invariance_tensors(
        torch.empty(0, 2, dtype=torch.bfloat16),
        torch.empty(0, 2, dtype=torch.bfloat16),
        variant="empty",
        m=0,
        seed=1,
    )
    assert not empty_row["passed"] and empty_row["N"] == 0

    helper_pass = glm.make_helper_invariance_row(
        variant="helper",
        m=4,
        seed=1,
        category="A4",
        differing_names=(),
        n_elements=16,
    )
    assert helper_pass["passed"] and helper_pass["N"] == 16
    helper_fail = glm.make_helper_invariance_row(
        variant="helper",
        m=4,
        seed=1,
        category="A4",
        differing_names=("chunked y",),
        n_elements=16,
    )
    assert not helper_fail["passed"] and helper_fail["mismatches"] == 1
    assert helper_fail["mismatch_count"] >= 1
    helper_empty = glm.make_helper_invariance_row(
        variant="helper",
        m=0,
        seed=1,
        category="A4",
        differing_names=(),
        n_elements=0,
    )
    assert not helper_empty["passed"]


def test_fp32_reference_diagnostic_and_strict_context_restore():
    generator = torch.Generator().manual_seed(9)
    a = torch.randn(5, 64, generator=generator, dtype=torch.bfloat16)
    b = torch.randn(64, 7, generator=generator, dtype=torch.bfloat16)
    ref = glm.fp32_reference(a, b)
    assert ref.dtype == torch.float32
    assert torch.allclose(ref, a.float() @ b.float(), atol=0, rtol=0)

    candidate = ref.clone()
    full = glm.fp32_diagnostic(candidate, a, b)
    assert full["N"] == 35
    assert full["max_abs"] == pytest.approx(0.0)

    # A chunked diagnostic must be checked against a reference built with the
    # same row chunks.  Full and chunked matmuls can differ in their last bits
    # because BLAS accumulation order depends on the row count (e.g. 4.77e-7 on
    # macOS arm64 with PyTorch 2.8), so a full-matmul candidate is not an exact
    # expected value for a chunked diagnostic.
    chunk_candidate = _chunked_fp32_reference(a, b, chunk_rows=2)
    chunked = glm.fp32_diagnostic(chunk_candidate, a, b, chunk_rows=2)
    assert chunked["N"] == 35 and chunked["chunk_rows"] == 2
    assert chunked["max_abs"] == pytest.approx(0.0)

    # The full-vs-chunked BLAS drift is reported as a bounded diagnostic, not
    # asserted to be bitwise zero.
    drift = glm.fp32_diagnostic(candidate, a, b, chunk_rows=2)
    assert drift["N"] == 35 and not drift["shape_mismatch"]
    assert drift["max_abs"] < 1e-4

    perturbed = chunk_candidate.clone()
    perturbed[0, 0] += 1.0
    diag = glm.fp32_diagnostic(perturbed, a, b, chunk_rows=2)
    assert diag["max_abs"] == pytest.approx(1.0)
    mismatch = glm.fp32_diagnostic(torch.zeros(5, 6), a, b)
    assert mismatch["shape_mismatch"]

    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("medium")
        with glm.strict_fp32_context("cpu"):
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
        torch.set_float32_matmul_precision(previous_precision)


def test_fp32_diagnostic_chunked_does_not_require_full_matmul_equality():
    generator = torch.Generator().manual_seed(11)
    a = torch.randn(5, 64, generator=generator, dtype=torch.bfloat16)
    b = torch.randn(64, 7, generator=generator, dtype=torch.bfloat16)
    same_chunk_ref = _chunked_fp32_reference(a, b, chunk_rows=2)

    # Same row chunks -> identical per-chunk reference, independent of BLAS.
    exact = glm.fp32_diagnostic(same_chunk_ref, a, b, chunk_rows=2)
    assert exact["chunk_rows"] == 2 and exact["N"] == 35
    assert exact["max_abs"] == pytest.approx(0.0)

    # Simulate a candidate computed with a different BLAS accumulation order or
    # chunk partition drifting by a float32 ULP, as seen between full and
    # chunked matmuls on macOS arm64 with PyTorch 2.8.  The chunked diagnostic
    # reports the bounded drift instead of failing an exact comparison.
    alternate = same_chunk_ref.clone()
    alternate[2:4] = torch.nextafter(alternate[2:4], torch.full_like(alternate[2:4], float("inf")))
    drifted = glm.fp32_diagnostic(alternate, a, b, chunk_rows=2)
    assert drifted["chunk_rows"] == 2 and drifted["N"] == 35
    assert 0.0 < drifted["max_abs"] < 1e-5
    assert drifted["mean_abs"] <= drifted["max_abs"]


# --------------------------------------------------------------------------- #
# Fail-closed / negative contracts (CPU)
# --------------------------------------------------------------------------- #


def test_det_gemm_backend_record_and_fail_closed_env(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    record = glm.det_gemm_backend_record()
    assert record["error"] is None
    assert record["det_gemm_backend_id"] == glm.SM90_BACKEND_ID
    assert record["resolved_backend"] == "sm90"

    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "splitk")
    record = glm.det_gemm_backend_record()
    assert record["error"] is not None
    assert "must be 'auto', 'sm90', or 'cublaslt_nosplitk'" in record["error"]

    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    record = glm.det_gemm_backend_record()
    assert record["error"] is None
    assert record["det_gemm_backend_id"] == glm.CUBLASLT_BACKEND_ID
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("CUBLASLT_WORKSPACE_SIZE", raising=False)
    assert not glm.cublaslt_startup_contract_ready()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
    assert glm.cublaslt_startup_contract_ready()


def test_det_gemm_linear_out_and_missing_extension_fail_closed(monkeypatch):
    from rl_engine.backends.cuda.gemm import det_gemm as cuda_det_gemm

    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    x = torch.zeros(2, 64, dtype=torch.bfloat16)
    weight = torch.zeros(64, 64, dtype=torch.bfloat16)
    out = torch.empty(2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requires cublaslt_nosplitk"):
        cuda_det_gemm.det_gemm_linear(x, weight, out=out)

    monkeypatch.setattr(cuda_det_gemm, "_EXT_AVAILABLE", False)
    monkeypatch.setattr(cuda_det_gemm, "_C", None)
    with pytest.raises(RuntimeError, match="refusing naive fallback"):
        cuda_det_gemm.det_gemm_linear(x, weight)


def test_sm90_lm_head_rejects_missing_symbol_and_non_hopper(monkeypatch):
    from rl_engine.backends.cuda.embedding import lm_head as lm_head_module

    class EmptyExtension:
        pass

    monkeypatch.setattr(lm_head_module, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(lm_head_module, "_C", EmptyExtension())
    with pytest.raises(RuntimeError, match="lm_head_sm90_forward is not compiled"):
        lm_head_module.SM90LMHeadOp()

    class FakeExtension:
        @staticmethod
        def lm_head_sm90_forward(hidden, weight, bias):
            return hidden @ weight.t()

    monkeypatch.setattr(lm_head_module, "_C", FakeExtension())

    class FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)
        dtype = torch.bfloat16

        def __init__(self, shape):
            self.shape = shape

        def dim(self):
            return len(self.shape)

        def size(self, index):
            return self.shape[index]

    hidden = FakeCudaTensor((2, 8))
    weight = FakeCudaTensor((16, 8))
    hopper_calls = []
    monkeypatch.setattr(
        lm_head_module,
        "_is_hopper",
        lambda device: hopper_calls.append(device) or False,
    )
    op = lm_head_module.SM90LMHeadOp()
    assert op._can_use_sm90(hidden, weight, None) is False
    assert hopper_calls == [torch.device("cuda", 0)]
    with pytest.raises(RuntimeError, match="fallback is forbidden"):
        op.forward(hidden, weight)
    with pytest.raises(RuntimeError, match="fallback is forbidden"):
        op.forward_fp32(hidden, weight)
    monkeypatch.setattr(
        lm_head_module,
        "_is_hopper",
        lambda device: hopper_calls.append(device) or True,
    )
    assert op._can_use_sm90(hidden, weight, None) is True
    assert len(hopper_calls) >= 4


def test_triton_tree_gemm_rejects_dtype_shape_and_device(monkeypatch):
    from rl_engine.backends.shared.triton.gemm import det_gemm as triton_det_gemm

    monkeypatch.setattr(triton_det_gemm, "_TRITON_AVAILABLE", True)
    a = torch.zeros(2, 64, dtype=torch.bfloat16)
    b = torch.zeros(64, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="K mismatch"):
        triton_det_gemm._triton_tree_gemm(a, torch.zeros(65, 32, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="two 2-D"):
        triton_det_gemm._triton_tree_gemm(torch.zeros(64, dtype=torch.bfloat16), b)
    with pytest.raises(TypeError, match="BF16 inputs"):
        triton_det_gemm._triton_tree_gemm(
            torch.zeros(2, 64, dtype=torch.float32),
            torch.zeros(64, 32, dtype=torch.float32),
        )
    with pytest.raises(RuntimeError, match="share one CUDA/ROCm device"):
        triton_det_gemm._triton_tree_gemm(a, b)
    with pytest.raises(RuntimeError, match="Triton is unavailable"):
        monkeypatch.setattr(triton_det_gemm, "_TRITON_AVAILABLE", False)
        triton_det_gemm._triton_tree_gemm(a, b)


def test_compare_accuracy_near_threshold_and_single_ulp_controls():
    from rl_engine.contracts.numerical import resolve_tolerance

    contract = load_contract()
    tol = resolve_tolerance(
        contract, judgment="forward_accuracy", op_class="reduction", dtype="bfloat16"
    )
    gold = torch.tensor([[1.0]], dtype=torch.bfloat16)
    bits = gold.view(torch.int16)
    one_ulp = (bits + 1).view(torch.bfloat16)
    ulp = float((one_ulp - gold).float().item())
    assert ulp > 0
    threshold = float(tol.atol + tol.rtol * 1.0)
    above_steps = int(threshold // ulp) + 1
    within = (bits + above_steps - 1).view(torch.bfloat16)
    above = (bits + above_steps).view(torch.bfloat16)

    def compare(candidate):
        return glm.compare_accuracy(
            candidate,
            gold,
            judgment="forward_accuracy",
            tolerance_dtype="bfloat16",
            gold_name="g",
            gold_arithmetic_role="r",
            contract=contract,
        )

    assert not compare(above)["passed"]
    assert compare(within)["passed"]
    assert compare(one_ulp)["passed"]
    assert not bits_equal(one_ulp, gold)


def test_glm54_design_confirmations_and_evidence_constants():
    assert [item["id"] for item in glm.DESIGN_CONFIRMATIONS] == [
        f"R{index}" for index in range(1, 13)
    ]
    assert all(item["status"] == "pending_confirmation" for item in glm.DESIGN_CONFIRMATIONS)
    assert glm.GLM54_ROW04_RECONCILIATION["status"] == "pending_confirmation"
    assert glm.GLM54_ROW04_RECONCILIATION["observed_shapes"]["hidden_size"] == 6144
    assert "not found" in glm.GLM54_ROW04_RECONCILIATION["padded_vocab_155648"]
    assert glm.GLM54_INPUT_DISTRIBUTION["weight"] == "N(0,0.02) -> bfloat16"
    assert "pending" in glm.GLM54_DIMENSION_SOURCE
    assert "row 04" in glm.GLM54_DIMENSION_SOURCE


def test_det_gemm_and_triton_op_dtype_and_device_rejection(monkeypatch):
    from rl_engine.backends.cuda.gemm import det_gemm as cuda_det_gemm
    from rl_engine.backends.shared.triton.gemm import det_gemm as triton_det_gemm

    class FakeExtension:
        @staticmethod
        def det_gemm_sm90_compiled():
            return True

        @staticmethod
        def det_gemm_fwd(a, b):
            return a @ b

        @staticmethod
        def det_gemm_fwd_rhs_transposed(a, bt):
            return a @ bt.t()

        @staticmethod
        def det_gemm_db_transposed(a, dc):
            return dc.t() @ a

    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    monkeypatch.setattr(cuda_det_gemm, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(cuda_det_gemm, "_C", FakeExtension())
    cuda_op = cuda_det_gemm.DetGemmOp()
    for dtype in (torch.float32, torch.float16):
        a = torch.zeros(2, 64, dtype=dtype)
        b = torch.zeros(64, 64, dtype=dtype)
        with pytest.raises(AssertionError, match="BF16 only"):
            cuda_op(a, b)
    a_bf16 = torch.zeros(2, 64, dtype=torch.bfloat16)
    b_bf16 = torch.zeros(64, 64, dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="Inputs must be on CUDA device"):
        cuda_op(a_bf16, b_bf16)

    empty_dy = torch.empty(0, 64, dtype=torch.bfloat16)
    weight = torch.ones(64, 64, dtype=torch.bfloat16)
    empty_grad = cuda_det_gemm.det_gemm_linear_input_gradient(empty_dy, weight)
    assert empty_grad.shape == (0, 64)
    zero_grad = cuda_det_gemm.det_gemm_linear_input_gradient(
        torch.zeros(2, 64, dtype=torch.bfloat16), weight
    )
    assert zero_grad.shape == (2, 64) and bool((zero_grad.float() == 0).all().item())
    with pytest.raises(RuntimeError):
        cuda_det_gemm.det_gemm_linear_input_gradient(
            torch.zeros(2, 63, dtype=torch.bfloat16), weight
        )

    monkeypatch.setattr(triton_det_gemm, "_TRITON_AVAILABLE", True)
    triton_op = triton_det_gemm.TritonDetGemmOp()
    for dtype in (torch.float32, torch.float16):
        a = torch.zeros(2, 64, dtype=dtype)
        b = torch.zeros(64, 64, dtype=dtype)
        with pytest.raises(AssertionError, match="BF16 only"):
            triton_op(a, b)
    with pytest.raises(AssertionError):
        triton_op(a_bf16, b_bf16)


def test_sm90_lm_head_backward_dy_shape_zero_and_empty_gradient(monkeypatch):
    from rl_engine.backends.cuda.embedding import lm_head as lm_head_module

    class FakeExtension:
        @staticmethod
        def lm_head_sm90_forward(hidden, weight, bias):
            return hidden @ weight.t()

        @staticmethod
        def det_gemm_fwd(a, b):
            return a @ b

    monkeypatch.setattr(lm_head_module, "_EXT_AVAILABLE", True)
    monkeypatch.setattr(lm_head_module, "_C", FakeExtension())
    monkeypatch.setattr(lm_head_module, "_is_hopper", lambda device: True)
    monkeypatch.setattr(
        lm_head_module.SM90LMHeadOp,
        "_can_use_sm90",
        staticmethod(lambda hidden, weight, bias: True),
    )
    op = lm_head_module.SM90LMHeadOp()
    weight = torch.zeros(5, 4, dtype=torch.bfloat16)
    hidden = torch.zeros(2, 4, dtype=torch.bfloat16, requires_grad=True)
    out = op.forward(hidden, weight)
    assert out.shape == (2, 5)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(out, hidden, torch.zeros(2, 3, dtype=torch.bfloat16))

    hidden_zero = torch.zeros(2, 4, dtype=torch.bfloat16, requires_grad=True)
    out_zero = op.forward(hidden_zero, weight)
    grad_zero = torch.autograd.grad(out_zero, hidden_zero, torch.zeros_like(out_zero))[0]
    assert grad_zero.shape == (2, 4)
    assert bool((grad_zero.float() == 0).all().item())

    hidden_empty = torch.empty(0, 4, dtype=torch.bfloat16, requires_grad=True)
    out_empty = op.forward(hidden_empty, weight)
    assert out_empty.shape == (0, 5)
    grad_empty = torch.autograd.grad(out_empty, hidden_empty, torch.zeros_like(out_empty))[0]
    assert grad_empty.shape == (0, 4)


def test_triton_lm_head_dtype_and_prepared_contracts():
    from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp

    op = TritonLMHeadOp()
    hidden_fp32 = torch.zeros(2, 4, dtype=torch.float32)
    weight_fp32 = torch.zeros(5, 4, dtype=torch.float32)
    with pytest.raises(TypeError, match="requires BF16"):
        op.forward(hidden_fp32, weight_fp32)
    with pytest.raises(TypeError, match="requires BF16"):
        op.forward_fp32(hidden_fp32, weight_fp32)
    with pytest.raises(TypeError, match="requires BF16"):
        op.forward_fp32_prepared(hidden_fp32, weight_fp32.t())
    hidden_fp16 = torch.zeros(2, 4, dtype=torch.float16)
    weight_fp16 = torch.zeros(5, 4, dtype=torch.float16)
    with pytest.raises(TypeError, match="requires BF16"):
        op.forward(hidden_fp16, weight_fp16)
    with pytest.raises(TypeError, match="requires BF16"):
        op.forward_fp32(hidden_fp16, weight_fp16)
    with pytest.raises(TypeError, match="requires BF16"):
        op.forward_fp32_prepared(hidden_fp16, weight_fp16.t())

    hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
    weight_t = torch.zeros(4, 5, dtype=torch.bfloat16)
    noncontiguous = torch.zeros(5, 4, dtype=torch.bfloat16).t()
    assert not noncontiguous.is_contiguous()
    with pytest.raises(ValueError, match="must be contiguous"):
        op.forward_fp32_prepared(hidden, noncontiguous)
    with pytest.raises(ValueError, match="aligned hidden"):
        op.forward_fp32_prepared(hidden, torch.zeros(5, 6, dtype=torch.bfloat16))
    hidden_req = torch.zeros(2, 4, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        op.forward_fp32_prepared(hidden_req, weight_t)
    weight_req = weight_t.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        op.forward_fp32_prepared(hidden, weight_req)


# --------------------------------------------------------------------------- #
# GPU smoke (skipped without H20/SM90 extension)
# --------------------------------------------------------------------------- #


def _sm90_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE

        if not _EXT_AVAILABLE or _C is None:
            return False
        marker = getattr(_C, "det_gemm_sm90_compiled", None)
        return bool(
            callable(marker)
            and marker()
            and hasattr(_C, "lm_head_sm90_forward")
            and hasattr(_C, "det_gemm_fwd")
        )
    except Exception:
        return False


def _triton_cuda_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        from rl_engine.backends.shared.triton.gemm import det_gemm as triton_det_gemm

        return bool(getattr(triton_det_gemm, "_TRITON_AVAILABLE", False))
    except Exception:
        return False


cuda_smoke = pytest.mark.skipif(
    not _sm90_ready(),
    reason="GLM-5.4 projection GPU smoke requires H20/SM90 plus the SM90 extension",
)


@cuda_smoke
@pytest.mark.cuda_only
@pytest.mark.parametrize("projection_name", [p.name for p in glm.GLM54_PROJECTIONS])
@pytest.mark.parametrize("m", [1, 8, 129])
def test_glm54_det_gemm_cuda_smoke_matches_tree_gold(projection_name, m, monkeypatch):
    from rl_engine.backends.cuda.gemm.det_gemm import (
        det_gemm_backend_id,
        det_gemm_linear,
        det_gemm_linear_input_gradient,
    )

    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "sm90")
    assert det_gemm_backend_id() == glm.SM90_BACKEND_ID
    projection = glm.GLM54_PROJECTIONS_BY_NAME[projection_name]
    inputs = glm.make_glm54_inputs(projection, m, seed=123, device="cuda")
    contract = load_contract()
    forward = det_gemm_linear(inputs.x, inputs.weight)
    forward_path = glm.cuda_det_gemm_path_id(
        projection.k, projection.n, operation="forward", backend_id=glm.SM90_BACKEND_ID
    )
    forward_spec = glm.tree_gold_for_path(forward_path, operation="forward")
    b_forward = inputs.weight.t().contiguous()
    forward_gold = _chunked_gold(
        forward_spec.fn,
        inputs.x,
        b_forward,
        full_vocab=projection.name == "lm_head",
        chunk_rows=64,
    )
    forward_row = glm.compare_accuracy(
        forward,
        forward_gold,
        judgment=forward_spec.judgment,
        tolerance_dtype=forward_spec.tolerance_dtype,
        gold_name=forward_spec.gold_name,
        gold_arithmetic_role=forward_spec.arithmetic_role,
        contract=contract,
        backend_profile="cuda_bf16",
        arch_key="sm90",
    )
    assert forward_row["passed"], forward_row

    dx = det_gemm_linear_input_gradient(inputs.dy, inputs.weight)
    dx_path = glm.cuda_det_gemm_path_id(
        projection.n, projection.k, operation="dx", backend_id=glm.SM90_BACKEND_ID
    )
    dx_spec = glm.tree_gold_for_path(dx_path, operation="dx")
    dx_gold = _chunked_gold(
        dx_spec.fn,
        inputs.dy,
        inputs.weight.contiguous(),
        full_vocab=projection.name == "lm_head",
        chunk_rows=64,
    )
    dx_row = glm.compare_accuracy(
        dx,
        dx_gold,
        judgment=dx_spec.judgment,
        tolerance_dtype=dx_spec.tolerance_dtype,
        gold_name=dx_spec.gold_name,
        gold_arithmetic_role=dx_spec.arithmetic_role,
        contract=contract,
        backend_profile="cuda_bf16",
        arch_key="sm90",
    )
    assert dx_row["passed"], dx_row
    if projection.name == "lm_head":
        assert dx_path == glm.PATH_C_NAIVE_TREE
    else:
        assert dx_path == glm.PATH_C_SM90_TREE


@pytest.mark.cuda_only
@pytest.mark.skipif(not _triton_cuda_ready(), reason="Triton is unavailable")
@pytest.mark.parametrize("m", [1, 8])
def test_glm54_det_gemm_triton_smoke_matches_element_gold(m):
    from rl_engine.backends.shared.triton.gemm import det_gemm as triton_det_gemm

    contract = load_contract()
    for projection_name in ("q_a", "kv_a", "o_proj"):
        projection = glm.GLM54_PROJECTIONS_BY_NAME[projection_name]
        inputs = glm.make_glm54_inputs(projection, m, seed=123, device="cuda")
        output = triton_det_gemm._triton_tree_gemm(inputs.x, inputs.weight.t().contiguous())
        spec = glm.tree_gold_for_path(glm.PATH_T_TREE, operation="forward")
        gold = _chunked_gold(
            spec.fn,
            inputs.x,
            inputs.weight.t().contiguous(),
            full_vocab=False,
            chunk_rows=64,
        )
        row = glm.compare_accuracy(
            output,
            gold,
            judgment=spec.judgment,
            tolerance_dtype=spec.tolerance_dtype,
            gold_name=spec.gold_name,
            gold_arithmetic_role=spec.arithmetic_role,
            contract=contract,
            backend_profile="triton_cuda_bf16",
            arch_key="sm90",
        )
        assert row["passed"], (projection_name, row)
        dx = triton_det_gemm._triton_tree_gemm(inputs.dy, inputs.weight)
        dx_spec = glm.tree_gold_for_path(glm.PATH_T_TREE, operation="dx")
        dx_gold = _chunked_gold(
            dx_spec.fn,
            inputs.dy,
            inputs.weight,
            full_vocab=False,
            chunk_rows=64,
        )
        dx_row = glm.compare_accuracy(
            dx,
            dx_gold,
            judgment=dx_spec.judgment,
            tolerance_dtype=dx_spec.tolerance_dtype,
            gold_name=dx_spec.gold_name,
            gold_arithmetic_role=dx_spec.arithmetic_role,
            contract=contract,
            backend_profile="triton_cuda_bf16",
            arch_key="sm90",
        )
        assert dx_row["passed"], (projection_name, dx_row)


@cuda_smoke
@pytest.mark.cuda_only
@pytest.mark.parametrize("m", [1, 8])
def test_glm54_lm_head_ops_real_and_padded_smoke(m):
    from rl_engine.backends.cuda.embedding.lm_head import SM90LMHeadOp

    contract = load_contract()
    projection = glm.GLM54_PROJECTIONS_BY_NAME["lm_head"]
    real_inputs = glm.make_glm54_inputs(projection, m, seed=123, device="cuda")
    padded_inputs = glm.make_glm54_inputs(projection, m, seed=123, device="cuda", padded_vocab=True)
    op = SM90LMHeadOp()
    real_hidden = real_inputs.x.clone().requires_grad_(True)
    real_out = op.forward(real_hidden, real_inputs.weight)
    padded_hidden = padded_inputs.x.clone().requires_grad_(True)
    padded_out = op.forward(padded_hidden, padded_inputs.weight)
    assert bits_equal(padded_out[:, : glm.GLM54_VOCAB], real_out.detach())
    gold = NativeLMHeadOp().forward_fp32(real_inputs.x, real_inputs.weight)
    row = glm.compare_accuracy(
        real_out.detach(),
        gold,
        judgment="forward_accuracy",
        tolerance_dtype="bfloat16",
        gold_name="NativeLMHeadOp.forward_fp32",
        gold_arithmetic_role="fp32_fixed_k_reference_gold",
        contract=contract,
        backend_profile="cuda_bf16",
        arch_key="sm90",
    )
    assert row["passed"], row
    dx_spec = glm.tree_gold_for_path(glm.PATH_C_NAIVE_TREE, operation="dx")
    dx_real = torch.autograd.grad(real_out, real_hidden, real_inputs.dy)[0]
    dx_gold_real = dx_spec.fn(real_inputs.dy, real_inputs.weight.contiguous())
    dx_row = glm.compare_accuracy(
        dx_real,
        dx_gold_real,
        judgment=dx_spec.judgment,
        tolerance_dtype=dx_spec.tolerance_dtype,
        gold_name=dx_spec.gold_name,
        gold_arithmetic_role=dx_spec.arithmetic_role,
        contract=contract,
        backend_profile="cuda_bf16",
        arch_key="sm90",
    )
    assert dx_row["passed"], dx_row
    dx_padded = torch.autograd.grad(padded_out, padded_hidden, padded_inputs.dy)[0]
    dx_gold_padded = dx_spec.fn(padded_inputs.dy, padded_inputs.weight.contiguous())
    dx_padded_row = glm.compare_accuracy(
        dx_padded,
        dx_gold_padded,
        judgment=dx_spec.judgment,
        tolerance_dtype=dx_spec.tolerance_dtype,
        gold_name=dx_spec.gold_name,
        gold_arithmetic_role=dx_spec.arithmetic_role,
        contract=contract,
        backend_profile="cuda_bf16",
        arch_key="sm90",
    )
    assert dx_padded_row["passed"], dx_padded_row


@pytest.mark.cuda_only
@pytest.mark.skipif(not _triton_cuda_ready(), reason="Triton is unavailable")
@pytest.mark.parametrize("m", [1, 8])
def test_glm54_triton_lm_head_real_and_padded_smoke(m):
    from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp

    contract = load_contract()
    projection = glm.GLM54_PROJECTIONS_BY_NAME["lm_head"]
    real_inputs = glm.make_glm54_inputs(projection, m, seed=123, device="cuda")
    padded_inputs = glm.make_glm54_inputs(projection, m, seed=123, device="cuda", padded_vocab=True)
    op = TritonLMHeadOp()
    real_out = op.forward(real_inputs.x, real_inputs.weight)
    padded_out = op.forward(padded_inputs.x, padded_inputs.weight)
    assert bits_equal(padded_out[:, : glm.GLM54_VOCAB], real_out)
    spec = glm.tree_gold_for_path(glm.PATH_T_TREE, operation="forward")
    gold = _chunked_gold(
        spec.fn,
        real_inputs.x,
        real_inputs.weight.t().contiguous(),
        full_vocab=True,
        chunk_rows=64,
    )
    row = glm.compare_accuracy(
        real_out,
        gold,
        judgment=spec.judgment,
        tolerance_dtype=spec.tolerance_dtype,
        gold_name=spec.gold_name,
        gold_arithmetic_role=spec.arithmetic_role,
        contract=contract,
        backend_profile="triton_cuda_bf16",
        arch_key="sm90",
    )
    assert row["passed"], row
    fp32_real = op.forward_fp32(real_inputs.x, real_inputs.weight)
    prepared_real = op.forward_fp32_prepared(real_inputs.x, real_inputs.weight.t().contiguous())
    assert bits_equal(fp32_real, prepared_real)
    fp32_padded = op.forward_fp32(padded_inputs.x, padded_inputs.weight)
    assert bits_equal(fp32_padded[:, : glm.GLM54_VOCAB], fp32_real)
    native_gold = NativeLMHeadOp().forward_fp32(real_inputs.x, real_inputs.weight)
    fp32_row = glm.compare_accuracy(
        fp32_real,
        native_gold,
        judgment="forward_accuracy",
        tolerance_dtype="float32",
        gold_name="NativeLMHeadOp.forward_fp32",
        gold_arithmetic_role="fp32_fixed_k_reference_gold",
        contract=contract,
        backend_profile="triton_cuda_bf16",
        arch_key="sm90",
    )
    assert fp32_row["passed"], fp32_row
    bwd_spec = glm.tree_gold_for_path(glm.PATH_T_LMHEAD_BWD_FP32, operation="dx")
    for name, inputs in (("real", real_inputs), ("padded", padded_inputs)):
        hidden = inputs.x.clone().requires_grad_(True)
        logits = op.forward(hidden, inputs.weight)
        dx = torch.autograd.grad(logits, hidden, inputs.dy)[0]
        dx_gold = bwd_spec.fn(inputs.dy, inputs.weight.contiguous())
        dx_row = glm.compare_accuracy(
            dx,
            dx_gold,
            judgment=bwd_spec.judgment,
            tolerance_dtype=bwd_spec.tolerance_dtype,
            gold_name=bwd_spec.gold_name,
            gold_arithmetic_role=bwd_spec.arithmetic_role,
            contract=contract,
            backend_profile="triton_cuda_bf16",
            arch_key="sm90",
        )
        assert dx_row["passed"], (name, dx_row)
