# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Harness tests for GLM-5.4 projection qualification.

These tests load no real kernel.  A CPU/fake runtime exercises the library
harness in ``rl_engine.validation.operators.glm54_projection_qualification``:
the pure plan builder, JSON evidence schema, failure propagation, comparator
negative controls, M ladders, split variants, LM real/padded checks, and
``--quick`` marking, plus the thin CLI wrapper.
"""

from __future__ import annotations

import argparse
import json

import torch

from rl_engine.contracts.numerical import BackendProvenance, load_contract
from rl_engine.reference.embedding.lm_head import NativeLMHeadOp
from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp, ElementSplitTreeReferenceOp
from rl_engine.validation.operators import glm54_projection as glm
from rl_engine.validation.operators import glm54_projection_qualification as harness
from tools.validation.operators import check_glm54_projection_gemm as cli

_DET = DetGemmTreeReferenceOp()
_ELEM = ElementSplitTreeReferenceOp()
_NATIVE = NativeLMHeadOp()


def _rowwise(fn, rows):
    if rows.shape[0] == 0:
        return fn(rows)
    return torch.cat([fn(rows[index : index + 1]) for index in range(rows.shape[0])], dim=0)


def _tree_forward(rows, weight):
    return _rowwise(lambda row: _DET(row, weight.t().contiguous()), rows)


def _tree_dx(rows, weight):
    return _rowwise(lambda row: _DET(row, weight), rows)


def _element_forward(rows, weight):
    return _rowwise(lambda row: _ELEM(row, weight.t().contiguous()), rows)


def _element_dx(rows, weight):
    return _rowwise(lambda row: _ELEM(row, weight), rows)


def _cuda_lm_forward(hidden, weight):
    return _NATIVE.forward(hidden, weight)


def _cuda_lm_dx(dy, weight):
    return _rowwise(lambda row: _ELEM(row, weight), dy)


def _triton_lm_forward(hidden, weight):
    return _rowwise(lambda row: _ELEM(row, weight.t().contiguous()), hidden)


def _triton_lm_fp32(hidden, weight):
    return _NATIVE.forward_fp32(hidden, weight)


def _triton_lm_prepared(hidden, weight_t):
    return _NATIVE.forward_fp32(hidden, weight_t.t().contiguous())


def _triton_lm_dx(dy, weight):
    return _rowwise(lambda row: glm.fp32_reference(row, weight).to(torch.bfloat16), dy)


def _cuda_det_path(operation, k_red, n_out):
    path = glm.cuda_det_gemm_path_id(
        k_red,
        n_out,
        operation=operation,
        backend_id=glm.SM90_BACKEND_ID,
    )
    return {
        "path_id": path,
        "det_gemm_backend_id": glm.SM90_BACKEND_ID,
        "kernel_id": glm.SM90_BACKEND_ID,
        "actual_backend": "cuda",
    }


def _cuda_lm_path(entry_point, vocab, hidden):
    del vocab, hidden
    mapping = {
        "lm_head": glm.PATH_C_LMHEAD_BLOCK,
        "lm_head_dx": glm.PATH_C_NAIVE_TREE,
    }
    return {
        "path_id": mapping[entry_point],
        "det_gemm_backend_id": glm.SM90_BACKEND_ID,
        "kernel_id": "fake_cuda_lm_head",
        "actual_backend": "cuda",
    }


def _triton_det_path(operation, k_red, n_out):
    del operation, k_red, n_out
    return {
        "path_id": glm.PATH_T_TREE,
        "det_gemm_backend_id": None,
        "kernel_id": glm.TRITON_TREE_KERNEL_ID,
        "actual_backend": "triton",
    }


def _triton_lm_path(entry_point, vocab, hidden):
    return {
        "path_id": glm.lm_head_op_path_id("triton", entry_point, vocab=vocab, hidden=hidden),
        "det_gemm_backend_id": None,
        "kernel_id": "fake_triton_lm_head",
        "actual_backend": "triton",
    }


def _triton_variant(
    entry_point,
    operation,
    rows,
    weight,
    *,
    fused,
    fused_dot,
):
    del fused
    if fused_dot:
        raise RuntimeError("fused_dot=True is validated only on SM12x")
    if entry_point == "det_gemm" and operation == "forward":
        return _rowwise(lambda row: _ELEM(row, weight.t().contiguous()), rows)
    if entry_point == "det_gemm" and operation == "dx":
        return _rowwise(lambda row: _ELEM(row, weight), rows)
    if entry_point == "lm_head" and operation == "forward":
        return _rowwise(lambda row: _ELEM(row, weight.t().contiguous()), rows)
    raise ValueError(entry_point)


def _triton_fused_eligible(entry_point, operation, rows, weight, *, use_dot):
    del entry_point, operation, rows, weight
    return use_dot is False


def _triton_chunks(rows, weight, rows_per_chunk):
    chunks = [
        _element_forward(rows[start : start + rows_per_chunk].contiguous(), weight)
        for start in range(0, rows.shape[0], rows_per_chunk)
    ]
    return torch.cat(chunks, dim=0)


def _fake_runtimes():
    cuda = harness.Glm54Runtime(
        name="cuda",
        backend_profile="cuda_bf16",
        det_gemm_backend_id=glm.SM90_BACKEND_ID,
        kernel_id=glm.SM90_BACKEND_ID,
        forward=_tree_forward,
        input_gradient=_tree_dx,
        det_gemm_path=_cuda_det_path,
        lm_head_forward=_cuda_lm_forward,
        lm_head_input_gradient=_cuda_lm_dx,
        lm_head_path=_cuda_lm_path,
    )
    triton = harness.Glm54Runtime(
        name="triton",
        backend_profile="triton_cuda_bf16",
        det_gemm_backend_id=None,
        kernel_id=glm.TRITON_TREE_KERNEL_ID,
        forward=_element_forward,
        input_gradient=_element_dx,
        det_gemm_path=_triton_det_path,
        lm_head_forward=_triton_lm_forward,
        lm_head_forward_fp32=_triton_lm_fp32,
        lm_head_forward_fp32_prepared=_triton_lm_prepared,
        lm_head_input_gradient=_triton_lm_dx,
        lm_head_path=_triton_lm_path,
        triton_variant=_triton_variant,
        triton_fused_eligible=_triton_fused_eligible,
        triton_explicit_row_chunks=_triton_chunks,
    )
    return {"cuda": cuda, "triton": triton}


def _tiny_projections():
    tiny = glm.Glm54Projection(
        name="tiny",
        k=256,
        n=256,
        lora_target=False,
        frozen=False,
        notes="tiny synthetic projection",
    )
    tiny_lm = glm.Glm54Projection(
        name="lm_head",
        k=256,
        n=256,
        lora_target=False,
        frozen=True,
        notes="tiny synthetic LM projection",
        padded_vocab=True,
        padded_n=320,
    )
    return {"tiny": tiny, "lm_head": tiny_lm}


def _tiny_plan(*, quick: bool = False) -> harness.QualificationPlan:
    accuracy = [
        harness.AccuracyCase("cuda", "tiny", "det_gemm", "forward", 1, 123),
        harness.AccuracyCase("cuda", "tiny", "det_gemm", "dx", 1, 123),
        harness.AccuracyCase("triton", "tiny", "det_gemm", "forward", 1, 123),
        harness.AccuracyCase("triton", "tiny", "det_gemm", "dx", 1, 123),
    ]
    for candidate, entry, operation in (
        ("cuda", "det_gemm", "forward"),
        ("cuda", "det_gemm", "dx"),
        ("cuda", "lm_head", "forward"),
        ("cuda", "lm_head_dx", "dx"),
        ("triton", "det_gemm", "forward"),
        ("triton", "det_gemm", "dx"),
        ("triton", "lm_head", "forward"),
        ("triton", "lm_head_fp32", "forward"),
        ("triton", "lm_head_fp32_prepared", "forward"),
        ("triton", "lm_head_dx", "dx"),
    ):
        for padded in (False, True):
            accuracy.append(
                harness.AccuracyCase(candidate, "lm_head", entry, operation, 1, 123, padded)
            )
    invariance = []
    for candidate in ("cuda", "triton"):
        for operation in ("forward", "dx"):
            for check in ("row_in_batch", "chunk_reorder_pad", "restride", "between_runs"):
                invariance.append(
                    harness.InvarianceCase(candidate, "tiny", "det_gemm", operation, check, 8, 123)
                )
        invariance.append(
            harness.InvarianceCase(
                candidate,
                "special_synthetic",
                "det_gemm",
                "forward",
                "special_values",
                5,
                123,
                {"k": 64, "n": 64},
            )
        )
    for candidate, entry in (
        ("cuda", "det_gemm"),
        ("cuda", "lm_head"),
        ("triton", "det_gemm"),
        ("triton", "lm_head"),
        ("triton", "lm_head_fp32_prepared"),
    ):
        invariance.append(
            harness.InvarianceCase(
                candidate, "lm_head", entry, "forward", "lm_real_vs_padded", 1, 123
            )
        )
        invariance.append(
            harness.InvarianceCase(
                candidate, "lm_head", entry, "forward", "lm_padding_perturbation", 1, 123
            )
        )
    for padded in (False, True):
        invariance.append(
            harness.InvarianceCase(
                "triton",
                "lm_head",
                "lm_head_fp32_prepared",
                "forward",
                "lm_prepared_matches",
                1,
                123,
                {"padded_vocab": padded},
            )
        )
    tiling = []
    for candidate in ("cuda", "triton"):
        tiling.append(
            harness.TilingCase(
                "T4",
                candidate,
                "tiny",
                "forward",
                "det_gemm",
                1,
                {
                    "split_kind": "forward_output_columns",
                    "parts": (2, 4),
                    "padded_vocab": False,
                },
                seed=123,
            )
        )
        tiling.append(
            harness.TilingCase(
                "T4",
                candidate,
                "lm_head",
                "forward",
                "det_gemm",
                1,
                {
                    "split_kind": "forward_output_columns",
                    "parts": (2, 4),
                    "padded_vocab": True,
                },
                seed=123,
            )
        )
        tiling.append(
            harness.TilingCase(
                "T4",
                candidate,
                "lm_head",
                "dx",
                "det_gemm" if candidate == "cuda" else "lm_head_dx",
                1,
                {
                    "split_kind": "dx_hidden_columns",
                    "parts": (2, 4),
                    "padded_vocab": False,
                },
                seed=123,
            )
        )
    for candidate in ("cuda", "triton"):
        for tp in (2, 4):
            tiling.append(
                harness.TilingCase(
                    "T5",
                    candidate,
                    "tiny",
                    "forward",
                    "det_gemm",
                    1,
                    {"tp": tp, "split_kind": "forward_k"},
                    seed=123,
                )
            )
            tiling.append(
                harness.TilingCase(
                    "T5",
                    candidate,
                    "tiny",
                    "dx",
                    "det_gemm",
                    1,
                    {"tp": tp, "split_kind": "dx_n"},
                    seed=123,
                )
            )
    tiling.append(
        harness.TilingCase(
            "T5_negative",
            "cuda",
            "q_a",
            "forward",
            "det_gemm",
            1,
            {"path_id": glm.PATH_C_SM90_TREE, "shape": [1, 2048]},
            seed=123,
        )
    )
    tiling.append(
        harness.TilingCase(
            "T6",
            "cuda",
            "tiny",
            "forward",
            "det_gemm",
            1,
            {"check": "unaligned_weight_view"},
            seed=123,
        )
    )
    return harness.QualificationPlan(
        seed=123,
        quick=quick,
        accuracy=tuple(accuracy),
        invariance=tuple(invariance),
        tiling=tuple(tiling),
    )


# --------------------------------------------------------------------------- #
# Plan construction (pure)
# --------------------------------------------------------------------------- #


def test_plan_accuracy_matrix_matches_design():
    plan = harness.build_qualification_plan(quick=False)
    assert plan.quick is False and plan.seed == 123
    assert len(plan.accuracy) == 262
    assert len(plan.invariance) == 553
    assert len(plan.tiling) == 344
    accuracy = plan.accuracy
    p1_p5 = {"q_a", "q_b", "kv_a", "kv_b", "o_proj"}
    for candidate in ("cuda", "triton"):
        for projection in p1_p5:
            for operation in ("forward", "dx"):
                for m in glm.ACCURACY_M_P1_P5:
                    assert any(
                        case.candidate == candidate
                        and case.projection == projection
                        and case.entry_point == "det_gemm"
                        and case.operation == operation
                        and case.m == m
                        and case.seed == 123
                        and not case.padded_vocab
                        for case in accuracy
                    )
                for boundary_m in glm.BOUNDARY_M:
                    assert any(
                        case.candidate == candidate
                        and case.projection == projection
                        and case.operation == operation
                        and case.m == boundary_m
                        and case.seed == glm.BOUNDARY_SECOND_SEED
                        for case in accuracy
                    )
    boundary_cases = [case for case in accuracy if case.seed == glm.BOUNDARY_SECOND_SEED]
    assert len(boundary_cases) == 5 * 2 * 2 * len(glm.BOUNDARY_M)

    for padded in (False, True):
        for m in glm.ACCURACY_M_P6_CUDA_FWD:
            assert (
                harness.AccuracyCase("cuda", "lm_head", "det_gemm", "forward", m, 123, padded)
                in accuracy
            )
        for m in glm.ACCURACY_M_P6_CUDA_DX:
            assert (
                harness.AccuracyCase("cuda", "lm_head", "det_gemm", "dx", m, 123, padded)
                in accuracy
            )
        for operation in ("forward", "dx"):
            for m in glm.ACCURACY_M_P6_TRITON:
                assert (
                    harness.AccuracyCase("triton", "lm_head", "det_gemm", operation, m, 123, padded)
                    in accuracy
                )
        for entry, operation in (("lm_head", "forward"), ("lm_head_dx", "dx")):
            for m in glm.ACCURACY_M_LMHEAD_SM90:
                assert (
                    harness.AccuracyCase("cuda", "lm_head", entry, operation, m, 123, padded)
                    in accuracy
                )
        for m in glm.ACCURACY_M_TRITON_LMHEAD_BF16:
            assert (
                harness.AccuracyCase("triton", "lm_head", "lm_head", "forward", m, 123, padded)
                in accuracy
            )
        for entry in ("lm_head_fp32", "lm_head_fp32_prepared"):
            for m in glm.ACCURACY_M_TRITON_LMHEAD_FP32:
                assert (
                    harness.AccuracyCase("triton", "lm_head", entry, "forward", m, 123, padded)
                    in accuracy
                )
        for m in glm.ACCURACY_M_TRITON_LMHEAD_DX:
            assert (
                harness.AccuracyCase("triton", "lm_head", "lm_head_dx", "dx", m, 123, padded)
                in accuracy
            )
    assert any(case.entry_point == "lm_head" for case in accuracy)
    assert any(case.padded_vocab for case in accuracy)


def test_plan_invariance_matrices_match_design():
    plan = harness.build_qualification_plan(quick=False)
    invariance = plan.invariance
    p1_p5 = {"q_a", "q_b", "kv_a", "kv_b", "o_proj"}
    for candidate in ("cuda", "triton"):
        for projection in p1_p5:
            for operation in ("forward", "dx"):
                for m in glm.ROW_INVARIANCE_M_P1_P5:
                    assert (
                        harness.InvarianceCase(
                            candidate,
                            projection,
                            "det_gemm",
                            operation,
                            "row_in_batch",
                            m,
                            123,
                        )
                        in invariance
                    )
                for m in glm.CHUNK_REORDER_M_P1_P5:
                    assert (
                        harness.InvarianceCase(
                            candidate,
                            projection,
                            "det_gemm",
                            operation,
                            "chunk_reorder_pad",
                            m,
                            123,
                        )
                        in invariance
                    )
                for check in ("restride", "between_runs"):
                    assert (
                        harness.InvarianceCase(
                            candidate,
                            projection,
                            "det_gemm",
                            operation,
                            check,
                            glm.RESTRIDE_REPEAT_M[0],
                            123,
                        )
                        in invariance
                    )
    for m in glm.ROW_INVARIANCE_M_P6_CUDA_FWD:
        assert (
            harness.InvarianceCase("cuda", "lm_head", "det_gemm", "forward", "row_in_batch", m, 123)
            in invariance
        )
    for m in glm.ROW_INVARIANCE_M_P6_CUDA_DX:
        assert (
            harness.InvarianceCase("cuda", "lm_head", "det_gemm", "dx", "row_in_batch", m, 123)
            in invariance
        )
    for operation in ("forward", "dx"):
        for m in glm.ROW_INVARIANCE_M_TRITON:
            assert (
                harness.InvarianceCase(
                    "triton", "lm_head", "det_gemm", operation, "row_in_batch", m, 123
                )
                in invariance
            )
    for m in glm.ROW_INVARIANCE_M_LM_SM90:
        for entry, operation in (("lm_head", "forward"), ("lm_head_dx", "dx")):
            assert (
                harness.InvarianceCase("cuda", "lm_head", entry, operation, "row_in_batch", m, 123)
                in invariance
            )
    for entry, operation in (
        ("lm_head", "forward"),
        ("lm_head_fp32", "forward"),
        ("lm_head_fp32_prepared", "forward"),
        ("lm_head_dx", "dx"),
    ):
        for m in glm.ROW_INVARIANCE_M_TRITON:
            assert (
                harness.InvarianceCase(
                    "triton", "lm_head", entry, operation, "row_in_batch", m, 123
                )
                in invariance
            )
    for candidate in ("cuda", "triton"):
        for operation in ("forward", "dx"):
            special = [
                case
                for case in invariance
                if case.candidate == candidate
                and case.operation == operation
                and case.check == "special_values"
            ]
            assert len(special) == 1
            assert special[0].m == glm.SPECIAL_VALUES_M == 5
            assert special[0].params == {"k": 64, "n": 64}
    for check in ("lm_real_vs_padded", "lm_padding_perturbation"):
        for candidate, entry in (
            ("cuda", "det_gemm"),
            ("cuda", "lm_head"),
            ("triton", "det_gemm"),
            ("triton", "lm_head"),
            ("triton", "lm_head_fp32"),
            ("triton", "lm_head_fp32_prepared"),
        ):
            assert any(
                case.candidate == candidate and case.entry_point == entry and case.check == check
                for case in invariance
            )
    prepared = [case for case in invariance if case.check == "lm_prepared_matches"]
    assert {case.params["padded_vocab"] for case in prepared} == {False, True}
    for projection in ("q_a", "q_b", "kv_a", "kv_b", "o_proj", "lm_head"):
        assert any(
            case.candidate == "cuda"
            and case.projection == projection
            and case.m == 63
            and case.params.get("stage") == "T6"
            for case in invariance
        )


def test_plan_tiling_exclusions_and_split_variants():
    plan = harness.build_qualification_plan(quick=False)
    tiling = plan.tiling
    t5_applicable = [case for case in tiling if case.kind == "T5" and case.applicable]
    t5_excluded = [case for case in tiling if case.kind == "T5" and not case.applicable]
    for candidate in ("cuda", "triton"):
        for tp in (2, 4, 8):
            for projection in ("q_a", "q_b", "kv_a", "kv_b", "o_proj", "lm_head"):
                assert any(
                    case.candidate == candidate
                    and case.projection == projection
                    and case.operation == "forward"
                    and case.entry_point == "det_gemm"
                    and case.params.get("tp") == tp
                    for case in t5_applicable
                ), (candidate, projection, tp)
                if candidate == "cuda" and (
                    (projection == "kv_a" and tp in (4, 8)) or (projection == "lm_head" and tp == 8)
                ):
                    assert not any(
                        case.candidate == candidate
                        and case.projection == projection
                        and case.operation == "dx"
                        and case.params.get("tp") == tp
                        for case in t5_applicable
                    )
                    continue
                assert any(
                    case.candidate == candidate
                    and case.projection == projection
                    and case.operation == "dx"
                    and case.entry_point == "det_gemm"
                    and case.params.get("tp") == tp
                    for case in t5_applicable
                ), (candidate, projection, tp)
    kv_a_excluded = [
        case
        for case in t5_excluded
        if case.candidate == "cuda" and case.projection == "kv_a" and case.operation == "dx"
    ]
    assert {case.params["tp"] for case in kv_a_excluded} == {4, 8}
    assert all("path switch" in case.reason for case in kv_a_excluded)
    naive_excluded = [
        case
        for case in t5_excluded
        if case.candidate == "cuda" and case.projection == "lm_head" and case.operation == "dx"
    ]
    assert {case.params["tp"] for case in naive_excluded} == {8}
    assert {case.params["padded_vocab"] for case in naive_excluded} == {False, True}
    assert all("32768" in case.reason for case in naive_excluded)

    # T1 only on Triton BF16 tree, including LM head forward.
    assert all(case.candidate == "triton" for case in tiling if case.kind == "T1")
    assert any(
        case.kind == "T1"
        and case.projection == "lm_head"
        and case.entry_point == "lm_head"
        and case.operation == "forward"
        for case in tiling
    )
    assert any(
        case.kind == "T1" and case.projection == "q_a" and case.operation == "dx" for case in tiling
    )

    t2 = [case for case in tiling if case.kind == "T2"]
    assert [case.params["k"] for case in t2] == list(glm.T2_LEAF_K_SET)
    assert all(tuple(case.params["leaf_configs"]) == glm.T2_LEAF_CONFIGS for case in t2)
    assert all(
        tuple(case.params["shapes"]) == (glm.T2_REGULAR_M_N, glm.T2_RAGGED_M_N) for case in t2
    )

    t3 = {case.projection: case for case in tiling if case.kind == "T3"}
    assert t3["lm_head"].m == 2 and t3["lm_head"].params["rows_per_chunk"] == 1
    assert t3["o_proj"].m == 64
    assert t3["o_proj"].params["rows_per_chunk"] == glm.triton_rows_per_chunk(16384, 6144)
    assert t3["o_proj"].params["rows_per_chunk"] == 21

    t4 = [case for case in tiling if case.kind == "T4"]
    forward_t4 = [case for case in t4 if case.params["split_kind"] == "forward_output_columns"]
    dx_t4 = [case for case in t4 if case.params["split_kind"] == "dx_hidden_columns"]
    assert forward_t4 and dx_t4
    assert all(tuple(case.params["parts"]) == (2, 4) for case in t4)
    assert any(
        case.candidate == "cuda"
        and case.projection == "lm_head"
        and case.operation == "forward"
        and case.entry_point == "det_gemm"
        and case.params["padded_vocab"]
        for case in forward_t4
    )
    assert any(
        case.candidate == "cuda"
        and case.projection == "lm_head"
        and case.operation == "forward"
        and case.entry_point == "lm_head"
        for case in forward_t4
    )
    for entry in ("lm_head", "lm_head_fp32", "lm_head_fp32_prepared"):
        assert any(
            case.candidate == "triton"
            and case.projection == "lm_head"
            and case.entry_point == entry
            for case in forward_t4
        )
    assert any(
        case.candidate == "cuda"
        and case.projection == "lm_head"
        and case.operation == "dx"
        and case.entry_point == "det_gemm"
        for case in dx_t4
    )
    assert any(
        case.candidate == "triton"
        and case.projection == "lm_head"
        and case.operation == "dx"
        and case.entry_point == "lm_head_dx"
        for case in dx_t4
    )
    assert any(case.kind == "T5_negative" for case in tiling)
    assert {case.params["path_id"] for case in tiling if case.kind == "T5_negative"} == {
        glm.PATH_C_SM90_TREE,
        glm.PATH_C_NAIVE_TREE,
        glm.PATH_T_TREE,
    }
    t6 = [case for case in tiling if case.kind == "T6"]
    assert {case.projection for case in t6} == {
        "q_a",
        "q_b",
        "kv_a",
        "kv_b",
        "o_proj",
        "lm_head",
    }


def test_plan_quick_mode_subsets_and_marks_quick():
    plan = harness.build_qualification_plan(quick=True)
    assert plan.quick is True
    assert len(plan.accuracy) < len(harness.build_qualification_plan(quick=False).accuracy)
    assert len(plan.invariance) < len(harness.build_qualification_plan(quick=False).invariance)
    assert len(plan.tiling) < len(harness.build_qualification_plan(quick=False).tiling)
    assert all(case.seed == 123 for case in plan.accuracy)
    assert {case.m for case in plan.accuracy} <= {1, 8}
    assert any(case.padded_vocab for case in plan.accuracy)
    assert all(case.m <= 8 for case in plan.invariance if case.check != "special_values")
    assert any(case.check == "lm_real_vs_padded" for case in plan.invariance)
    tiling = plan.tiling
    t2_ks = [case.params["k"] for case in tiling if case.kind == "T2"]
    assert t2_ks == [512, 576, 6144]
    assert not any(case.kind == "T3" and case.projection == "lm_head" for case in tiling)
    assert any(case.kind == "T3" and case.projection == "o_proj" for case in tiling)
    assert all(case.params["tp"] == 2 for case in tiling if case.kind == "T5" and case.applicable)
    t6 = [case for case in tiling if case.kind == "T6"]
    assert [case.projection for case in t6] == ["q_a"]
    assert not any(case.params.get("stage") == "T6" for case in plan.invariance)


# --------------------------------------------------------------------------- #
# Execution with a CPU/fake runtime
# --------------------------------------------------------------------------- #


def _run_execution_functions():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    plan = _tiny_plan()
    contract = load_contract()
    failures: list[str] = []
    negative_controls: list[dict] = []
    not_applicable: list[dict] = []
    lmemory: dict[str, float | None] = {}
    device = torch.device("cpu")
    with glm.strict_fp32_context("cpu"):
        accuracy_rows, lm_head_rows = harness._execute_accuracy_cases(
            plan,
            runtimes,
            projections,
            contract=contract,
            device=device,
            arch_key=None,
            gold_chunk_rows=2,
            failures=failures,
            lmemory=lmemory,
        )
        invariance_rows = harness._execute_invariance_cases(
            plan,
            runtimes,
            projections,
            device=device,
            failures=failures,
            lmemory=lmemory,
        )
        tiling_rows = harness._execute_tiling_cases(
            plan,
            runtimes,
            projections,
            device=device,
            failures=failures,
            negative_controls=negative_controls,
            not_applicable=not_applicable,
            lmemory=lmemory,
        )
    return {
        "plan": plan,
        "projections": projections,
        "runtimes": runtimes,
        "accuracy": accuracy_rows,
        "lm_head": lm_head_rows,
        "invariance": invariance_rows,
        "tiling": tiling_rows,
        "negative_controls": negative_controls,
        "not_applicable": not_applicable,
        "failures": failures,
    }


def test_accuracy_execution_rows_have_schema_and_pass():
    result = _run_execution_functions()
    assert result["failures"] == []
    accuracy = result["accuracy"]
    assert len(accuracy) == 24
    assert result["lm_head"]
    required = {
        "projection",
        "candidate",
        "backend",
        "entry_point",
        "operation",
        "M",
        "m",
        "seed",
        "padded_vocab",
        "vocab_mode",
        "N",
        "max_abs",
        "mean_abs",
        "max_rel",
        "gold",
        "gold_arithmetic_role",
        "judgment",
        "comparison_lhs_role",
        "comparison_rhs_role",
        "tolerance_resolution",
        "thresholds",
        "fp32_diagnostic",
        "path",
        "kernel_id",
        "det_gemm_backend_id",
        "actual_backend",
        "backend_profile",
        "gold_chunk_rows",
        "passed",
    }
    for row in accuracy:
        assert required <= set(row)
        assert row["N"] > 0
        assert row["passed"] is True
        assert row["thresholds"]["atol"] in (0.05, 0.1, 1e-4)
        assert row["judgment"] in ("forward_accuracy", "gradient_accuracy")
        assert row["gold_arithmetic_role"]
        assert row["fp32_diagnostic"]["N"] == row["N"]
        if row["padded_vocab"]:
            assert row["vocab_mode"] == "padded"
        if row["entry_point"] == "lm_head_fp32_prepared":
            assert row["prepared_matches_unprepared"] is True
    lm_entries = {
        (row["candidate"], row["entry_point"], row["padded_vocab"]) for row in result["lm_head"]
    }
    assert ("cuda", "lm_head", True) in lm_entries
    assert ("cuda", "lm_head_dx", True) in lm_entries
    assert ("triton", "lm_head_fp32_prepared", True) in lm_entries
    assert all(row["projection"] == "lm_head" for row in result["lm_head"])
    # Padded zero-weight rows must produce zero padding columns.
    padded_forward_rows = [
        row for row in accuracy if row["padded_vocab"] and row["operation"] == "forward"
    ]
    assert padded_forward_rows
    assert all(row["padding_columns_zero"] is True for row in padded_forward_rows)


def test_accuracy_execution_propagates_failure():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    contract = load_contract()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(harness.AccuracyCase("cuda", "tiny", "det_gemm", "forward", 1, 123),),
        invariance=(),
        tiling=(),
    )
    broken = harness.Glm54Runtime(
        **{
            **runtimes["cuda"].__dict__,
            "forward": lambda x, weight: _tree_forward(x, weight) + 1.0,
        }
    )
    failures: list[str] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows, _ = harness._execute_accuracy_cases(
            plan,
            {"cuda": broken},
            projections,
            contract=contract,
            device=torch.device("cpu"),
            arch_key=None,
            gold_chunk_rows=2,
            failures=failures,
            lmemory=lmemory,
        )
    assert len(rows) == 1 and rows[0]["passed"] is False
    assert failures and "accuracy failed" in failures[0]


def test_padded_forward_wrong_shape_fails_closed():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    contract = load_contract()
    real_n = projections["lm_head"].n

    def truncate(fn):
        def wrapped(*args):
            return fn(*args)[:, :real_n]

        return wrapped

    broken_cuda = harness.Glm54Runtime(
        **{
            **runtimes["cuda"].__dict__,
            "forward": truncate(_tree_forward),
            "lm_head_forward": truncate(_cuda_lm_forward),
        }
    )
    broken_triton = harness.Glm54Runtime(
        **{
            **runtimes["triton"].__dict__,
            "lm_head_forward_fp32": truncate(_triton_lm_fp32),
            "lm_head_forward_fp32_prepared": truncate(_triton_lm_prepared),
        }
    )
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(
            harness.AccuracyCase("cuda", "lm_head", "det_gemm", "forward", 1, 123, True),
            harness.AccuracyCase("cuda", "lm_head", "lm_head", "forward", 1, 123, True),
            harness.AccuracyCase("triton", "lm_head", "lm_head_fp32", "forward", 1, 123, True),
            harness.AccuracyCase(
                "triton", "lm_head", "lm_head_fp32_prepared", "forward", 1, 123, True
            ),
        ),
        invariance=(),
        tiling=(),
    )
    failures: list[str] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows, _ = harness._execute_accuracy_cases(
            plan,
            {"cuda": broken_cuda, "triton": broken_triton},
            projections,
            contract=contract,
            device=torch.device("cpu"),
            arch_key=None,
            gold_chunk_rows=2,
            failures=failures,
            lmemory=lmemory,
        )
    assert len(rows) == 4
    for row in rows:
        assert row["passed"] is False
        assert row["candidate_output_shape_matches_weight_rows"] is False
        assert row["padding_columns_zero"] is False
        assert row["extra_checks_passed"] is False
        assert "output shape" in row["message"]
    assert len(failures) == 4
    assert all("accuracy failed" in failure for failure in failures)


def test_padded_forward_empty_padding_columns_is_not_zero():
    runtimes = _fake_runtimes()
    projection = glm.Glm54Projection(
        name="lm_head",
        k=256,
        n=256,
        lora_target=False,
        frozen=True,
        notes="padded width equal to real width",
        padded_vocab=True,
        padded_n=256,
    )
    projections = {"lm_head": projection}
    contract = load_contract()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(harness.AccuracyCase("cuda", "lm_head", "det_gemm", "forward", 1, 123, True),),
        invariance=(),
        tiling=(),
    )
    failures: list[str] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows, _ = harness._execute_accuracy_cases(
            plan,
            runtimes,
            projections,
            contract=contract,
            device=torch.device("cpu"),
            arch_key=None,
            gold_chunk_rows=2,
            failures=failures,
            lmemory=lmemory,
        )
    assert len(rows) == 1 and rows[0]["passed"] is False
    assert rows[0]["candidate_output_shape_matches_weight_rows"] is True
    assert rows[0]["padding_columns_zero"] is False
    assert failures


def test_invariance_execution_rows_have_schema_and_pass():
    result = _run_execution_functions()
    assert result["failures"] == []
    rows = result["invariance"]
    assert rows
    categories = {row["category"] for row in rows}
    assert {"A4", "A6"} <= categories
    required = {
        "variant",
        "category",
        "M",
        "m",
        "N",
        "mismatches",
        "mismatch_count",
        "mean_abs_diff",
        "max_abs_diff",
        "first_mismatch_row_col",
        "passed",
    }
    for row in rows:
        assert required <= set(row)
        assert row["N"] > 0
        assert row["passed"] is True
        assert row["mismatches"] == 0
        assert row["mismatch_count"] == 0
        assert row["mean_abs_diff"] == 0
        assert row["max_abs_diff"] == 0
        assert row["first_mismatch_row_col"] is None
    assert any(row["check"] == "special_values" for row in rows if "check" in row)
    assert any(row["variant"].startswith("A6-real-vs-padded") for row in rows)
    assert any(row["variant"].startswith("A6-padding-rows-perturbed") for row in rows)
    assert any(row["variant"].startswith("A6-prepared-matches") for row in rows)
    assert any(row["check"] == "chunk_reorder_pad" for row in rows if "check" in row)


def test_row_invariance_detects_batch_dependent_runtime():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(),
        invariance=(
            harness.InvarianceCase("cuda", "tiny", "det_gemm", "forward", "row_in_batch", 8, 123),
        ),
        tiling=(),
    )

    def batch_dependent(rows, weight):
        return _tree_forward(rows, weight) + rows.shape[0]

    broken = harness.Glm54Runtime(**{**runtimes["cuda"].__dict__, "forward": batch_dependent})
    failures: list[str] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows = harness._execute_invariance_cases(
            plan,
            {"cuda": broken},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            lmemory=lmemory,
        )
    assert len(rows) == 1
    assert rows[0]["passed"] is False
    assert rows[0]["mismatches"] == 1
    assert rows[0]["mismatch_count"] > 0
    assert rows[0]["first_mismatch_row_col"] is not None
    assert failures and "invariance failed" in failures[0]


def test_lm_padding_perturbation_detects_leaking_padding_rows():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(),
        invariance=(
            harness.InvarianceCase(
                "cuda",
                "lm_head",
                "lm_head",
                "forward",
                "lm_padding_perturbation",
                1,
                123,
            ),
        ),
        tiling=(),
    )

    def leaking_lm_forward(hidden, weight):
        real = _cuda_lm_forward(hidden, weight)
        if weight.shape[0] > weight.shape[1]:
            padding = weight[weight.shape[1] :].float().sum()
            real = real + padding
        return real

    broken = harness.Glm54Runtime(
        **{**runtimes["cuda"].__dict__, "lm_head_forward": leaking_lm_forward}
    )
    failures: list[str] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows = harness._execute_invariance_cases(
            plan,
            {"cuda": broken},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            lmemory=lmemory,
        )
    assert rows[0]["passed"] is False
    assert rows[0]["mismatch_count"] > 0
    assert failures and "LM invariance failed" in failures[0]


def test_lm_invariance_wrong_padded_output_shape_fails_closed():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    real_n = projections["lm_head"].n

    def truncated_lm_forward(hidden, weight):
        return _cuda_lm_forward(hidden, weight)[:, :real_n]

    broken = harness.Glm54Runtime(
        **{**runtimes["cuda"].__dict__, "lm_head_forward": truncated_lm_forward}
    )
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(),
        invariance=(
            harness.InvarianceCase(
                "cuda", "lm_head", "lm_head", "forward", "lm_real_vs_padded", 1, 123
            ),
            harness.InvarianceCase(
                "cuda", "lm_head", "lm_head", "forward", "lm_padding_perturbation", 1, 123
            ),
        ),
        tiling=(),
    )
    failures: list[str] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows = harness._execute_invariance_cases(
            plan,
            {"cuda": broken},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            lmemory=lmemory,
        )
    assert len(rows) == 2
    for row in rows:
        assert row["passed"] is False
        assert row["candidate_output_shape_matches_weight_rows"] is False
        assert "output shape" in row["shape_gate_error"]
    assert len(failures) == 2
    assert all("LM invariance failed" in failure for failure in failures)
    assert all("shape_gate_error" in failure for failure in failures)


def test_lm_real_vs_padded_wrong_shape_fails_closed_under_cublaslt(tmp_path, monkeypatch):
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    real_n = projections["lm_head"].n
    contract, device_probe, base_backend_record, extension_info, triton_info = (
        _valid_fake_preflight_inputs()
    )
    backend_record = {
        **base_backend_record,
        "backend_env": "cublaslt_nosplitk",
        "requested_backend_env": "cublaslt_nosplitk",
        "resolved_backend": "cublaslt_nosplitk",
        "det_gemm_backend_id": glm.CUBLASLT_BACKEND_ID,
    }

    def wrong_real_shape_lm_forward(hidden, weight):
        out = _cuda_lm_forward(hidden, weight)
        if weight.shape[0] == real_n:
            return out[:, : real_n // 2]
        return out

    def cublaslt_det_path(operation, k_red, n_out):
        return {
            "path_id": glm.cuda_det_gemm_path_id(
                k_red, n_out, operation=operation, backend_id=glm.CUBLASLT_BACKEND_ID
            ),
            "det_gemm_backend_id": glm.CUBLASLT_BACKEND_ID,
            "kernel_id": "torch.mm:cublaslt_nosplitk",
            "actual_backend": "cuda",
        }

    def cublaslt_lm_path(entry_point, vocab, hidden):
        del vocab, hidden
        mapping = {
            "lm_head": glm.PATH_C_LMHEAD_BLOCK,
            "lm_head_dx": glm.PATH_C_NAIVE_TREE,
        }
        return {
            "path_id": mapping[entry_point],
            "det_gemm_backend_id": glm.CUBLASLT_BACKEND_ID,
            "kernel_id": "fake_cublaslt_lm_head",
            "actual_backend": "cuda",
        }

    cublaslt_runtime = harness.Glm54Runtime(
        **{
            **runtimes["cuda"].__dict__,
            "det_gemm_backend_id": glm.CUBLASLT_BACKEND_ID,
            "kernel_id": glm.CUBLASLT_BACKEND_ID,
            "det_gemm_path": cublaslt_det_path,
            "lm_head_forward": wrong_real_shape_lm_forward,
            "lm_head_path": cublaslt_lm_path,
        }
    )
    cuda_prov = BackendProvenance(
        backend_profile="cuda_bf16",
        requested_backend="cuda",
        actual_backend="cuda",
        execution_dtype="bfloat16",
        accumulation_dtype="float32",
        output_dtype="bfloat16",
        reference_dtype="float32",
        candidate_tf32_enabled=False,
        reference_tf32_enabled=False,
    )
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(),
        invariance=(
            harness.InvarianceCase(
                "cuda", "lm_head", "lm_head", "forward", "lm_real_vs_padded", 1, 123
            ),
        ),
        tiling=(),
    )
    monkeypatch.setattr(harness, "collect_device_probe", lambda device: device_probe)
    monkeypatch.setattr(harness, "collect_extension_info", lambda: extension_info)
    monkeypatch.setattr(harness, "collect_triton_info", lambda: triton_info)
    monkeypatch.setattr(harness.glm, "det_gemm_backend_record", lambda: dict(backend_record))
    monkeypatch.setattr(harness.glm, "GLM54_PROJECTIONS_BY_NAME", projections)
    monkeypatch.setattr(
        harness, "_make_cuda_runtime", lambda record, loaded: (cublaslt_runtime, cuda_prov)
    )
    monkeypatch.setattr(harness, "_execution_device", lambda probe: torch.device("cpu"))
    monkeypatch.setattr(harness, "build_qualification_plan", lambda seed=123, quick=False: plan)
    args = cli.parse_args(
        [
            "--device",
            "cuda",
            "--candidate",
            "cuda",
            "--output",
            str(tmp_path / "cublaslt_failed.json"),
        ]
    )
    environ = {
        "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk",
        "CUBLAS_WORKSPACE_CONFIG": ":16:8",
        "CUBLASLT_WORKSPACE_SIZE": "1",
    }
    report, exit_code = harness.run_qualification(args, environ=environ)
    assert exit_code == 1
    assert report["overall_passed"] is False
    assert report["failures"]
    assert all("LM invariance failed" in failure for failure in report["failures"])
    assert any("shape_gate_error" in failure for failure in report["failures"])
    assert len(report["invariance"]) == 1
    row = report["invariance"][0]
    assert row["passed"] is False
    assert row["enforced"] is False
    assert row["candidate_output_shape_matches_weight_rows"] is False
    assert row["real_output_shape"] == [1, real_n // 2]
    assert row["padded_output_shape"] == [1, projections["lm_head"].padded_n]
    assert "real output shape" in row["shape_gate_error"]
    assert "limitation" not in row


def test_tiling_execution_t4_t5_t6_and_negative_controls_pass():
    result = _run_execution_functions()
    assert result["failures"] == []
    tiling_rows = result["tiling"]
    kinds = {row["category"] for row in tiling_rows}
    assert {"T4", "T5", "T6"} <= kinds
    for row in tiling_rows:
        assert row["N"] > 0 and row["passed"] is True
        assert row["mismatches"] == 0 and row["mismatch_count"] == 0
        assert row["mean_abs_diff"] == 0 and row["max_abs_diff"] == 0
    t4_forward = [
        row for row in tiling_rows if row["category"] == "T4" and row["operation"] == "forward"
    ]
    assert t4_forward
    assert all(all(check["matched"] for check in row["shard_path_checks"]) for row in t4_forward)
    t4_dx = [row for row in tiling_rows if row["category"] == "T4" and row["operation"] == "dx"]
    assert t4_dx and all(
        all(check["matched"] for check in row["shard_path_checks"]) for row in t4_dx
    )
    t5_rows = [row for row in tiling_rows if row["category"] == "T5"]
    assert t5_rows
    assert all(all(check["matched"] for check in row["partial_path_checks"]) for row in t5_rows)
    assert all(row["merge_order"] == "balanced_tree" for row in t5_rows)
    t6 = [row for row in tiling_rows if row["category"] == "T6"]
    assert len(t6) == 1
    assert t6[0]["unaligned_data_ptr_mod16"] != 0
    assert t6[0]["unaligned_is_contiguous"] is True
    negative = result["negative_controls"]
    assert len(negative) == 1
    assert negative[0]["name"] == "T5-left-fold-negative-C-SM90-TREE"
    assert negative[0]["passed"] is True
    assert negative[0]["observed_mismatch"] is True
    assert negative[0]["comparator_flagged_mismatch"] is True
    assert negative[0]["mismatch_count"] > 0


def test_tiling_split_failure_and_path_switch_are_reported():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(),
        invariance=(),
        tiling=(
            harness.TilingCase(
                "T5",
                "cuda",
                "tiny",
                "forward",
                "det_gemm",
                1,
                {"tp": 2, "split_kind": "forward_k"},
                seed=123,
            ),
            harness.TilingCase(
                "T5",
                "cuda",
                "tiny",
                "dx",
                "det_gemm",
                1,
                {"tp": 2, "split_kind": "dx_n"},
                seed=123,
            ),
        ),
    )

    def split_broken(rows, weight):
        return _tree_forward(rows, weight) + 0.25

    def split_broken_dx(rows, weight):
        return _tree_dx(rows, weight) + 0.25

    def switching_path(operation, k_red, n_out):
        if operation == "forward" and k_red < 256:
            path = glm.PATH_C_NAIVE_TREE
        else:
            path = glm.cuda_det_gemm_path_id(
                k_red,
                n_out,
                operation=operation,
                backend_id=glm.SM90_BACKEND_ID,
            )
        return {
            "path_id": path,
            "det_gemm_backend_id": glm.SM90_BACKEND_ID,
            "kernel_id": "fake",
            "actual_backend": "cuda",
        }

    broken = harness.Glm54Runtime(
        **{
            **runtimes["cuda"].__dict__,
            "forward": split_broken,
            "input_gradient": split_broken_dx,
            "det_gemm_path": switching_path,
        }
    )
    failures: list[str] = []
    negative: list[dict] = []
    not_applicable: list[dict] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows = harness._execute_tiling_cases(
            plan,
            {"cuda": broken},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            negative_controls=negative,
            not_applicable=not_applicable,
            lmemory=lmemory,
        )
    assert len(rows) == 2
    assert all(row["passed"] is False for row in rows)
    forward_row = [row for row in rows if row["operation"] == "forward"][0]
    assert forward_row["path_switch"] is True
    assert forward_row["skipped_raw_bit_compare"] is True
    assert forward_row["mismatch_count"] == 0
    assert forward_row["mismatches"] >= 1
    assert any(not check["matched"] for check in forward_row["partial_path_checks"])
    dx_row = [row for row in rows if row["operation"] == "dx"][0]
    assert dx_row["passed"] is False
    assert dx_row.get("path_switch", False) is False
    assert dx_row["mismatch_count"] > 0
    assert any("path switch" in failure for failure in failures)
    assert any("T5 dX N split failed" in failure for failure in failures)
    assert not any("T5 forward K split failed" in failure for failure in failures)


def test_path_switch_with_equal_outputs_never_passes_raw_bit_rows():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(),
        invariance=(),
        tiling=(
            harness.TilingCase(
                "T4",
                "cuda",
                "tiny",
                "forward",
                "det_gemm",
                1,
                {
                    "split_kind": "forward_output_columns",
                    "parts": (2,),
                    "padded_vocab": False,
                },
                seed=123,
            ),
            harness.TilingCase(
                "T5",
                "cuda",
                "tiny",
                "forward",
                "det_gemm",
                1,
                {"tp": 2, "split_kind": "forward_k"},
                seed=123,
            ),
        ),
    )

    def switching_path(operation, k_red, n_out):
        if operation == "forward" and (k_red < 256 or n_out < 256):
            path = glm.PATH_C_NAIVE_TREE
        else:
            path = glm.cuda_det_gemm_path_id(
                k_red,
                n_out,
                operation=operation,
                backend_id=glm.SM90_BACKEND_ID,
            )
        return {
            "path_id": path,
            "det_gemm_backend_id": glm.SM90_BACKEND_ID,
            "kernel_id": "fake",
            "actual_backend": "cuda",
        }

    # Outputs are identical across paths; raw-bit comparison is still forbidden.
    switching = harness.Glm54Runtime(
        **{**runtimes["cuda"].__dict__, "det_gemm_path": switching_path}
    )
    failures: list[str] = []
    negative: list[dict] = []
    not_applicable: list[dict] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows = harness._execute_tiling_cases(
            plan,
            {"cuda": switching},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            negative_controls=negative,
            not_applicable=not_applicable,
            lmemory=lmemory,
        )
    assert len(rows) == 2
    for row in rows:
        assert row["passed"] is False
        assert row["path_switch"] is True
        assert row["skipped_raw_bit_compare"] is True
        assert row["mismatch_count"] == 0
        assert row["mismatches"] >= 1
        assert row["N"] > 0
    assert any("path switch" in failure for failure in failures)
    assert not any("T4 forward column split failed" in failure for failure in failures)
    assert not any("T5 forward K split failed" in failure for failure in failures)


def test_t5_negative_control_mode_is_cuda_specific_and_lists_exclusions():
    runtimes = _fake_runtimes()
    rows = harness.static_not_applicable(runtimes, quick=False)
    hints = {row.get("path_hint") for row in rows}
    assert {
        glm.PATH_C_LMHEAD_BLOCK,
        glm.PATH_T_LMHEAD_FP32,
        glm.PATH_T_LMHEAD_BWD_FP32,
    } <= hints
    assert all(row["reason"] == harness.REASON_NON_TREE_SPLIT for row in rows)
    assert any(row.get("path_hint") == glm.PATH_C_CUBLASLT for row in rows) is False
    cublas_runtime = harness.Glm54Runtime(
        **{
            **runtimes["cuda"].__dict__,
            "det_gemm_backend_id": glm.CUBLASLT_BACKEND_ID,
        }
    )
    cublas_rows = harness.static_not_applicable(
        {"cuda": cublas_runtime, "triton": runtimes["triton"]}, quick=False
    )
    assert any(row.get("path_hint") == glm.PATH_C_CUBLASLT for row in cublas_rows)


def test_path_assertions_match_design_for_fake_runtimes():
    runtimes = _fake_runtimes()
    failures: list[str] = []
    rows = harness.run_path_assertions(
        runtimes,
        glm.GLM54_PROJECTIONS,
        sm90_compiled=True,
        failures=failures,
    )
    assert failures == []
    assert rows
    assert all(row["matched"] for row in rows)
    p6_dx = [
        row
        for row in rows
        if row["kind"] == "det_gemm"
        and row["candidate"] == "cuda"
        and row["projection"] == "lm_head"
        and row["operation"] == "dx"
        and not row["padded_vocab"]
    ]
    assert len(p6_dx) == 1
    assert p6_dx[0]["actual_path"] == glm.PATH_C_NAIVE_TREE
    assert "naive scalar element-midpoint fallback" in p6_dx[0]["notes"]
    padded_p6_dx = [
        row
        for row in rows
        if row["kind"] == "det_gemm"
        and row["candidate"] == "cuda"
        and row["projection"] == "lm_head"
        and row["operation"] == "dx"
        and row["padded_vocab"]
    ]
    assert padded_p6_dx[0]["n_out"] == glm.GLM54_HIDDEN
    assert padded_p6_dx[0]["k_red"] == glm.GLM54_PADDED_VOCAB


def test_t1_execution_records_entry_note_and_requires_fused_scalar():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(),
        invariance=(),
        tiling=(
            harness.TilingCase(
                "T1",
                "triton",
                "tiny",
                "forward",
                "det_gemm",
                4,
                {
                    "variants": ("fused_auto", "fused_scalar"),
                    "negative": "fused_dot",
                    "entry_note": "TritonDetGemmOp/_triton_tree_gemm",
                },
                seed=123,
            ),
            harness.TilingCase(
                "T1",
                "triton",
                "lm_head",
                "forward",
                "lm_head",
                4,
                {
                    "variants": ("fused_auto", "fused_scalar"),
                    "negative": "fused_dot",
                    "entry_note": "TritonLMHeadOp.forward BF16 uses _triton_tree_gemm",
                },
                seed=123,
            ),
        ),
    )
    failures: list[str] = []
    negative: list[dict] = []
    not_applicable: list[dict] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        rows = harness._execute_tiling_cases(
            plan,
            {"triton": runtimes["triton"]},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            negative_controls=negative,
            not_applicable=not_applicable,
            lmemory=lmemory,
        )
    assert failures == []
    assert len(rows) == 4
    scalar_rows = [row for row in rows if row["variant_label"] == "fused_scalar"]
    auto_rows = [row for row in rows if row["variant_label"] == "fused_auto"]
    assert all(row["passed"] is True for row in scalar_rows)
    assert all(row["fused_eligible"] is True for row in scalar_rows)
    assert all(row["effective_schedule"] == "fused_scalar" for row in scalar_rows)
    assert all(row["fused_eligible"] is False for row in auto_rows)
    assert all(row["auto_falls_back_to_legacy"] is True for row in auto_rows)
    for row in rows:
        assert row["entry_note"]
        if row["entry_point"] == "lm_head":
            assert row["direct_tree_gemm_entry"] is True
            assert "triton_tree_gemm" in row["entry_note"]
    assert len(negative) == 2
    assert all(row["passed"] for row in negative)
    assert {row["name"] for row in negative} == {
        "T1-fused-dot-rejected-tiny-det_gemm-forward-M4",
        "T1-fused-dot-rejected-lm_head-lm_head-forward-M4",
    }

    disabled = harness.Glm54Runtime(
        **{
            **runtimes["triton"].__dict__,
            "triton_fused_eligible": lambda *args, **kwargs: False,
        }
    )
    failures = []
    negative = []
    with glm.strict_fp32_context("cpu"):
        rows = harness._execute_tiling_cases(
            plan,
            {"triton": disabled},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            negative_controls=negative,
            not_applicable=not_applicable,
            lmemory=lmemory,
        )
    scalar_rows = [row for row in rows if row["variant_label"] == "fused_scalar"]
    assert all(row["passed"] is False for row in scalar_rows)
    assert any("T1 fused_scalar not eligible" in failure for failure in failures)


def test_t3_execution_and_m_chunked_gold_metadata():
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(harness.AccuracyCase("triton", "lm_head", "det_gemm", "forward", 4, 123),),
        invariance=(),
        tiling=(
            harness.TilingCase(
                "T3",
                "triton",
                "tiny",
                "forward",
                "det_gemm",
                4,
                {"rows_per_chunk": 2, "workspace_triggered": False},
                seed=123,
            ),
        ),
    )
    contract = load_contract()
    failures: list[str] = []
    negative: list[dict] = []
    not_applicable: list[dict] = []
    lmemory: dict[str, float | None] = {}
    with glm.strict_fp32_context("cpu"):
        accuracy_rows, lm_rows = harness._execute_accuracy_cases(
            plan,
            {"triton": runtimes["triton"]},
            projections,
            contract=contract,
            device=torch.device("cpu"),
            arch_key=None,
            gold_chunk_rows=2,
            failures=failures,
            lmemory=lmemory,
        )
        rows = harness._execute_tiling_cases(
            plan,
            {"triton": runtimes["triton"]},
            projections,
            device=torch.device("cpu"),
            failures=failures,
            negative_controls=negative,
            not_applicable=not_applicable,
            lmemory=lmemory,
        )
    assert failures == []
    assert accuracy_rows[0]["passed"] is True
    assert accuracy_rows[0]["gold_chunk_rows"] == 2
    assert accuracy_rows[0]["gold_chunk_calls"] == 2
    assert lm_rows and lm_rows[0]["gold_chunk_calls"] == 2
    assert len(rows) == 1 and rows[0]["passed"] is True
    assert rows[0]["category"] == "T3"


# --------------------------------------------------------------------------- #
# Preflight, environment and full report assembly
# --------------------------------------------------------------------------- #


def _fake_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        device="cuda",
        candidate="both",
        output=None,
        seed=123,
        quick=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _valid_fake_preflight_inputs():
    contract = load_contract()
    device_probe = harness.DeviceProbe("cuda", False, True, (9, 0), "fake H20", 1)
    backend_record = {
        "backend_env": "sm90",
        "requested_backend_env": "sm90",
        "resolved_backend": "sm90",
        "det_gemm_backend_id": glm.SM90_BACKEND_ID,
        "fallback_reason": None,
        "error": None,
    }
    extension_info = {
        "extension_available": True,
        "symbols": [
            "det_gemm_fwd",
            "det_gemm_fwd_rhs_transposed",
            "det_gemm_db_transposed",
            "det_gemm_sm90_compiled",
            "lm_head_sm90_forward",
            "lm_head_sm90_forward_fp32",
        ],
        "det_gemm_sm90_compiled": True,
        "error": None,
    }
    triton_info = {"available": True, "version": "fake", "error": None}
    return contract, device_probe, backend_record, extension_info, triton_info


def test_validate_preflight_passes_for_valid_sm90_inputs_and_records_tolerances():
    contract, device_probe, backend_record, extension_info, triton_info = (
        _valid_fake_preflight_inputs()
    )
    result = harness.validate_preflight(
        args=_fake_args(),
        environ={"RL_KERNEL_DET_GEMM_BACKEND": "sm90"},
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert result["ok"] is True
    assert result["failures"] == []
    assert result["cublaslt_mode"] is False
    assert result["pending"]
    pending_items = {row["item"] for row in result["pending"]}
    assert any("ROCm" in item for item in pending_items)
    assert any("C-CUBLASLT" in item for item in pending_items)
    assert any("R5" in item for item in pending_items)
    assert any("R11" in item for item in pending_items)
    assert any("R1/R3" in item or "R2" in item for item in pending_items)
    resolutions = result["tolerance_resolutions"]
    assert resolutions["cuda_bf16:forward_accuracy:reduction:bfloat16"]["atol"] == 0.05
    assert resolutions["cuda_bf16:gradient_accuracy:reduction:bfloat16"]["atol"] == 0.1
    assert resolutions["cuda_bf16:forward_accuracy:reduction:float32"]["atol"] == 1e-4
    assert resolutions["cuda_bf16:forward_invariance:reduction:bfloat16"]["mode"] == "bitwise"


def test_validate_preflight_fails_closed_on_bad_inputs():
    contract, device_probe, backend_record, extension_info, triton_info = (
        _valid_fake_preflight_inputs()
    )
    result = harness.validate_preflight(
        args=_fake_args(device="cpu"),
        environ={},
        device_probe=harness.DeviceProbe("cpu", False, False, None, None, 0),
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert not result["ok"]
    assert any("requires CUDA" in failure for failure in result["failures"])

    result = harness.validate_preflight(
        args=_fake_args(),
        environ={},
        device_probe=harness.DeviceProbe("cuda", False, True, (8, 0), "A100", 1),
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert any("Hopper SM90" in failure for failure in result["failures"])

    bad_backend = {**backend_record, "error": "RuntimeError: invalid env"}
    result = harness.validate_preflight(
        args=_fake_args(),
        environ={},
        device_probe=device_probe,
        backend_record=bad_backend,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert any("backend selection failed" in failure for failure in result["failures"])

    result = harness.validate_preflight(
        args=_fake_args(),
        environ={},
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info={**extension_info, "extension_available": False, "symbols": []},
        triton_info=triton_info,
        contract=contract,
    )
    assert any("compiled extension is unavailable" in failure for failure in result["failures"])

    result = harness.validate_preflight(
        args=_fake_args(),
        environ={},
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info={**extension_info, "det_gemm_sm90_compiled": False},
        triton_info=triton_info,
        contract=contract,
    )
    assert any("KERNEL_ALIGN_DET_GEMM_SM90" in failure for failure in result["failures"])

    result = harness.validate_preflight(
        args=_fake_args(),
        environ={},
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info={"available": False, "version": None},
        contract=contract,
    )
    assert any("Triton is unavailable" in failure for failure in result["failures"])

    cublas_backend = {
        **backend_record,
        "det_gemm_backend_id": glm.CUBLASLT_BACKEND_ID,
        "resolved_backend": "cublaslt_nosplitk",
        "requested_backend_env": "cublaslt_nosplitk",
    }
    result = harness.validate_preflight(
        args=_fake_args(candidate="cuda"),
        environ={},
        device_probe=device_probe,
        backend_record=cublas_backend,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert any("CUBLAS_WORKSPACE_CONFIG" in failure for failure in result["failures"])
    result = harness.validate_preflight(
        args=_fake_args(candidate="cuda"),
        environ={
            "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk",
            "CUBLAS_WORKSPACE_CONFIG": ":16:8",
            "CUBLASLT_WORKSPACE_SIZE": "1",
        },
        device_probe=device_probe,
        backend_record=cublas_backend,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert result["ok"] is True and result["cublaslt_mode"] is True
    result = harness.validate_preflight(
        args=_fake_args(candidate="both"),
        environ={
            "RL_KERNEL_DET_GEMM_BACKEND": "cublaslt_nosplitk",
            "CUBLAS_WORKSPACE_CONFIG": ":16:8",
            "CUBLASLT_WORKSPACE_SIZE": "1",
        },
        device_probe=device_probe,
        backend_record=cublas_backend,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert not result["ok"]
    assert any("must run with --candidate cuda" in failure for failure in result["failures"])


def test_collect_environment_contains_required_evidence_fields():
    contract, device_probe, backend_record, extension_info, triton_info = (
        _valid_fake_preflight_inputs()
    )
    environment = harness.collect_environment(
        args=_fake_args(),
        environ={
            "RL_KERNEL_DET_GEMM_BACKEND": "sm90",
            "KERNEL_ALIGN_DET_GEMM_SM90": "1",
            "RL_KERNEL_MODE": "strict",
        },
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    required = {
        "gpu_name",
        "gpu_count",
        "compute_capability",
        "driver_version",
        "nvcc_version",
        "cuda_runtime",
        "torch_version",
        "triton_version",
        "python_version",
        "extension_available",
        "det_gemm_sm90_compiled",
        "det_gemm_backend_id",
        "det_gemm_route",
        "extension_build_flags",
        "cublas_workspace_config",
        "cublaslt_workspace_size",
        "rl_kernel_mode",
        "allow_tf32_candidate",
        "allow_tf32_reference",
        "float32_matmul_precision",
        "seed",
        "tolerance_contract_version",
    }
    assert required <= set(environment)
    assert environment["extension_build_flags"]["KERNEL_ALIGN_DET_GEMM_SM90"] == "1"
    assert environment["det_gemm_backend_id"] == glm.SM90_BACKEND_ID
    assert environment["allow_tf32_reference"] is False
    assert environment["git_commit"]
    assert environment["extension_build_commit"] is None
    with_build_commit = harness.collect_environment(
        args=_fake_args(),
        environ={
            "RL_KERNEL_DET_GEMM_BACKEND": "sm90",
            "RL_KERNEL_BUILD_COMMIT": "abc123",
        },
        device_probe=device_probe,
        backend_record=backend_record,
        extension_info=extension_info,
        triton_info=triton_info,
        contract=contract,
    )
    assert with_build_commit["extension_build_commit"] == "abc123"


def test_run_qualification_fake_cpu_report_schema_and_quick(tmp_path, monkeypatch):
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    contract, device_probe, backend_record, extension_info, triton_info = (
        _valid_fake_preflight_inputs()
    )
    cuda_prov = BackendProvenance(
        backend_profile="cuda_bf16",
        requested_backend="cuda",
        actual_backend="cuda",
        execution_dtype="bfloat16",
        accumulation_dtype="float32",
        output_dtype="bfloat16",
        reference_dtype="float32",
        candidate_tf32_enabled=False,
        reference_tf32_enabled=False,
    )
    triton_prov = BackendProvenance(
        backend_profile="triton_cuda_bf16",
        requested_backend="triton",
        actual_backend="triton",
        execution_dtype="bfloat16",
        accumulation_dtype="float32",
        output_dtype="bfloat16",
        reference_dtype="float32",
        candidate_tf32_enabled=False,
        reference_tf32_enabled=False,
    )
    monkeypatch.setattr(harness, "collect_device_probe", lambda device: device_probe)
    monkeypatch.setattr(harness, "collect_extension_info", lambda: extension_info)
    monkeypatch.setattr(harness, "collect_triton_info", lambda: triton_info)
    monkeypatch.setattr(harness.glm, "det_gemm_backend_record", lambda: dict(backend_record))
    monkeypatch.setattr(harness.glm, "GLM54_PROJECTIONS_BY_NAME", projections)
    monkeypatch.setattr(
        harness,
        "_make_cuda_runtime",
        lambda record, loaded: (runtimes["cuda"], cuda_prov),
    )
    monkeypatch.setattr(
        harness,
        "_make_triton_runtime",
        lambda loaded: (runtimes["triton"], triton_prov),
    )
    monkeypatch.setattr(harness, "_execution_device", lambda probe: torch.device("cpu"))
    monkeypatch.setattr(
        harness, "build_qualification_plan", lambda seed=123, quick=False: _tiny_plan(quick=quick)
    )
    args = cli.parse_args(
        [
            "--device",
            "cuda",
            "--candidate",
            "both",
            "--output",
            str(tmp_path / "report.json"),
        ]
    )
    report, exit_code = harness.run_qualification(
        args, environ={"RL_KERNEL_DET_GEMM_BACKEND": "sm90"}
    )
    assert exit_code == 0
    assert report["overall_passed"] is True
    assert report["failures"] == []
    assert report["quick"] is False
    output_path = tmp_path / "report.json"
    assert output_path.exists()
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == harness.SCHEMA_VERSION
    assert loaded["work_item"] == "rfc1388-13"
    assert loaded["dimension_source"] == glm.GLM54_DIMENSION_SOURCE
    assert loaded["det_gemm_backend_id"] == glm.SM90_BACKEND_ID
    assert loaded["overall_passed"] is True
    for key in (
        "environment",
        "accuracy",
        "invariance",
        "lm_head",
        "negative_controls",
        "path_assertions",
        "not_applicable",
        "pending",
        "failures",
    ):
        assert key in loaded
    assert loaded["accuracy"] and loaded["invariance"] and loaded["lm_head"]
    negative_names = {row["name"] for row in loaded["negative_controls"]}
    assert "comparator_bits_equal_single_bit" in negative_names
    assert "comparator_tolerance_controls" in negative_names
    assert "unknown_backend_path_helper" in negative_names
    assert "triton_prepared_noncontiguous_rejected" in negative_names
    assert "triton_prepared_shape_mismatch_rejected" in negative_names
    assert "triton_prepared_requires_grad_rejected" in negative_names
    assert all(row["passed"] for row in loaded["negative_controls"])
    assert loaded["path_assertions"] and all(row["matched"] for row in loaded["path_assertions"])
    assert loaded["confirmations"] and len(loaded["confirmations"]) == 12
    assert {item["id"] for item in loaded["confirmations"]} == {
        f"R{index}" for index in range(1, 13)
    }
    assert all(item["status"] == "pending_confirmation" for item in loaded["confirmations"])
    assert set(loaded["input_distribution"]) >= {"x", "weight", "dy"}
    assert loaded["environment"]["input_distribution"] == loaded["input_distribution"]
    assert loaded["dimension_reconciliation"]["status"] == "pending_confirmation"
    assert "padded_vocab_155648" in loaded["dimension_reconciliation"]
    pending_text = " ".join(row["item"] for row in loaded["pending"])
    assert "R5" in pending_text and "R11" in pending_text and "R2" in pending_text
    assert "comparator_tolerance_threshold_boundary" in negative_names
    assert "noncontiguous_weight_raw_equal_cuda" in negative_names
    assert "noncontiguous_weight_raw_equal_triton" in negative_names
    assert "triton_prepared_weight_requires_grad_rejected" in negative_names
    assert loaded["lm_head_grid_limits"]["real_vocab"]["max_m_int32_grid"] == 13865
    assert loaded["lm_head_grid_limits"]["padded_vocab"]["max_m_int32_grid"] == 13797
    assert "git_commit" in loaded["environment"]
    assert "extension_build_commit" in loaded["environment"]
    assert loaded["environment"]["extension_build_commit"] is None
    assert any(row.get("path_hint") == glm.PATH_T_LMHEAD_FP32 for row in loaded["not_applicable"])
    invariance_ok = all(row["N"] > 0 and row["passed"] for row in loaded["invariance"])
    assert invariance_ok, "invariance rows must be non-empty and pass"
    assert len(loaded["backend_provenance"]) == 2

    quick_args = cli.parse_args(
        [
            "--device",
            "cuda",
            "--candidate",
            "both",
            "--quick",
            "--output",
            str(tmp_path / "quick.json"),
        ]
    )
    quick_report, quick_exit = harness.run_qualification(quick_args, environ={})
    assert quick_exit == 0 and quick_report["quick"] is True
    assert any("quick" in note for note in quick_report["notes"])
    assert json.loads((tmp_path / "quick.json").read_text(encoding="utf-8"))["quick"] is True


def test_run_qualification_failure_propagates_to_exit_code_and_json(tmp_path, monkeypatch):
    runtimes = _fake_runtimes()
    projections = _tiny_projections()
    contract, device_probe, backend_record, extension_info, triton_info = (
        _valid_fake_preflight_inputs()
    )
    cuda_prov = BackendProvenance(
        backend_profile="cuda_bf16",
        requested_backend="cuda",
        actual_backend="cuda",
        execution_dtype="bfloat16",
        accumulation_dtype="float32",
        output_dtype="bfloat16",
        reference_dtype="float32",
        candidate_tf32_enabled=False,
        reference_tf32_enabled=False,
    )
    broken_cuda = harness.Glm54Runtime(
        **{
            **runtimes["cuda"].__dict__,
            "forward": lambda x, weight: _tree_forward(x, weight) + 1.0,
        }
    )
    monkeypatch.setattr(harness, "collect_device_probe", lambda device: device_probe)
    monkeypatch.setattr(harness, "collect_extension_info", lambda: extension_info)
    monkeypatch.setattr(harness, "collect_triton_info", lambda: triton_info)
    monkeypatch.setattr(harness.glm, "det_gemm_backend_record", lambda: dict(backend_record))
    monkeypatch.setattr(harness.glm, "GLM54_PROJECTIONS_BY_NAME", projections)
    monkeypatch.setattr(
        harness, "_make_cuda_runtime", lambda record, loaded: (broken_cuda, cuda_prov)
    )
    monkeypatch.setattr(harness, "_execution_device", lambda probe: torch.device("cpu"))
    monkeypatch.setattr(
        harness,
        "validate_preflight",
        lambda **kwargs: {
            "ok": True,
            "failures": [],
            "pending": [],
            "tolerance_resolutions": {},
            "cublaslt_mode": False,
            "selected_candidates": ["cuda"],
        },
    )
    plan = harness.QualificationPlan(
        seed=123,
        quick=False,
        accuracy=(harness.AccuracyCase("cuda", "tiny", "det_gemm", "forward", 1, 123),),
        invariance=(),
        tiling=(),
    )
    monkeypatch.setattr(harness, "build_qualification_plan", lambda seed=123, quick=False: plan)
    output_path = tmp_path / "failed.json"
    args = cli.parse_args(
        [
            "--device",
            "cuda",
            "--candidate",
            "cuda",
            "--output",
            str(output_path),
        ]
    )
    report, exit_code = harness.run_qualification(args, environ={})
    assert exit_code == 1
    assert report["overall_passed"] is False
    assert report["failures"]
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["overall_passed"] is False
    assert loaded["failures"] == report["failures"]


def test_runtime_setup_failure_writes_json_and_fails_closed(tmp_path, monkeypatch):
    contract, device_probe, backend_record, extension_info, triton_info = (
        _valid_fake_preflight_inputs()
    )
    monkeypatch.setattr(harness, "collect_device_probe", lambda device: device_probe)
    monkeypatch.setattr(harness, "collect_extension_info", lambda: extension_info)
    monkeypatch.setattr(harness, "collect_triton_info", lambda: triton_info)
    monkeypatch.setattr(harness.glm, "det_gemm_backend_record", lambda: dict(backend_record))
    monkeypatch.setattr(harness, "_execution_device", lambda probe: torch.device("cpu"))

    def exploding_runtime(record, loaded):
        raise RuntimeError("simulated runtime setup failure")

    monkeypatch.setattr(harness, "_make_cuda_runtime", exploding_runtime)
    output_path = tmp_path / "runtime_failure.json"
    args = cli.parse_args(
        [
            "--device",
            "cuda",
            "--candidate",
            "cuda",
            "--output",
            str(output_path),
        ]
    )
    report, exit_code = harness.run_qualification(
        args, environ={"RL_KERNEL_DET_GEMM_BACKEND": "sm90"}
    )
    assert exit_code == 1
    assert report["overall_passed"] is False
    assert any("harness setup/runtime error" in failure for failure in report["failures"])
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["overall_passed"] is False
    assert any("simulated runtime setup failure" in f for f in loaded["failures"])


def test_preflight_failure_writes_json_before_exit_on_cpu(tmp_path, monkeypatch):
    output_path = tmp_path / "preflight_failure.json"
    _, _, backend_record, _, _ = _valid_fake_preflight_inputs()
    monkeypatch.setattr(
        harness,
        "collect_device_probe",
        lambda device: harness.DeviceProbe("cuda", False, False, None, None, 0),
    )
    monkeypatch.setattr(
        harness,
        "collect_extension_info",
        lambda: {
            "extension_available": False,
            "symbols": [],
            "det_gemm_sm90_compiled": False,
            "module_path": None,
            "error": None,
        },
    )
    monkeypatch.setattr(
        harness,
        "collect_triton_info",
        lambda: {"available": False, "version": None, "error": None},
    )
    monkeypatch.setattr(harness.glm, "det_gemm_backend_record", lambda: dict(backend_record))
    monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    exit_code = cli.main(
        [
            "--device",
            "cuda",
            "--candidate",
            "both",
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 1
    assert output_path.exists()
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == harness.SCHEMA_VERSION
    assert loaded["overall_passed"] is False
    assert loaded["failures"]
    assert any("CUDA is unavailable" in failure for failure in loaded["failures"])
    assert any("ROCm" in row["item"] for row in loaded["pending"])
    assert loaded["accuracy"] == []
    assert loaded["invariance"] == []
    assert loaded["lm_head"] == []


def test_cli_wrapper_is_thin_and_reexports_library_api():
    from rl_engine.validation.operators import glm54_projection_qualification as qualification

    assert cli.run_qualification is qualification.run_qualification
    assert cli.build_qualification_plan is qualification.build_qualification_plan
    assert cli.Glm54Runtime is qualification.Glm54Runtime
    assert cli.SCHEMA_VERSION == qualification.SCHEMA_VERSION
    # Legacy access to non-exported helpers still resolves through the wrapper.
    assert cli._write_report is qualification._write_report
    args = cli.parse_args(
        [
            "--device",
            "cuda",
            "--candidate",
            "triton",
            "--output",
            "evidence.json",
            "--seed",
            "7",
            "--quick",
        ]
    )
    assert vars(args) == {
        "device": "cuda",
        "candidate": "triton",
        "output": "evidence.json",
        "seed": 7,
        "quick": True,
    }


def test_cli_main_delegates_to_library_run_qualification(monkeypatch):
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return {"overall_passed": False}, 3

    monkeypatch.setattr(cli, "run_qualification", fake_run)
    exit_code = cli.main(
        [
            "--device",
            "cuda",
            "--candidate",
            "cuda",
            "--output",
            "out.json",
            "--seed",
            "9",
            "--quick",
        ]
    )
    assert exit_code == 3
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert kwargs == {}
    assert (args.device, args.candidate, args.output, args.seed, args.quick) == (
        "cuda",
        "cuda",
        "out.json",
        9,
        True,
    )
