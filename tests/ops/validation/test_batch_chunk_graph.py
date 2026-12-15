# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for RFC #924 item 30 (batch_chunk_graph_regression) matrix and harness."""

from __future__ import annotations

import pytest
import torch

from rl_engine.ops.validation.bitwise_row_diff import bitwise_row_diff
from rl_engine.validation.k31_regression.batch_chunk_graph import (
    OP_NAMES,
    build_ops,
    run_matrix,
    run_op,
    to_markdown,
)
from rl_engine.validation.k31_regression.controls import ctrl_cublas_matmul
from rl_engine.validation.k31_regression.core import (
    VARIANTS,
    CellResult,
    Comparator,
    MatrixReport,
    na_cell,
    run_cell,
)
from rl_engine.validation.k31_regression.reference import ULP_NAN

# --------------------------------------------------------------------------- CPU unit tests


def test_cell_result_ok_semantics():
    assert CellResult(op="a", variant="V1_insert", status="bitwise").ok is True
    assert CellResult(op="a", variant="V1_insert", status="drift").ok is False
    assert CellResult(op="a", variant="V1_insert", status="n/a").ok is True
    assert CellResult(op="a", variant="V1_insert", status="error").ok is False
    assert (
        CellResult(op="c", variant="V1_insert", status="drift", control=True, expect="detect").ok
        is True
    )
    assert (
        CellResult(op="c", variant="V1_insert", status="bitwise", control=True, expect="detect").ok
        is False
    )
    assert (
        CellResult(op="i", variant="V1_insert", status="drift", control=True, expect="info").ok
        is True
    )
    assert (
        CellResult(op="i", variant="V1_insert", status="bitwise", control=True, expect="info").ok
        is True
    )
    assert (
        CellResult(op="i", variant="V1_insert", status="error", control=True, expect="info").ok
        is False
    )


def test_comparator_cpu_golden_tracks_first_divergence_and_shape_mismatch():
    cmp = Comparator(impl="torch")
    a = torch.zeros(3, 5, dtype=torch.float32)
    b = a.clone()
    assert cmp.compare("same", a, b) is True
    b[2, 3] = -0.0
    assert cmp.compare("negzero", a, b) is False
    res = cmp.result("op", "V1_insert")
    assert res.status == "drift"
    assert res.n_diff == 1
    assert res.max_ulp == 1
    assert res.first_divergence == {"tensor": "negzero", "row": 2, "col": 3}

    cmp2 = Comparator(impl="torch")
    assert cmp2.compare("mismatch", a, a[:, :4]) is False
    res2 = cmp2.result("op", "V1_insert")
    assert res2.status == "drift"
    assert res2.max_ulp == ULP_NAN
    assert res2.to_dict()["max_ulp_is_nan_sentinel"] is True


def test_matrix_report_serialization_and_markdown():
    rep = MatrixReport(
        device="CPU",
        size="small",
        cells=[
            CellResult(op="situ_glu", variant="V1_insert", status="bitwise", bitwise_equal=True),
            na_cell("situ_glu", "V8_cache_mutation", "stateless"),
        ],
        controls=[
            CellResult(
                op="cuBLAS",
                variant="V1_insert",
                status="drift",
                bitwise_equal=False,
                n_diff=4,
                control=True,
                expect="detect",
            )
        ],
    )
    assert rep.strict_ok() is True
    assert rep.controls_detected() is True
    d = rep.to_dict()
    assert d["all_strict_cells_bitwise"] is True
    assert d["all_controls_detected"] is True
    md = to_markdown(rep)
    assert "| situ_glu |" in md
    assert "bitwise" in md
    assert "n/a" in md


def test_cpu_golden_all_supported_dtypes():
    for dt in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
        torch.float64,
        torch.int32,
        torch.int64,
    ):
        a = torch.zeros(4, 8, dtype=dt)
        assert bitwise_row_diff(a, a.clone(), impl="torch").equal is True


def test_variants_and_op_names_complete():
    assert len(VARIANTS) == 8
    assert len(OP_NAMES) == 10
    assert "synthetic_chain" in OP_NAMES


# --------------------------------------------------------------------------- CUDA integration tests


def _cuda_ready() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    try:
        from rl_engine.backends.extension import _C
    except ImportError:
        return False
    return _C is not None and hasattr(_C, "bitwise_row_diff")


cuda_only = pytest.mark.skipif(
    not _cuda_ready(), reason="CUDA rl_engine._C with bitwise_row_diff required"
)


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_small_matrix_all_strict_bitwise_and_controls_detected():
    report = run_matrix("small", controls=True, impl="cuda")
    errors = [c for c in report.cells + report.controls + report.info if c.status == "error"]
    assert errors == [], f"unexpected error cells: {[(c.op, c.variant, c.note) for c in errors]}"
    bad_strict = [c for c in report.cells if not c.ok]
    assert bad_strict == [], [
        (c.op, c.variant, c.status, c.n_diff, c.first_divergence, c.note) for c in bad_strict
    ]
    assert report.strict_ok() is True

    missed_controls = [c for c in report.controls if not c.ok]
    assert missed_controls == [], [(c.op, c.variant, c.status, c.note) for c in missed_controls]
    assert report.controls_detected() is True
    for c in report.controls:
        assert c.status == "drift"
        assert c.n_diff > 0
        assert c.first_divergence is not None

    seen_ops = {c.op for c in report.cells}
    assert seen_ops == set(OP_NAMES)
    assert len(report.cells) == len(OP_NAMES) * len(VARIANTS)


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_cuda_and_torch_comparator_agree_on_ops_and_control():
    ops = {op.name: op for op in build_ops("small")}
    for name in ("situ_glu", "kda_recurrent"):
        cuda_cells = run_op(ops[name], impl="cuda", variants=("V1_insert", "V2_reorder"))
        torch_cells = run_op(ops[name], impl="torch", variants=("V1_insert", "V2_reorder"))
        for a, b in zip(cuda_cells, torch_cells, strict=True):
            assert a.status == b.status == "bitwise"
            assert a.n_diff == b.n_diff == 0
            assert a.n_elements == b.n_elements

    c_cuda = ctrl_cublas_matmul("small", impl="cuda")
    c_torch = ctrl_cublas_matmul("small", impl="torch")
    assert c_cuda.status == c_torch.status == "drift"
    assert c_cuda.n_diff == c_torch.n_diff
    assert c_cuda.max_ulp == c_torch.max_ulp
    assert c_cuda.first_divergence == c_torch.first_divergence


@cuda_only
@pytest.mark.ws1
@pytest.mark.cuda_only
def test_run_cell_captures_unexpected_exception_as_error():
    def boom(_cmp: Comparator) -> str:
        raise RuntimeError("boom")

    res = run_cell("broken_op", "V1_insert", boom, impl="cuda")
    assert res.status == "error"
    assert res.ok is False
    assert "RuntimeError: boom" in res.note


def test_missing_or_extra_evidence_fails_closed():
    cmp = Comparator(impl="torch")
    with pytest.raises(ValueError, match="no comparisons"):
        cmp.result("op", "V1_insert")
    x = torch.ones(2)
    for got, ref in [({}, {}), ({"x": x, "y": x}, {"x": x}), ({}, {"x": x})]:
        with pytest.raises(ValueError, match="output keys"):
            cmp.compare_dicts("op.", got, ref)
    assert not MatrixReport("cuda", "quick").strict_ok()
    assert not MatrixReport("cuda", "quick", [na_cell("op", "V1_insert", "disabled")]).strict_ok()
