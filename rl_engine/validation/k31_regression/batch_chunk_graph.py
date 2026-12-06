# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #924 item 30 ``batch_chunk_graph_regression``: the (op x variant) regression matrix.

Ops (all strict, from the sibling PRs): ``situ_glu`` (cuda and triton), ``attn_res_mix``,
``k31_router``, ``dsa_topk_select`` / ``dsa_topk_decode`` / ``dsa_topk_prefill``,
``kda_recurrent`` (cuda and triton) and a reduced SYNTHETIC chain of all five (item 29, the
full 93-layer model, does not exist yet). Variants V1..V8 are documented in
``docs/contracts/batch_chunk_graph_regression.md``. Every comparison goes through the
``bitwise_row_diff`` CUDA kernel (``impl="torch"`` selects the golden for cross-checks).

CLI: ``python -m rl_engine.validation.k31_regression.batch_chunk_graph --size k31 --out r.json``.
"""

from __future__ import annotations

import argparse
import json

import torch

from rl_engine.validation.k31_regression.controls import run_controls
from rl_engine.validation.k31_regression.core import (
    VARIANTS,
    CellResult,
    MatrixReport,
    na_cell,
    run_cell,
)
from rl_engine.validation.k31_regression.row_ops import (
    AttnResOp,
    DSADecodeOp,
    DSASelectOp,
    RouterOp,
    RowOp,
    SituOp,
)
from rl_engine.validation.k31_regression.seq_ops import DSAPrefillOp, KDAOp, SeqOp, SyntheticChainOp

__all__ = ["OP_NAMES", "build_ops", "run_matrix", "run_op"]

_CELL_ATTR = {
    "V1_insert": "cell_v1",
    "V2_reorder": "cell_v2",
    "V3_prefill_decode": "cell_v3",
    "V4_chunk": "cell_v4",
    "V5_packing": "cell_v5",
    "V6_cuda_graph": "cell_v6",
    "V7_padding": "cell_v7",
    "V8_cache_mutation": "cell_v8",
}

#: V3 / V4 on a stateless row op mean batch-shape equivalence (decode shape = one row per call).
_ROW_V3_NOTE = "prefill = one call over all rows, decode = one call per row"


def build_ops(size: str) -> list[RowOp | SeqOp]:
    return [
        SituOp(size, "cuda"),
        SituOp(size, "triton"),
        AttnResOp(size),
        RouterOp(size),
        DSASelectOp(size),
        DSADecodeOp(size),
        DSAPrefillOp(size),
        KDAOp(size, "cuda"),
        KDAOp(size, "triton"),
        SyntheticChainOp(size),
    ]


OP_NAMES = (
    "situ_glu", "situ_glu[triton]", "attn_res_mix", "k31_router", "dsa_topk_select",
    "dsa_topk_decode", "dsa_topk_prefill", "kda_recurrent", "kda_recurrent[triton]",
    "synthetic_chain",
)  # fmt: skip


def run_op(op: RowOp | SeqOp, *, impl: str = "cuda", variants=VARIANTS) -> list[CellResult]:
    cells = []
    for variant in variants:
        fn = getattr(op, _CELL_ATTR[variant])
        cell = run_cell(op.name, variant, fn, impl=impl)
        if variant == "V3_prefill_decode" and isinstance(op, RowOp) and cell.status != "n/a":
            cell.note = (cell.note + "; " if cell.note else "") + _ROW_V3_NOTE
        cells.append(cell)
    return cells


def run_matrix(size: str = "k31", *, ops: tuple[str, ...] | None = None, controls: bool = True,
               impl: str = "cuda", device: str | None = None) -> MatrixReport:  # fmt: skip
    """Run the whole matrix (or the ``ops`` subset) and the negative controls."""
    if not torch.cuda.is_available():
        raise RuntimeError("the regression matrix runs on CUDA")
    report = MatrixReport(device=torch.cuda.get_device_name(), size=size)
    for op in build_ops(size):
        if ops is not None and op.name not in ops:
            continue
        report.cells.extend(run_op(op, impl=impl))
    if controls:
        report.controls, report.info = run_controls(size, impl)
    return report


def to_markdown(report: MatrixReport) -> str:
    lines = [f"Device: {report.device}; size: {report.size}", ""]
    head = "| op | " + " | ".join(VARIANTS) + " |"
    lines += [head, "|---" * (len(VARIANTS) + 1) + "|"]
    by_op: dict[str, dict[str, CellResult]] = {}
    for c in report.cells:
        by_op.setdefault(c.op, {})[c.variant] = c
    for op, cells in by_op.items():
        row = []
        for v in VARIANTS:
            c = cells.get(v, na_cell(op, v, "missing"))
            row.append({"bitwise": "bitwise", "n/a": "n/a", "drift": f"DRIFT({c.n_diff})",
                        "error": "ERROR"}[c.status])  # fmt: skip
        lines.append(f"| {op} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", choices=("k31", "small"), default="k31")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--impl", choices=("cuda", "torch"), default="cuda", help="bitwise_row_diff impl"
    )
    ap.add_argument("--no-controls", action="store_true")
    args = ap.parse_args()
    report = run_matrix(args.size, controls=not args.no_controls, impl=args.impl)
    print(to_markdown(report))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report.to_dict(), fh, indent=2)


if __name__ == "__main__":
    main()
