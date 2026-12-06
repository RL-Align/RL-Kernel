# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Negative controls: deliberately non-strict computations that the harness must flag as divergent.

Each control reuses a matrix variant on a computation that is *known* to break the property the
variant checks (``expect="detect"``): if the harness reported it as bitwise-equal, the harness
would be blind. Informational cells (``expect="info"``) record behaviour that is not claimed
(Triton vs CUDA profile, ``torch.topk`` batch composition) without failing.
"""

from __future__ import annotations

import torch

from rl_engine.validation.k31_regression.core import CellResult, Comparator, gen, run_cell
from rl_engine.validation.k31_regression.row_ops import (
    DSASelectOp,
    SituOp,
    cat_rows,
    clone_rows,
    index_rows,
)
from rl_engine.validation.k31_regression.seq_ops import KDAOp


def _torch_topk_select(op: DSASelectOp, inp) -> torch.Tensor:
    """Masked ``torch.topk`` with ``dsa_topk_select`` range semantics (non-strict ties)."""
    scores, starts, ends = inp["scores"], inp["starts"].long(), inp["ends"].long()
    col = torch.arange(scores.shape[1], device=scores.device)[None]
    inside = (col >= starts[:, None]) & (col < ends[:, None])
    masked = torch.where(inside, scores, torch.full_like(scores, float("-inf")))
    vals, ind = torch.topk(masked, op.contract.top_k, dim=1)
    return torch.where(vals == float("-inf"), -1, ind - starts[:, None]).int()


def ctrl_torch_topk_reorder(size: str, impl: str) -> CellResult:
    def body(cmp: Comparator):
        op = DSASelectOp(size)
        base = op.make(op.cfg["rows"] * 3, 800)
        strict = op.run(base)["idx"]
        perm = torch.randperm(base["scores"].shape[0], generator=torch.Generator().manual_seed(3))
        cand = _torch_topk_select(op, index_rows(base, perm))
        inv = torch.argsort(perm).to(cand.device)
        cmp.compare("torch.topk(reordered) vs stable top-k", cand[inv], strict)
        return "torch.topk on tie-heavy scores does not follow the larger-index tie rule"

    return run_cell("torch.topk (non-stable)", "V2_reorder", body, impl=impl, expect="detect",
                    control=True)  # fmt: skip


def ctrl_torch_topk_batch(size: str, impl: str) -> CellResult:
    """Informational: does torch.topk change a row when the batch around it changes?"""

    def body(cmp: Comparator):
        op = DSASelectOp(size)
        base = op.make(op.cfg["rows"], 801)
        extra = op.make(op.cfg["before"] + 300, 802)
        alone = _torch_topk_select(op, base)
        big = _torch_topk_select(op, cat_rows([extra, base]))[extra["scores"].shape[0] :]
        cmp.compare("torch.topk row alone vs in batch", big, alone)
        return "informational (not claimed either way)"

    return run_cell("torch.topk (non-stable)", "V1_insert", body, impl=impl, expect="info",
                    control=True)  # fmt: skip


def _matmul_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.matmul(x, w.t())


def ctrl_cublas_matmul(size: str, impl: str, dtype=torch.float32, expect="detect") -> CellResult:
    name = f"cuBLAS matmul ({str(dtype).split('.')[-1]})"

    def body(cmp: Comparator):
        c = SIZES_ROWS[size]
        H = 7168 if size == "k31" else 1024
        g = gen(810, "cuda")
        w = (torch.randn(896, H, generator=g, device="cuda") * 0.02).to(dtype)
        x = torch.randn(c["before"] + 4, H, generator=g, device="cuda").to(dtype)
        x2 = torch.randn(300, H, generator=g, device="cuda").to(dtype)
        alone = _matmul_rows(x[:4], w)
        for tag, big in (("before", torch.cat([x2, x[:4]])), ("after", torch.cat([x[:4], x2]))):
            out = _matmul_rows(big, w)
            sl = out[300:] if tag == "before" else out[:4]
            cmp.compare(f"{tag}: 4 rows alone vs inside {big.shape[0]} rows", sl, alone)
        one = _matmul_rows(x[:1], w)
        cmp.compare("1 row alone vs 4-row call", alone[:1], one)
        return "torch.matmul picks a batch-size dependent kernel / reduction split"

    return run_cell(name, "V1_insert", body, impl=impl, expect=expect, control=True)


def ctrl_chunked_cumsum(size: str, impl: str) -> CellResult:
    def body(cmp: Comparator):
        g = gen(820, "cuda")
        x = torch.randn(4096, generator=g, device="cuda")
        ref = torch.cumsum(x, 0)
        for chunk in (1, 7, 64, 1000):
            outs, carry = [], torch.zeros((), device="cuda")
            for a in range(0, x.numel(), chunk):
                part = torch.cumsum(x[a : a + chunk], 0) + carry  # re-associated, not serial
                outs.append(part)
                carry = part[-1]
            cmp.compare(f"chunk{chunk}", torch.cat(outs), ref)
        return "chunk-parallel scan re-associates the FP32 additions"

    return run_cell("chunked FP32 scan", "V4_chunk", body, impl=impl, expect="detect", control=True)


def ctrl_atomic_index_add(size: str, impl: str) -> CellResult:
    def body(cmp: Comparator):
        g = gen(830, "cuda")
        src = torch.randn(1 << 21, generator=g, device="cuda")
        idx = torch.randint(0, 32, (src.numel(),), generator=g, device="cuda")
        first = torch.zeros(32, device="cuda").index_add_(0, idx, src)
        for rep in range(4):
            again = torch.zeros(32, device="cuda").index_add_(0, idx, src)
            cmp.compare(f"run{rep}", again, first)
        return "atomic FP32 accumulation order varies run to run"

    return run_cell("atomic index_add_", "V1_insert", body, impl=impl, expect="detect",
                    control=True)  # fmt: skip


def ctrl_stale_graph_input(size: str, impl: str) -> CellResult:
    """Classic CUDA-graph bug: the caller rebinds the input tensor instead of ``copy_`` in place."""

    def body(cmp: Comparator):
        op = SituOp(size)
        inp = op.make(op.cfg["rows"], 840)
        op.graph_run(inp)
        static = clone_rows(inp)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = op.graph_run(static)
        graph.replay()
        new = op.make(op.cfg["rows"], 841)
        static["x"] = new["x"].clone()  # BUG: rebinding does not update the captured pointe
        static["w"] = new["w"].clone()
        graph.replay()
        cmp.compare("replay after rebinding the input", out["out"], op.graph_run(new)["out"])
        return "replay reads the old buffer"

    return run_cell("stale graph input", "V6_cuda_graph", body, impl=impl, expect="detect",
                    control=True)  # fmt: skip


def ctrl_kda_live_slot_scribble(size: str, impl: str) -> CellResult:
    def body(cmp: Comparator):
        return KDAOp(size, "cuda")._v8(cmp, scribble_live=True)

    return run_cell("KDA live-slot corruption", "V8_cache_mutation", body, impl=impl,
                    expect="detect", control=True)  # fmt: skip


def ctrl_batch_mean_leak(size: str, impl: str) -> CellResult:
    """A batch-statistic op (mean over rows) lets padding rows leak into live rows."""

    def body(cmp: Comparator):
        g = gen(850, "cuda")
        live = torch.randn(21, 512, generator=g, device="cuda")
        pad = torch.randn(11, 512, generator=g, device="cuda") * 1e3
        alone = live - live.mean(0, keepdim=True)
        padded = torch.cat([live, pad])
        out = padded - padded.mean(0, keepdim=True)
        cmp.compare("live rows with padding in the batch statistic", out[:21], alone)
        return "padding rows contaminate a batch-wide statistic"

    return run_cell("batch-mean normalisation", "V7_padding", body, impl=impl, expect="detect",
                    control=True)  # fmt: skip


def info_situ_triton_vs_cuda(size: str, impl: str) -> CellResult:
    def body(cmp: Comparator):
        a, b = SituOp(size, "cuda"), SituOp(size, "triton")
        inp = a.make(a.cfg["rows"], 860)
        cmp.compare_dicts("triton vs cuda.", b.run(inp), a.run(inp))
        return "two separate numeric profiles; bit equality across them is not claimed"

    return run_cell("situ_glu cuda vs triton", "profile", body, impl=impl, expect="info",
                    control=True)  # fmt: skip


def info_kda_triton_vs_cuda(size: str, impl: str) -> CellResult:
    def body(cmp: Comparator):
        a, b = KDAOp(size, "cuda"), KDAOp(size, "triton")
        seqs = [a.make_seq(n, 870 + i) for i, n in enumerate(a.lens[:2])]
        for n, (ra, rb) in enumerate(zip(a.run(seqs), b.run(seqs), strict=True)):
            for k in ("o", "ht", "dq", "dk", "dv"):
                cmp.compare(f"seq{n}.{k}", rb[k], ra[k])
        return "two separate numeric profiles; bit equality across them is not claimed"

    return run_cell("kda cuda vs triton", "profile", body, impl=impl, expect="info", control=True)


# late import to avoid a cycle
from rl_engine.validation.k31_regression.row_ops import SIZES as SIZES_ROWS  # noqa: E402


def run_controls(size: str, impl: str = "cuda") -> tuple[list[CellResult], list[CellResult]]:
    """``(negative controls that must be detected, informational cells)``."""
    detect = [
        ctrl_torch_topk_reorder(size, impl),
        ctrl_cublas_matmul(size, impl),
        ctrl_chunked_cumsum(size, impl),
        ctrl_atomic_index_add(size, impl),
        ctrl_stale_graph_input(size, impl),
        ctrl_kda_live_slot_scribble(size, impl),
        ctrl_batch_mean_leak(size, impl),
    ]
    info = [
        ctrl_cublas_matmul(size, impl, torch.bfloat16, expect="info"),
        ctrl_torch_topk_batch(size, impl),
        info_situ_triton_vs_cuda(size, impl),
        info_kda_triton_vs_cuda(size, impl),
    ]
    return detect, info
