# SPDX-License-Identifier: Apache-2.0
"""Prior-art check for the Inkling 2 MoE / dense GEMMs: batch invariance and accuracy.

Every candidate is called directly on the Inkling 2 Mini shapes (hidden 2304,
128 experts, top-8, expert intermediate 1152).  Optional candidates are
skipped, with the reason recorded, when their library is not importable.

Batch invariance (row-output GEMMs: forward and input gradient): a fixed set
of probe rows is computed alone, then inside batches of ``B`` extra rows
(``B`` swept over 1 ... 131072, including 2^k - 1 / 2^k / 2^k + 1), with the
probe rows placed at the front, middle and back of each expert group (or of
the batch, for dense GEMMs), for two seeds.  A candidate is batch invariant
here when every probe row is bitwise equal to the alone run in every case.
Weight gradients reduce over rows, so they are checked for run-to-run
determinism (three runs, bitwise).

Accuracy: relative L2 error against a float64 reference on one real-size
batch.

"ours" is always the INK-56 Triton kernel, called directly.  The model's BF16
expert GEMMs and dense forward/dX run on ``torch._grouped_mm`` (a candidate
here) because it gives the same bits.

Prints one JSON line per check and writes them all to ``--out``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from typing import Callable

import torch

from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels
from rl_engine.models.inkling2 import dense_linear as dl
from rl_engine.models.inkling2 import moe_triton as moe

DEV = "cuda"
BF16, F32 = torch.bfloat16, torch.float32
D, F, E, TOP_K = 2304, 1152, 128, 8
PROBE_EXPERTS = (0, 1, 31, 64, 100, 127)
PROBE_ROWS_PER_EXPERT = 4


def sweep_sizes(limit: int) -> list[int]:
    sizes = {1, 2, 3, 5, 7, 9}
    k = 4
    while 2**k <= limit:
        sizes.update({2**k - 1, 2**k, 2**k + 1})
        k += 1
    return sorted(s for s in sizes if s <= limit)


# --------------------------------------------------------------------------
# grouped (per-expert) GEMM candidates: fn(a_rows [R, K], offsets [E+1] int32) -> [R, N]
# --------------------------------------------------------------------------


def _ours(w: torch.Tensor, layout: str):
    def run(a, offsets):
        schedule = moe.expert_block_schedule(offsets, a.shape[0])
        return kernels.grouped_gemm(a, w, schedule, a.shape[0], weight_layout=layout)

    return run


def _torch_grouped(w: torch.Tensor, layout: str):
    wt = w.transpose(1, 2) if layout == "nk" else w  # [E, K, N]

    def run(a, offsets):
        return torch._grouped_mm(a, wt, offs=offsets[1:].contiguous())

    return run


def _sglang_grouped(sglang, w: torch.Tensor):
    """SGLang Inkling ``grouped_gemm_triton`` with SGLang's own per-size config.

    ``select_grouped_gemm_block_m``: BLOCK_M 16 / BLOCK_K 128 up to 6144 routed
    rows, BLOCK_M 128 / BLOCK_K 64 above.
    """

    def run(a, offsets):
        rows = a.shape[0]
        counts = (offsets[1:] - offsets[:-1]).contiguous()
        block_m = sglang.select_grouped_gemm_block_m(rows)
        block_offs, schedule = sglang.compute_expert_block_metadata(
            counts, rows, block_size_m=block_m
        )
        return sglang.grouped_gemm_triton(
            a, w, E, counts, offsets.contiguous(), block_offs, schedule, block_size_m=block_m
        )

    return run


def _te_grouped(w: torch.Tensor, backward: bool):
    """TransformerEngine ``GroupedLinear`` (Megatron ``TEGroupedMLP``): y = a @ w[e].T.

    Forward: ``a`` is the input.  Backward: ``a`` is the output gradient and the
    result is the input gradient (the forward input is zeros, so only dX's GEMM
    is checked).
    """
    import transformer_engine.pytorch as te

    n, k = w.shape[1], w.shape[2]
    layer = te.GroupedLinear(E, k, n, bias=False, params_dtype=BF16, device=DEV)
    with torch.no_grad():
        for e in range(E):
            getattr(layer, f"weight{e}").copy_(w[e])

    def run(a, offsets):
        splits = (offsets[1:] - offsets[:-1]).tolist()
        if not backward:
            with torch.no_grad():
                return layer(a, splits)
        inp = torch.zeros(a.shape[0], k, device=DEV, dtype=BF16, requires_grad=True)
        layer(inp, splits).backward(a)
        return inp.grad

    return run


# --------------------------------------------------------------------------
# batch construction
# --------------------------------------------------------------------------


def _grouped_batch(probe: torch.Tensor, extra: int, position: str, seed: int, k: int):
    """Probe rows (fixed experts) plus ``extra`` random rows routed uniformly."""
    gen = torch.Generator(device=DEV).manual_seed(seed)
    ids = torch.randint(0, E, (extra,), device=DEV, generator=gen)
    rows = (torch.randn(extra, k, device=DEV, generator=gen) * 0.5).to(probe.dtype)
    counts = torch.bincount(ids, minlength=E).tolist()
    order = torch.argsort(ids, stable=True)
    rows = rows[order]
    parts, probe_idx, start, cursor = [], [], 0, 0
    for e in range(E):
        bg = rows[cursor : cursor + counts[e]]
        cursor += counts[e]
        if e in PROBE_EXPERTS:
            p = probe[PROBE_EXPERTS.index(e) * PROBE_ROWS_PER_EXPERT :][:PROBE_ROWS_PER_EXPERT]
            cut = {"front": 0, "middle": bg.shape[0] // 2, "back": bg.shape[0]}[position]
            parts += [bg[:cut], p, bg[cut:]]
            probe_idx += list(range(start + cut, start + cut + p.shape[0]))
            start += bg.shape[0] + p.shape[0]
        else:
            parts.append(bg)
            start += bg.shape[0]
    a = torch.cat(parts)
    sizes = [0] * E
    for e in range(E):
        sizes[e] = counts[e] + (PROBE_ROWS_PER_EXPERT if e in PROBE_EXPERTS else 0)
    offsets = torch.zeros(E + 1, dtype=torch.int32, device=DEV)
    offsets[1:] = torch.tensor(sizes, device=DEV).cumsum(0)
    return a, offsets, torch.tensor(probe_idx, device=DEV)


def _dense_batch(probe: torch.Tensor, extra: int, position: str, seed: int):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    bg = (torch.randn(extra, probe.shape[1], device=DEV, generator=gen) * 0.5).to(probe.dtype)
    cut = {"front": 0, "middle": extra // 2, "back": extra}[position]
    a = torch.cat([bg[:cut], probe, bg[cut:]])
    return a, torch.arange(cut, cut + probe.shape[0], device=DEV)


def bi_check(name: str, run: Callable, make: Callable, sizes: list[int]) -> dict:
    alone = run(*make(0, "front", 0)[:-1])
    alone_probe = alone[make(0, "front", 0)[-1]] if alone.shape[0] else alone
    fails, cases = [], 0
    for extra in sizes:
        for position in ("front", "middle", "back"):
            for seed in (1, 2):
                *args, idx = make(extra, position, seed)
                out = run(*args)
                cases += 1
                if not torch.equal(out[idx], alone_probe):
                    fails.append([extra, position, seed])
        torch.cuda.empty_cache()
    return {
        "check": "batch_invariance",
        "name": name,
        "cases": cases,
        "failures": len(fails),
        "first_failures": fails[:5],
        "max_extra_rows": max(sizes),
        "batch_invariant": not fails,
    }


def determinism_check(name: str, run: Callable, runs: int = 3) -> dict:
    first = run()
    same = all(torch.equal(first, run()) for _ in range(runs - 1))
    return {"check": "determinism", "name": name, "runs": runs, "bitwise": same}


def rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    return ((got.double() - ref).norm() / ref.norm()).item()


# --------------------------------------------------------------------------


def grouped_section(args, sglang, emit) -> None:
    gen = torch.Generator(device=DEV).manual_seed(0)
    w13 = (torch.randn(E, 2 * F, D, device=DEV, generator=gen) * 0.02).bfloat16()
    w2 = (torch.randn(E, D, F, device=DEV, generator=gen) * 0.02).bfloat16()
    w13_hf = w13.view(E, 2, F, D).permute(0, 2, 1, 3).reshape(E, 2 * F, D).contiguous()
    sizes = sweep_sizes(args.max_rows)
    n_probe = len(PROBE_EXPERTS) * PROBE_ROWS_PER_EXPERT
    # (gemm, K of a, weights per layout)
    gemms = {
        "gate_up_fwd": (D, {"nk": w13}),
        "down_fwd": (F, {"nk": w2}),
        "down_dX": (D, {"kn": w2}),
        "gate_up_dX": (2 * F, {"kn": w13}),
    }
    for gemm, (k, weights) in gemms.items():
        probe = (torch.randn(n_probe, k, device=DEV, generator=gen) * 0.5).bfloat16()

        def make(extra, position, seed, probe=probe, k=k):
            return _grouped_batch(probe, extra, position, seed, k)

        layout, w = next(iter(weights.items()))
        candidates = {"ours": _ours(w, layout), "torch._grouped_mm": _torch_grouped(w, layout)}
        if sglang is not None and layout == "nk":
            # SGLang's kernel takes [E, N, K] weights; gate/up interleaved as in HF.
            candidates["sglang.grouped_gemm_triton"] = _sglang_grouped(
                sglang, w13_hf if gemm == "gate_up_fwd" else w
            )
        for cand, run in candidates.items():
            emit({"gemm": gemm, **bi_check(cand, run, make, sizes)})
    # TransformerEngine GroupedLinear: forward and dX through autograd
    try:
        sizes_te = sweep_sizes(min(args.max_rows, 16384))
        for gemm, backward, k in (("down_fwd", False, F), ("down_dX", True, D)):
            probe = (torch.randn(n_probe, k, device=DEV, generator=gen) * 0.5).bfloat16()

            def make(extra, position, seed, probe=probe, k=k):
                return _grouped_batch(probe, extra, position, seed, k)

            run = _te_grouped(w2, backward)
            emit({"gemm": gemm, **bi_check("te.GroupedLinear", run, make, sizes_te)})
    except Exception as exc:  # noqa: BLE001
        emit(
            {
                "check": "batch_invariance",
                "name": "te.GroupedLinear",
                "unavailable": repr(exc)[:300],
            }
        )

    # weight-gradient determinism and accuracy at a real batch
    tokens = args.accuracy_tokens
    x = (torch.randn(tokens, D, device=DEV, generator=gen) * 0.5).bfloat16()
    ids = torch.rand(tokens, E, device=DEV, generator=gen).topk(TOP_K, dim=-1).indices
    plan = moe.plan_routes(ids, E)
    xs = x.index_select(0, plan.row_token.long())
    rows = xs.shape[0]
    offs = plan.expert_offsets
    dy = torch.randn(rows, D, device=DEV, generator=gen).bfloat16()
    h = (torch.randn(rows, F, device=DEV, generator=gen) * 0.5).bfloat16()
    emit(determinism_check("ours dW2", lambda: kernels.grouped_wgrad(dy, h, offs, out_dtype=BF16)))
    emit(
        determinism_check(
            "torch._grouped_mm dW2",
            lambda: torch._grouped_mm(dy.t(), h, offs=offs[1:].contiguous()),
        )
    )

    ref_pre = torch.empty(rows, 2 * F, dtype=torch.float64, device=DEV)
    ref_dw = torch.empty(E, D, F, dtype=torch.float64, device=DEV)
    off = offs.tolist()
    for e in range(E):
        s, t = off[e], off[e + 1]
        ref_pre[s:t] = xs[s:t].double() @ w13[e].double().T
        ref_dw[e] = dy[s:t].double().T @ h[s:t].double()
    accuracy = {
        "ours": (_ours(w13, "nk")(xs, offs), kernels.grouped_wgrad(dy, h, offs, out_dtype=BF16)),
        "torch._grouped_mm": (
            _torch_grouped(w13, "nk")(xs, offs),
            torch._grouped_mm(dy.t(), h, offs=offs[1:].contiguous()),
        ),
    }
    if sglang is not None:
        pre = _sglang_grouped(sglang, w13_hf)(xs, offs)
        accuracy["sglang.grouped_gemm_triton"] = (
            pre.view(rows, F, 2).permute(0, 2, 1).reshape(rows, 2 * F),
            None,
        )
    for cand, (pre, dw) in accuracy.items():
        row = {
            "check": "accuracy",
            "section": "moe",
            "name": cand,
            "tokens": tokens,
            "gate_up_fwd_rel_err": rel_err(pre, ref_pre),
        }
        row["gate_up_fwd_bitwise_vs_ours"] = bool(torch.equal(pre, accuracy["ours"][0]))
        if dw is not None:
            row["dW_rel_err"] = rel_err(dw, ref_dw)
            row["dW_bitwise_vs_ours"] = bool(torch.equal(dw, accuracy["ours"][1]))
        emit(row)


def token_section(args, emit) -> None:
    """Token-level fused MoE (SiLU activation, not Inkling's softcapped SwiGLU).

    vLLM ``fused_experts`` (forward only) and Liger ``LigerFusedMoEFunction``
    (forward, dX, dW).  Outputs are per token: [T, D].
    """
    gen = torch.Generator(device=DEV).manual_seed(5)
    w1 = (torch.randn(E, 2 * F, D, device=DEV, generator=gen) * 0.02).bfloat16()
    w2 = (torch.randn(E, D, F, device=DEV, generator=gen) * 0.02).bfloat16()
    probe_x = (torch.randn(8, D, device=DEV, generator=gen) * 0.5).bfloat16()
    probe_ids = torch.rand(8, E, device=DEV, generator=gen).topk(TOP_K, dim=-1).indices.int()
    probe_dy = torch.randn(8, D, device=DEV, generator=gen).bfloat16()
    sizes = sweep_sizes(args.max_rows // TOP_K)

    def make(extra, position, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        bx = (torch.randn(extra, D, device=DEV, generator=g) * 0.5).bfloat16()
        bids = torch.rand(extra, E, device=DEV, generator=g).topk(TOP_K, dim=-1).indices.int()
        bdy = torch.randn(extra, D, device=DEV, generator=g).bfloat16()
        cut = {"front": 0, "middle": extra // 2, "back": extra}[position]
        x = torch.cat([bx[:cut], probe_x, bx[cut:]])
        ids = torch.cat([bids[:cut], probe_ids, bids[cut:]])
        dy = torch.cat([bdy[:cut], probe_dy, bdy[cut:]])
        return x, ids, dy, torch.arange(cut, cut + 8, device=DEV)

    def weights(ids):
        return torch.full(ids.shape, 1.0 / TOP_K, device=DEV, dtype=F32)

    try:
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        def vllm_fwd(x, ids, dy):
            return fused_experts(x, w1, w2, weights(ids), ids)

        emit({"gemm": "moe_fwd(silu)", **bi_check("vllm.fused_experts", vllm_fwd, make, sizes)})
    except Exception as exc:  # noqa: BLE001
        emit(
            {
                "check": "batch_invariance",
                "name": "vllm.fused_experts",
                "unavailable": repr(exc)[:300],
            }
        )
    try:
        from liger_kernel.ops.fused_moe import LigerFusedMoEFunction

        def liger_fwd(x, ids, dy):
            with torch.no_grad():
                return LigerFusedMoEFunction.apply(x, w1, w2, ids, weights(ids))

        def liger_dx(x, ids, dy):
            x = x.detach().requires_grad_()
            LigerFusedMoEFunction.apply(x, w1, w2, ids, weights(ids)).backward(dy)
            return x.grad

        emit({"gemm": "moe_fwd(silu)", **bi_check("liger.LigerFusedMoE", liger_fwd, make, sizes)})
        emit({"gemm": "moe_dX(silu)", **bi_check("liger.LigerFusedMoE", liger_dx, make, sizes)})
        x, ids, dy, _ = make(4096, "front", 3)
        w1g, w2g = w1.detach().requires_grad_(), w2.detach().requires_grad_()

        def liger_dw():
            w1g.grad = w2g.grad = None
            LigerFusedMoEFunction.apply(x, w1g, w2g, ids, weights(ids)).backward(dy)
            return torch.cat([w1g.grad.flatten(), w2g.grad.flatten()])

        emit(determinism_check("liger.LigerFusedMoE dW1+dW2", liger_dw))
    except Exception as exc:  # noqa: BLE001
        emit(
            {
                "check": "batch_invariance",
                "name": "liger.LigerFusedMoE",
                "unavailable": repr(exc)[:300],
            }
        )


def dense_section(args, emit) -> None:
    gen = torch.Generator(device=DEV).manual_seed(7)
    sglang_bi = vllm_bi = None
    try:
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import matmul_persistent

        sglang_bi = matmul_persistent
    except Exception as exc:  # noqa: BLE001
        emit(
            {
                "check": "batch_invariance",
                "name": "sglang matmul_persistent",
                "unavailable": repr(exc)[:300],
            }
        )
    try:
        from vllm.model_executor.determinism.batch_invariant import matmul_persistent as vmp

        vllm_bi = vmp
    except Exception as exc:  # noqa: BLE001
        emit(
            {
                "check": "batch_invariance",
                "name": "vllm matmul_persistent",
                "unavailable": repr(exc)[:300],
            }
        )
    for layer, k, n, out in (("wq", D, 3072, BF16), ("router", D, 128, F32)):
        w = (torch.randn(n, k, device=DEV, generator=gen) / k**0.5).bfloat16()
        sizes = sweep_sizes(args.max_dense_rows)
        for direction in ("fwd", "dX"):
            kk = k if direction == "fwd" else n
            probe = (torch.randn(8, kk, device=DEV, generator=gen) * 0.5).to(
                BF16 if direction == "fwd" else out
            )

            def make(extra, position, seed, probe=probe):
                return _dense_batch(probe, extra, position, seed)

            if direction == "fwd":
                cands = {
                    "ours": lambda a: dl._triton_forward(a, w, out),
                    "cuBLAS torch.mm": (
                        (lambda a: torch.mm(a, w.T, out_dtype=F32))
                        if out == F32
                        else (lambda a: torch.mm(a, w.T))
                    ),
                }
                if sglang_bi is not None:
                    cands["sglang matmul_persistent"] = lambda a: sglang_bi(a, w.T, out_dtype=out)
                if vllm_bi is not None:
                    cands["vllm matmul_persistent"] = lambda a: vllm_bi(a, w.T).to(out)
            else:
                # dX = grad @ w; FP32 output gradients (router) go through each path's own split
                cands = {
                    "ours": lambda g: dl._triton_input_grad(g, w, BF16),
                    "cuBLAS torch.mm": (
                        (lambda g: torch.mm(g.float(), w.float()).bfloat16())
                        if out == F32
                        else (lambda g: torch.mm(g, w))
                    ),
                }
                # The BI matmuls take the gradient as is (FP32 gradients run as FP32 dots).
                wg = w.float() if out == F32 else w
                if sglang_bi is not None:
                    cands["sglang matmul_persistent"] = lambda g, wg=wg: sglang_bi(
                        g, wg, out_dtype=F32
                    ).bfloat16()
                if vllm_bi is not None:
                    cands["vllm matmul_persistent"] = lambda g, wg=wg: vllm_bi(g, wg).bfloat16()
            for cand, fn in cands.items():
                try:
                    emit({"gemm": f"{layer}_{direction}", **bi_check(cand, fn, make, sizes)})
                except Exception as exc:  # noqa: BLE001
                    emit(
                        {
                            "gemm": f"{layer}_{direction}",
                            "name": cand,
                            "unavailable": repr(exc)[:300],
                        }
                    )
        # dW determinism + accuracy at a real batch
        m = args.accuracy_tokens
        x = (torch.randn(m, k, device=DEV, generator=gen) * 0.5).bfloat16()
        g = torch.randn(m, n, device=DEV, generator=gen).to(out)
        emit(determinism_check(f"ours {layer} dW", lambda: dl._weight_grad(g, x, BF16)))
        emit(
            determinism_check(
                f"cuBLAS {layer} dW", lambda: torch.mm(g.t().to(BF16), x, out_dtype=F32)
            )
        )
        ref = x.double() @ w.double().T
        acc = {
            "ours": dl._triton_forward(x, w, out),
            "cuBLAS torch.mm": torch.mm(x, w.T, out_dtype=F32).to(out),
        }
        if sglang_bi is not None:
            acc["sglang matmul_persistent"] = sglang_bi(x, w.T, out_dtype=out)
        if vllm_bi is not None:
            acc["vllm matmul_persistent"] = vllm_bi(x, w.T).to(out)
        ref_dx = g.double() @ w.double()
        wg = w.float() if out == F32 else w
        acc_dx = {
            "ours": dl._triton_input_grad(g, w, BF16),
            "cuBLAS torch.mm": torch.mm(g.to(wg.dtype), wg).bfloat16(),
        }
        if sglang_bi is not None:
            acc_dx["sglang matmul_persistent"] = sglang_bi(g, wg, out_dtype=F32).bfloat16()
            emit(
                determinism_check(
                    f"sglang matmul_persistent {layer} dW",
                    lambda: sglang_bi(g.t().contiguous(), x.to(g.dtype), out_dtype=F32),
                )
            )
        if vllm_bi is not None:
            acc_dx["vllm matmul_persistent"] = vllm_bi(g, wg).bfloat16()
        acc_dw = {}
        if out == F32:  # the router's weight gradient is FP32 in the strict model
            ref_dw = g.double().T @ x.double()
            acc_dw = {
                "ours": dl._weight_grad(g, x, F32),
                "cuBLAS torch.mm": torch.mm(g.t(), x.float()),
            }
            if sglang_bi is not None:
                acc_dw["sglang matmul_persistent"] = sglang_bi(
                    g.t().contiguous(), x.float(), out_dtype=F32
                )
        for cand, y in acc.items():
            row = {
                "check": "accuracy",
                "section": "dense",
                "layer": layer,
                "name": cand,
                "tokens": m,
                "fwd_rel_err": rel_err(y, ref),
            }
            row["fwd_bitwise_vs_ours"] = bool(torch.equal(y, acc["ours"]))
            if cand in acc_dx:
                row["dX_rel_err"] = rel_err(acc_dx[cand], ref_dx)
                row["dX_bitwise_vs_ours"] = bool(torch.equal(acc_dx[cand], acc_dx["ours"]))
            if cand in acc_dw:
                row["dW_rel_err"] = rel_err(acc_dw[cand], ref_dw)
            emit(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sglang-moe-file",
        default=None,
        help="copy of SGLang python/sglang/kernels/ops/moe/inkling_moe.py",
    )
    parser.add_argument("--max-rows", type=int, default=131072)
    parser.add_argument("--max-dense-rows", type=int, default=16384)
    parser.add_argument("--accuracy-tokens", type=int, default=4096)
    parser.add_argument("--out", default="inkling2_moe_prior_art.jsonl")
    args = parser.parse_args()

    rows: list[dict] = []

    def emit(row: dict) -> None:
        rows.append(row)
        print(json.dumps(row), flush=True)

    versions = {}
    for pkg in ("torch", "triton", "sglang", "vllm", "transformer_engine", "flashinfer-python"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    emit(
        {
            "check": "header",
            "device": torch.cuda.get_device_name(),
            "capability": list(torch.cuda.get_device_capability()),
            "versions": versions,
            "contract": kernels.ARITHMETIC_CONTRACT,
        }
    )
    sglang = None
    if args.sglang_moe_file:
        from benchmarks.operators.moe.benchmark_inkling2_moe import _load_sglang

        saved = {k: v for k, v in sys.modules.items() if k == "sglang" or k.startswith("sglang.")}
        sglang = _load_sglang(args.sglang_moe_file)
        for key in [k for k in sys.modules if k == "sglang" or k.startswith("sglang.")]:
            del sys.modules[key]
        sys.modules.update(saved)
    grouped_section(args, sglang, emit)
    token_section(args, emit)
    dense_section(args, emit)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
