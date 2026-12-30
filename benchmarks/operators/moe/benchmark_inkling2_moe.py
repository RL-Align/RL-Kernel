# SPDX-License-Identifier: Apache-2.0
"""Benchmark the INK-56 Triton MoE path against other expert GEMM backends.

Backends (Inkling 2 Mini shapes: D=2304, F=1152, E=128, top-8):

* ``triton``  - ``rl_engine.models.inkling2.moe_triton`` (row independent), the
                model's path: its BF16 expert GEMMs run on ``torch._grouped_mm``;
                the gather, activation, router and combine on the INK-56 Triton
                kernels.  ``triton_bwd_gemms_ms`` calls the Triton GEMM kernels
                directly.  ``reuse_vs_triton_inkling2.py`` compares the model's
                path with every GEMM on Triton.
* ``torch``   - ``index_select`` + ``torch._grouped_mm`` + PyTorch activation
                (TorchTitan native path; backward via autograd).
* ``sglang``  - SGLang ``grouped_gemm_triton`` (forward GEMMs only).  Pass
                ``--sglang-moe-file`` pointing at a copy of
                ``python/sglang/kernels/ops/moe/inkling_moe.py``.
* ``scalar_c`` - INK-27 ``_C`` grouped GEMM (one thread per output) for the
                two projections, small token counts only.

Writes a JSON file and prints a Markdown table.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import types
from collections.abc import Callable
from pathlib import Path

import torch

from rl_engine.models.inkling2 import moe_triton as moe

DEV = "cuda"
D, F, E, TOP_K = 2304, 1152, 128, 8


def _time(fn: Callable[[], object], iters: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _act(gate_up: torch.Tensor) -> torch.Tensor:
    g, u = gate_up[:, :F].float(), gate_up[:, F:].float()
    return (4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))).to(gate_up.dtype)


def _load_sglang(path: str):
    arch = types.SimpleNamespace(
        num_sms=torch.cuda.get_device_properties(0).multi_processor_count,
        is_sm=lambda major, minor: torch.cuda.get_device_capability() == (major, minor),
    )
    stubs = {
        "sglang": types.ModuleType("sglang"),
        "sglang.kernels": types.ModuleType("sglang.kernels"),
        "sglang.kernels.arch": types.ModuleType("sglang.kernels.arch"),
        "sglang.kernels.jit": types.ModuleType("sglang.kernels.jit"),
        "sglang.kernels.jit.utils": types.ModuleType("sglang.kernels.jit.utils"),
    }
    setattr(stubs["sglang.kernels.arch"], "current_arch", lambda: arch)
    setattr(stubs["sglang.kernels.jit.utils"], "is_arch_support_pdl", lambda: False)
    sys.modules.update(stubs)
    spec = importlib.util.spec_from_file_location("sglang_inkling_moe", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inputs(tokens: int, experts: int, seed: int = 0):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    x = (torch.randn(tokens, D, device=DEV, generator=gen) * 0.5).bfloat16()
    w13 = (torch.randn(experts, 2, F, D, device=DEV, generator=gen) * 0.02).bfloat16()
    w2 = (torch.randn(experts, D, F, device=DEV, generator=gen) * 0.02).bfloat16()
    gate = (torch.randn(E, D, device=DEV, generator=gen) * 0.02).bfloat16()
    scores = torch.rand(tokens, experts, device=DEV, generator=gen)
    ids = scores.topk(min(TOP_K, experts), dim=-1).indices
    return x, w13, w2, gate, ids


def bench_ep1(tokens: int, iters: int, sglang, scalar_max_tokens: int) -> dict:
    x, w13, w2, gate, ids = _inputs(tokens, E)
    rows = tokens * TOP_K
    result: dict = {"case": f"EP1 T={tokens}", "tokens": tokens, "rows": rows}
    plan = moe.plan_routes(ids, E)
    result["plan_ms"] = _time(lambda: moe.plan_routes(ids, E), iters)

    # ---- forward -------------------------------------------------------
    result["triton_fwd_ms"] = _time(
        lambda: moe.routed_expert_mlp(x, ids, w13, w2, plan=plan), iters
    )
    xs = x.index_select(0, plan.row_token.long())
    offs = plan.expert_offsets[1:].contiguous()
    w13_t = w13.reshape(E, 2 * F, D).transpose(1, 2)
    w2_t = w2.transpose(1, 2)

    def torch_fwd():
        xs_ = x.index_select(0, plan.row_token.long())
        h = _act(torch._grouped_mm(xs_, w13_t, offs=offs))
        return torch._grouped_mm(h, w2_t, offs=offs)

    result["torch_fwd_ms"] = _time(torch_fwd, iters)
    tri_rows, _ = moe.routed_expert_mlp(x, ids, w13, w2, plan=plan)
    ref_rows = torch_fwd()
    result["triton_vs_torch_bitwise"] = bool(torch.equal(tri_rows, ref_rows))
    result["triton_vs_torch_max_abs"] = float((tri_rows.float() - ref_rows.float()).abs().max())

    # component timings
    h_tri = moe.grouped_gate_up_act(xs, w13, plan.expert_offsets, schedule=plan.schedule)
    result["triton_gate_up_act_ms"] = _time(
        lambda: moe.grouped_gate_up_act(xs, w13, plan.expert_offsets, schedule=plan.schedule),
        iters,
    )
    result["triton_down_ms"] = _time(
        lambda: moe.grouped_down(h_tri, w2, plan.expert_offsets, schedule=plan.schedule), iters
    )
    result["torch_gate_up_gemm_ms"] = _time(lambda: torch._grouped_mm(xs, w13_t, offs=offs), iters)
    result["torch_down_gemm_ms"] = _time(lambda: torch._grouped_mm(h_tri, w2_t, offs=offs), iters)

    if sglang is not None:
        w13_hf = w13.permute(0, 2, 1, 3).reshape(E, 2 * F, D).contiguous()
        counts = (plan.expert_offsets[1:] - plan.expert_offsets[:-1]).contiguous()
        token_offs = plan.expert_offsets.contiguous()
        block_m = 16 if tokens <= 64 else sglang.BLOCK_SIZE_M
        block_offs, schedule = sglang.compute_expert_block_metadata(
            counts, rows, block_size_m=block_m
        )

        def sg_gemm(a, b):
            return sglang.grouped_gemm_triton(
                a, b, E, counts, token_offs, block_offs, schedule, block_size_m=block_m
            )

        result["sglang_block_m"] = block_m
        result["sglang_gate_up_gemm_ms"] = _time(lambda: sg_gemm(xs, w13_hf), iters)
        result["sglang_down_gemm_ms"] = _time(lambda: sg_gemm(h_tri, w2), iters)
        sg_pre = sg_gemm(xs, w13_hf)
        tri_pre = torch._grouped_mm(xs, w13_t, offs=offs)
        sg_pre_stacked = sg_pre.view(rows, F, 2).permute(0, 2, 1).reshape(rows, 2 * F)
        result["sglang_vs_torch_gate_up_bitwise"] = bool(torch.equal(sg_pre_stacked, tri_pre))

    if tokens <= scalar_max_tokens:
        from rl_engine.backends.extension import _C

        if _C is not None and hasattr(_C, "inkling2_grouped_gemm_forward"):
            from rl_engine.models.inkling2.grouped_gemm import grouped_expert_gemm_cuda

            row_expert = torch.repeat_interleave(
                torch.arange(E, device=DEV),
                (plan.expert_offsets[1:] - plan.expert_offsets[:-1]).long(),
            )
            w13_flat = w13.reshape(E, 2 * F, D)

            def scalar_fwd():
                h = _act(grouped_expert_gemm_cuda(xs, row_expert, w13_flat))
                return grouped_expert_gemm_cuda(h, row_expert, w2)

            result["scalar_c_fwd_ms"] = _time(scalar_fwd, max(2, iters // 4), warmup=1)

            def scalar_fwd_bwd():
                xs_ = xs.detach().requires_grad_()
                w13_ = w13_flat.detach().requires_grad_()
                w2_ = w2.detach().requires_grad_()
                h = _act(grouped_expert_gemm_cuda(xs_, row_expert, w13_))
                grouped_expert_gemm_cuda(h, row_expert, w2_).backward(ref_rows)

            result["scalar_c_fwd_bwd_ms"] = _time(scalar_fwd_bwd, max(2, iters // 4), warmup=1)

    # ---- forward + backward ---------------------------------------------
    dy = torch.randn_like(ref_rows)
    x_g = x.detach().requires_grad_()
    w13_g = w13.detach().requires_grad_()
    w2_g = w2.detach().requires_grad_()

    def _clear(*tensors):
        for tensor in tensors:
            tensor.grad = None

    def triton_fwd_bwd():
        _clear(x_g, w13_g, w2_g)
        out, _ = moe.routed_expert_mlp(x_g, ids, w13_g, w2_g, plan=plan)
        out.backward(dy)

    def torch_fwd_bwd():
        _clear(x_g, w13_g, w2_g)
        xs_ = x_g.index_select(0, plan.row_token.long())
        h = _act(torch._grouped_mm(xs_, w13_g.reshape(E, 2 * F, D).transpose(1, 2), offs=offs))
        torch._grouped_mm(h, w2_g.transpose(1, 2), offs=offs).backward(dy)

    result["triton_fwd_bwd_ms"] = _time(triton_fwd_bwd, iters)
    result["torch_fwd_bwd_ms"] = _time(torch_fwd_bwd, iters)
    # GEMM-only backward components (activation excluded on both sides)
    from rl_engine.backends.shared.triton.moe import inkling2_moe as kernels

    w13_flat = w13.reshape(E, 2 * F, D)
    pre = torch._grouped_mm(xs, w13_t, offs=offs)
    result["triton_bwd_gemms_ms"] = _time(
        lambda: (
            kernels.grouped_gemm(dy, w2, plan.schedule, rows, weight_layout="kn"),
            kernels.grouped_wgrad(dy, h_tri, plan.expert_offsets, out_dtype=torch.bfloat16),
            kernels.grouped_gemm(pre, w13_flat, plan.schedule, rows, weight_layout="kn"),
            kernels.grouped_wgrad(pre, xs, plan.expert_offsets, out_dtype=torch.bfloat16),
        ),
        iters,
    )
    result["torch_bwd_gemms_ms"] = _time(
        lambda: (
            torch._grouped_mm(dy, w2, offs=offs),
            torch._grouped_mm(dy.t(), h_tri, offs=offs),
            torch._grouped_mm(pre, w13_flat, offs=offs),
            torch._grouped_mm(pre.t(), xs, offs=offs),
        ),
        iters,
    )

    # ---- router -----------------------------------------------------------
    result["triton_router_fwd_ms"] = _time(lambda: moe.router_gate_logits(x, gate), iters)
    result["torch_router_fwd_ms"] = _time(
        lambda: torch.mm(x, gate.T, out_dtype=torch.float32), iters
    )
    gate_g = gate.detach().requires_grad_()
    d_logits = torch.randn(tokens, E, device=DEV)

    def triton_router_bwd():
        _clear(x_g, gate_g)
        moe.router_gate_logits(x_g, gate_g).backward(d_logits)

    def torch_router_fp32_bwd():
        _clear(x_g, gate_g)
        torch.mm(x_g.float(), gate_g.float().T).backward(d_logits)

    def torch_hi_mid_lo_router(pieces: int):
        # TorchTitan HiMidLoLinear: BF16 forward with FP32 output; the FP32
        # output gradient is split into BF16 pieces for the backward GEMMs.
        def run():
            torch.mm(x, gate.T, out_dtype=torch.float32)
            rest, parts = d_logits, []
            for _ in range(pieces):
                part = rest.bfloat16()
                parts.append(part)
                rest = rest - part.float()
            sum(torch.mm(p, gate, out_dtype=torch.float32) for p in parts).bfloat16()
            sum(torch.mm(p.T, x, out_dtype=torch.float32) for p in parts)

        return run

    result["triton_router_fwd_bwd_ms"] = _time(triton_router_bwd, iters)
    result["torch_fp32_router_fwd_bwd_ms"] = _time(torch_router_fp32_bwd, iters)
    result["torch_hi_mid_router_fwd_bwd_ms"] = _time(torch_hi_mid_lo_router(2), iters)
    result["torch_hi_mid_lo_router_fwd_bwd_ms"] = _time(torch_hi_mid_lo_router(3), iters)
    return result


def bench_ep8_local(tokens_per_rank: int, iters: int) -> dict:
    """One EP8 rank: 16 local experts receive ``tokens * 8`` rows on average."""
    local_experts = E // 8
    rows = tokens_per_rank * TOP_K
    gen = torch.Generator(device=DEV).manual_seed(1)
    xs = (torch.randn(rows, D, device=DEV, generator=gen) * 0.5).bfloat16()
    w13 = (torch.randn(local_experts, 2, F, D, device=DEV, generator=gen) * 0.02).bfloat16()
    w2 = (torch.randn(local_experts, D, F, device=DEV, generator=gen) * 0.02).bfloat16()
    owner = torch.randint(0, local_experts, (rows,), device=DEV, generator=gen).sort().values
    offsets = torch.searchsorted(owner, torch.arange(local_experts + 1, device=DEV)).to(torch.int32)
    offs = offsets[1:].contiguous()
    dy = torch.randn(rows, D, device=DEV, generator=gen).bfloat16()
    result: dict = {
        "case": f"EP8 rank, T={tokens_per_rank}",
        "tokens": tokens_per_rank,
        "rows": rows,
    }

    xs_g = xs.detach().requires_grad_()
    w13_g = w13.detach().requires_grad_()
    w2_g = w2.detach().requires_grad_()
    sched = moe._offsets_schedule(offsets, rows)

    def triton_fwd():
        h = moe.grouped_gate_up_act(xs, w13, offsets, schedule=sched)
        return moe.grouped_down(h, w2, offsets, schedule=sched)

    def torch_fwd():
        h = _act(
            torch._grouped_mm(xs, w13.reshape(local_experts, 2 * F, D).transpose(1, 2), offs=offs)
        )
        return torch._grouped_mm(h, w2.transpose(1, 2), offs=offs)

    def triton_fwd_bwd():
        for tensor in (xs_g, w13_g, w2_g):
            tensor.grad = None
        h = moe.grouped_gate_up_act(xs_g, w13_g, offsets, schedule=sched)
        moe.grouped_down(h, w2_g, offsets, schedule=sched).backward(dy)

    def torch_fwd_bwd():
        for tensor in (xs_g, w13_g, w2_g):
            tensor.grad = None
        h = _act(
            torch._grouped_mm(
                xs_g, w13_g.reshape(local_experts, 2 * F, D).transpose(1, 2), offs=offs
            )
        )
        torch._grouped_mm(h, w2_g.transpose(1, 2), offs=offs).backward(dy)

    result["triton_fwd_ms"] = _time(triton_fwd, iters)
    result["torch_fwd_ms"] = _time(torch_fwd, iters)
    result["triton_vs_torch_bitwise"] = bool(torch.equal(triton_fwd(), torch_fwd()))
    result["triton_fwd_bwd_ms"] = _time(triton_fwd_bwd, iters)
    result["torch_fwd_bwd_ms"] = _time(torch_fwd_bwd, iters)
    flops = 2 * rows * D * 3 * F
    result["triton_fwd_tflops"] = flops / result["triton_fwd_ms"] / 1e9
    result["torch_fwd_tflops"] = flops / result["torch_fwd_ms"] / 1e9
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[64, 1024, 4096, 16384])
    parser.add_argument("--ep8-tokens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--sglang-moe-file", default=None)
    parser.add_argument("--scalar-max-tokens", type=int, default=1024)
    parser.add_argument("--out", default="inkling2_moe_bench.json")
    args = parser.parse_args()

    sglang = _load_sglang(args.sglang_moe_file) if args.sglang_moe_file else None
    results = [bench_ep1(t, args.iters, sglang, args.scalar_max_tokens) for t in args.tokens]
    results += [bench_ep8_local(t, args.iters) for t in args.ep8_tokens]
    meta = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": __import__("triton").__version__,
        "contract": moe.ARITHMETIC_CONTRACT,
    }
    Path(args.out).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print(json.dumps(meta))
    for row in results:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
