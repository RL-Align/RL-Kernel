# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Isolate Qwen4 HC projection drift with a common BF16 gate.

Run python -m tools.validation.operators.check_qwen4_hc_projection OUT --tokens 33
on SM80+ with CUDA profiling available. Use --inputs FILE instead for a captured
unpacked first mix. --split evaluates each row separately and can be slow.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from rl_engine.ops.mhc.qwen4_hc import qwen4_hc_lowrank_mix
from rl_engine.reference.mhc.qwen4_hc import HIDDEN, RANK, STREAMS, WIDTH
from rl_engine.validation.common.tensor_comparison import raw_mismatch_stats


def veomni(x, logits):
    """VeOmni 3336c403, Qwen4ExpTextGatedResidual.forward, after the up projection."""
    return (logits.sigmoid() * x).unflatten(-1, (STREAMS, HIDDEN)).mean(-2)


def delta(a, b):
    if (
        a.dtype != torch.bfloat16
        or b.dtype != torch.bfloat16
        or a.shape != b.shape
        or a.device != b.device
    ):
        raise ValueError("Expected matching BF16 tensors")
    if not a.isfinite().all() or not b.isfinite().all():
        raise ValueError("Nonfinite HC result")
    stats = raw_mismatch_stats(a, b)
    return dict(
        changed=stats["mismatched_elements"],
        words=a.numel(),
        max_abs=float((a.float() - b.float()).abs().max()),
    )


def stages(x, down, up, *, linear, silu):
    """Cross one provider boundary at a time without changing the BF16 gate."""
    if (
        x.ndim != 2
        or x.shape[1] != WIDTH
        or not len(x)
        or down.shape != (RANK, WIDTH)
        or up.shape != (WIDTH, RANK)
        or any(
            t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
            for t in (x, down, up)
        )
    ):
        raise ValueError("Expected contiguous BF16 operands with 256 unpacked down rows")
    eager_down = F.linear(x, down)
    fixed_down = linear(x, down)
    eager_low = F.silu(eager_down / STREAMS)
    fixed_low = silu(fixed_down)
    crossed = silu(eager_down)
    return dict(
        eager_down=eager_down,
        fixed_down=fixed_down,
        eager_low=eager_low,
        fixed_low=fixed_low,
        fixed_low_eager_down=crossed,
        eager_low_fixed_down=F.silu(fixed_down / STREAMS),
        eager_up=F.linear(eager_low, up),
        fixed_up=linear(fixed_low, up),
        fixed_up_eager_low=linear(eager_low, up),
        eager_up_fixed_low=F.linear(fixed_low, up),
        fixed_up_eager_down=linear(crossed, up),
    )


def diagnostics(x, s):
    pairs = {
        "down": ("fixed_down", "eager_down"),
        "silu_total": ("fixed_low", "eager_low"),
        "silu_same_eager_input": ("fixed_low_eager_down", "eager_low"),
        "silu_same_fixed_input": ("fixed_low", "eager_low_fixed_down"),
        "up_total": ("fixed_up", "eager_up"),
        "up_same_eager_input": ("fixed_up_eager_low", "eager_up"),
        "up_same_fixed_input": ("fixed_up", "eager_up_fixed_low"),
    }
    result = {key: delta(s[a], s[b]) for key, (a, b) in pairs.items()}
    baseline = veomni(x, s["eager_up"])
    for name in ("fixed_up", "fixed_up_eager_down", "fixed_up_eager_low", "eager_up_fixed_low"):
        result["mix_" + name] = delta(veomni(x, s[name]), baseline)
    return result


def gradients(x, down, up, *, silu, up_linear):
    """Hold eager down and the BF16 gate fixed for the two backward passes."""
    inputs = tuple(t.detach().requires_grad_() for t in (x, down, up))
    dy = (
        torch.randn(len(x), HIDDEN, generator=torch.Generator().manual_seed(923))
        .bfloat16()
        .to(x.device)
    )

    def run(act, linear):
        a, w, u = inputs
        y = veomni(a, linear(act(F.linear(a, w)), u))
        return (y.detach(), *torch.autograd.grad(y, inputs, dy))

    ref = run(lambda t: F.silu(t / STREAMS), F.linear)
    test = run(silu, up_linear)
    again = run(silu, up_linear)
    if any(delta(a, b)["changed"] for a, b in zip(test, again, strict=True)):
        raise RuntimeError("Unstable output or gradients")
    return {
        key: delta(a, b) for key, a, b in zip(("mix", "dx", "ddown", "dup"), test, ref, strict=True)
    }


def accumulator_control(x, w, s):
    """Changing the output type may change the generated kernel. Check the recast."""
    from rl_engine.backends.shared.triton.gemm.det_gemm import _det_gemm_fp32_kernel

    out = x.new_empty((len(x), RANK), dtype=torch.float32)
    b = w.t()
    _det_gemm_fp32_kernel[((len(x) + 31) // 32, RANK // 32)](
        x,
        b,
        out,
        len(x),
        RANK,
        WIDTH,
        *x.stride(),
        *b.stride(),
        *out.stride(),
        BLOCK_M=32,
        BLOCK_N=32,
        BLOCK_K=64,
        PROMOTE_INPUTS=False,
        num_warps=4,
        num_stages=4,
    )
    s["fixed_fp32_control"] = out
    results = {"fixed_recast": delta(out.bfloat16(), s["fixed_down"])}
    try:
        eager = torch.mm(x, b, out_dtype=torch.float32)
    except (TypeError, NotImplementedError) as error:
        results["eager_control_unavailable"] = str(error)
    else:
        s["eager_fp32_control"] = eager
        results["eager_recast"] = delta(eager.bfloat16(), s["eager_down"])
    return results


def require_launch(events):
    names = [e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    if (
        sum("_det_gemm_fp32_kernel" in n for n in names) < 4
        or sum("_down_silu_forward" in n for n in names) < 2
    ):
        raise RuntimeError("Missing CUDA projection or SiLU launches")
    return names


def split_rows(x, fn):
    """Change only the token dimension, preserving the row order."""
    full = fn(x)
    single = torch.cat([fn(row) for row in x.split(1)])
    result = delta(full, single)
    result["rows"] = int((full.view(torch.int16) != single.view(torch.int16)).any(dim=1).sum())
    return result


def batch_controls(x, w, u, *, linear, silu):
    """Compare the down GEMMs separately from their downstream effects."""

    def eager(a):
        low = F.silu(F.linear(a, w) / STREAMS)
        return veomni(a, F.linear(low, u))

    def crossed(a):
        return veomni(a, linear(silu(F.linear(a, w)), u))

    return {
        "fixed_down": split_rows(x, lambda a: linear(a, w)),
        "eager_down": split_rows(x, lambda a: F.linear(a, w)),
        "public_mix": split_rows(x, lambda a: qwen4_hc_lowrank_mix(a, w, u)[0]),
        "eager_mix": split_rows(x, eager),
        "eager_down_fixed_up": split_rows(x, crossed),
    }


def synthetic(tokens, device):
    if tokens <= 0:
        raise ValueError("Expected a positive token count")
    rng = torch.Generator(device=device).manual_seed(923)

    def rand(m, k, scale):
        return (torch.randn(m, k, device=device, generator=rng) * scale).bfloat16()

    return dict(
        normalized=rand(tokens, WIDTH, 1),
        down=rand(RANK, WIDTH, WIDTH**-0.5),
        up=rand(WIDTH, RANK, RANK**-0.5),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--inputs", type=Path, help="BF16 safetensors with normalized, down, up, logits and native"
    )
    source.add_argument("--tokens", type=int, default=33, help="Synthetic rows (seed 923)")
    parser.add_argument(
        "--split", action="store_true", help="Compare batched and single-row outputs"
    )
    parser.add_argument("output", type=Path, help="New directory for stage capture")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability()[0] < 8
    ):
        raise RuntimeError("NVIDIA SM80+ required")
    import triton

    from rl_engine.backends.cuda.mhc.qwen4_hc import down_silu_cuda, linear_cuda

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = (
        load_file(str(args.inputs), device="cuda")
        if args.inputs
        else synthetic(args.tokens, "cuda")
    )
    x, w, u = (data[k] for k in ("normalized", "down", "up"))

    def silu(t):
        return down_silu_cuda(t)[0]

    def run():
        return stages(x, w, u, linear=linear_cuda, silu=silu)

    warm = run()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as p:
        s = run()
        torch.cuda.synchronize()
    names = require_launch(p.events())
    if any(delta(v, warm[k])["changed"] for k, v in s.items()):
        raise RuntimeError("Stage repeat mismatch")
    if args.inputs and (
        delta(s["eager_up"], data["logits"])["changed"]
        or delta(veomni(x, s["eager_up"]), data["native"])["changed"]
    ):
        raise RuntimeError("Pinned VeOmni export mismatch")
    report = dict(
        source="capture" if args.inputs else "synthetic",
        cuda=torch.version.cuda,
        tokens=len(x),
        torch=torch.__version__,
        triton=triton.__version__,
        gpu=torch.cuda.get_device_name(),
        kernels=names,
        stages=diagnostics(x, s),
        accumulator_controls=accumulator_control(x, w, s),
        down_positions=(s["eager_down"].view(torch.int16) != s["fixed_down"].view(torch.int16))
        .nonzero()
        .tolist(),
        mix_positions=(
            veomni(x, s["fixed_up"]).view(torch.int16) != veomni(x, s["eager_up"]).view(torch.int16)
        )
        .nonzero()
        .tolist(),
        gradients=gradients(x, w, u, silu=silu, up_linear=linear_cuda),
    )
    if args.split:
        report["split"] = batch_controls(x, w, u, linear=linear_cuda, silu=silu)
    args.output.mkdir(parents=True, exist_ok=False)
    save_file(
        {k: v.contiguous().clone() for k, v in s.items()}, str(args.output / "stages.safetensors")
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
