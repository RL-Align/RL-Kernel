# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-input G7 probe on one MoE layer: expert-GEMM row-invariance, combine order, cost.

One Qwen3-30B-A3B-shaped MoE layer (H=2048, FFN=768, E=128, K=8) with synthetic BF16
weights. Routing uses the G6 FP32 reference. Expert outputs are computed with one backend:

* ``det``   RL-Kernel ``det_gemm_linear`` per expert (``RL_KERNEL_DET_GEMM_BACKEND`` picks
  ``sm90`` or ``cublaslt_nosplitk``; both SM90 only). Gated: strict G7 requires it.
* ``torch`` ``torch.mm`` per expert (native cuBLAS). Recorded, not gated.
* ``vllm``  vLLM ``fused_experts`` (Triton fused MoE). Recorded, not gated.

Checks:

* run_to_run: the full batch twice, bitwise;
* row_invariance: probe tokens alone vs inside larger batches (other tokens change every
  expert's row count) and in reversed order; expert outputs per (token, slot) and the
  ordered FP32 combine (``reference_combine``) must not change;
* stage report (recorded): a native training-like path (FP32 router logits, unordered
  BF16 ``index_add_`` combine) vs a native rollout-like path (BF16 router logits, BF16
  slot sum), compared stage by stage with ``compare_moe_layer``;
* timing: median ms of one layer forward (route + experts + combine) per token count.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl_engine.contracts.moe_hybrid import RouterSpec, reference_combine, reference_route
from rl_engine.validation.common.bitwise import summarize_diff
from rl_engine.validation.common.moe_comparison import MoELayerCapture, compare_moe_layer

ExpertFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class Layer:
    def __init__(self, hidden: int, ffn: int, experts: int, device: torch.device, seed: int):
        gen = torch.Generator().manual_seed(seed)
        scale = hidden**-0.5
        self.w13 = (torch.randn(experts, 2 * ffn, hidden, generator=gen) * scale).bfloat16()
        self.w2 = (torch.randn(experts, hidden, ffn, generator=gen) * ffn**-0.5).bfloat16()
        self.router = (torch.randn(experts, hidden, generator=gen) * scale).bfloat16()
        self.w13, self.w2, self.router = (
            t.to(device).contiguous() for t in (self.w13, self.w2, self.router)
        )
        self.ffn = ffn
        self.experts = experts


def make_hidden(tokens: int, hidden: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(tokens, hidden, generator=gen).bfloat16().to(device)


def router_logits_fp32(layer: Layer, hidden: torch.Tensor) -> torch.Tensor:
    # Routing only defines the batch composition (FP64 on CPU); probe-token logits are
    # computed once and reused, so the probe routes never depend on the batch.
    return (hidden.double().cpu() @ layer.router.double().cpu().t()).float().to(hidden.device)


def _gemm_det(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_linear

    return det_gemm_linear(a.contiguous(), weight)


def _gemm_torch(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.mm(a, weight.t())


def _swiglu(gate_up: torch.Tensor, ffn: int) -> torch.Tensor:
    gate, up = gate_up.float().split(ffn, dim=-1)
    return (torch.nn.functional.silu(gate) * up).bfloat16()


def looped_expert_outputs(
    layer: Layer, hidden: torch.Tensor, ids: torch.Tensor, gemm: ExpertFn
) -> torch.Tensor:
    """Unweighted expert output per (token, slot), ``[T, K, H]``; rows in (expert, token, slot)."""
    tokens, k = ids.shape
    flat = ids.flatten()
    order = torch.argsort(flat * tokens * k + torch.arange(flat.numel(), device=flat.device))
    out = torch.empty(tokens * k, hidden.shape[1], dtype=hidden.dtype, device=hidden.device)
    counts = torch.bincount(flat, minlength=layer.experts).tolist()
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        rows = order[start : start + count]
        x = hidden[rows // k]
        act = _swiglu(gemm(x, layer.w13[expert]), layer.ffn)
        out[rows] = gemm(act, layer.w2[expert])
        start += count
    return out.view(tokens, k, -1)


def vllm_expert_outputs(layer: Layer, hidden: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe import fused_experts

    ones = torch.ones(ids.shape[0], 1, dtype=torch.float32, device=hidden.device)
    slots = [
        fused_experts(hidden, layer.w13, layer.w2, ones, ids[:, s : s + 1].to(torch.int32))
        for s in range(ids.shape[1])
    ]
    return torch.stack(slots, dim=1)


def expert_fn(backend: str, layer: Layer) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if backend == "det":
        return lambda h, ids: looped_expert_outputs(layer, h, ids, _gemm_det)
    if backend == "torch":
        return lambda h, ids: looped_expert_outputs(layer, h, ids, _gemm_torch)
    if backend == "vllm":
        return lambda h, ids: vllm_expert_outputs(layer, h, ids)
    raise ValueError(backend)


def _diff(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    return summarize_diff(a.cpu(), b.cpu()).to_dict()


def run_checks(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    layer = Layer(args.hidden, args.ffn, args.num_experts, device, seed=872)
    spec = RouterSpec(num_experts=args.num_experts, top_k=args.top_k)
    experts = expert_fn(args.experts, layer)

    def route_logits(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return reference_route(logits, spec)

    def route(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return route_logits(router_logits_fp32(layer, hidden))

    report: dict[str, Any] = {}
    # run_to_run
    big = make_hidden(args.tokens, args.hidden, 1, device)
    ids, weights = route(big)
    first = experts(big, ids)
    second = experts(big, ids)
    report["run_to_run"] = _diff(first, second)

    # row_invariance: probe tokens alone, appended to a batch, reversed inside a larger batch
    probe = make_hidden(args.probe_tokens, args.hidden, 2, device)
    p_logits = router_logits_fp32(layer, probe)
    p_ids, p_w = route_logits(p_logits)
    alone = experts(probe, p_ids)
    cases: dict[str, Any] = {}
    for name, other_tokens, reverse in (
        ("appended_to_batch", args.tokens, False),
        ("reversed_in_large_batch", 4 * args.tokens, True),
    ):
        other = make_hidden(other_tokens, args.hidden, 3, device)
        batch = torch.cat([other, probe])
        # Probe logits are reused, so probe routes are identical by construction.
        b_ids, _ = route_logits(torch.cat([router_logits_fp32(layer, other), p_logits]))
        if reverse:
            batch, b_ids = batch.flip(0), b_ids.flip(0)
        out = experts(batch, b_ids)
        rows = torch.arange(other_tokens, other_tokens + args.probe_tokens, device=device)
        if reverse:
            rows = batch.shape[0] - 1 - rows
        got = out[rows]
        if not torch.equal(b_ids[rows], p_ids):
            raise RuntimeError("probe routes changed with batch composition; routing is broken")
        ref_combined = reference_combine(alone, p_w, torch.bfloat16)
        cand_combined = reference_combine(got, p_w, torch.bfloat16)
        cases[name] = {
            "expert_outputs": _diff(alone, got),
            "ordered_combine": _diff(ref_combined, cand_combined),
            "stage_counts": compare_moe_layer(
                MoELayerCapture(p_ids.cpu(), p_w.cpu(), alone.cpu(), ref_combined.cpu()),
                MoELayerCapture(p_ids.cpu(), p_w.cpu(), got.cpu(), cand_combined.cpu()),
            ).first_stage_counts,
        }
    report["row_invariance"] = cases

    # stage report: native train-like vs native rollout-like (recorded)
    if args.stage_report:
        report["native_train_vs_rollout"] = native_stage_report(
            layer, big[: args.probe_tokens * 16], spec, experts
        )

    report["timing_ms"] = timing(args, layer, spec, experts, device)
    return report


def native_stage_report(
    layer: Layer,
    hidden: torch.Tensor,
    spec: RouterSpec,
    experts: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> dict[str, Any]:
    tokens = hidden.shape[0]
    # Training-like (Megatron, moe_router_dtype=fp32): FP32 logits, softmax, topk, renorm,
    # unordered BF16 scatter-add combine.
    train_logits = hidden.float() @ layer.router.float().t()
    probs = torch.softmax(train_logits, dim=-1)
    t_w, t_ids = probs.topk(spec.top_k, dim=-1)
    t_w = t_w / t_w.sum(dim=-1, keepdim=True)
    t_out = experts(hidden, t_ids)
    t_comb = torch.zeros_like(hidden)
    t_comb.index_add_(
        0,
        torch.arange(tokens, device=hidden.device).repeat_interleave(spec.top_k),
        (t_out.float() * t_w.unsqueeze(-1)).bfloat16().flatten(0, 1),
    )
    # Rollout-like (vLLM Qwen3MoE gate): BF16 logits, fused top-k when available.
    r_logits = hidden @ layer.router.t()
    try:
        from vllm.model_executor.layers.fused_moe import fused_topk

        r_w, r_ids, _ = fused_topk(hidden, r_logits, spec.top_k, True)
        topk_backend = "vllm.fused_topk"
    except Exception as exc:  # noqa: BLE001 - recorded, the probe stays usable without vLLM
        r_w, r_ids = torch.softmax(r_logits.float(), dim=-1).topk(spec.top_k, dim=-1)
        r_w = r_w / r_w.sum(dim=-1, keepdim=True)
        topk_backend = f"torch ({type(exc).__name__})"
    r_ids = r_ids.long()
    r_out = experts(hidden, r_ids)
    r_comb = (r_out.float() * r_w.float().unsqueeze(-1)).bfloat16().sum(dim=1)
    diff = compare_moe_layer(
        MoELayerCapture(t_ids.cpu(), t_w.float().cpu(), t_out.cpu(), t_comb.cpu(), probs.cpu()),
        MoELayerCapture(r_ids.cpu(), r_w.float().cpu(), r_out.cpu(), r_comb.cpu()),
        num_experts=spec.num_experts,
    )
    return {"rollout_topk_backend": topk_backend, "tokens": tokens, **diff.to_dict()}


def timing(
    args: argparse.Namespace,
    layer: Layer,
    spec: RouterSpec,
    experts: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for tokens in args.timing_tokens:
        hidden = make_hidden(tokens, args.hidden, 4, device)
        ids, weights = reference_route(router_logits_fp32(layer, hidden), spec)
        samples = []
        for step in range(args.warmup + args.repeats):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            reference_combine(experts(hidden, ids), weights, torch.bfloat16)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if step >= args.warmup:
                samples.append((time.perf_counter() - start) * 1e3)
        results[str(tokens)] = {
            "median": statistics.median(samples),
            "min": min(samples),
            "max": max(samples),
            "repeats": len(samples),
        }
    return results


def environment(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    env: dict[str, Any] = {
        "torch": torch.__version__,
        "device": str(device),
        "git_sha": os.environ.get("RLK_GIT_SHA"),
        "experts": args.experts,
        "shape": {
            "hidden": args.hidden,
            "ffn": args.ffn,
            "num_experts": args.num_experts,
            "top_k": args.top_k,
        },
    }
    if device.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(device)
        env["capability"] = list(torch.cuda.get_device_capability(device))
    if args.experts == "det":
        from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend_id

        env["det_gemm_backend"] = det_gemm_backend_id()
        env["det_gemm_env"] = os.environ.get("RL_KERNEL_DET_GEMM_BACKEND", "auto")
    try:
        from rl_engine.backends.extension import _C

        env["rl_engine_C"] = Path(getattr(_C, "__file__", "") or "").name or None
        marker = getattr(_C, "det_gemm_sm90_compiled", None)
        env["det_gemm_sm90_compiled"] = bool(marker()) if callable(marker) else False
    except Exception as exc:  # noqa: BLE001
        env["rl_engine_C"] = f"unavailable: {type(exc).__name__}"
    try:
        import vllm

        env["vllm"] = vllm.__version__
    except Exception:  # noqa: BLE001
        env["vllm"] = None
    return env


def verdict(experts: str, report: dict[str, Any]) -> dict[str, Any]:
    checks = {"run_to_run": report["run_to_run"]["bitwise"]}
    for name, case in report["row_invariance"].items():
        checks[f"{name}.expert_outputs"] = case["expert_outputs"]["bitwise"]
        checks[f"{name}.ordered_combine"] = case["ordered_combine"]["bitwise"]
    gated = experts == "det"
    return {"gated": gated, "checks": checks, "pass": all(checks.values()) if gated else None}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experts", choices=("det", "torch", "vllm"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--ffn", type=int, default=768)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--probe-tokens", type=int, default=64)
    parser.add_argument(
        "--timing-tokens",
        type=lambda s: [int(v) for v in s.split(",")],
        default=[1024, 8192, 32768],
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--stage-report", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"environment": environment(args, device)}
    try:
        report = run_checks(args, device)
    except Exception as exc:  # noqa: BLE001 - fail closed, keep the reason
        payload["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        payload["verdict"] = {"gated": args.experts == "det", "pass": False}
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(json.dumps(payload["verdict"]), payload["error"])
        return 2
    payload.update(report)
    payload["verdict"] = verdict(args.experts, report)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload["verdict"], sort_keys=True))
    return 1 if payload["verdict"]["pass"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
