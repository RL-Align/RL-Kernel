# SPDX-License-Identifier: Apache-2.0
"""Synthetic single-rank projection + GRPO + entropy + AdamW step, not model training."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rl_engine.reference.loss.grpo_loss import NativeGRPOLossOp
from rl_engine.runtime.registry import kernel_registry
from rl_engine.validation.reports.training_step import TrainingStep


def run(args, name):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    model = torch.nn.Linear(args.hidden, args.vocab, dtype=dtype).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, foreach=False)
    shape = (args.batch, args.seq)
    x = torch.randn(*shape, args.hidden, dtype=dtype).to(device).requires_grad_()
    ids = torch.randint(args.vocab, shape).to(device)
    ref = torch.randn(*shape, args.vocab, dtype=dtype).to(device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    old = torch.full(shape, -float(torch.tensor(args.vocab).log()), device=device)
    adv = torch.randn(args.batch).to(device)
    op = kernel_registry.get_op("chunked_grpo", device)
    baseline = NativeGRPOLossOp()
    samples = []
    for i in range(args.warmup + args.steps):
        timer = TrainingStep(device)
        with timer.region("step"):
            opt.zero_grad(set_to_none=True)
            x.grad = None
            with timer.region("forward"):
                z = model(x)
                with timer.region("logp_entropy_kl_loss"):
                    if name == "chunked":
                        loss = op(
                            z,
                            ids,
                            old,
                            adv,
                            mask,
                            ref_logits=ref,
                            chunk_rows=args.chunk_rows,
                            profiler=timer,
                            beta=0.02,
                            entropy_coef=0.01,
                        ).loss
                    else:
                        with timer.region("entropy"):
                            lp = z.float().log_softmax(-1)
                            entropy = -(lp.exp() * lp).sum(-1).mean()
                        with timer.region("logp_kl_loss"):
                            if name == "rl_kernel":
                                total = baseline.apply(z, ref, ids, old, adv, mask, beta=0.02)[0]
                            else:
                                selected = lp.gather(-1, ids[..., None]).squeeze(-1)
                                other = (
                                    ref.float()
                                    .log_softmax(-1)
                                    .gather(-1, ids[..., None])
                                    .squeeze(-1)
                                )
                                ratio = (selected - old).exp()
                                gap = other - selected
                                total = baseline.reduce_terms(
                                    ratio, gap.exp() - gap - 1, adv, mask, beta=0.02, clip_eps=0.2
                                )[0]
                                del selected, other, ratio, gap
                        loss = total - 0.01 * entropy
                        del total, lp, entropy
            with timer.region("backward"):
                loss.backward()
            with timer.region("optimizer"):
                opt.step()
        report = timer.report(
            parameters=model.parameters(),
            gradients=[x.grad, *(p.grad for p in model.parameters())],
            optimizer=[v for state in opt.state.values() for v in state.values()],
            logits=[z, ref],
            activations=[x],
        )
        if not torch.isfinite(loss).item():
            raise ValueError("non-finite benchmark loss")
        if i >= args.warmup:
            report.update(
                loss=loss.item(), tokens_per_s=1000 * ids.numel() / report["elapsed_ms"]["step"]
            )
            samples.append(report)
        del z, loss
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "npu"], default="npu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    for key, default in dict(
        batch=2, seq=64, hidden=4096, vocab=151936, chunk_rows=8, seed=123, warmup=2, steps=5
    ).items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    parser.add_argument("--output", default="step.json")
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu  # noqa: F401

    results = {}
    for name in ("native", "rl_kernel", "chunked"):
        if args.device == "npu":
            torch.npu.empty_cache()
        samples = run(args, name)
        step = median(s["elapsed_ms"]["step"] for s in samples)
        peak = samples[0]["allocator_bytes"]["max_memory_allocated"]
        if peak is not None:
            peak = max(s["allocator_bytes"]["max_memory_allocated"] for s in samples)
        results[name] = dict(
            samples=samples,
            median_step_ms=step,
            peak_bytes=peak,
            speedup_vs_native=results.get("native", {}).get("median_step_ms", step) / step,
            saved_bytes_vs_native=(
                results.get("native", {}).get("peak_bytes", peak) - peak
                if peak is not None
                else None
            ),
        )
    Path(args.output).write_text(json.dumps(dict(config=vars(args), results=results), indent=2))


if __name__ == "__main__":
    main()
