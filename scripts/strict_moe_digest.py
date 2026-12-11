# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Digests of ``strict_moe_forward`` on fixed inputs, to compare two environments (#872 task 25).

Rollout and training may run in different images (for example vLLM with torch 2.10 / CUDA 12.9
and Megatron with torch 2.14 / CUDA 13.0). They share the strict MoE bits only if this script
prints the same digests in both. Inputs are generated on the CPU from fixed seeds, so they are
identical everywhere; the forward (hidden, ids, gates, logits) and the backward (input, router
and expert gradients for a fixed upstream gradient) are hashed per token count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

H, F, E, K = 256, 128, 16, 4
TOKENS = (1, 7, 64, 256, 1024)


def _digest(t) -> str:  # type: ignore[no-untyped-def]
    import torch

    t = t.detach().contiguous().cpu()
    raw = t.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="another run's JSON: report equal digests")
    args = parser.parse_args(argv)

    import torch

    from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward, strict_moe_provenance
    from rl_engine.contracts.moe_hybrid import RouterSpec

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    spec = RouterSpec(num_experts=E, top_k=K)

    def randn(*shape: int, seed: int, scale: float = 1.0) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return (torch.randn(*shape, generator=gen) * scale).bfloat16().cuda()

    router = randn(E, H, seed=1, scale=H**-0.5)
    w13 = randn(E, 2 * F, H, seed=2, scale=H**-0.5)
    w2 = randn(E, H, F, seed=3, scale=F**-0.5)
    report: dict = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "capability": list(torch.cuda.get_device_capability()),
        "provenance": strict_moe_provenance(),
        "digests": {},
    }
    for tokens in TOKENS:
        hidden = randn(tokens, H, seed=100 + tokens).requires_grad_(True)
        params = [p.clone().requires_grad_(True) for p in (router, w13, w2)]
        out = strict_moe_forward(hidden, params[0], params[1], params[2], spec)
        out.hidden.backward(randn(tokens, H, seed=200 + tokens))
        report["digests"][str(tokens)] = {
            "hidden": _digest(out.hidden),
            "topk_ids": _digest(out.topk_ids),
            "gates": _digest(out.gate_weights),
            "logits": _digest(out.router_logits),
            "d_hidden": _digest(hidden.grad),
            "d_router": _digest(params[0].grad),
            "d_w13": _digest(params[1].grad),
            "d_w2": _digest(params[2].grad),
        }
    if args.compare is not None:
        other = json.loads(args.compare.read_text())["digests"]
        equal = {
            n: [k for k, v in d.items() if other.get(n, {}).get(k) == v]
            for n, d in report["digests"].items()
        }
        report["compare"] = {
            "other": args.compare.name,
            "equal": {n: len(v) for n, v in equal.items()},
            "of": len(next(iter(report["digests"].values()))),
            "differs": {
                n: sorted(set(report["digests"][n]) - set(v))
                for n, v in equal.items()
                if len(v) < 8
            },
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report.get("compare", {"tokens": list(report["digests"])})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
