# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Emit a synthetic Qwen4-shaped QW4-46 route ablation report as JSON."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.ops.moe.route_replay import record_routes
from rl_engine.reference.moe import route_softmax_topk
from rl_engine.validation.ablation.router_r3 import RouterLayerInput, run_router_r3_ablation

QWEN4 = MoERoutingContract(num_experts=256, top_k=8)


def _synthetic_inputs(device: torch.device) -> list[RouterLayerInput]:
    seq_ids = torch.tensor([101, 202])
    cu = torch.tensor([0, 2, 4])
    positions = torch.tensor([[2, 3], [0, 1]], device=device)
    mask = torch.ones_like(positions, dtype=torch.bool)
    layers = []
    for layer in range(4):
        logits = torch.full((4, QWEN4.num_experts), -20.0, device=device, dtype=torch.float32)
        logits[:, :8] = torch.arange(16, 8, -1, device=device, dtype=torch.float32)
        if layer == 2:
            # FP32 chooses expert 8; both scores round to 8.0 in BF16.
            logits[0, 7:9] = logits.new_tensor([8.0, 8.01])
        elif layer == 3:
            # The two tie rules choose different experts at the top-k boundary.
            logits[0, 7:9] = 8.0
        rollout_logits = logits.clone()
        if layer == 1:
            # Force an actual rollout/trainer disagreement for the R3 probe.
            rollout_logits[0, 8] = 9.5
        _, ids = route_softmax_topk(rollout_logits, QWEN4)
        record = record_routes(
            ids.reshape(2, 2, 8), mask, seq_ids, layer, QWEN4, token_positions=positions
        )
        layers.append(RouterLayerInput(logits, seq_ids, cu, positions.flatten(), record))
    return layers


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.device == "cuda" and (torch.version.cuda is None or not torch.cuda.is_available()):
        parser.error("--device cuda requires a CUDA-enabled PyTorch build and a visible GPU")
    device = torch.device(args.device)
    cases = run_router_r3_ablation(_synthetic_inputs(device), QWEN4)
    report = {
        "scope": "synthetic_router_only",
        "backend": "pytorch_reference",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "num_experts": QWEN4.num_experts,
        "top_k": QWEN4.top_k,
        "cases": [asdict(case) for case in cases],
        "not_exercised": ["shared_expert_gate", "selected_token_logprobs", "cross_engine_routes"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
