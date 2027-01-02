# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row 30 reduced FSDP2 probe. Run with torchrun on one host at 1, 2 and 4 ranks."""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.longcat_video_avatar.lora_target_map import TrainingLoRA
from rl_engine.models.longcat_video_avatar.masked_flow_objective import MaskedFlowObjective
from rl_engine.models.longcat_video_avatar.optimizer_step import make_adamw
from rl_engine.models.longcat_video_avatar.video_latent_layout import VideoLatentLayout

from .fixture_comparators import measure_fixture
from .strict_profile import read_flags, read_identity

LAYOUT = VideoLatentLayout(frames=9, height=32, width=32)
SAMPLES = (0, 1, 2, 3)


class ReducedBlock(nn.Module):
    """Temporary residual projection until row 19 lands."""

    def __init__(self):
        super().__init__()
        self.base = nn.Linear(64, 64, dtype=torch.bfloat16).requires_grad_(False)
        self.adapter = TrainingLoRA(self.base.weight)
        nn.init.normal_(self.adapter.b, std=0.02)

    def forward(self, x):
        return x + self.base(x) + self.adapter(x)


def check_assignment(actual, size):
    recorded = {1: [SAMPLES], 2: [(0, 2), (1, 3)], 4: [(0,), (1,), (2,), (3,)]}
    if (
        size not in recorded
        or actual != recorded[size]
        or any(type(i) is not int for ids in actual for i in ids)
    ):
        raise ValueError("sample-to-rank map differs from the recorded layout")


def fixture(device):
    generator = torch.Generator().manual_seed(42)
    clean, noise = torch.randn(2, 4, *LAYOUT.latent_shape, generator=generator).to(device)
    sigma = torch.tensor([0.1, 0.35, 0.6, 0.85])
    fixed = LAYOUT.first_frame_mask(1)
    return [
        MaskedFlowObjective(clean[i : i + 1], noise[i : i + 1], sigma[i], fixed) for i in SAMPLES
    ]


def full(tensor):
    value = tensor.detach()
    if isinstance(value, DTensor):
        value = value.full_tensor()
    return value.to(device="cpu", copy=True)


def step(samples, ids, mesh=None):
    torch.random.default_generator.manual_seed(17)
    device = samples[0].noisy.device
    blocks = nn.Sequential(ReducedBlock(), ReducedBlock()).to(device)
    head = nn.Linear(64, 64, dtype=torch.bfloat16).requires_grad_(False).to(device)
    # Ensure the reference actually exercises global clipping.
    head.weight.mul_(4)
    if mesh is not None:
        for block in blocks:
            fully_shard(block, mesh=mesh)
            if device.type == "cpu":
                # Gloo in PyTorch 2.8 sums reduce-scatter even for AVG. Let FSDP divide.
                block.set_force_sum_reduction_for_comms(True)

    adapters = {str(i): block.adapter for i, block in enumerate(blocks)}
    opt = make_adamw(adapters, len(SAMPLES))
    group = opt.param_groups[0]
    factors = dict(zip(group["param_names"], group["params"], strict=True))
    if mesh is not None and not all(
        isinstance(p, DTensor) and p.placements[0].is_shard() for p in factors.values()
    ):
        raise ValueError("expected sharded training factors")
    start = {k: full(p) for k, p in factors.items()}
    for i in ids:
        objective = samples[i]
        x = LAYOUT.pack(objective.noisy).bfloat16()
        prediction = LAYOUT.unpack(head(blocks(x))).float()
        # FSDP averages across ranks. Each backward therefore uses the local sample count.
        (objective.loss(prediction) / len(ids)).backward()

    result = {f"grad/{k}": full(p.grad) for k, p in factors.items()}
    norm = nn.utils.clip_grad_norm_(group["params"], group["max_norm"])
    result["norm"] = full(norm)
    result.update({f"clipped/{k}": full(p.grad) for k, p in factors.items()})
    opt.step()
    result.update({f"update/{k}": full(p) - start[k] for k, p in factors.items()})
    return result


def compare(actual, reference):
    factors = ("0.a", "0.b", "1.a", "1.b")
    stages = ("grad", "clipped", "update")
    required = {"norm"} | {f"{stage}/{k}" for stage in stages for k in factors}
    if actual.keys() != required or reference.keys() != required:
        raise ValueError("missing or unexpected FSDP evidence")
    if reference["norm"].item() <= 1:
        raise ValueError("fixture must exercise global clipping")
    tier = resolve_tolerance(
        load_contract(), judgment="gradient_accuracy", op_class="reduction", dtype=torch.float32
    )
    metrics = {}
    for key, expected in reference.items():
        value = actual[key]
        if value.dtype != torch.float32 or expected.dtype != torch.float32:
            raise ValueError(f"expected FP32 evidence at {key}")
        metrics[key] = asdict(measure_fixture(value, expected, stream=key, boundary="fsdp"))
        scale = expected.square().mean().sqrt()
        if not scale:
            raise ValueError(f"silent reference at {key}")
        torch.testing.assert_close(
            value / scale,
            expected / scale,
            atol=tier.atol,
            rtol=tier.rtol,
            msg=lambda m, name=key: f"{name}: {m}",
        )
    return metrics


def digest(values):
    h = hashlib.sha256()
    for name, x in sorted(values.items()):
        h.update(f"{name}:{x.dtype}:{tuple(x.shape)}".encode())
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def probe(device):
    size = dist.get_world_size()
    ids = SAMPLES[dist.get_rank() :: size]
    actual = [None] * size
    dist.all_gather_object(actual, ids)
    check_assignment(actual, size)
    mesh = init_device_mesh(device.type, (size,))
    samples = fixture(device)
    reference = step(samples, SAMPLES)
    candidate = step(samples, ids, mesh)
    repeated = step(samples, ids, mesh)
    signature, repeat = digest(candidate), digest(repeated)
    if signature != repeat:
        raise ValueError("FSDP repeat differs within layout")
    metrics = compare(candidate, reference)
    identity = read_identity(device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    ranks = [None] * size
    dist.all_gather_object(ranks, (identity, signature, peak))
    if any((card, result) != (identity, signature) for card, result, _ in ranks):
        raise ValueError("device profile or gathered result differs across ranks")
    report = dict(
        identity=identity,
        flags=read_flags(),
        samples=actual,
        fixture="row30-stand-in-v1",
        model_seed=17,
        data_seed=42,
        peak_bytes=[p for _, _, p in ranks],
        reference=digest(reference),
        result=signature,
        repeat=repeat,
        global_norm=candidate["norm"].item(),
        metrics=metrics,
    )
    return report, reference, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--out", type=Path, required=True, help="report stem for .json and .pt")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.cuda.reset_peak_memory_stats()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        report, reference, candidate = probe(device)
        if dist.get_rank() == 0:
            torch.save(
                {"reference": reference, "candidate": candidate}, args.out.with_suffix(".pt")
            )
            args.out.with_suffix(".json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
