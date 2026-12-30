# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One adapter update on one GPU and with FSDP, and their comparison (RFC #1209 row 30)."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.fsdp import fully_shard

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.optimizer_step import make_adamw, update_adapter

SampleMap = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class AdapterUpdate:
    """The samples of each rank, and whole CPU tensors by factor name."""

    sample_map: SampleMap
    gradients: dict[str, Tensor]
    norm: Tensor
    clipped: dict[str, Tensor]
    changes: dict[str, Tensor]


def shard_factors(blocks: Iterable[nn.Module]) -> None:
    """Shard the trainable factors of each block over all ranks. Frozen weights stay whole.

    PyTorch 2.7 cannot shard BF16 weights and FP32 factors of one block together.
    """
    for block in blocks:
        frozen = {p for p in block.parameters() if not p.requires_grad}
        fully_shard(block, ignored_params=frozen)


def _gather(tensor: Tensor) -> Tensor:
    whole = tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor
    return whole.detach().cpu()


def run_update(
    model: nn.Module, loss: Callable[[int], Tensor], samples: Sequence[int], **settings: float
) -> AdapterUpdate:
    """Run one sample at a time, then one AdamW step. ``settings`` are those of ``make_adamw``.

    ``samples`` are those of this rank, and each rank has as many. FSDP averages over the ranks in
    FP32, so the update belongs to the mean loss of all samples.
    """
    factors = {name: p for name, p in model.named_parameters() if p.requires_grad}
    sample_map = [tuple(samples)]
    if dist.is_initialized():
        sample_map *= dist.get_world_size()
        dist.all_gather_object(sample_map, tuple(samples))
    gradients = []
    for sample in samples:
        model.zero_grad()
        loss(sample).backward()
        gradients.append({name: p.grad for name, p in factors.items() if p.grad is not None})
    weights = [1 / len(samples)] * len(samples)
    total = {}
    for name in factors:
        first, *others = (weight * sample[name] for weight, sample in zip(weights, gradients))
        total[name] = _gather(sum(others, first))
    starts = {name: _gather(p) for name, p in factors.items()}
    norm = update_adapter(make_adamw(model, weights, **settings), gradients)
    return AdapterUpdate(
        sample_map=tuple(sample_map),
        gradients=total,
        norm=_gather(norm),
        clipped={name: _gather(p.grad) for name, p in factors.items() if p.grad is not None},
        changes={name: _gather(p) - starts[name] for name, p in factors.items()},
    )


def compare_updates(
    actual: AdapterUpdate, expected: AdapterUpdate, sample_map: SampleMap, lr: float
) -> list[str]:
    """What misses the limits of RFC §3 against the update on one GPU, for example ``norm``.

    ``sample_map`` is the recorded one. Another map is an error, because it can give the same
    gradients.
    """
    if actual.sample_map != sample_map:
        raise ValueError(f"samples of the ranks: {actual.sample_map}, recorded {sample_map}")
    reduction, elementwise = (
        resolve_tolerance(
            load_contract(), judgment="gradient_accuracy", op_class=kind, dtype=torch.float32
        )
        for kind in ("reduction", "elementwise")
    )
    failed = []

    def check(name, value, reference, scale, tier):
        value, reference = value.double() / scale, reference.double() / scale
        if not ((value - reference).abs() <= tier.atol + tier.rtol * reference.abs()).all():
            failed.append(name)

    check("norm", actual.norm, expected.norm, expected.norm.double(), reduction)
    for field in ("gradients", "clipped"):
        for name, reference in getattr(expected, field).items():
            scale = reference.double().square().mean().sqrt()
            check(f"{field} {name}", getattr(actual, field)[name], reference, scale, reduction)
    for name, reference in expected.changes.items():
        check(f"changes {name}", actual.changes[name], reference, lr, elementwise)
    return failed
