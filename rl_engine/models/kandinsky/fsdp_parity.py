# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One adapter update on one GPU and with FSDP, and their comparison (RFC #1209 row 30)."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import reduce

import torch
import torch.distributed as dist
from torch import Tensor, nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.kandinsky.comparators import TensorComparison, compare_tensors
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
    from torch.distributed.fsdp import fully_shard  # absent in PyTorch 2.4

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
        dist.all_gather_object(sample_map, sample_map[0])
    gradients = []
    for sample in samples:
        model.zero_grad()
        loss(sample).backward()
        gradients.append({name: p.grad for name, p in factors.items() if p.grad is not None})
    sample_weights = [1 / len(samples)] * len(samples)
    total = {}
    for name in factors:
        parts = (weight * sample[name] for weight, sample in zip(sample_weights, gradients))
        total[name] = _gather(reduce(torch.add, parts))
    starts = {name: p.detach().clone() for name, p in factors.items()}
    norm = update_adapter(make_adamw(model, sample_weights, **settings), gradients)
    return AdapterUpdate(
        sample_map=tuple(sample_map),
        gradients=total,
        norm=_gather(norm),
        clipped={name: _gather(p.grad) for name, p in factors.items() if p.grad is not None},
        changes={name: _gather(p.detach() - starts[name]) for name, p in factors.items()},
    )


def compare_updates(
    actual: AdapterUpdate, expected: AdapterUpdate, sample_map: SampleMap, lr: float
) -> dict[str, TensorComparison]:
    """What misses the limits of RFC §3 against the update on one GPU, by name, with its errors.

    ``sample_map`` is the recorded one. Another map is an error, because it can give the same
    gradients.
    """
    if actual.sample_map != sample_map:
        raise ValueError(f"samples of the ranks: {actual.sample_map}, recorded {sample_map}")
    reduction, elementwise = (
        resolve_tolerance(
            load_contract(), judgment="gradient_accuracy", op_class=op_class, dtype=torch.float32
        )
        for op_class in ("reduction", "elementwise")
    )
    failed = {}

    def check(boundary, candidate, reference, scale, tier, name=""):
        error = (candidate - reference.double()).abs()
        limit = tier.atol * scale + tier.rtol * reference.double().abs()
        # Where the reference is all zeros, the result must be too.
        within = error <= limit * bool(reference.any())
        if not (within & error.isfinite()).all():
            key = f"{boundary} {name}".strip()
            failed[key] = compare_tensors(
                candidate, reference, stream="adapter", boundary=boundary, name=key
            )

    check("norm", actual.norm, expected.norm, expected.norm, reduction)
    for field in ("gradients", "clipped"):
        for name, reference in getattr(expected, field).items():
            scale = reference.double().square().mean().sqrt()
            check(field, getattr(actual, field)[name], reference, scale, reduction, name)
    for name, reference in expected.changes.items():
        check("changes", actual.changes[name], reference, lr, elementwise, name)
    return failed
