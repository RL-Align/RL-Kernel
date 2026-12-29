# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One update of the LTX-2.5 LoRA factors on a single rank (RFC #1208 row 27).

Reference: ``TrainingStrategy.train_step``, ``create_optimizer`` and ``create_scheduler`` of
ltx-trainer in Lightricks/LTX-2 at c3a7efb18256cba2d76cc32f5b47811d7c9ad642, for the ``adamw`` and
``linear`` settings of ``t2v_lora.yaml`` without gradient accumulation.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.optim.lr_scheduler import LinearLR


def make_optimizer(
    model: nn.Module, total_steps: int, lr: float = 1e-4, weight_decay: float = 1e-2
) -> tuple[torch.optim.AdamW, LinearLR]:
    """AdamW over the trainable FP32 factors, and the LR that falls to a tenth in ``total_steps``.

    The trainer leaves the implementation open and gets ``foreach`` on CUDA. The others round
    differently there. A factor that is replaced in ``model`` later, for example by
    ``load_state_dict(assign=True)``, is not updated.
    """
    factors = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if {p.dtype for p in factors.values()} != {torch.float32}:
        raise ValueError("the model needs trainable factors, all of them FP32")
    group = {"params": list(factors.values()), "param_names": list(factors)}
    optimizer = torch.optim.AdamW(
        [group], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay, foreach=True
    )
    return optimizer, LinearLR(optimizer, 1.0, 0.1, total_iters=total_steps)


def apply_update(
    optimizer: torch.optim.AdamW,
    scheduler: LinearLR,
    gradients: Mapping[str, torch.Tensor],
    max_norm: float = 1.0,
    num_processes: int = 1,
) -> torch.Tensor:
    """Clip the FP32 gradients by their global norm, step AdamW, then move the LR.

    Returns the norm before the clipping. The clipped gradients stay in ``grad``.

    ``gradients`` has every factor by name. Pass ``max_norm=math.inf`` for gradients that are
    clipped already. ``num_processes`` is the number of processes of the trainer: its Accelerate
    moves the LR once per process, so four of them end the schedule after a quarter of the updates.

    Not checked: gradients that are all zero, that belong to another step, that were rounded to
    another dtype before, or that are swapped between factors of one shape; NaN in a factor. The
    caller must rule these out, and also answers for optimizer and scheduler state that it restores:
    step counts, moments, LR and settings of another run, or moments that are NaN or were rounded,
    are used as they are.
    """
    if scheduler.optimizer is not optimizer:
        raise ValueError("the scheduler belongs to another optimizer")
    if not max_norm > 0 or num_processes < 1:
        raise ValueError(f"{max_norm=} must be above 0 and {num_processes=} at least 1")
    moves = range(num_processes)  # a count that is no integer fails here, before the update
    (group,) = optimizer.param_groups
    names, factors = group["param_names"], group["params"]
    if gradients.keys() != set(names):
        raise ValueError(f"gradients and factors differ in {sorted(gradients.keys() ^ set(names))}")
    for name, factor in zip(names, factors):
        # A copy, because clipping works in place. It is row-major like the factors of row 24 and
        # the gradients that autograd stores for them: another order can change the norm's bits.
        factor.grad = gradients[name].clone(memory_format=torch.contiguous_format)
    norm = nn.utils.clip_grad_norm_(factors, max_norm, error_if_nonfinite=True, foreach=True)
    optimizer.step()
    for _ in moves:
        scheduler.step()
    return norm
