# SPDX-License-Identifier: Apache-2.0
"""Which parallel shapes the INK-56 strict worker is qualified for, and the guards that say so.

The strict model is one framework-free forward (``StrictInkling2Model``). The trainer binds it
under FSDP2 + expert parallelism (data movement only), the rollout binds it into SGLang with
one engine per GPU. Everything else (tensor, context or pipeline parallelism on either side,
SGLang data-parallel attention) would hand the strict operators a shard they treat as the
whole tensor, so it is refused at build time instead of producing wrong or unproven bits.

Pure Python: no torch, no framework import, so the guards run on the CPU test machines.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class StrictTopologyError(RuntimeError):
    """The requested parallel shape is outside what the strict worker supports."""


# TorchTitan ``ParallelDims`` / job-config spellings of each degree (first present wins).
_TRAINER_FIELDS: dict[str, tuple[str, ...]] = {
    "tp": ("tensor_parallel_degree", "tp"),
    "cp": ("context_parallel_degree", "cp"),
    "pp": ("pipeline_parallel_degree", "pp"),
    "ep": ("expert_parallel_degree", "ep"),
    "dp_shard": ("data_parallel_shard_degree", "dp_shard"),
    "dp_replicate": ("data_parallel_replicate_degree", "dp_replicate"),
}


def parallel_sizes(parallelism: Any) -> dict[str, int]:
    """Read the degrees of a TorchTitan parallelism object (or mapping); absent fields are 1.

    A value of ``-1`` (TorchTitan's "derive it") is returned as ``-1``: it is not a size the
    guard can judge, and ``check_trainer`` leaves it alone.
    """
    sizes: dict[str, int] = {}
    for key, names in _TRAINER_FIELDS.items():
        value: Any = None
        for name in names:
            if isinstance(parallelism, Mapping):
                value = parallelism.get(name)
            else:
                value = getattr(parallelism, name, None)
            if value is not None:
                break
        sizes[key] = 1 if value is None else int(value)
    return sizes


def check_trainer(parallelism: Any, *, num_experts: int | None = None) -> dict[str, int]:
    """Refuse trainer shapes the strict binding is not built for; return the degrees.

    Supported: FSDP2 (any ``dp_shard`` / ``dp_replicate``) and expert parallelism over a
    divisor of the expert count. ``tp``, ``cp`` and ``pp`` must be 1: the strict layers call
    whole-tensor operators and would need their own sharded variants.
    """
    sizes = parallel_sizes(parallelism)
    bad = {k: v for k, v in sizes.items() if k in ("tp", "cp", "pp") and v > 1}
    if bad:
        raise StrictTopologyError(
            f"strict Inkling2 trainer supports FSDP2 + EP only; got {bad} "
            "(tensor/context/pipeline parallel need sharded strict operators)"
        )
    ep = sizes["ep"]
    if ep > 1 and num_experts is not None and num_experts % ep:
        raise StrictTopologyError(f"{num_experts} experts do not divide over EP={ep}")
    return sizes


def check_rollout(
    *,
    tp_size: int | None,
    ep_size: int | None = None,
    pp_size: int | None = None,
    dp_attention: bool = False,
) -> dict[str, int | bool]:
    """Refuse SGLang shapes the strict package is not built for; ``None`` = not reported.

    One engine holds the whole model on one GPU. SGLang resolves ``ep_size = tp_size`` for
    Inkling 2, so ``tp_size == 1`` also means EP1.
    """
    sizes: dict[str, int | bool] = {
        "tp": 1 if tp_size is None else int(tp_size),
        "ep": 1 if ep_size is None else int(ep_size),
        "pp": 1 if pp_size is None else int(pp_size),
        "dp_attention": bool(dp_attention),
    }
    bad = {k: v for k, v in sizes.items() if (v is True) or (v is not False and v != 1)}
    if bad:
        raise StrictTopologyError(
            f"strict Inkling2 rollout needs one engine per GPU (TP1, EP1, PP1, no DP attention); "
            f"got {bad}. Start SGLang with --tp-size 1 and one engine per GPU."
        )
    return sizes


def ep_slices(num_experts: int, ep: int) -> list[range]:
    """Contiguous expert ranges per EP rank (TorchTitan's ``num_experts // ep`` local experts)."""
    if ep < 1 or num_experts % ep:
        raise StrictTopologyError(f"{num_experts} experts do not divide over EP={ep}")
    per = num_experts // ep
    return [range(r * per, (r + 1) * per) for r in range(ep)]
