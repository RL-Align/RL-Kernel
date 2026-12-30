# SPDX-License-Identifier: Apache-2.0
"""Tensor parallelism of the strict model for inference (INK-36 / INK-40).

``size`` ranks run the same forward on the same rows. Each rank holds one contiguous range
of attention heads (query, KV, KV cache, short-convolution state of k and v) and one of
experts, the split SGLang uses for this model; every other weight is whole on every rank.

A floating-point sum across ranks would change the order of the additions, so none is made.
Two exchanges bring results back, both of finished BF16 values:

* :meth:`TensorParallel.gather_heads`: the attention output of every head, in head order,
  before the output projection, which each rank computes on the whole row;
* :meth:`TensorParallel.union_rows`: the expert output of every ``(token, slot)``, before
  the fixed-order combine. One rank computed the row, the others hold zero bits, and the sum
  is over the integers, so it returns the owner's bits.

A head and an expert row do not depend on the heads and rows computed beside them (see
``attention.py`` and ``moe.py``), so every size gives the bits of one GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import torch
import torch.distributed as dist

from .config import StrictInkling2Config
from .weights import LayerWeights, StrictInkling2Weights

# LayerWeights field -> the dimension that is split; every other tensor is whole on every rank
SHARD_DIMS = {
    **dict.fromkeys(("wq", "wk", "wv", "wr", "gate", "sink", "q_scale", "rel_scale"), 0),
    **dict.fromkeys(("k_sconv_proj", "v_sconv_proj", "w13", "w2"), 0),
}


def _shard_dim(layer: LayerWeights, name: str) -> int | None:
    if name in ("k_sconv", "v_sconv"):  # local: [kv_dim, 1, taps]; full: static_w [taps, kv_dim]
        return 0 if layer.is_local else 1
    return SHARD_DIMS.get(name)


def _split_sizes(cfg: StrictInkling2Config) -> dict[str, int]:
    """Whole length of every split dimension."""
    q, kv = cfg.q_dim, cfg.kv_dim
    return {
        **{"wq": q, "wk": kv, "wv": kv, "wr": cfg.n_heads * cfg.d_rel, "gate": q},
        **dict.fromkeys(("sink", "q_scale", "rel_scale"), cfg.n_heads),
        **dict.fromkeys(("k_sconv", "v_sconv"), kv),
        **dict.fromkeys(("k_sconv_proj", "v_sconv_proj"), cfg.n_kv_heads * cfg.sconv_kernel),
        **dict.fromkeys(("w13", "w2"), cfg.num_experts),
    }


def shard_config(config: StrictInkling2Config, size: int) -> StrictInkling2Config:
    """``config`` with one rank's head counts (its KV pool and k/v convolution state)."""
    for what, count in (
        ("query heads", config.n_heads),
        ("KV heads", config.n_kv_heads),
        ("experts", config.num_experts),
    ):
        if count % size:
            raise ValueError(f"{count} {what} do not split over {size} ranks")
    return replace(config, n_heads=config.n_heads // size, n_kv_heads=config.n_kv_heads // size)


def shard_weights(weights: StrictInkling2Weights, rank: int, size: int) -> StrictInkling2Weights:
    """One rank's share of whole weights (views, or copies where a view has gaps)."""
    shard_config(weights.config, size)
    layers = []
    for layer in weights.layers:
        local: dict[str, Any] = {}
        for field in fields(layer):
            value, dim = getattr(layer, field.name), _shard_dim(layer, field.name)
            if dim is not None and value is not None:
                local[field.name] = value.chunk(size, dim=dim)[rank].contiguous()
        layers.append(replace(layer, **local))
    return replace(weights, layers=layers)


def check_shard(weights: StrictInkling2Weights, size: int) -> None:
    """Raise unless the split tensors have one rank's shape and the head and embedding,
    which every rank reads whole, are whole."""
    cfg = weights.config
    sizes = _split_sizes(cfg)
    bad = []
    for layer in weights.layers:
        for name, whole in sizes.items():
            value, dim = getattr(layer, name), _shard_dim(layer, name)
            assert dim is not None
            if value is not None and value.shape[dim] * size != whole:
                bad.append(f"layers.{layer.layer}.{name} {tuple(value.shape)}")
        if tuple(layer.wo.shape) != (cfg.hidden, cfg.q_dim):
            bad.append(f"layers.{layer.layer}.wo {tuple(layer.wo.shape)}")
    for name in ("embed", "unembed"):
        table = getattr(weights, name)
        if tuple(table.shape) != (cfg.vocab_size, cfg.hidden):
            bad.append(f"{name} {tuple(table.shape)}")
    if bad:
        raise ValueError(f"not the weights of one of {size} tensor-parallel ranks: {bad[:6]}")


@dataclass(frozen=True)
class TensorParallel:
    """This process's place in a tensor-parallel strict model (``size`` > 1)."""

    group: Any  # torch process group (NCCL, or gloo in CPU tests)
    rank: int
    size: int

    @classmethod
    def from_group(cls, group: Any) -> "TensorParallel":
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        if rank < 0 or size < 2:
            raise ValueError(f"tensor parallelism needs a member of a group > 1, got {rank}/{size}")
        return cls(group, rank, size)

    def _gather(self, rows: torch.Tensor) -> torch.Tensor:
        """``[size, *rows.shape]``, moved as bytes."""
        rows = rows.contiguous()
        out = rows.new_empty((self.size, *rows.shape))
        dist.all_gather_into_tensor(
            out.view(-1).view(torch.uint8), rows.view(-1).view(torch.uint8), group=self.group
        )
        return out

    def gather_heads(self, rows: torch.Tensor) -> torch.Tensor:
        """``[N, C]`` of this rank's heads -> ``[N, size * C]`` of all heads, in head order."""
        n, c = rows.shape
        return self._gather(rows).transpose(0, 1).reshape(n, self.size * c)

    def union_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Rows whose bits are zero on every rank but their owner -> the owner's rows (in place)."""
        rows = rows.contiguous()
        dist.all_reduce(rows.view(torch.int32), op=dist.ReduceOp.SUM, group=self.group)
        return rows

    def check_same(self, tensor: torch.Tensor, what: str) -> None:
        """Raise unless ``tensor`` has the same bits on every rank (synchronizes the host)."""
        # A single value of a wider table keeps the table's stride, which a byte view refuses.
        flat = tensor.reshape(-1).clone(memory_format=torch.contiguous_format)
        both = self._gather(flat).view(torch.uint8).view(self.size, -1)
        if not bool((both == both[0]).all()):
            raise RuntimeError(f"tensor-parallel ranks disagree on {what}")
