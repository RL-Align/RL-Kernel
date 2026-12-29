# SPDX-License-Identifier: Apache-2.0
"""Tensor parallelism of the strict SGLang model: the supported shape and the whole tensors.

At ``--tp-size N`` SGLang splits this model's attention by heads and its experts by ID over
the same ``N`` ranks (EP = TP), and sizes the KV pool and the k/v convolution state for one
rank's heads. The strict model (``strict/parallel.py``) uses exactly that split, so it reads
SGLang's shards in place. Three weights SGLang splits are needed whole on every rank: the
token table and the LM head (the strict head computes every logit on every rank, so there is
no logits gather) and ``wo_ud``, whose split sum would add in another order.

``WholeTensors`` keeps those. SGLang's loaders are given every checkpoint tensor whole on
every rank, from disk and in an online update, so the copy is made as the tensor passes: no
collective, and an update can never leave it behind the shard. The two tables are not
duplicated: SGLang's parameter becomes a row view of the whole buffer.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import torch

from .weights import sglang_param_name

if TYPE_CHECKING:
    from rl_engine.models.inkling2.strict import TensorParallel

TABLES = ("llm.embed_tokens.weight", "llm.lm_head.weight")


def tensor_parallel() -> TensorParallel | None:
    """This rank's place, or ``None`` on one GPU. Raises for a shape the strict model does
    not serve: data parallelism (whole model, attention or MoE), pipeline or context
    parallelism, or experts split otherwise than attention."""
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    tp = int(p.tp_size)
    want = dict.fromkeys(
        ("dp_size", "pp_size", "attn_dp_size", "attn_cp_size", "moe_dp_size", "moe_tp_size"), 1
    )
    want |= {"attn_tp_size": tp, "moe_ep_size": tp}
    got = {name: int(getattr(p, name)) for name in want}
    if got != want:
        wrong = ", ".join(f"{k}={got[k]} (needs {v})" for k, v in want.items() if got[k] != v)
        raise RuntimeError(f"strict Inkling2 at tp_size={tp} does not support {wrong}")
    if tp == 1:
        return None
    if not int(p.tp_rank) == int(p.attn_tp_rank) == int(p.moe_ep_rank):
        raise RuntimeError("strict Inkling2 needs one rank order for attention and experts")
    from rl_engine.models.inkling2.strict import TensorParallel

    return TensorParallel.from_group(p.tp_group.device_group)


class WholeTensors:
    """The whole token table, LM head and output projections of one tensor-parallel rank."""

    def __init__(self, model: torch.nn.Module, rank: int, size: int):
        self.rank, self.size = rank, size
        self.params = {
            name: p
            for name, p in model.named_parameters()
            if name in TABLES or name.endswith(".attn.wo_ud.weight")
        }
        self.buffers: dict[str, torch.Tensor] = {}
        self.loaded: set[str] = set()  # ever
        self.fresh: set[str] = set()  # since the last check
        for name, param in self.params.items():
            shape = list(param.shape)
            shape[self._dim(name)] *= size
            with torch.inference_mode(False):  # writable in any mode
                self.buffers[name] = param.data.new_empty(shape)
            if name in TABLES:
                param.data = self._shard(name)

    @staticmethod
    def _dim(name: str) -> int:
        return 0 if name in TABLES else 1

    def _shard(self, name: str) -> torch.Tensor:
        return self.buffers[name].chunk(self.size, dim=self._dim(name))[self.rank]

    def tee(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator:
        """Pass ``weights`` on to SGLang's loader, copying the whole tensors on the way."""
        for checkpoint_name, tensor in weights:
            name, _ = sglang_param_name(checkpoint_name)
            whole = self.buffers.get(name)
            if whole is not None:
                if tensor.shape != whole.shape or tensor.dtype != whole.dtype:
                    raise ValueError(
                        f"{checkpoint_name}: {tuple(tensor.shape)} {tensor.dtype} is not the "
                        f"whole {tuple(whole.shape)} {whole.dtype} tensor"
                    )
                whole.copy_(tensor)
                self.loaded.add(name)
                self.fresh.add(name)
            yield checkpoint_name, tensor

    def check(self) -> None:
        """After a load: every whole tensor has been filled at least once, and SGLang's
        parameter holds the bits of this rank's part of what just passed (one host read)."""
        missing = sorted(self.buffers.keys() - self.loaded)
        if missing:
            raise RuntimeError(f"strict Inkling2 has no whole copy of {missing[:4]}")
        names, self.fresh = sorted(self.fresh), set()
        if not names:
            return
        same = torch.stack(
            [
                (self._shard(n).view(torch.int16) == self.params[n].data.view(torch.int16)).all()
                for n in names
            ]
        ).tolist()
        wrong = [n for n, ok in zip(names, same, strict=True) if not ok]
        if wrong:
            raise RuntimeError(f"SGLang's shard differs from the whole tensor: {wrong[:4]}")
