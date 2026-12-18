# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reduced multi-layer AttnRes chain used as the block-of-12 boundary fixture (item 24).

Follows NeMo AutoModel's ``_forward_attn_residual`` per layer exactly, with the attention and
MLP sub-layers replaced by small deterministic linear stand-ins (the real ones are other work
items), plus the final output mix:

    prefix = h
    if k > 0:               h = mix(prefix, blocks, attn norm/proj)
    if layer % B == 0:      blocks.append(prefix); prefix = None      (the *unmixed* prefix)
    a = attn(h);            prefix = a if prefix is None else prefix + a
    m = mix(prefix, blocks, mlp norm/proj)
    h = prefix + mlp(m)
    ...
    out = mix(h, blocks, output norm/proj)

The mix is injected, so the same chain runs on the strict op and on the FP64 reference.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = ["ChainParams", "attn_res_chain", "make_chain_params"]

Mix = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass
class ChainParams:
    """Toy weights: per layer ``attn_w``/``mlp_w`` [H, H] and two (norm, proj) [H] pairs."""

    attn_w: list[torch.Tensor]
    mlp_w: list[torch.Tensor]
    attn_norm: list[torch.Tensor]
    attn_proj: list[torch.Tensor]
    mlp_norm: list[torch.Tensor]
    mlp_proj: list[torch.Tensor]
    out_norm: torch.Tensor
    out_proj: torch.Tensor

    def leaves(self) -> list[torch.Tensor]:
        flat: list[torch.Tensor] = []
        for group in (
            self.attn_w,
            self.mlp_w,
            self.attn_norm,
            self.attn_proj,
            self.mlp_norm,
            self.mlp_proj,
        ):
            flat.extend(group)
        flat.extend([self.out_norm, self.out_proj])
        return flat

    def to(self, dtype: torch.dtype) -> ChainParams:
        """Differentiable copy cast to ``dtype`` (fresh leaves when ``requires_grad``)."""

        def cast(ts):
            return [t.detach().to(dtype).requires_grad_(True) for t in ts]

        return ChainParams(
            cast(self.attn_w),
            cast(self.mlp_w),
            cast(self.attn_norm),
            cast(self.attn_proj),
            cast(self.mlp_norm),
            cast(self.mlp_proj),
            cast([self.out_norm])[0],
            cast([self.out_proj])[0],
        )


def make_chain_params(
    num_layers: int, hidden: int, device="cuda", dtype=torch.float32, seed: int = 0
) -> ChainParams:
    gen = torch.Generator(device=device).manual_seed(seed)

    def rnd(*shape, scale):
        t = torch.randn(*shape, generator=gen, device=device) * scale
        return t.to(dtype).requires_grad_(True)

    s = 0.5 / hidden**0.5
    return ChainParams(
        attn_w=[rnd(hidden, hidden, scale=s) for _ in range(num_layers)],
        mlp_w=[rnd(hidden, hidden, scale=s) for _ in range(num_layers)],
        attn_norm=[
            (1.0 + rnd(hidden, scale=0.2)).detach().requires_grad_(True) for _ in range(num_layers)
        ],
        attn_proj=[rnd(hidden, scale=1.0) for _ in range(num_layers)],
        mlp_norm=[
            (1.0 + rnd(hidden, scale=0.2)).detach().requires_grad_(True) for _ in range(num_layers)
        ],
        mlp_proj=[rnd(hidden, scale=1.0) for _ in range(num_layers)],
        out_norm=(1.0 + rnd(hidden, scale=0.2)).detach().requires_grad_(True),
        out_proj=rnd(hidden, scale=1.0),
    )


def attn_res_chain(
    x: torch.Tensor,
    params: ChainParams,
    mix: Mix,
    *,
    block_size: int = 12,
) -> tuple[torch.Tensor, list[dict[str, int | bool]]]:
    """Run ``len(params.attn_w)`` layers and the output mix on ``x [T, H]``.

    Returns ``(out, trace)``; ``trace[i]`` records the entry counts the layer actually used:
    ``attn_entries`` (block starts mixed before attention; 0 means no mix), ``pushed`` and
    ``mlp_entries``. The last element has ``layer == "output"`` semantics via ``layer = -1``.
    """
    num_layers = len(params.attn_w)
    h = x
    blocks = x.new_zeros(x.shape[0], 0, x.shape[1])
    trace: list[dict[str, int | bool]] = []
    for i in range(num_layers):
        prefix = h
        attn_entries = blocks.shape[1]
        if attn_entries > 0:
            h = mix(prefix, blocks, params.attn_norm[i], params.attn_proj[i])
        pushed = i % block_size == 0
        if pushed:
            blocks = torch.cat((blocks, prefix.unsqueeze(1)), dim=1)
            prefix = None
        attn_out = F.linear(h, params.attn_w[i])
        prefix = attn_out if prefix is None else prefix + attn_out
        mlp_in = mix(prefix, blocks, params.mlp_norm[i], params.mlp_proj[i])
        h = prefix + F.linear(torch.tanh(mlp_in), params.mlp_w[i])
        trace.append(
            {
                "layer": i,
                "attn_entries": attn_entries,
                "pushed": pushed,
                "mlp_entries": blocks.shape[1],
            }
        )
    out = mix(h, blocks, params.out_norm, params.out_proj)
    trace.append({"layer": -1, "attn_entries": 0, "pushed": False, "mlp_entries": blocks.shape[1]})
    return out, trace
