# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LingBot-VLA 2.0 time features and the BF16 layers around the action expert.

Same operations in the same order as ``embed_suffix`` in RLinf's lingbot-vla-v2 fork c1a56c59
(Apache-2.0, ``lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla.py``, lines 1126-1169).
The fork's ``action_fp32`` is not offered (RFC #1539 row 33).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.token_linear import token_linear
from rl_engine.ops.embedding.time_features import time_features

# (input width, output width)
LAYERS = {
    "state_proj": (55, 768),
    "action_in_proj": (55, 768),
    "action_time_mlp_in": (1536, 768),
    "action_time_mlp_out": (768, 768),
    "action_out_proj": (768, 55),
}


def action_projection(name: str, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """The layer ``name`` of :data:`LAYERS` on BF16 ``x[..., K]``, ``weight[N, K]`` and ``bias[N]``.

    CUDA only.
    """
    if name not in LAYERS:
        raise ValueError(f"action_projection: unknown layer {name!r}")
    width, out = LAYERS[name]
    if (
        bias is None
        or weight.shape != (out, width)
        or bias.shape != (out,)
        or x.ndim < 2
        or x.shape[-1] != width
    ):
        raise ValueError(f"{name}: expected x[..., {width}], weight[{out}, {width}], bias[{out}]")
    if not x.dtype == weight.dtype == bias.dtype == torch.bfloat16:
        raise TypeError(
            f"{name}: x, weight and bias must be BF16, got {x.dtype}, {weight.dtype}, {bias.dtype}"
        )
    return token_linear(x, weight, bias, fixed_tile=True)


def time_embedding(time: Tensor) -> Tensor:
    """BF16 ``[B, 768]`` features of the FP32 flow times ``[B]``.

    The values of ``time`` are not checked. Under ``torch.compile`` this is a graph break.
    """
    return _time_embedding(time)


@torch.compiler.disable
def _time_embedding(time: Tensor) -> Tensor:
    return time_features(time, LAYERS["action_time_mlp_out"][1]).to(torch.bfloat16)


def suffix_embeddings(
    state: Tensor,
    actions: Tensor,
    time_emb: Tensor,
    layers: Mapping[str, Callable[[Tensor], Tensor]],
) -> Tensor:
    """BF16 ``[B, 1 + N, 768]``: the state token, then one token for each of the ``N`` actions.

    ``state[B, 55]``, ``actions[B, N, 55]`` and ``time_emb[B, 768]`` are BF16. ``layers`` maps the
    names of :data:`LAYERS`, without ``action_out_proj`` if wished, to callables; their weights are
    checked only by :func:`action_projection`. Under ``torch.compile`` this is a graph break.
    """
    return _suffix_embeddings(state, actions, time_emb, layers)


@torch.compiler.disable
def _suffix_embeddings(state, actions, time_emb, layers):
    suffix_layers = [name for name in LAYERS if name != "action_out_proj"]
    missing = [name for name in suffix_layers if name not in layers]
    unknown = [name for name in layers if name not in LAYERS]
    if missing or unknown:
        raise ValueError(f"suffix_embeddings: missing layers {missing}, unknown layers {unknown}")
    width = LAYERS["action_time_mlp_out"][1]
    if state.ndim != 2 or actions.ndim != 3 or actions.shape[0] != state.shape[0]:
        raise ValueError("suffix_embeddings: expected state[B, 55] and actions[B, N, 55]")
    if time_emb.shape != (state.shape[0], width):
        raise ValueError(
            f"suffix_embeddings: time_emb must be [B, {width}], got {tuple(time_emb.shape)}"
        )
    if time_emb.dtype != torch.bfloat16:
        raise TypeError(f"suffix_embeddings: time_emb must be BF16, got {time_emb.dtype}")

    def run(name, x):
        y = layers[name](x)
        # torch.cat would widen the whole suffix to the dtype of one FP32 result.
        if y.dtype != torch.bfloat16:
            raise TypeError(f"suffix_embeddings: {name} must return BF16, got {y.dtype}")
        return y

    state_emb = run("state_proj", state)
    action_emb = run("action_in_proj", actions)
    time_emb = time_emb[:, None].expand(-1, action_emb.shape[1], -1)
    joined = torch.cat([action_emb, time_emb], dim=-1)
    hidden = F.silu(run("action_time_mlp_in", joined))
    tokens = run("action_time_mlp_out", hidden)
    return torch.cat([state_emb[:, None], tokens], dim=1)
