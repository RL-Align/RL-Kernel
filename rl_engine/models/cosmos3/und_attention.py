# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib
from collections.abc import Callable

import torch

from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core


def und_causal_attention(
    core: StrictFlashAttention4Core,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    und_lengths: tuple[int, ...],
    gen_k: torch.Tensor,
    readback: Callable[..., None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run plain FA4 on rotated, right-padded UND tensors in BSHD order.

    Training with standalone FA4 requires FLASH_ATTENTION_BWD_PACK_GQA=0
    before the first call for bitwise gradient parity across padded batches.
    The caller supplies Edge's separately normalized and rotated GEN keys
    (or k itself on Nano). Return them and v unchanged for joint attention.
    """
    if q.ndim != 4 or q.shape[2:] != (16, 128) or k.shape != (*q.shape[:2], 8, 128):
        raise ValueError("expected 16 query and 8 KV heads of width 128")
    if v.shape != k.shape or gen_k.shape != k.shape:
        raise ValueError("expected matching UND and GEN cache shapes")
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v, gen_k)):
        raise ValueError("expected BF16 tensors on one device")
    batch, length = q.shape[:2]
    if (
        not batch
        or len(und_lengths) != batch
        or any(type(n) is not int or not 0 < n <= length for n in und_lengths)
    ):
        raise ValueError("invalid UND lengths")

    # Causality hides trailing padding from every live query. Zero padded
    # inputs as well so their values cannot pollute the backward reduction.
    with torch.inference_mode(False):
        ids = torch.arange(length, device=q.device).expand(batch, -1)
    padding = None
    if min(und_lengths) < length:
        padding = (ids >= ids.new_tensor(und_lengths)[:, None])[:, :, None, None]
        q, k, values = (t.masked_fill(padding, 0) for t in (q, k, v))
    else:
        values = v
    result = core.forward_bshd_with_lse(
        q, k, values, causal=True, query_position_ids=ids, key_position_ids=ids
    )
    if readback is not None:
        info = result.provenance
        source = info["fa_api_source"]
        if not isinstance(source, str):
            raise TypeError("expected a string FA4 API source")
        api = importlib.import_module(source)
        getter = getattr(getattr(api, "utils", None), "_get_bwd_pack_gqa_override", None)
        override = getter() if getter is not None else "unknown"
        readback(
            operator="text_attention",
            dtype=q.dtype,
            shape=(16, 8, 128),
            kernel_id=(
                f"{source}.flash_attn_func@{info['fa_package_version']}"
                f"/{info['strict_schedule']}/causal=True/pack_gqa=True"
                f"/bwd_pack_gqa_override={override}"
                f"/num_splits={info['num_splits']}/deterministic={info['deterministic_backward']}"
            ),
        )
    out = result.out if padding is None else result.out.masked_fill(padding, 0)
    return out, gen_k, v
