# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Single-device Gemma 4 probes for shared projection and embedding parameters."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from rl_engine.reference.embedding.lm_head import NativeLMHeadOp
from rl_engine.reference.embedding.scaled_embedding import NativeScaledTokenEmbeddingOp
from rl_engine.validation.ablation.gemma4_overlay import compare_gemma4_boundaries


def _matrix(
    name: str, x: Tensor, like: Tensor, shape: tuple[int, ...], *, dtype: torch.dtype | None = None
) -> None:
    expected = like.dtype if dtype is None else dtype
    if (
        not isinstance(x, Tensor)
        or x.shape != shape
        or x.dtype != expected
        or x.device != like.device
        or x.layout != torch.strided
        or not bool(torch.isfinite(x).all())
    ):
        raise ValueError(f"{name} must be finite with shape {shape}, {expected} on {like.device}")


def _check_projection(hidden: Tensor, weight: Tensor, grad: Tensor) -> None:
    if (
        not isinstance(hidden, Tensor)
        or not isinstance(weight, Tensor)
        or hidden.ndim != 2
        or weight.ndim != 2
        or not hidden.numel()
        or not weight.numel()
        or hidden.device.type not in ("cpu", "cuda")
        or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("expected real nonempty [tokens, hidden] and [rows, hidden] matrices")
    _matrix("hidden", hidden, hidden, hidden.shape)
    _matrix("weight", weight, hidden, (weight.size(0), hidden.size(1)))
    _matrix("projection gradient", grad, hidden, (hidden.size(0), weight.size(0)))


def _replay(x: Tensor) -> Tensor:
    # Autograd may need to save captures made during inference. Keep both arms
    # contiguous so untying an expanded or strided table cannot change the layout.
    if x.is_inference():
        return x.clone(memory_format=torch.contiguous_format)
    return x.detach().contiguous()


@torch.inference_mode(False)
def run_global_k_eq_v_ablation(
    hidden: Tensor,
    kv_weight: Tensor,
    grad_k: Tensor,
    grad_v: Tensor,
    *,
    independent_v_weight: Tensor | None = None,
) -> dict[str, Any]:
    """Split a global kv_proj before K-only RoPE and the distinct K/V norms.

    Supply upstream gradients at the raw projection boundary [tokens, kv_width].
    By default the independent V starts at identical bits. A separate V matrix can
    replay an actual mapping error. Compare each role against the shared VJP.
    """
    _check_projection(hidden, kv_weight, grad_k)
    _matrix("grad_v", grad_v, grad_k, grad_k.shape)
    if independent_v_weight is not None:
        _matrix("independent_v_weight", independent_v_weight, kv_weight, kv_weight.shape)
    inputs = _replay(hidden)
    gradients = (_replay(grad_k), _replay(grad_v))
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        shared = _replay(kv_weight).requires_grad_()
        kv = F.linear(inputs, shared)
        (d_shared,) = torch.autograd.grad((kv, kv), shared, gradients)

        k_weight = shared.detach().requires_grad_()
        v_source = shared if independent_v_weight is None else independent_v_weight
        v_weight = v_source.detach().clone(memory_format=torch.contiguous_format).requires_grad_()
        k, v = F.linear(inputs, k_weight), F.linear(inputs, v_weight)
        dk, dv = torch.autograd.grad((k, v), (k_weight, v_weight), gradients)

    return compare_gemma4_boundaries(
        "independent_global_v_projection",
        {"k_proj": kv, "v_proj": kv, "k_weight_grad": d_shared, "v_weight_grad": d_shared},
        {"k_proj": k, "v_proj": v, "k_weight_grad": dk, "v_weight_grad": dv},
    )


@torch.inference_mode(False)
def run_tied_weight_ablation(
    token_ids: Tensor,
    weight: Tensor,
    hidden: Tensor,
    grad_embedding: Tensor,
    grad_logits: Tensor,
    *,
    prior_grad: Tensor | None = None,
    use_triton: bool = False,
) -> dict[str, Any]:
    """Untie an identical LM-head copy with fixed inputs and upstream gradients.

    Use [tokens] IDs, [vocab, hidden] weights, [tokens, hidden] hidden states and
    embedding gradients, and [tokens, vocab] logit gradients. The two sites are
    isolated with independent upstream signals. An optional FP32 running gradient
    enables a separate A7 replay with both contributions in opposite orders.
    """
    _check_projection(hidden, weight, grad_logits)
    _matrix("grad_embedding", grad_embedding, hidden, hidden.shape)
    if (
        not isinstance(token_ids, Tensor)
        or token_ids.shape != hidden.shape[:1]
        or token_ids.device != weight.device
        or token_ids.layout != torch.strided
        or token_ids.dtype not in (torch.int32, torch.int64)
        or bool(((token_ids < 0) | (token_ids >= weight.size(0))).any())
    ):
        raise ValueError("token_ids must be valid integer vocabulary indices for each token")
    if prior_grad is not None:
        _matrix("prior_grad", prior_grad, weight, weight.shape, dtype=torch.float32)

    embedding: Any = NativeScaledTokenEmbeddingOp()
    head: Any = NativeLMHeadOp()
    if use_triton:
        if weight.device.type != "cuda" or weight.dtype != torch.bfloat16:
            raise ValueError("the Triton pair requires BF16 on CUDA or ROCm")
        from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
        from rl_engine.backends.shared.triton.embedding.scaled_embedding import (
            TritonScaledTokenEmbeddingOp,
        )

        embedding, head = TritonScaledTokenEmbeddingOp(), TritonLMHeadOp()

    scale = math.sqrt(weight.size(1))
    inputs = _replay(hidden)
    ids = _replay(token_ids)
    gradients = (_replay(grad_embedding), _replay(grad_logits))
    with torch.autocast(device_type=weight.device.type, enabled=False):
        shared = _replay(weight).requires_grad_()
        rows, logits = embedding(ids, shared, scale), head(inputs, shared)
        (d_shared,) = torch.autograd.grad((rows, logits), shared, gradients)

        table = shared.detach().requires_grad_()
        output = shared.detach().clone().requires_grad_()
        untied_rows, untied_logits = embedding(ids, table, scale), head(inputs, output)
        d_table, d_head = torch.autograd.grad(
            (untied_rows, untied_logits), (table, output), gradients
        )

    report = compare_gemma4_boundaries(
        "untied_lm_head",
        {"embedding": rows, "lm_head": logits, "embedding_grad": d_shared, "head_grad": d_shared},
        {
            "embedding": untied_rows,
            "lm_head": untied_logits,
            "embedding_grad": d_table,
            "head_grad": d_head,
        },
    )
    report["operators"] = [type(embedding).__name__, type(head).__name__]
    if prior_grad is not None:
        prior = prior_grad.detach()
        report["gradient_order"] = compare_gemma4_boundaries(
            "shared_gradient_order",
            {"shared_grad": (prior + d_table.float()) + d_head.float()},
            {"shared_grad": (prior + d_head.float()) + d_table.float()},
        )
    return report
