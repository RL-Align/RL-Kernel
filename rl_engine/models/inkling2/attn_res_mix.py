# SPDX-License-Identifier: Apache-2.0
"""INK-08: portable fixed-order Block Attention Residuals arithmetic."""

from collections.abc import Sequence

import torch

from rl_engine.ops.norm.fixed_tree import fixed_sum_last


def _validated_sources(
    blocks: Sequence[torch.Tensor],
    partial: torch.Tensor | None,
    query: torch.Tensor,
    partial_addend: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    sources = tuple(blocks) + (() if partial is None else (partial,))
    if not sources or sources[0].ndim != 2 or sources[0].shape[-1] == 0:
        raise ValueError("expected nonempty [tokens, hidden] residual sources")
    first = sources[0]
    hidden = first.shape[-1]
    if query.shape != (hidden,) or query.device != first.device:
        raise ValueError("query must be [hidden] on the residual device")
    if any(t.shape != first.shape or t.device != first.device for t in sources):
        raise ValueError("residual sources must share shape and device")
    if partial_addend is not None:
        if partial is None or partial_addend.shape != first.shape:
            raise ValueError("partial addend requires a matching partial residual")
        if partial_addend.device != first.device:
            raise ValueError("partial addend must share the residual device")
    if any(t.dtype not in (torch.float32, torch.bfloat16) for t in (*sources, query)):
        raise TypeError("residual sources and query must be BF16 or FP32")
    if partial_addend is not None and partial_addend.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("partial addend must be BF16 or FP32")
    return sources


def block_attention_residual(
    blocks: Sequence[torch.Tensor],
    partial: torch.Tensor | None,
    query: torch.Tensor,
    *,
    partial_addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read completed blocks then partial; normalize keys AND values in FP32.

    The reduction graph is explicit on CPU and CUDA/ROCm. The hidden-axis
    dot uses a fixed tree and depth uses a left fold. The output is FP32.
    This is a portable candidate, not a qualified engine binding or fused
    kernel. Parameter VJP across different token partitions is not certified.
    """
    sources = _validated_sources(blocks, partial, query, partial_addend)
    first = sources[0]
    hidden = first.shape[-1]
    values = [source.float() for source in sources]
    if partial_addend is not None:
        values[-1] = values[-1] + partial_addend.float()
    inv = [torch.rsqrt(fixed_sum_last(value.square()) / hidden + 1e-6) for value in values]
    normalized = [value * scale for value, scale in zip(values, inv, strict=True)]
    if len(values) == 1:
        return normalized[0]

    q = query.float() * (hidden**-0.5)
    logits = [fixed_sum_last(value * q) * scale for value, scale in zip(values, inv, strict=True)]
    # Stable depth softmax; the same source order is used in the weighted fold.
    peak = logits[0]
    for score in logits[1:]:
        peak = torch.maximum(peak, score)
    exp = [(score - peak).exp() for score in logits]
    denominator = exp[0]
    for term in exp[1:]:
        denominator = denominator + term
    result = (exp[0] / denominator) * normalized[0]
    for term, value in zip(exp[1:], normalized[1:], strict=True):
        result = result + (term / denominator) * value
    return result


def block_attention_residual_strict(
    blocks: Sequence[torch.Tensor],
    partial: torch.Tensor | None,
    query: torch.Tensor,
    *,
    partial_addend: torch.Tensor | None = None,
) -> torch.Tensor:
    """Batch-invariant INK-56 binding of ``block_attention_residual``.

    CUDA runs one fused Triton kernel per call (one program per token, no
    stacking copy, at most 16 sources) with a recomputing, atomic-free
    backward; the forward is bit-identical to the reference. CPU runs the
    reference. No host synchronization, so CUDA graphs can capture it.
    """
    sources = _validated_sources(blocks, partial, query, partial_addend)
    if not sources[0].is_cuda or torch.version.hip is not None:
        return block_attention_residual(blocks, partial, query, partial_addend=partial_addend)
    from rl_engine.backends.shared.triton.inkling2 import block_attention_residual_triton

    return block_attention_residual_triton(sources, query, partial_addend)


def block_attention_residual_multi_strict(
    blocks: Sequence[torch.Tensor],
    partial: torch.Tensor | None,
    queries: Sequence[torch.Tensor],
    *,
    partial_addend: torch.Tensor | None = None,
    rmsnorm: bool = False,
    rmsnorm_weights: Sequence[torch.Tensor] | None = None,
    rmsnorm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.bfloat16,
) -> list[torch.Tensor]:
    """Up to four AttnRes queries over the same sources in one CUDA pass.

    Without ``rmsnorm``: one FP32 ``[T, H]`` mix per query, each bit-identical
    to ``block_attention_residual_strict`` (and the reference) for that query.
    With ``rmsnorm``: each mix is RMS-normalized by the fixed pair tree (times
    ``rmsnorm_weights[j]`` when given) and cast once to ``out_dtype``,
    bit-identical to ``inkling_rmsnorm_tree_reference`` of the mix. Use it for
    the three full-layer input streams (``attn_res.input.{0,1,2}`` + input
    norms), the four message reads (``attn_res.message.*``, no norm) and the
    output read (``attn_res.output`` + final norm). CPU runs the reference.
    """
    if not 1 <= len(queries) <= 4:
        raise ValueError("expected 1 to 4 queries")
    sources: tuple[torch.Tensor, ...] = ()
    for query in queries:
        sources = _validated_sources(blocks, partial, query, partial_addend)
    if rmsnorm_weights is not None:
        if not rmsnorm or len(rmsnorm_weights) != len(queries):
            raise ValueError("rmsnorm_weights need rmsnorm=True and one weight per query")
        hidden = sources[0].shape[-1]
        if any(w.shape != (hidden,) or w.device != sources[0].device for w in rmsnorm_weights):
            raise ValueError("norm weights must be [hidden] on the residual device")
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("output must be BF16 or FP32")
    if not sources[0].is_cuda or torch.version.hip is not None:
        from rl_engine.models.inkling2.norm_clip import inkling_rmsnorm_tree_reference

        outs = [
            block_attention_residual(blocks, partial, q, partial_addend=partial_addend)
            for q in queries
        ]
        if not rmsnorm:
            return outs
        ws = rmsnorm_weights if rmsnorm_weights is not None else [None] * len(outs)
        return [
            inkling_rmsnorm_tree_reference(o, w, eps=rmsnorm_eps, out_dtype=out_dtype)
            for o, w in zip(outs, ws, strict=True)
        ]
    from rl_engine.backends.shared.triton.inkling2 import block_attention_residual_multi_triton

    return block_attention_residual_multi_triton(
        sources,
        list(queries),
        partial_addend,
        norm_weights=list(rmsnorm_weights) if rmsnorm_weights is not None else None,
        normalize=rmsnorm,
        norm_eps=rmsnorm_eps,
        out_dtype=out_dtype if rmsnorm else torch.float32,
    )
