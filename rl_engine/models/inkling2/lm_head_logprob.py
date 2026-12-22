# SPDX-License-Identifier: Apache-2.0
"""INK-32: BF16 unembedding, valid-vocabulary FP32 softcap and selected logprob."""

import torch
import torch.nn.functional as F

PADDED_VOCAB_SIZE = 201024
VALID_VOCAB_SIZE = 200058
LOGIT_SOFTCAP = 30.0
IGNORE_INDEX = -100


def _matmul_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.is_cuda:
        from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm

        return _triton_gemm(a, b, output_dtype=torch.float32)
    with torch.autocast(device_type="cpu", enabled=False):
        return a.float() @ b.float()


class _UnembedFP32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(hidden, weight)
        return _matmul_fp32(hidden, weight.t())

    @staticmethod
    def backward(ctx, grad_logits):
        hidden, weight = ctx.saved_tensors
        # Miles' FP32-output linear backward rounds the logit gradient first.
        grad = grad_logits.to(torch.bfloat16)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = _matmul_fp32(grad, weight).to(hidden.dtype)
        if ctx.needs_input_grad[1]:
            dw = _matmul_fp32(grad.t(), hidden).to(weight.dtype)
        return dx, dw


def softcap_valid_logits(
    raw_logits: torch.Tensor, *, valid_vocab_size: int = VALID_VOCAB_SIZE
) -> torch.Tensor:
    """Exclude padded columns before FP32 cap=30; no BF16 logit cast."""
    if raw_logits.ndim != 2 or not 0 < valid_vocab_size <= raw_logits.shape[-1]:
        raise ValueError("invalid [tokens, vocab] logits or valid vocabulary size")
    if raw_logits.dtype != torch.float32:
        raise TypeError("unembedding logits must remain FP32")
    return LOGIT_SOFTCAP * torch.tanh(raw_logits[:, :valid_vocab_size] / LOGIT_SOFTCAP)


def selected_logprob(capped_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """FP32 selected logprob over already-capped, valid-vocabulary logits.

    GPU dispatches to the existing batch-invariant Triton logprob; CPU uses
    an explicit diagnostic reference. Ignored rows return zero and zero VJP.
    Target validation is eager; production graph metadata is future work.
    """
    if capped_logits.ndim != 2 or min(capped_logits.shape) <= 0:
        raise ValueError("expected nonempty [tokens, valid_vocab] logits")
    if capped_logits.dtype != torch.float32:
        raise TypeError("capped logits must be FP32")
    if targets.shape != capped_logits.shape[:1] or targets.device != capped_logits.device:
        raise ValueError("targets must match token count and device")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("targets must be integer IDs")
    ignored = targets == IGNORE_INDEX
    invalid = ((targets < 0) | (targets >= capped_logits.shape[-1])) & ~ignored
    if bool(invalid.any()):
        raise ValueError("target outside valid vocabulary")
    if capped_logits.is_cuda:
        from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
            TritonBatchInvariantLogpOp,
        )

        return TritonBatchInvariantLogpOp()(capped_logits, targets, ignore_index=IGNORE_INDEX)
    if capped_logits.device.type != "cpu":
        raise RuntimeError("expected CPU reference or CUDA/ROCm Triton path")
    safe = torch.where(ignored, 0, targets).long()
    logp = F.log_softmax(capped_logits, dim=-1).gather(1, safe[:, None]).squeeze(1)
    return torch.where(ignored, 0.0, logp)


def lm_head_logprob(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_vocab_size: int = VALID_VOCAB_SIZE,
) -> torch.Tensor:
    """BF16 compute operands -> FP32 GEMM -> valid-vocab softcap -> logprob.

    Discarding padded weight rows before GEMM avoids computing unused logits.
    The released checkpoint has 201024 stored / 200058 valid rows. A smaller
    explicit valid_vocab_size is allowed for fixtures. FP32 master weights
    are cast to BF16. No fused softcap GEMM or TP gradient parity is claimed.
    """
    if hidden.ndim != 2 or min(hidden.shape) <= 0 or weight.ndim != 2:
        raise ValueError("expected nonempty 2-D hidden and unembedding weight")
    if weight.shape[1] != hidden.shape[1] or not 0 < valid_vocab_size <= weight.shape[0]:
        raise ValueError("invalid unembedding geometry or valid vocabulary size")
    if hidden.dtype != torch.bfloat16 or weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("unembedding requires BF16 hidden and BF16/FP32 weight")
    if hidden.device != weight.device or hidden.device.type not in ("cpu", "cuda"):
        raise ValueError("unembedding tensors must share a CPU or CUDA/ROCm device")
    raw = _UnembedFP32.apply(hidden, weight[:valid_vocab_size].bfloat16())
    return selected_logprob(softcap_valid_logits(raw, valid_vocab_size=valid_vocab_size), targets)


class _SoftcapSelectedLogprob(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw_logits, targets, cap):
        from rl_engine.backends.shared.triton.inkling2_ws1.softcap_logprob import (
            softcap_logp_forward,
        )

        raw = raw_logits.contiguous()
        target_1d = targets.reshape(-1).to(torch.int64).contiguous()
        output, lse = softcap_logp_forward(raw, target_1d, cap, IGNORE_INDEX)
        ctx.save_for_backward(raw, target_1d, lse)
        ctx.cap = cap
        return output

    @staticmethod
    def backward(ctx, grad_output):
        from rl_engine.backends.shared.triton.inkling2_ws1.softcap_logprob import (
            softcap_logp_backward,
        )

        raw, target_1d, lse = ctx.saved_tensors
        grad = softcap_logp_backward(
            raw,
            target_1d,
            lse,
            grad_output.reshape(-1).contiguous().float(),
            ctx.cap,
            IGNORE_INDEX,
        )
        return grad, None, None


def softcap_selected_logprob(
    raw_logits: torch.Tensor, targets: torch.Tensor, *, validate: bool = True
) -> torch.Tensor:
    """Fused ``selected_logprob(softcap_valid_logits(raw))`` on valid-vocabulary FP32 logits.

    The softcap runs inside the batch-invariant online-LSE kernel and its
    backward, so no capped copy is stored. Values and gradients equal the
    unfused composition bit for bit. ``validate=False`` skips the target range
    check (a host sync) for CUDA-graph capture.
    """
    if raw_logits.ndim != 2 or min(raw_logits.shape) <= 0:
        raise ValueError("expected nonempty [tokens, valid_vocab] logits")
    if raw_logits.dtype != torch.float32 or not raw_logits.is_cuda:
        raise TypeError("fused softcap logprob expects CUDA FP32 logits")
    if targets.shape != raw_logits.shape[:1] or targets.device != raw_logits.device:
        raise ValueError("targets must match token count and device")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("targets must be integer IDs")
    if validate:
        ignored = targets == IGNORE_INDEX
        invalid = ((targets < 0) | (targets >= raw_logits.shape[-1])) & ~ignored
        if bool(invalid.any()):
            raise ValueError("target outside valid vocabulary")
    return _SoftcapSelectedLogprob.apply(raw_logits, targets, LOGIT_SOFTCAP)


def lm_head_logprob_fused(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_vocab_size: int = VALID_VOCAB_SIZE,
    validate: bool = True,
) -> torch.Tensor:
    """:func:`lm_head_logprob` with the softcap fused into the logprob kernel (CUDA).

    Same GEMM (``_UnembedFP32``) and the same result bit for bit; the capped
    FP32 logits are neither materialized nor saved for backward.
    """
    if hidden.ndim != 2 or min(hidden.shape) <= 0 or weight.ndim != 2:
        raise ValueError("expected nonempty 2-D hidden and unembedding weight")
    if weight.shape[1] != hidden.shape[1] or not 0 < valid_vocab_size <= weight.shape[0]:
        raise ValueError("invalid unembedding geometry or valid vocabulary size")
    if hidden.dtype != torch.bfloat16 or weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("unembedding requires BF16 hidden and BF16/FP32 weight")
    if hidden.device != weight.device or not hidden.is_cuda:
        raise ValueError("fused unembedding logprob needs both tensors on one CUDA device")
    raw = _UnembedFP32.apply(hidden, weight[:valid_vocab_size].bfloat16())
    return softcap_selected_logprob(raw, targets, validate=validate)


class _TensorCoreLmHeadLogprob(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, real_vocab, with_entropy):
        from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import lm_head_forward

        hidden = hidden.contiguous()
        weight = weight.contiguous()
        target_1d = targets.reshape(-1).to(torch.int64).contiguous()
        logp, lse, entropy = lm_head_forward(
            hidden,
            weight,
            target_1d,
            real_vocab,
            LOGIT_SOFTCAP,
            IGNORE_INDEX,
            with_entropy=with_entropy,
        )
        if entropy is None:
            entropy = lse.new_empty((0,))
        ctx.save_for_backward(hidden, weight, target_1d, lse)
        ctx.real_vocab = real_vocab
        ctx.mark_non_differentiable(lse, entropy)
        return logp, lse, entropy

    @staticmethod
    def backward(ctx, grad_logp, grad_lse, grad_entropy):
        from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import lm_head_backward

        hidden, weight, target_1d, lse = ctx.saved_tensors
        if grad_logp is None:
            return None, None, None, None, None
        d_hidden, d_weight = lm_head_backward(
            hidden,
            weight,
            target_1d,
            lse,
            grad_logp.reshape(-1).float().contiguous(),
            ctx.real_vocab,
            LOGIT_SOFTCAP,
            IGNORE_INDEX,
            need_hidden=ctx.needs_input_grad[0],
            need_weight=ctx.needs_input_grad[1],
        )
        return d_hidden, d_weight, None, None, None


def lm_head_logprob_tc(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_vocab_size: int = VALID_VOCAB_SIZE,
    validate: bool = True,
    return_lse: bool = False,
    return_entropy: bool = False,
):
    """Fused tensor-core LM head + softcap + selected logprob (strict v3 arithmetic).

    ``hidden [T, H]`` BF16 and the stored ``weight [V, H]`` (BF16, or FP32
    master weights cast to BF16) give the FP32 selected logprob of ``targets``
    over the first ``valid_vocab_size`` columns, with ``cap * tanh(x / cap)``,
    cap 30, and ignore index -100 (logprob 0, no gradient). The FP32 logits
    are never materialized: 64 fixed vocabulary tiles produce per-row
    ``(max, sumexp, target)`` partials merged in tile order. Each row's result
    depends only on that row. The logits use BF16 tensor-core MMA, so the bits
    differ from :func:`lm_head_logprob` (FP32 FFMA tile); the values agree to
    FP32 GEMM rounding. ``validate=False`` skips the target check (a host
    sync) for CUDA-graph capture. With ``return_lse`` the per-row FP32 LSE is
    also returned (no gradient). With ``return_entropy`` the per-row FP32
    entropy of the capped distribution is returned too (no gradient), from one
    more per-tile statistic; ``logp`` and ``lse`` have the same bits with or
    without it. Return order: ``logp``, then ``lse`` and ``entropy`` when
    requested.
    """
    if hidden.ndim != 2 or min(hidden.shape) <= 0 or weight.ndim != 2:
        raise ValueError("expected nonempty 2-D hidden and unembedding weight")
    if weight.shape[1] != hidden.shape[1] or not 0 < valid_vocab_size <= weight.shape[0]:
        raise ValueError("invalid unembedding geometry or valid vocabulary size")
    if hidden.dtype != torch.bfloat16 or weight.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("unembedding requires BF16 hidden and BF16/FP32 weight")
    if hidden.device != weight.device or not hidden.is_cuda:
        raise ValueError("tensor-core LM head needs both tensors on one CUDA device")
    if targets.shape != hidden.shape[:1] or targets.device != hidden.device:
        raise ValueError("targets must match token count and device")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("targets must be integer IDs")
    if validate:
        ignored = targets == IGNORE_INDEX
        invalid = ((targets < 0) | (targets >= valid_vocab_size)) & ~ignored
        if bool(invalid.any()):
            raise ValueError("target outside valid vocabulary")
    logp, lse, entropy = _TensorCoreLmHeadLogprob.apply(
        hidden, weight.to(torch.bfloat16), targets, valid_vocab_size, return_entropy
    )
    if not return_lse and not return_entropy:
        return logp
    out = [logp]
    if return_lse:
        out.append(lse)
    if return_entropy:
        out.append(entropy)
    return tuple(out)


def split_head_supported(device: torch.device) -> bool:
    """Whether :func:`lm_head_logits_lse_tc` gives the bits of :func:`lm_head_logprob_tc`.

    SM100, where the GEMM tile does not change bits, and the Triton release whose sum order
    the kernel repeats.
    """
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    import triton

    from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import SPLIT_HEAD_TRITON

    sm100 = torch.cuda.get_device_capability(device)[0] == 10
    return sm100 and triton.__version__.startswith(SPLIT_HEAD_TRITON)


@torch.no_grad()
def lm_head_logits_lse_tc(
    hidden: torch.Tensor, weight: torch.Tensor, *, valid_vocab_size: int = VALID_VOCAB_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sampling logits ``[T, V]`` and the ``lse [T]`` of :func:`lm_head_logprob_tc`, one GEMM.

    For an engine: it samples from the logits, then :func:`lm_head_logprob_from_lse_tc`
    gives the selected logprob without a second pass over the vocabulary. The logits are
    softcapped FP32, ``-inf`` at or past ``valid_vocab_size``. No gradient.
    """
    from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import lm_head_logits_lse
    from rl_engine.models.inkling2.dense_linear import fast_linear

    if not split_head_supported(hidden.device):
        raise RuntimeError("the split LM head needs SM100 and its Triton release")
    raw = fast_linear(hidden, weight[:valid_vocab_size], torch.float32)
    return lm_head_logits_lse(raw, weight.shape[0], valid_vocab_size, LOGIT_SOFTCAP)


@torch.no_grad()
def lm_head_logprob_from_lse_tc(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, lse: torch.Tensor
) -> torch.Tensor:
    """:func:`lm_head_logprob_tc` of ``targets`` given its ``lse``, bit for bit (no gradient).

    Only the targets' rows of ``weight`` are read. Targets must be valid ids or -100.
    """
    from rl_engine.backends.shared.triton.inkling2_ws1.lm_head_tc import lm_head_target_logprob
    from rl_engine.models.inkling2.dense_linear import fast_linear

    if targets.shape != hidden.shape[:1] or lse.shape != targets.shape:
        raise ValueError("one target and one lse per hidden row")
    if not targets.numel():
        return lse.clone()
    rows = weight.index_select(0, targets.clamp(min=0))
    raw = fast_linear(hidden, rows, torch.float32)
    return lm_head_target_logprob(raw, lse, targets, LOGIT_SOFTCAP, IGNORE_INDEX)
