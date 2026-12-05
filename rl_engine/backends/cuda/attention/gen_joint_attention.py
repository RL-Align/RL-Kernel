# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA execution and input adapters for packed BAGEL joint attention."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Sequence
from functools import cache
from itertools import accumulate

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.gen_joint_attention import (
    JointAttentionInputs,
    validate_gen_joint_attention,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

_CUDA_REF = "cuda_det_varlen_ref"
_TRITON = "triton_det_varlen"
_FA4 = "fa4_cute_varlen"
# deterministic_attention.cu backward launches grid.y = ceil(Skv / 16) (CUDA max 65,535).
_CUDA_REF_MAX_BWD_SKV = 65535 * 16
# Both cuda_det_varlen_ref and triton_det_varlen map B * Hq (B=1) to CUDA grid.z (max 65,535).
_MATERIALIZING_MAX_HQ = 65535
_BACKWARD_IDS = {
    _CUDA_REF: "rl_engine._C.deterministic_attention_backward",
    _TRITON: "triton.deterministic_attention_backward",
    _FA4: "flash_attn.cute.varlen_backward",
}
_FA4_CONTROLS = {
    "cu_seqlens_q",
    "cu_seqlens_k",
    "max_seqlen_q",
    "max_seqlen_k",
    "softmax_scale",
    "causal",
    "num_splits",
    "pack_gqa",
    "deterministic",
    "return_lse",
}


def _check_cuda(q: Tensor) -> None:
    if q.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("gen_joint_attention requires NVIDIA CUDA tensors")


def _resolve_backend(q: Tensor, backend: str, allow_fa4_fastmath: bool, sm90_only: bool) -> str:
    if backend not in ("auto", _CUDA_REF, _TRITON, _FA4):
        raise ValueError(f"unknown gen_joint_attention backend {backend!r}")
    if not isinstance(allow_fa4_fastmath, bool):
        raise TypeError(
            f"allow_fa4_fastmath must be a bool, got {type(allow_fa4_fastmath).__name__}"
        )
    if backend == _FA4 and not allow_fa4_fastmath:
        raise ValueError(
            "fa4_cute_varlen requires allow_fa4_fastmath=True because FA4 softmax uses "
            "exp2(fastmath=True), rcp_approx and log2(fastmath=True)"
        )
    major, _ = torch.cuda.get_device_capability(q.device)
    if sm90_only and (major != 9 or backend == _TRITON):
        raise RuntimeError("cuda-sm90 requires Hopper SM90 and a Hopper backend")
    if major < 8:
        raise RuntimeError("gen_joint_attention requires CUDA SM80 or newer")
    if backend == "auto":
        return _CUDA_REF if major == 9 else _TRITON
    if backend in (_CUDA_REF, _FA4) and major != 9:
        raise RuntimeError(f"{backend} requires Hopper SM90")
    return backend


@cache
def _load_fa4_varlen() -> Callable:
    errors = []
    for module_name in (
        "vllm.vllm_flash_attn.cute.interface",
        "flash_attn.cute.interface",
    ):
        try:
            op = importlib.import_module(module_name).flash_attn_varlen_func
            parameters = inspect.signature(op).parameters
            missing = _FA4_CONTROLS.difference(
                name
                for name, param in parameters.items()
                if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
            )
            if missing:
                raise ValueError(f"missing varlen controls {', '.join(sorted(missing))}")
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            errors.append(f"{module_name}: {exc}")
        else:
            return op
    raise RuntimeError("FA4 CuTe varlen API unavailable (" + "; ".join(errors) + ")")


@cache
def _triton_branch_op() -> Callable:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    from rl_engine.backends.shared.triton.attention.deterministic_attn import (
        _QK_BLOCK_K,
        _QK_BLOCK_Q,
        _SOFTMAX_LANES,
        TritonDeterministicAttentionOp,
        _pv_kernel,
        _qk_kernel,
        _tree_sum_256,
        _TritonDeterministicAttentionFn,
    )

    softmax_lanes = tl.constexpr(_SOFTMAX_LANES)

    @triton.jit
    def _cuda_softmax_lse(scores, lse, sq, skv, causal):
        # Match the shared core's lane assignment and tree. Its CUDA tl.exp/log
        # and floating division can lower to approximate math. Use libdevice
        # and IEEE division for this strict CUDA profile.
        row = tl.program_id(0)
        row_scores = scores + row.to(tl.int64) * skv
        limit = tl.where(causal, skv - sq + row % sq + 1, skv)
        lane = tl.arange(0, softmax_lanes)
        neg_inf = float("-inf")
        lane_max = tl.full((softmax_lanes,), neg_inf, tl.float32)
        for start in range(0, skv, softmax_lanes):
            cols = start + lane
            scores_block = tl.load(row_scores + cols, mask=cols < limit, other=neg_inf)
            lane_max = tl.maximum(lane_max, scores_block)
        row_max = tl.max(lane_max, axis=0)

        lane_sum = tl.zeros((softmax_lanes,), tl.float32)
        for start in range(0, skv, softmax_lanes):
            cols = start + lane
            scores_block = tl.load(row_scores + cols, mask=cols < limit, other=neg_inf)
            probs = tl.where(cols < limit, libdevice.exp(scores_block - row_max), 0.0)
            tl.store(row_scores + cols, probs, mask=cols < skv)
            lane_sum += probs
        row_sum = _tree_sum_256(lane_sum)

        for start in range(0, skv, softmax_lanes):
            cols = start + lane
            probs = tl.load(row_scores + cols, mask=cols < skv, other=0.0)
            tl.store(row_scores + cols, tl.div_rn(probs, row_sum), mask=cols < skv)
        tl.store(lse + row, row_max + libdevice.log(row_sum))

    class _StrictTritonAttentionFn(_TritonDeterministicAttentionFn):
        @staticmethod
        def forward(ctx, q, k, v, causal, scale, key_padding_mask, output_fp32):
            batch, hq, sq, dim = q.shape
            hkv, skv = k.shape[1:3]
            rows = batch * hq * sq
            scores = torch.empty((batch, hq, sq, skv), device=q.device, dtype=torch.float32)
            lse = torch.empty((batch, hq, sq), device=q.device, dtype=torch.float32)
            out = torch.empty_like(q)
            _qk_kernel[(triton.cdiv(skv, _QK_BLOCK_K), triton.cdiv(sq, _QK_BLOCK_Q), batch * hq)](
                q,
                k,
                scores,
                scale,
                hq,
                hkv,
                sq,
                skv,
                D=dim,
                BLOCK_Q=_QK_BLOCK_Q,
                BLOCK_K=_QK_BLOCK_K,
                num_warps=4,
            )
            _cuda_softmax_lse[(rows,)](
                scores,
                lse,
                sq,
                skv,
                causal,
                num_warps=4,
                enable_reflect_ftz=False,
                enable_fp_fusion=False,
            )
            _pv_kernel[(rows,)](scores, v, out, hq, hkv, sq, skv, D=dim, BLOCK_D=dim, num_warps=4)
            ctx.save_for_backward(q, k, v, scores, None)
            ctx.scale = scale
            ctx.mark_non_differentiable(lse)
            return out, lse

    class _StrictTritonAttentionOp(TritonDeterministicAttentionOp):
        def forward_with_lse(self, q, k, v, *, causal, scale, key_padding_mask):
            self._validate_inputs(q, k, v, key_padding_mask)
            return _StrictTritonAttentionFn.apply(q, k, v, causal, scale, key_padding_mask, False)

    return _StrictTritonAttentionOp(require_bitwise_libm=False).forward_with_lse


def _branch_op(backend: str) -> Callable:
    if backend == _TRITON:
        return _triton_branch_op()

    from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionOp

    return DeterministicAttentionOp().forward_with_lse


class _GuardedAttention(torch.autograd.Function):
    """Run the backend's existing autograd under the input device and autocast guards."""

    @staticmethod
    def forward(ctx, q, k, v, run, backend):
        ctx.set_materialize_grads(False)
        inputs = tuple(t.detach().requires_grad_(t.requires_grad) for t in (q, k, v))
        with (
            torch.cuda.device(q.device),
            torch.autocast("cuda", enabled=False),
            torch.enable_grad(),
        ):
            out, lse = run(*inputs)
        ctx.save_for_backward(out, *inputs)
        ctx.backend = backend
        lse = lse.detach()
        ctx.mark_non_differentiable(lse)
        return out.detach(), lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out, _grad_lse):
        if grad_out is None:
            return None, None, None, None, None
        out, q, k, v = ctx.saved_tensors
        inputs = (q, k, v)
        with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
            grads = iter(
                torch.autograd.grad(
                    out, tuple(t for t in inputs if t.requires_grad), grad_out, retain_graph=True
                )
            )
            dq, dk, dv = (next(grads) if t.requires_grad else None for t in inputs)
            record_backward(
                "gen_joint_attention",
                kernel_id=_BACKWARD_IDS[ctx.backend],
                impl=ctx.backend,
                family="triton" if ctx.backend == _TRITON else "cuda",
            )
        return dq, dk, dv, None, None


def _head_major(t: Tensor) -> Tensor:
    return t.transpose(0, 1).unsqueeze(0).contiguous()


class GenJointAttentionOp:
    """BF16 packed attention on NVIDIA CUDA with explicit backend selection."""

    _sm90_only = False

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, return_lse: bool = False, **kwargs):
        out, lse, _ = self.forward_with_provenance(*args, **kwargs)
        return (out, lse) if return_lse else out

    def forward_with_provenance(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        *,
        causal: bool = False,
        softmax_scale: float | None = None,
        backend: str = "auto",
        allow_fa4_fastmath: bool = False,
        num_splits: int = 1,
    ) -> tuple[Tensor, Tensor, dict[str, object]]:
        _check_cuda(q)
        if any(t.dtype != torch.bfloat16 for t in (q, k, v)):
            raise ValueError("gen_joint_attention requires BF16 q/k/v")
        if num_splits != 1:
            raise ValueError("gen_joint_attention requires num_splits=1")
        q_offsets, k_offsets, scale = validate_gen_joint_attention(
            q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale
        )
        resolved = _resolve_backend(q, backend, allow_fa4_fastmath, self._sm90_only)

        with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
            if resolved == _FA4:
                fa4 = _load_fa4_varlen()
                cu_q = cu_seqlens_q.to(q.device, non_blocking=True).contiguous()
                cu_k = cu_seqlens_k.to(q.device, non_blocking=True).contiguous()
                max_q = max(
                    end - start for start, end in zip(q_offsets[:-1], q_offsets[1:], strict=True)
                )
                max_k = max(
                    end - start for start, end in zip(k_offsets[:-1], k_offsets[1:], strict=True)
                )

                def run(q, k, v):
                    return fa4(
                        q.contiguous(),
                        k.contiguous(),
                        v.contiguous(),
                        cu_seqlens_q=cu_q,
                        cu_seqlens_k=cu_k,
                        max_seqlen_q=max_q,
                        max_seqlen_k=max_k,
                        softmax_scale=scale,
                        causal=causal,
                        num_splits=1,
                        pack_gqa=False,
                        deterministic=True,
                        return_lse=True,
                    )

            else:
                if q.size(1) > _MATERIALIZING_MAX_HQ:
                    raise ValueError(
                        f"{resolved} supports Hq <= {_MATERIALIZING_MAX_HQ}, got {q.size(1)}"
                    )
                op = _branch_op(resolved)

                def run(q, k, v):
                    outs, lses = [], []
                    for q0, q1, k0, k1 in zip(
                        q_offsets[:-1], q_offsets[1:], k_offsets[:-1], k_offsets[1:], strict=True
                    ):
                        out, lse = op(
                            _head_major(q[q0:q1]),
                            _head_major(k[k0:k1]),
                            _head_major(v[k0:k1]),
                            causal=causal,
                            scale=scale,
                            key_padding_mask=None,
                        )
                        outs.append(out.squeeze(0).transpose(0, 1).contiguous())
                        lses.append(lse.squeeze(0).contiguous())
                    return torch.cat(outs, dim=0), torch.cat(lses, dim=1)

            needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
            if resolved == _CUDA_REF and needs_grad:
                max_k_branch = max(
                    end - start for start, end in zip(k_offsets[:-1], k_offsets[1:], strict=True)
                )
                if max_k_branch > _CUDA_REF_MAX_BWD_SKV:
                    raise ValueError(
                        f"{_CUDA_REF} backward supports branch Skv <= {_CUDA_REF_MAX_BWD_SKV}, "
                        f"got {max_k_branch}"
                    )
            if needs_grad:
                out, lse = _GuardedAttention.apply(q, k, v, run, resolved)
            else:
                out, lse = run(q, k, v)

        return (
            out,
            lse.detach(),
            {
                "backend": resolved,
                "uses_fastmath": resolved == _FA4,
                "fastmath_ops": ("exp2", "rcp_approx", "log2") if resolved == _FA4 else (),
                "split_kv": False,
                "deterministic_backward": True,
            },
        )


class GenJointAttentionSm90Op(GenJointAttentionOp):
    """Candidate for Hopper-only validation."""

    _sm90_only = True


def _pack(qs: Sequence[Tensor], ks: Sequence[Tensor], vs: Sequence[Tensor]) -> JointAttentionInputs:
    if not qs:
        raise ValueError("at least one joint attention branch is required")
    cu_q = torch.tensor([0, *accumulate(q.size(0) for q in qs)], dtype=torch.int32, device="cpu")
    cu_k = torch.tensor([0, *accumulate(k.size(0) for k in ks)], dtype=torch.int32, device="cpu")
    return JointAttentionInputs(torch.cat(qs), torch.cat(ks), torch.cat(vs), cu_q, cu_k)


def pack_bagel_joint_branches(
    branches: Sequence[tuple[Tensor | None, Tensor | None, Tensor, Tensor, Tensor]],
) -> JointAttentionInputs:
    """Pack (prompt_k, prompt_v, gen_q, gen_k, gen_v) for each CFG branch."""
    qs, ks, vs = [], [], []
    for prompt_k, prompt_v, gen_q, gen_k, gen_v in branches:
        if gen_q.ndim != 3 or gen_k.ndim != 3 or gen_k.shape != gen_v.shape:
            raise ValueError("generation q/k/v must be rank 3 with matching k/v shapes")
        if gen_q.size(0) != gen_k.size(0) or gen_q.size(0) == 0:
            raise ValueError("generation q/k/v must have matching positive token lengths")
        if (prompt_k is None) != (prompt_v is None):
            raise ValueError("prompt_k and prompt_v must both be given or both be None")
        if prompt_k is not None and prompt_v is not None:
            if prompt_k.shape != prompt_v.shape or prompt_k.shape[1:] != gen_k.shape[1:]:
                raise ValueError("prompt k/v geometry must match generation k/v")
            gen_k = torch.cat((prompt_k, gen_k))
            gen_v = torch.cat((prompt_v, gen_v))
        qs.append(gen_q)
        ks.append(gen_k)
        vs.append(gen_v)
    return _pack(qs, ks, vs)


def unpad_bagel_joint_attention(
    q: Tensor, k: Tensor, v: Tensor, key_padding_mask: Tensor
) -> JointAttentionInputs:
    """Strip exterior KV padding from [B, H, S, D]. True mask entries are kept."""
    if q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.size(0) != k.size(0):
        raise ValueError("q/k/v must be [B, H, S, D] with matching batch and k/v shapes")
    if key_padding_mask.dtype != torch.bool or key_padding_mask.shape != (k.size(0), k.size(2)):
        raise ValueError("key_padding_mask must be bool with shape [B, Skv]")
    qs, ks, vs = [], [], []
    for qb, kb, vb, keep in zip(q, k, v, key_padding_mask.tolist(), strict=True):
        if not any(keep):
            raise ValueError("each branch must have a nonempty KV span")
        start = keep.index(True)
        end = len(keep) - keep[::-1].index(True)
        if not all(keep[start:end]):
            raise ValueError("key_padding_mask must keep a contiguous KV span")
        if end - start < q.size(2):
            raise ValueError("each branch must have Skv >= Sq after unpadding")
        qs.append(qb.transpose(0, 1))
        ks.append(kb[:, start:end].transpose(0, 1))
        vs.append(vb[:, start:end].transpose(0, 1))
    return _pack(qs, ks, vs)
