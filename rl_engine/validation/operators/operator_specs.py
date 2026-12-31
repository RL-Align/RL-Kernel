# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.validation.operators.op_checks import CandidateSpec, OperatorCase
from rl_engine.validation.operators.operator_inputs import make_operator_inputs, operator_shape_name


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    op_class: str
    gold_path: str
    gold_method: str
    candidate_paths: dict[str, str]
    grad_input_names: tuple[str, ...] = ()
    grad_output_mode: str = "unit"
    gold_grad_dtype: torch.dtype | None = None


def _load_object(path: str) -> Any:
    module_path, object_name = path.rsplit(".", 1)
    # dynamic loading ops
    module = importlib.import_module(module_path)
    return getattr(module, object_name)


OP_SPECS = {
    "bagel_flow_sde_step_logp": OperatorSpec(
        name="bagel_flow_sde_step_logp",
        op_class="reduction",
        gold_path="rl_engine.reference.diffusion.BagelFlowSDEReference",
        gold_method="forward_fp64",
        candidate_paths={
            "pytorch": "rl_engine.reference.diffusion.BagelFlowSDEReference",
            "cuda": "rl_engine.backends.cuda.diffusion.BagelFlowSDECUDA",
        },
        grad_input_names=("sample", "velocity"),
    ),
    "rms_norm": OperatorSpec(
        name="rms_norm",
        op_class="reduction",
        gold_path="rl_engine.kernels.ops.pytorch.norm.rms_norm.NativeRMSNormOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.norm.rms_norm.NativeRMSNormOp",
            "triton": "rl_engine.kernels.ops.triton.rmsnorm_triton.RMSNormTritonOp",
            "cuda": "rl_engine.kernels.ops.cuda.norm.rmsnorm.RMSNormCudaOp",
            "cuda-sm90": "rl_engine.kernels.ops.cuda.norm.rmsnorm.RMSNormCudaOp",
            "ascend": "rl_engine.kernels.ops.ascend.norm.rmsnorm.RMSNormAscendOp",
        },
        grad_input_names=("x", "weight"),
    ),
    "qk_norm": OperatorSpec(
        name="qk_norm",
        op_class="reduction",
        gold_path="rl_engine.kernels.ops.pytorch.norm.rms_norm.NativeRMSNormOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.norm.rms_norm.NativeRMSNormOp",
            "triton": "rl_engine.kernels.ops.triton.rmsnorm_triton.RMSNormTritonOp",
            "cuda": "rl_engine.kernels.ops.cuda.norm.rmsnorm.RMSNormCudaOp",
            "cuda-sm90": "rl_engine.kernels.ops.cuda.norm.rmsnorm.RMSNormCudaOp",
            "ascend": "rl_engine.kernels.ops.ascend.norm.rmsnorm.RMSNormAscendOp",
        },
        grad_input_names=("x", "weight"),
    ),
    "attention": OperatorSpec(
        name="attention",
        op_class="attention",
        gold_path="rl_engine.kernels.ops.pytorch.attention.standard_attn.NativeAttentionOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.attention.standard_attn.NativeAttentionOp",
            "triton": (
                (
                    "rl_engine.kernels.ops.triton.attention.standard_attn.TritonBatchInvariantAt"
                    "tentionOp"
                )
            ),
            "cuda": (
                "rl_engine.kernels.ops.cuda.attention.deterministic_attn.DeterministicAttentionOp"
            ),
            "ascend": (
                (
                    "rl_engine.kernels.ops.ascend.attention.deterministic_attn.DeterministicAtte"
                    "ntionAscendOp"
                )
            ),
        },
        grad_input_names=("q", "k", "v"),
    ),
    # GRPO decode: every G group attends over one shared K/V sequence
    # ([B, Skv, D] instead of [B, Hkv, Skv, D]). Forward-only (no backward),
    # same surface as the CUDA PrefixSharedAttentionOp.
    "prefix_shared_attention": OperatorSpec(
        name="prefix_shared_attention",
        op_class="attention",
        gold_path="rl_engine.validation.operators.operator_specs.GtestPrefixSharedAttentionOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.validation.operators.operator_specs.GtestPrefixSharedAttentionOp",
            "cuda": (
                "rl_engine.kernels.ops.cuda.attention.prefix_shared_attn.PrefixSharedAttentionOp"
            ),
            "ascend": (
                (
                    "rl_engine.kernels.ops.ascend.attention.prefix_shared_attn.PrefixSharedAtten"
                    "tionAscendOp"
                )
            ),
        },
    ),
    "cp_attention": OperatorSpec(
        name="cp_attention",
        op_class="attention",
        gold_path=(
            (
                "rl_engine.kernels.ops.pytorch.attention.cp_attention.DeterministicCPAttenti"
                "onReferenceOp"
            )
        ),
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": (
                (
                    "rl_engine.kernels.ops.pytorch.attention.cp_attention.DeterministicCPAttenti"
                    "onReferenceOp"
                )
            ),
        },
        grad_input_names=("q", "k", "v"),
    ),
    "logp": OperatorSpec(
        name="logp",
        op_class="logprob",
        gold_path="rl_engine.kernels.ops.pytorch.loss.logp.NativeLogpOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.loss.logp.NativeLogpOp",
            "triton": "rl_engine.kernels.ops.triton.loss.logp.TritonLogpOp",
            "cuda": "rl_engine.kernels.ops.cuda.loss.logp.FusedLogpGenericOp",
            "cuda-generic": "rl_engine.kernels.ops.cuda.loss.logp.FusedLogpGenericOp",
            "cuda-sm90": "rl_engine.kernels.ops.cuda.loss.logp.FusedLogpSM90Op",
            "ascend": "rl_engine.kernels.ops.ascend.loss.logp.FusedLogpAscendOp",
        },
        grad_input_names=("logits",),
    ),
    "linear_logp": OperatorSpec(
        name="linear_logp",
        op_class="logprob",
        gold_path="rl_engine.kernels.ops.pytorch.loss.linear_logp.NativeLinearLogpOp",
        gold_method="apply",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.loss.linear_logp.NativeLinearLogpOp",
            "triton": "rl_engine.kernels.ops.triton.loss.linear_logp.TritonLinearLogpOp",
            "cuda-sm90": "rl_engine.kernels.ops.cuda.loss.linear_logp.FusedLinearLogpSM90Op",
            "ascend": "rl_engine.kernels.ops.ascend.loss.linear_logp.FusedLinearLogpAscendOp",
        },
        grad_input_names=("hidden", "lm_head_weight"),
    ),
    "embedding": OperatorSpec(
        name="embedding",
        op_class="elementwise",
        gold_path="rl_engine.kernels.ops.pytorch.linear.embedding.NativeEmbeddingOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.linear.embedding.NativeEmbeddingOp",
            "triton": "rl_engine.kernels.ops.triton.linear.embedding.TritonEmbeddingOp",
            "cuda-sm90": "rl_engine.kernels.ops.cuda.linear.embedding.SM90EmbeddingOp",
            "ascend": "rl_engine.kernels.ops.ascend.linear.embedding.AscendEmbeddingOp",
        },
        grad_input_names=("weight",),
    ),
    "bagel_latent_embed_io": OperatorSpec(
        name="bagel_latent_embed_io",
        op_class="reduction",
        gold_path=(
            "rl_engine.reference.model_specific.bagel.latent_embed_io.BagelLatentEmbedIOReference"
        ),
        gold_method="forward",
        candidate_paths={
            "cuda": (
                "rl_engine.backends.cuda.model_specific.bagel.latent_embed_io."
                "BagelLatentEmbedIOCudaOp"
            ),
            "cuda-sm90": (
                "rl_engine.backends.cuda.model_specific.bagel.latent_embed_io."
                "BagelLatentEmbedIOSm90Op"
            ),
        },
        grad_input_names=(
            "packed_latent",
            "vae2llm_weight",
            "vae2llm_bias",
            "fc1_weight",
            "fc1_bias",
            "fc2_weight",
            "fc2_bias",
        ),
        grad_output_mode="token_mean",
        gold_grad_dtype=torch.float64,
    ),
    "lm_head": OperatorSpec(
        name="lm_head",
        op_class="reduction",
        gold_path="rl_engine.kernels.ops.pytorch.linear.lm_head.NativeLMHeadOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.linear.lm_head.NativeLMHeadOp",
            "triton": "rl_engine.kernels.ops.triton.linear.lm_head.TritonLMHeadOp",
            "cuda-sm90": "rl_engine.kernels.ops.cuda.linear.lm_head.SM90LMHeadOp",
            "ascend": "rl_engine.kernels.ops.ascend.linear.lm_head.AscendLMHeadOp",
        },
        grad_input_names=("hidden", "weight"),
    ),
    "det_gemm": OperatorSpec(
        name="det_gemm",
        op_class="reduction",
        # The deterministic GEMM rounds every leaf and merge node to BF16, so
        # the accuracy gold must be the same leaf-space tree, not the
        # single-rounding torch.matmul (which fails structurally at
        # near-cancellation outputs on random inputs).
        gold_path="rl_engine.kernels.ops.pytorch.matmul.det_gemm.DetGemmTreeReferenceOp",
        gold_method="__call__",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp",
            "cuda": "rl_engine.kernels.ops.cuda.matmul.det_gemm.DetGemmOp",
            "triton": "rl_engine.kernels.ops.triton.matmul.det_gemm.TritonDetGemmOp",
            "ascend": "rl_engine.kernels.ops.ascend.matmul.det_gemm.DetGemmAscendOp",
        },
        grad_input_names=("a", "b"),
    ),
    "rope": OperatorSpec(
        name="rope",
        op_class="elementwise",
        gold_path="rl_engine.kernels.ops.pytorch.rotary_embedding.rope.NativeRoPEOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.rotary_embedding.rope.NativeRoPEOp",
            "triton": "rl_engine.kernels.ops.triton.rotary_embedding.rope.TritonRoPEOp",
            "cuda-sm90": "rl_engine.kernels.ops.cuda.rotary_embedding.rope.RoPESM90Op",
            "ascend": "rl_engine.kernels.ops.ascend.rotary_embedding.rope.RoPEAscendOp",
        },
        grad_input_names=("x",),
    ),
    "silu": OperatorSpec(
        name="silu",
        op_class="elementwise",
        gold_path="rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSiLUOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSiLUOp",
            "triton": "rl_engine.kernels.ops.triton.activation.swiglu.TritonSiLUOp",
            "cuda": "rl_engine.kernels.ops.cuda.activation.swiglu.SiLUCudaOp",
            "ascend": "rl_engine.kernels.ops.ascend.activation.silu.SiLUAscendOp",
        },
        grad_input_names=("x",),
    ),
    "swiglu": OperatorSpec(
        name="swiglu",
        op_class="elementwise",
        gold_path="rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSwiGLUOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSwiGLUOp",
            "triton": "rl_engine.kernels.ops.triton.activation.swiglu.TritonSwiGLUOp",
            "cuda": "rl_engine.kernels.ops.cuda.activation.swiglu.SwiGLUCudaOp",
            "ascend": "rl_engine.kernels.ops.ascend.activation.swiglu.SwiGLUAscendOp",
        },
        grad_input_names=("gate", "up"),
    ),
    "final_logit_softcap": OperatorSpec(
        name="final_logit_softcap",
        op_class="elementwise",
        gold_path=(
            "rl_engine.kernels.ops.pytorch.activation.final_logit_softcap."
            "NativeFinalLogitSoftcapOp"
        ),
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": (
                "rl_engine.kernels.ops.pytorch.activation.final_logit_softcap."
                "NativeFinalLogitSoftcapOp"
            ),
            "triton": (
                "rl_engine.kernels.ops.triton.activation.final_logit_softcap."
                "TritonFinalLogitSoftcapOp"
            ),
        },
        grad_input_names=("x",),
    ),
    "batch_invariant_logp": OperatorSpec(
        name="batch_invariant_logp",
        op_class="logprob",
        gold_path=(
            "rl_engine.kernels.ops.pytorch.loss.batch_invariant_logp.NativeBatchInvarian" "tLogpOp"
        ),
        gold_method="apply",
        candidate_paths={
            "pytorch": (
                "rl_engine.kernels.ops.pytorch.loss.batch_invariant_logp.NativeBatchInvarian"
                "tLogpOp"
            ),
            "triton": (
                "rl_engine.kernels.ops.triton.loss.batch_invariant_logp.TritonBatchInvariant"
                "LogpOp"
            ),
            "cuda-sm90": (
                "rl_engine.kernels.ops.cuda.loss.batch_invariant_logp.BatchInvariantLogpSM90" "Op"
            ),
            "ascend": (
                "rl_engine.kernels.ops.ascend.loss.batch_invariant_logp.BatchInvariantLogpAs"
                "cendOp"
            ),
        },
        grad_input_names=("logits",),
    ),
    "pack": OperatorSpec(
        name="pack",
        op_class="elementwise",
        gold_path="rl_engine.validation.operators.operator_specs.GtestPackOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.validation.operators.operator_specs.GtestPackOp",
        },
        grad_input_names=("x",),
    ),
}


class GtestPackOp:
    """gtest view of NativePackOp: compare the packed rows, not cu_seqlens."""

    op_class = "elementwise"

    def __init__(self) -> None:
        from rl_engine.reference.packing.pack import NativePackOp

        self._op = NativePackOp()

    def __call__(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.forward(x, mask)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        packed, _cu_seqlens = self._op(x, mask)
        return packed

    def forward_fp32(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        packed, _cu_seqlens = self._op(x.float(), mask)
        return packed


class GtestPrefixSharedAttentionOp:
    """gtest view of the prefix-shared layout: expand the shared K/V over the
    G groups and reuse the standard fp32 attention reference (non-causal,
    default scale), which is the gold for the CUDA/Ascend prefix-shared ops.
    """

    op_class = "attention"

    def __init__(self) -> None:
        from rl_engine.reference.attention.standard_attn import NativeAttentionOp

        self._op = NativeAttentionOp()

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self._op(q, k.unsqueeze(1), v.unsqueeze(1), causal=False)

    def forward_fp32(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self._op.forward_fp32(q, k.unsqueeze(1), v.unsqueeze(1), causal=False)


class _LogpSM90CandidateAdapter:
    def __init__(self, candidate: Any) -> None:
        self._candidate = candidate

    def __call__(self, logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = logits.shape[:-1]
        logits_2d = logits.contiguous().view(-1, logits.size(-1))
        labels_1d = token_ids.contiguous().view(-1)
        return self._candidate(logits_2d, labels_1d).view(orig_shape)


def _bagel_logp(
    op: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    *,
    dtype: torch.dtype,
) -> Callable[..., torch.Tensor]:
    """Expose the differentiable score to the operator checker."""

    def score(**inputs) -> torch.Tensor:
        observed = inputs.get("observed_next")
        expected = None
        if observed is not None:
            # Snapshot before calling the operator so an in-place write cannot hide drift.
            expected = observed.detach().to(dtype=dtype, copy=True)
            if inputs.get("valid_tokens") is not None:
                lengths = torch.as_tensor(inputs["valid_tokens"], device=expected.device)
                positions = torch.arange(expected.shape[1], device=expected.device)
                padding = positions[None, :] >= lengths[:, None]
                expected.masked_fill_(padding.unsqueeze(-1), 0)
        outputs = op(**inputs)
        if not isinstance(outputs, tuple) or len(outputs) != 2:
            raise TypeError("BAGEL SDE must return an (action, logp) tuple")
        action, logp = outputs
        sample = inputs["sample"]
        for name, value, shape in (
            ("action", action, sample.shape),
            ("logp", logp, sample.shape[:1]),
        ):
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"BAGEL SDE {name} must be a tensor")
            if value.shape != shape or value.dtype != dtype or value.device != sample.device:
                raise ValueError(
                    f"BAGEL SDE {name} expected {shape}, {dtype}, {sample.device}, "
                    f"got {value.shape}, {value.dtype}, {value.device}"
                )
        if action.requires_grad or not torch.isfinite(action).all():
            raise ValueError("BAGEL SDE action must be detached and finite")
        if any(
            isinstance(value, torch.Tensor)
            and action.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
            for value in inputs.values()
        ):
            raise ValueError("BAGEL SDE action must have independent storage")
        if expected is not None:
            bits = torch.int32 if dtype == torch.float32 else torch.int64
            if not torch.equal(action.contiguous().view(bits), expected.contiguous().view(bits)):
                raise ValueError(
                    "BAGEL SDE replay action must match observed_next with zero padding"
                )
        return logp

    return score


def operator_names() -> tuple[str, ...]:
    return tuple(OP_SPECS)


def make_operator_case(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> OperatorCase:
    spec = OP_SPECS[args.op]
    gold_op = _load_object(spec.gold_path)()
    gold_fn = getattr(gold_op, spec.gold_method)
    if args.op == "bagel_flow_sde_step_logp":
        gold_fn = _bagel_logp(gold_fn, dtype=torch.float64)
    return OperatorCase(
        name=f"{args.op}-{dtype}-{operator_shape_name(args.op, args)}",
        op_class=spec.op_class,
        dtype=dtype,
        inputs=make_operator_inputs(args.op, args, dtype, device),
        gold_fn=gold_fn,
        grad_input_names=spec.grad_input_names,
        grad_output_mode=spec.grad_output_mode,
        gold_grad_dtype=spec.gold_grad_dtype,
    )


def make_candidate(args: argparse.Namespace) -> CandidateSpec:
    spec = OP_SPECS[args.op]
    candidate_name = "pytorch" if args.candidate == "native" else args.candidate

    if candidate_name in spec.candidate_paths:
        candidate_op = _load_object(spec.candidate_paths[candidate_name])()
        if args.op == "logp" and candidate_name == "cuda-sm90":
            candidate_op = _LogpSM90CandidateAdapter(candidate_op)
        elif args.op == "bagel_flow_sde_step_logp":
            candidate_op = _bagel_logp(candidate_op, dtype=torch.float32)
        return CandidateSpec(
            name=f"{candidate_name}-{args.op}",
            backend=candidate_name,
            arch_key=args.arch_key,
            fn=candidate_op,
        )

    supported = sorted([*spec.candidate_paths, "native"])
    raise ValueError(
        f"unsupported candidate {args.candidate!r} for op {args.op!r}; "
        f"supported candidates: {', '.join(supported)}"
    )
