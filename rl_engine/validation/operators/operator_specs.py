# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import argparse
import importlib
from contextlib import contextmanager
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


def _load_object(path: str) -> Any:
    module_path, object_name = path.rsplit(".", 1)
    # dynamic loading ops
    module = importlib.import_module(module_path)
    return getattr(module, object_name)


OP_SPECS = {
    "h3_mm_rope_3axis_partial": OperatorSpec(
        name="h3_mm_rope_3axis_partial",
        op_class="elementwise",
        gold_path="rl_engine.reference.rope.h3_mm_rope.NativeH3MMRoPEOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.rope.h3_mm_rope.NativeH3MMRoPEOp",
            "triton": "rl_engine.backends.shared.triton.rope.h3_mm_rope.TritonH3MMRoPEOp",
        },
        grad_input_names=("x",),
    ),
    "h3_full_attention": OperatorSpec(
        name="h3_full_attention",
        op_class="attention",
        gold_path=("rl_engine.reference.attention.standard_attn.H3FullAttentionReference"),
        gold_method="forward_fp32",
        candidate_paths={
            "cuda": "rl_engine.backends.cuda.attention.h3_full_attention.H3FullAttentionOp",
        },
        grad_input_names=("q", "k", "v"),
    ),
    "video_input_projection_fp32": OperatorSpec(
        name="video_input_projection_fp32",
        op_class="reduction",
        gold_path=(
            "rl_engine.reference.gemm.video_input_projection_fp32.NativeVideoInputProjectionFP32Op"
        ),
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": (
                "rl_engine.reference.gemm.video_input_projection_fp32."
                "NativeVideoInputProjectionFP32Op"
            ),
            "triton": (
                "rl_engine.backends.shared.triton.gemm.video_input_projection_fp32."
                "TritonVideoInputProjectionFP32Op"
            ),
        },
        grad_input_names=("x", "weight", "bias"),
    ),
    "video_output_projection_fp32": OperatorSpec(
        name="video_output_projection_fp32",
        op_class="reduction",
        gold_path=(
            "rl_engine.reference.gemm.video_output_projection_fp32."
            "NativeVideoOutputProjectionFP32Op"
        ),
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": (
                "rl_engine.reference.gemm.video_output_projection_fp32."
                "NativeVideoOutputProjectionFP32Op"
            ),
            "triton": (
                "rl_engine.backends.shared.triton.gemm.video_output_projection_fp32."
                "TritonVideoOutputProjectionFP32Op"
            ),
        },
        grad_input_names=("x", "weight", "bias"),
    ),
    "index_select": OperatorSpec(
        name="index_select",
        op_class="reduction",
        gold_path="rl_engine.reference.embedding.index_select.NativeIndexSelectOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.embedding.index_select.NativeIndexSelectOp",
            "triton": "rl_engine.backends.shared.triton.embedding.index_select.TritonIndexSelectOp",
        },
        # The integer indices and selection mode only route the gradient back to x.
        grad_input_names=("x",),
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
    "conditioning_noise_mix": OperatorSpec(
        name="conditioning_noise_mix",
        op_class="elementwise",
        gold_path="rl_engine.reference.conditioning.conditioning_noise_mix."
        "NativeConditioningNoiseMixOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.conditioning.conditioning_noise_mix."
            "NativeConditioningNoiseMixOp",
            "cuda": "rl_engine.backends.cuda.conditioning.conditioning_noise_mix."
            "ConditioningNoiseMixCudaOp",
        },
        grad_input_names=("sample", "noise"),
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
    # MiniMax-H3 (RFC #420) conditioning path. The op is FP32 end to end, so
    # its FP32 rows are the declared contract; other dtypes only change the
    # timestep input's storage dtype.
    "timestep_sinusoid_h3": OperatorSpec(
        name="timestep_sinusoid_h3",
        op_class="elementwise",
        gold_path="rl_engine.reference.minimax_h3.timestep_sinusoid.NativeH3TimestepSinusoidOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": (
                "rl_engine.reference.minimax_h3.timestep_sinusoid.NativeH3TimestepSinusoidOp"
            ),
            "cuda": (
                "rl_engine.backends.cuda.model_specific.minimax_h3."
                "timestep_sinusoid.H3TimestepSinusoidCudaOp"
            ),
        },
        grad_input_names=("timestep",),
    ),
    "timestep_mlp_fp32": OperatorSpec(
        name="timestep_mlp_fp32",
        op_class="reduction",
        gold_path="rl_engine.reference.minimax_h3.timestep_mlp.NativeH3TimestepMLPOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.minimax_h3.timestep_mlp.NativeH3TimestepMLPOp",
            "cuda": (
                "rl_engine.backends.cuda.model_specific.minimax_h3."
                "timestep_mlp.H3TimestepMLPCudaOp"
            ),
        },
        grad_input_names=("x", "w1", "b1", "w2", "b2"),
    ),
    "adaln_projection_3mod": OperatorSpec(
        name="adaln_projection_3mod",
        op_class="reduction",
        gold_path=("rl_engine.reference.minimax_h3.adaln_projection.NativeH3AdaLNProjectionOp"),
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": (
                "rl_engine.reference.minimax_h3.adaln_projection.NativeH3AdaLNProjectionOp"
            ),
            "cuda": (
                "rl_engine.backends.cuda.model_specific.minimax_h3."
                "adaln_projection.H3AdaLNProjectionCudaOp"
            ),
        },
        grad_input_names=("temb", "weight", "bias"),
    ),
    # The gather's forward is a copy (asserted bitwise in tests/models/minimax_h3), but its VJP
    # sums every packed position of a table row, so it is judged as a reduction.
    "adaln_row_gather": OperatorSpec(
        name="adaln_row_gather",
        op_class="reduction",
        gold_path="rl_engine.reference.minimax_h3.adaln_row_gather.NativeH3AdaLNRowGatherOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": ("rl_engine.reference.minimax_h3.adaln_row_gather.NativeH3AdaLNRowGatherOp"),
            "cuda": (
                "rl_engine.backends.cuda.model_specific.minimax_h3."
                "adaln_row_gather.H3AdaLNRowGatherCudaOp"
            ),
        },
        grad_input_names=("rows",),
    ),
    "h3_rmsnorm": OperatorSpec(
        name="h3_rmsnorm",
        op_class="reduction",
        gold_path="rl_engine.reference.minimax_h3.rmsnorm.NativeH3RMSNormOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.minimax_h3.rmsnorm.NativeH3RMSNormOp",
            "cuda": "rl_engine.backends.cuda.model_specific.minimax_h3.rmsnorm.H3RMSNormCudaOp",
        },
        grad_input_names=("x", "weight"),
    ),
    "h3_qk_rmsnorm_d128": OperatorSpec(
        name="h3_qk_rmsnorm_d128",
        op_class="reduction",
        gold_path="rl_engine.reference.minimax_h3.qk_rmsnorm.NativeH3QKRMSNormOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.minimax_h3.qk_rmsnorm.NativeH3QKRMSNormOp",
            "cuda": (
                "rl_engine.backends.cuda.model_specific.minimax_h3.qk_rmsnorm.H3QKRMSNormCudaOp"
            ),
        },
        grad_input_names=("x", "weight"),
    ),
    "adaln_gate_residual": OperatorSpec(
        name="adaln_gate_residual",
        op_class="reduction",  # forward is elementwise; the gate VJP sums positions
        gold_path="rl_engine.reference.minimax_h3.gate_residual.NativeH3GateResidualOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.minimax_h3.gate_residual.NativeH3GateResidualOp",
            "cuda": (
                "rl_engine.backends.cuda.model_specific.minimax_h3."
                "gate_residual.H3GateResidualCudaOp"
            ),
        },
        grad_input_names=("residual", "y", "gate"),
    ),
    "final_adaln_out": OperatorSpec(
        name="final_adaln_out",
        op_class="reduction",
        gold_path="rl_engine.reference.minimax_h3.final_adaln_out.NativeH3FinalAdaLNOutOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": ("rl_engine.reference.minimax_h3.final_adaln_out.NativeH3FinalAdaLNOutOp"),
            "cuda": (
                "rl_engine.backends.cuda.model_specific.minimax_h3."
                "final_adaln_out.H3FinalAdaLNOutCudaOp"
            ),
        },
        grad_input_names=("x", "norm_weight", "temb", "weight", "bias"),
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
    "packed_index_copy": OperatorSpec(
        name="packed_index_copy",
        op_class="elementwise",
        gold_path="rl_engine.reference.packing.packed_index_copy.NativePackedIndexCopyOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.packing.packed_index_copy.NativePackedIndexCopyOp",
            "cuda": "rl_engine.backends.cuda.packing.packed_index_copy.PackedIndexCopyCudaOp",
        },
        grad_input_names=("text", "video", "audio"),
    ),
    "video_patch_pack_unpack": OperatorSpec(
        name="video_patch_pack_unpack",
        op_class="elementwise",
        gold_path="rl_engine.validation.operators.operator_specs.GtestVideoPatchPackUnpackOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": (
                "rl_engine.reference.packing.video_patch_pack_unpack.NativeVideoPatchPackUnpackOp"
            ),
        },
        grad_input_names=("x",),
    ),
    # MiniMax-H3 deterministic rectified-flow Euler step (RFC #420 h3_ode_step).
    # Element-wise, no reduction: Axis-A batch invariance is expected bitwise.
    "h3_ode_step": OperatorSpec(
        name="h3_ode_step",
        op_class="elementwise",
        gold_path="rl_engine.reference.flow.ode_step.NativeH3OdeStepOp",
        gold_method="forward_fp32",
        # ``pytorch`` is the declared reference candidate, as in the other
        # reference-backed specs: the harness calls it through ``forward`` (public
        # entry, dtype cast and validation) while the gold uses ``forward_fp32``,
        # so the comparison covers that path rather than discriminating numerics.
        candidate_paths={
            "pytorch": "rl_engine.reference.flow.ode_step.NativeH3OdeStepOp",
            "triton": ("rl_engine.backends.shared.triton.flow.ode_step.H3OdeStepTritonOp"),
            "cuda": "rl_engine.backends.cuda.flow.ode_step.H3OdeStepCUDAOp",
            "cuda-sm90": "rl_engine.backends.cuda.flow.ode_step.H3OdeStepCUDAOp",
        },
        grad_input_names=("xt", "v"),
    ),
    # MiniMax-H3-Image velocity-form Euler step (RFC #738 image_velocity_step).
    "h3_image_velocity_step": OperatorSpec(
        name="h3_image_velocity_step",
        op_class="elementwise",
        gold_path="rl_engine.reference.flow.velocity_step.NativeH3ImageVelocityStepOp",
        gold_method="forward_fp32",
        candidate_paths={
            "pytorch": "rl_engine.reference.flow.velocity_step.NativeH3ImageVelocityStepOp",
            "triton": (
                "rl_engine.backends.shared.triton.flow.velocity_step.H3ImageVelocityStepTritonOp"
            ),
        },
        grad_input_names=("xt", "v"),
    ),
}


class GtestVideoPatchPackUnpackOp:
    """Adapt the two video permutation methods to the callable gtest interface."""

    def __init__(self, candidate: Any = None) -> None:
        if candidate is None:
            from rl_engine.reference.packing.video_patch_pack_unpack import (
                NativeVideoPatchPackUnpackOp,
            )

            candidate = NativeVideoPatchPackUnpackOp()
        self._op = candidate

    def __call__(
        self, x: torch.Tensor, shape: tuple[int, int, int, int, int], unpack: bool
    ) -> torch.Tensor:
        return self._op.unpack(x, shape) if unpack else self._op.pack(x)

    def forward_fp32(
        self, x: torch.Tensor, shape: tuple[int, int, int, int, int], unpack: bool
    ) -> torch.Tensor:
        from rl_engine.reference.packing.video_patch_pack_unpack import (
            pack_video_patch_reference,
            unpack_video_patch_reference,
        )

        return (
            unpack_video_patch_reference(x.float(), shape)
            if unpack
            else pack_video_patch_reference(x.float())
        )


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


def operator_names() -> tuple[str, ...]:
    return tuple(OP_SPECS)


def make_operator_case(
    args: argparse.Namespace, dtype: torch.dtype, device: torch.device
) -> OperatorCase:
    spec = OP_SPECS[args.op]
    gold_op = _load_object(spec.gold_path)()
    gold_fn = getattr(gold_op, spec.gold_method)
    return OperatorCase(
        name=f"{args.op}-{dtype}-{operator_shape_name(args.op, args)}",
        op_class=spec.op_class,
        dtype=dtype,
        inputs=make_operator_inputs(args.op, args, dtype, device),
        gold_fn=gold_fn,
        grad_input_names=spec.grad_input_names,
    )


def make_candidate(args: argparse.Namespace) -> CandidateSpec:
    spec = OP_SPECS[args.op]
    candidate_name = "pytorch" if args.candidate == "native" else args.candidate

    if candidate_name in spec.candidate_paths:
        candidate_op = _load_object(spec.candidate_paths[candidate_name])()
        if args.op == "logp" and candidate_name == "cuda-sm90":
            candidate_op = _LogpSM90CandidateAdapter(candidate_op)
        elif args.op == "video_patch_pack_unpack":
            candidate_op = GtestVideoPatchPackUnpackOp(candidate_op)
        return CandidateSpec(
            name=f"{candidate_name}-{args.op}",
            backend=candidate_name,
            arch_key=args.arch_key,
            fn=candidate_op,
            backward_context_factory=(
                _canonical_validation_context
                if args.op in {"video_input_projection_fp32", "video_output_projection_fp32"}
                and candidate_name != "pytorch"
                else None
            ),
        )

    supported = sorted([*spec.candidate_paths, "native"])
    raise ValueError(
        f"unsupported candidate {args.candidate!r} for op {args.op!r}; "
        f"supported candidates: {', '.join(supported)}"
    )


@contextmanager
def _canonical_validation_context():
    """Keep the session active for forward/backward and check contributions on exit."""

    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

    with canonical_backward_session() as session:
        yield session
        session.validate_complete()
