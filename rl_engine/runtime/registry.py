# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
import math
import os
from enum import Enum, EnumMeta
from typing import Any, Dict, Optional, Set, Type

import torch

from rl_engine.contracts.operators.attention import (
    AttentionBackendCapability,
    AttentionContract,
    AttentionContractError,
    AttentionDispatchResult,
    AttentionDType,
    AttentionMode,
    AttentionRole,
)
from rl_engine.contracts.operators.logprob import (
    IMPLEMENTATION_KINDS,
    DeterminismScope,
    LogprobBackendCapability,
    LogprobContract,
    LogprobContractError,
    LogprobDispatchResult,
    LogprobDType,
    LogprobRole,
    MaskMode,
)
from rl_engine.platforms.device import device_ctx
from rl_engine.runtime.semantic_registry import (
    OperatorBackendDescriptor,
    OperatorFallbackPolicy,
    OperatorLifecycle,
    SemanticOperatorCatalog,
)
from rl_engine.utils.logger import logger


def _rocm_vocab_logprob_native_available() -> bool:
    """Return whether the strict ROCm tile kernel is actually loadable."""

    if torch.version.hip is None:
        return False
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except ImportError:
        return False
    return bool(_EXT_AVAILABLE and hasattr(_C, "deterministic_logp_tile_stats"))


class _KernelEnumMeta(EnumMeta):
    """Metaclass to provide enhanced error messaging for backend lookups."""

    def __getitem__(cls, name: str):
        try:
            return super().__getitem__(name)
        except KeyError as exc:
            valid_ops = ", ".join(cls.__members__.keys())
            raise ValueError(
                f"Operator '{name}' not found. Supported backends: {valid_ops}"
            ) from exc


class OpBackend(Enum, metaclass=_KernelEnumMeta):
    # NVIDIA optimized stack
    FLASH_ATTN = "rl_engine.kernels.ops.cuda.attention.flash_attn.FlashAttentionOp"
    FLASHINFER = "rl_engine.kernels.ops.cuda.flashinfer.FlashInferOp"

    # TMA-accelerated LogP for SM90+ (Warp Specialization)
    CUDA_FUSED_LOGP_SM90 = "rl_engine.kernels.ops.cuda.loss.logp.FusedLogpSM90Op"
    CUDA_FUSED_LOGP_GENERIC = "rl_engine.kernels.ops.cuda.loss.logp.FusedLogpGenericOp"
    MUSA_FUSED_LOGP_GENERIC = "rl_engine.backends.musa.logprob.logp.MusaFusedLogpOp"
    CUDA_DETERMINISTIC_LOGP = "rl_engine.kernels.ops.cuda.loss.logp.DeterministicLogpCUDAOp"
    # Deterministic standard-softmax attention (issue #147); not FlashAttention.
    CUDA_DETERMINISTIC_ATTENTION = (
        "rl_engine.kernels.ops.cuda.attention.deterministic_attn.DeterministicAttentionOp"
    )
    CUDA_H3_FULL_ATTENTION = "rl_engine.backends.cuda.attention.h3_full_attention.H3FullAttentionOp"
    # Deterministic rectified-flow Euler step (RFC #420 h3_ode_step).
    PYTORCH_H3_ODE_STEP = "rl_engine.reference.flow.ode_step.NativeH3OdeStepOp"
    TRITON_H3_ODE_STEP = "rl_engine.backends.shared.triton.flow.ode_step.H3OdeStepTritonOp"

    # AMD ROCm optimized stack
    ROCM_AITER = "rl_engine.kernels.ops.rocm.aiter.AiterOp"
    ROCM_CK = "rl_engine.kernels.ops.rocm.composable_kernel.CKOp"
    ROCM_FLASH_ATTN = "rl_engine.kernels.ops.rocm.attention.flash_attn.RocmFlashAttentionOp"
    # WS2 strict ROCm attention core (AITER/CK dense MHA, Split-KV disabled).
    # Reachable only through ``get_attention_op``: it is not a drop-in for the
    # SDPA-shaped ``attn`` wrappers and must never be a silent fallback.
    ROCM_STRICT_ATTENTION = (
        "rl_engine.kernels.ops.rocm.attention.flash_attn.StrictRocmAiterCKAttentionCore"
    )

    # GRPO loss (group reward normalization + clipped surrogate + KL)
    TRITON_GRPO_LOSS = "rl_engine.kernels.ops.triton.loss.grpo_loss.TritonGRPOLossOp"
    PYTORCH_GRPO_LOSS = "rl_engine.kernels.ops.pytorch.loss.grpo_loss.NativeGRPOLossOp"

    # Fused linear log-prob (hidden @ W^T -> selected-token logp, no [N, V] logits)
    CUDA_FUSED_LINEAR_LOGP_SM90 = (
        "rl_engine.kernels.ops.cuda.loss.linear_logp.FusedLinearLogpSM90Op"
    )
    TRITON_LINEAR_LOGP = "rl_engine.kernels.ops.triton.loss.linear_logp.TritonLinearLogpOp"
    PYTORCH_LINEAR_LOGP = "rl_engine.kernels.ops.pytorch.loss.linear_logp.NativeLinearLogpOp"
    # Fused policy-ratio + KL-penalty front-end (PPO/GRPO), logits -> (ratio, kl)
    TRITON_RATIO_KL = "rl_engine.kernels.ops.triton.loss.ratio_kl.TritonRatioKLOp"
    PYTORCH_RATIO_KL = "rl_engine.kernels.ops.pytorch.loss.ratio_kl.NativeRatioKLOp"

    # Variable-length packing (pack-and-pad), [B,S,...] -> [Total_Active,...]
    PYTORCH_PACK = "rl_engine.kernels.ops.pytorch.packing.pack.NativePackOp"
    PYTORCH_VIDEO_PATCH_PACK_UNPACK = (
        "rl_engine.reference.packing.video_patch_pack_unpack.NativeVideoPatchPackUnpackOp"
    )
    PYTORCH_NATIVE_PACKED_INDEX_COPY = (
        "rl_engine.reference.packing.packed_index_copy.NativePackedIndexCopyOp"
    )
    CUDA_PACKED_INDEX_COPY = (
        "rl_engine.backends.cuda.packing.packed_index_copy.PackedIndexCopyCudaOp"
    )
    # Batch-invariant deterministic GEMM (WS1 #146)
    CUDA_DET_GEMM = "rl_engine.kernels.ops.cuda.matmul.det_gemm.DetGemmOp"
    MUSA_DET_GEMM = "rl_engine.backends.musa.gemm.det_gemm.MusaDetGemmOp"
    TRITON_DET_GEMM = "rl_engine.kernels.ops.triton.matmul.det_gemm.TritonDetGemmOp"
    TRITON_VIDEO_INPUT_PROJECTION_FP32 = (
        "rl_engine.backends.shared.triton.gemm.video_input_projection_fp32."
        "TritonVideoInputProjectionFP32Op"
    )
    TRITON_VIDEO_OUTPUT_PROJECTION_FP32 = (
        "rl_engine.backends.shared.triton.gemm.video_output_projection_fp32."
        "TritonVideoOutputProjectionFP32Op"
    )
    ASCEND_DET_GEMM = "rl_engine.kernels.ops.ascend.matmul.det_gemm.DetGemmAscendOp"
    # NON-deterministic reference (torch.matmul); reference/benchmark ONLY,
    # intentionally excluded from det_gemm dispatch (cuBLAS breaks invariance).
    PYTORCH_GEMM = "rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp"
    # Batch-invariant selected-logprob (WS1 #148: locked reduction order)
    TRITON_BATCH_INVARIANT_LOGP = (
        "rl_engine.kernels.ops.triton.loss.batch_invariant_logp.TritonBatchInvariantLogpOp"
    )
    PYTORCH_BATCH_INVARIANT_LOGP = (
        "rl_engine.kernels.ops.pytorch.loss.batch_invariant_logp.NativeBatchInvariantLogpOp"
    )
    CUDA_BATCH_INVARIANT_LOGP_SM90 = (
        "rl_engine.kernels.ops.cuda.loss.batch_invariant_logp.BatchInvariantLogpSM90Op"
    )
    ASCEND_BATCH_INVARIANT_LOGP = (
        "rl_engine.kernels.ops.ascend.loss.batch_invariant_logp.BatchInvariantLogpAscendOp"
    )
    ASCEND_RMS_NORM = "rl_engine.kernels.ops.ascend.norm.rmsnorm.RMSNormAscendOp"
    ASCEND_EMBEDDING = "rl_engine.kernels.ops.ascend.linear.embedding.AscendEmbeddingOp"
    ASCEND_FUSED_LOGP = "rl_engine.kernels.ops.ascend.loss.logp.FusedLogpAscendOp"
    ASCEND_LM_HEAD = "rl_engine.kernels.ops.ascend.linear.lm_head.AscendLMHeadOp"
    ASCEND_FUSED_LINEAR_LOGP = (
        "rl_engine.kernels.ops.ascend.loss.linear_logp.FusedLinearLogpAscendOp"
    )
    # Deterministic vocab-parallel TP logprob reference (WS2 #241 PR3)
    PYTORCH_VOCAB_PARALLEL_LOGP = (
        "rl_engine.kernels.ops.pytorch.loss.vocab_parallel_logp.VocabParallelLogprobOp"
    )
    ROCM_VOCAB_PARALLEL_LOGP = (
        "rl_engine.kernels.ops.rocm.loss.vocab_parallel_logp.RocmVocabParallelLogprobOp"
    )
    TRITON_VOCAB_PARALLEL_LOGP = (
        "rl_engine.kernels.ops.triton.loss.vocab_parallel_logp.TritonVocabParallelLogprobOp"
    )
    # Deterministic GRPO loss on the TP-aware logprob path (WS2 #241 PR5)
    PYTORCH_DISTRIBUTED_GRPO_LOSS = (
        "rl_engine.kernels.ops.pytorch.loss.distributed_grpo_loss.DistributedGRPOLossOp"
    )
    # Ascend NPU deterministic (batch-invariant, no split-K) standard-softmax
    # attention (issue #147); Ascend C forward + reference backward.
    ASCEND_DETERMINISTIC_ATTENTION = (
        "rl_engine.kernels.ops.ascend.attention.deterministic_attn.DeterministicAttentionAscendOp"
    )

    # RMSNorm(pre-norm / QK-Norm) - pure Pytorch reference(ws1 ground-truth)
    TRITON_RMS_NORM = "rl_engine.kernels.ops.triton.rmsnorm_triton.RMSNormTritonOp"
    CUDA_RMS_NORM = "rl_engine.kernels.ops.cuda.norm.rmsnorm.RMSNormCudaOp"
    PYTORCH_NATIVE_RMS_NORM = "rl_engine.kernels.ops.pytorch.norm.rms_norm.NativeRMSNormOp"

    # DeepSeek-V4 mHC on ROCm: Triton kernels copied from aiter, batch invariant by construction
    ROCM_TRITON_MHC_PRE = "rl_engine.backends.rocm.mhc.triton_mhc.TritonMHCPreOp"
    ROCM_TRITON_MHC_POST = "rl_engine.backends.rocm.mhc.triton_mhc.TritonMHCPostOp"
    ROCM_TRITON_MHC_HEAD = "rl_engine.backends.rocm.mhc.triton_mhc.TritonMHCHeadOp"
    # Batch-invariant linear y = x @ w^T + bias on ROCm: aiter's gemm_a16w16 kernel, copied
    ROCM_TRITON_BATCH_INVARIANT_LINEAR = (
        "rl_engine.backends.rocm.gemm.triton_gemm.TritonBatchInvariantLinearOp"
    )

    # Generic fallback
    TRITON_GENERIC = "rl_engine.kernels.ops.triton.generic.TritonOp"
    PYTORCH_ATTN = "rl_engine.kernels.ops.pytorch.attention.NativeAttentionOp"
    TRITON_LOGP = "rl_engine.kernels.ops.triton.loss.logp.TritonLogpOp"
    PYTORCH_NATIVE = "rl_engine.kernels.ops.pytorch.loss.logp.NativeLogpOp"
    PYTORCH_NATIVE_MATMUL = "rl_engine.kernels.ops.pytorch.linear.matmul.NativeMatmulOp"
    PYTORCH_NATIVE_ROPE = "rl_engine.kernels.ops.pytorch.rotary_embedding.rope.NativeRoPEOp"
    TRITON_ROPE = "rl_engine.kernels.ops.triton.rotary_embedding.rope.TritonRoPEOp"
    CUDA_ROPE_SM90 = "rl_engine.kernels.ops.cuda.rotary_embedding.rope.RoPESM90Op"
    ASCEND_ROPE = "rl_engine.kernels.ops.ascend.rotary_embedding.rope.RoPEAscendOp"
    PYTORCH_NATIVE_SILU = "rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSiLUOp"
    PYTORCH_NATIVE_SWIGLU = "rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSwiGLUOp"
    PYTORCH_NATIVE_CONDITIONING_NOISE_MIX = (
        "rl_engine.reference.conditioning.conditioning_noise_mix.NativeConditioningNoiseMixOp"
    )
    CUDA_SILU = "rl_engine.kernels.ops.cuda.activation.swiglu.SiLUCudaOp"
    CUDA_SWIGLU = "rl_engine.kernels.ops.cuda.activation.swiglu.SwiGLUCudaOp"
    CUDA_CONDITIONING_NOISE_MIX = (
        "rl_engine.backends.cuda.conditioning.conditioning_noise_mix.ConditioningNoiseMixCudaOp"
    )
    ASCEND_SWIGLU = "rl_engine.kernels.ops.ascend.activation.swiglu.SwiGLUAscendOp"
    ASCEND_SILU = "rl_engine.kernels.ops.ascend.activation.silu.SiLUAscendOp"
    TRITON_SILU = "rl_engine.kernels.ops.triton.activation.swiglu.TritonSiLUOp"
    TRITON_SWIGLU = "rl_engine.kernels.ops.triton.activation.swiglu.TritonSwiGLUOp"
    TRITON_FINAL_LOGIT_SOFTCAP = (
        "rl_engine.kernels.ops.triton.activation.final_logit_softcap.TritonFinalLogitSoftcapOp"
    )
    PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP = (
        "rl_engine.kernels.ops.pytorch.activation.final_logit_softcap.NativeFinalLogitSoftcapOp"
    )

    # WS1 pure-PyTorch ground-truth attention reference (hand-written fp32 softmax).
    # Distinct from PYTORCH_ATTN above, which is the production SDPA fallback.
    PYTORCH_NATIVE_ATTENTION = (
        "rl_engine.kernels.ops.pytorch.attention.standard_attn.NativeAttentionOp"
    )
    # WS1 pure-PyTorch ground-truth KV-cache (decode/incremental) attention
    # reference; concats cache+new then reuses the standard attention reduction.
    PYTORCH_NATIVE_KV_CACHE_ATTN = (
        "rl_engine.kernels.ops.pytorch.attention.kv_cache.NativeKVCacheAttnOp"
    )
    # WS2 correctness-first context-parallel attention reference. It emulates
    # CP prefill/chunked-prefill with fp32 attention-domain LSE merges.
    PYTORCH_CP_ATTENTION = (
        "rl_engine.kernels.ops.pytorch.attention.cp_attention.DeterministicCPAttentionReferenceOp"
    )
    # WS1 pure-PyTorch ground-truth linear ops
    PYTORCH_NATIVE_LM_HEAD = "rl_engine.kernels.ops.pytorch.linear.lm_head.NativeLMHeadOp"
    # WS1 pure-PyTorch ground-truth embedding ops
    TRITON_EMBEDDING = "rl_engine.kernels.ops.triton.linear.embedding.TritonEmbeddingOp"
    PYTORCH_NATIVE_EMBEDDING = "rl_engine.kernels.ops.pytorch.linear.embedding.NativeEmbeddingOp"
    PYTORCH_NATIVE_INDEX_SELECT = "rl_engine.reference.embedding.index_select.NativeIndexSelectOp"
    CUDA_SM90_LM_HEAD = "rl_engine.kernels.ops.cuda.linear.lm_head.SM90LMHeadOp"
    CUDA_SM90_EMBEDDING = "rl_engine.kernels.ops.cuda.linear.embedding.SM90EmbeddingOp"

    # MiniMax-H3 (RFC #420) scheduler grid. The PyTorch reference is the only
    # implementation, on every platform.
    PYTORCH_H3_SIGMA_SCHEDULE = (
        "rl_engine.reference.minimax_h3.sigma_schedule.NativeH3SigmaScheduleOp"
    )
    # MiniMax-H3 (RFC #420) conditioning path
    PYTORCH_H3_TIMESTEP_SINUSOID = (
        "rl_engine.reference.minimax_h3.timestep_sinusoid.NativeH3TimestepSinusoidOp"
    )
    CUDA_H3_TIMESTEP_SINUSOID = (
        "rl_engine.backends.cuda.model_specific.minimax_h3."
        "timestep_sinusoid.H3TimestepSinusoidCudaOp"
    )
    PYTORCH_H3_TIMESTEP_MLP = "rl_engine.reference.minimax_h3.timestep_mlp.NativeH3TimestepMLPOp"
    CUDA_H3_TIMESTEP_MLP = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.timestep_mlp.H3TimestepMLPCudaOp"
    )
    PYTORCH_H3_AUDIO_INPUT_PROJECTION = (
        "rl_engine.reference.minimax_h3.projection.NativeH3AudioInputProjectionOp"
    )
    CUDA_H3_AUDIO_INPUT_PROJECTION = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.projection.H3AudioInputProjectionCudaOp"
    )
    PYTORCH_H3_AUDIO_OUTPUT_PROJECTION = (
        "rl_engine.reference.minimax_h3.projection.NativeH3AudioOutputProjectionOp"
    )
    CUDA_H3_AUDIO_OUTPUT_PROJECTION = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.projection.H3AudioOutputProjectionCudaOp"
    )
    PYTORCH_H3_TEXT_CONTEXT_PROJECTION = (
        "rl_engine.reference.minimax_h3.projection.NativeH3TextContextProjectionOp"
    )
    CUDA_H3_TEXT_CONTEXT_PROJECTION = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.projection.H3TextContextProjectionCudaOp"
    )
    PYTORCH_H3_QKV_GEMM = "rl_engine.reference.minimax_h3.projection.NativeH3QKVGemmOp"
    CUDA_H3_QKV_GEMM = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.projection.H3QKVGemmCudaOp"
    )
    PYTORCH_H3_ADALN_PROJECTION = (
        "rl_engine.reference.minimax_h3.adaln_projection.NativeH3AdaLNProjectionOp"
    )
    CUDA_H3_ADALN_PROJECTION = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.adaln_projection.H3AdaLNProjectionCudaOp"
    )
    PYTORCH_H3_ADALN_ROW_GATHER = (
        "rl_engine.reference.minimax_h3.adaln_row_gather.NativeH3AdaLNRowGatherOp"
    )
    CUDA_H3_ADALN_ROW_GATHER = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.adaln_row_gather.H3AdaLNRowGatherCudaOp"
    )
    PYTORCH_H3_RMSNORM = "rl_engine.reference.minimax_h3.rmsnorm.NativeH3RMSNormOp"
    CUDA_H3_RMSNORM = "rl_engine.backends.cuda.model_specific.minimax_h3.rmsnorm.H3RMSNormCudaOp"
    PYTORCH_H3_QK_RMSNORM = "rl_engine.reference.minimax_h3.qk_rmsnorm.NativeH3QKRMSNormOp"
    CUDA_H3_QK_RMSNORM = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.qk_rmsnorm.H3QKRMSNormCudaOp"
    )
    PYTORCH_H3_MM_ROPE = "rl_engine.reference.rope.h3_mm_rope.NativeH3MMRoPEOp"
    TRITON_H3_MM_ROPE = "rl_engine.backends.shared.triton.rope.h3_mm_rope.TritonH3MMRoPEOp"
    PYTORCH_H3_GATE_RESIDUAL = "rl_engine.reference.minimax_h3.gate_residual.NativeH3GateResidualOp"
    CUDA_H3_GATE_RESIDUAL = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.gate_residual.H3GateResidualCudaOp"
    )
    PYTORCH_H3_FINAL_ADALN_OUT = (
        "rl_engine.reference.minimax_h3.final_adaln_out.NativeH3FinalAdaLNOutOp"
    )
    CUDA_H3_FINAL_ADALN_OUT = (
        "rl_engine.backends.cuda.model_specific.minimax_h3.final_adaln_out.H3FinalAdaLNOutCudaOp"
    )


# Descriptors freeze a copy of these, so sharing one dict between them is safe.
_SINGLE_GPU = {"world_size": (1,), "tensor_parallel_size": (1,), "context_parallel_size": (1,)}
_SINGLE_GPU_UNSHARDED = {
    "rollout": _SINGLE_GPU,
    "training": {"world_size": (1,), "sharding": ("unsharded",)},
}

# The MiniMax-H3 references: the only candidate of their op on ROCm, MUSA and the CPU (on ROCm,
# h3_mm_rope_3axis_partial uses it until the Triton path is qualified there).
_H3_REFERENCES = {
    "timestep_sinusoid_h3": OpBackend.PYTORCH_H3_TIMESTEP_SINUSOID,
    "timestep_mlp_fp32": OpBackend.PYTORCH_H3_TIMESTEP_MLP,
    "audio_input_projection_fp32": OpBackend.PYTORCH_H3_AUDIO_INPUT_PROJECTION,
    "audio_output_projection_fp32": OpBackend.PYTORCH_H3_AUDIO_OUTPUT_PROJECTION,
    "text_context_projection": OpBackend.PYTORCH_H3_TEXT_CONTEXT_PROJECTION,
    "h3_qkv_gemm": OpBackend.PYTORCH_H3_QKV_GEMM,
    "adaln_projection_3mod": OpBackend.PYTORCH_H3_ADALN_PROJECTION,
    "adaln_row_gather": OpBackend.PYTORCH_H3_ADALN_ROW_GATHER,
    "h3_rmsnorm": OpBackend.PYTORCH_H3_RMSNORM,
    "h3_qk_rmsnorm_d128": OpBackend.PYTORCH_H3_QK_RMSNORM,
    "h3_mm_rope_3axis_partial": OpBackend.PYTORCH_H3_MM_ROPE,
    "adaln_gate_residual": OpBackend.PYTORCH_H3_GATE_RESIDUAL,
    "final_adaln_out": OpBackend.PYTORCH_H3_FINAL_ADALN_OUT,
}


# The topology of the batch-invariant linear and the mHC descriptors: they are tested
# on one GPU without tensor parallelism only.
_SINGLE_GPU_TP1 = {
    "rollout": {"world_size": (1,), "tensor_parallel_size": (1,)},
    "training": {"world_size": (1,), "tensor_parallel_size": (1,)},
}


def _default_semantic_descriptors() -> tuple[OperatorBackendDescriptor, ...]:
    # Exact [batch, tokens, vocab] shapes validated for contiguous reference LogP on CPU and CUDA.
    logp_shapes = (
        (1, 2, 17),
        (2, 16, 257),
        (3, 7, 1025),
        (4, 128, 4096),
        (1, 1, 151936),
        (1, 4, 151936),
        (4, 27, 151936),
    )
    logp_domain = {
        "phases": ("train", "prefill", "decode"),
        "layouts": ("contiguous",),
        "shapes": logp_shapes,
    }
    # Conservative across the whole domain: FP32 input cast, saved log-softmax,
    # gather backward and log-softmax backward, without assuming buffer reuse.
    logp_workspace = 4 * torch.float32.itemsize * max(map(math.prod, logp_shapes))
    return (
        OperatorBackendDescriptor(
            semantic_op="moe_output_combine",
            backend_id="rlkernel.reference.moe_output_combine.v1",
            supported_targets=frozenset({"training"}),
            supported_devices=frozenset({"cpu"}),
            supported_dtypes=frozenset({"float32", "bfloat16", "float16"}),
            supported_topologies={
                "training": {
                    "world_size": (1,),
                    "sharding": ("unsharded",),
                }
            },
            determinism_or_alignment_properties={
                "algorithm": "validated_p6_request_preparation_only",
                "deterministic": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.PROCESS,
            implementation_class_or_factory=(
                "rl_engine.reference.moe.output_combine.MoEOutputCombineReferenceOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="MoEOutputCombineReferenceOp-p6-contract-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="router_gate_projection",
            backend_id="rlkernel.aiter_fixed_bf16_fp32.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies={
                "training": {"tensor_parallel_size": (1,)},
                "rollout": {"tensor_parallel_size": (1,)},
            },
            determinism_or_alignment_properties={
                "batch_invariant": True,
                "output_dtype": "float32",
                "split_k": 1,
                "graph": False,
                "architectures": ("gfx942", "gfx950"),
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=(
                "rl_engine.ops.moe.router_gate.RouterGateProjectionOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel.aiter_fixed_bf16_fp32.v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="h3_mm_rope_3axis_partial",
            backend_id="rlkernel.h3_mm_rope.triton",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda"}),
            supported_dtypes=frozenset({"bfloat16", "float32"}),
            supported_topologies=_SINGLE_GPU,
            determinism_or_alignment_properties={
                "deterministic": True,
                "batch_invariant": True,
                "strict_observable": True,
                "layout": "BSHD",
                "head_dim": 128,
                "rotary_dim": 96,
                # Callers supply FP32 tables. H3 rounds the loaded coefficients and
                # each product to the activation dtype before the final FP32 add.
                "table_dtype": "float32",
                "forward_rounding": "activation_dtype_tables_products_output",
                "backward_rounding": "forward_coefficients_fp32_math_final_cast",
                "fp_fusion": False,
                "reduction": "none",
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=OpBackend.TRITON_H3_MM_ROPE.value,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="h3-partial-rope-model-forward-fp32-vjp-v1",
        ),
        *(
            OperatorBackendDescriptor(
                semantic_op=semantic_op,
                backend_id=f"rlkernel.{semantic_op}.triton.fp32_tiles.v1",
                supported_targets=frozenset({"rollout", "training"}),
                supported_devices=frozenset({"cuda"}),
                supported_dtypes=frozenset({"bfloat16"}),
                supported_topologies={"world_size": (1,), "tensor_parallel_size": (1,)},
                determinism_or_alignment_properties={
                    "cuda_sm": 90,
                    "tf32": False,
                    "gpu_qualified": False,
                    "strict_observable": True,
                },
                lifecycle=OperatorLifecycle.REQUEST,
                implementation_class_or_factory=f"rl_engine.ops.gemm.h3_projections.{op_class}",
                fallback_policy=OperatorFallbackPolicy.ERROR,
                version_or_build_fingerprint=f"{semantic_op}-candidate-v1",
                is_smoke_only=True,
            )
            for semantic_op, op_class in (
                ("h3_ffn_gate_up_gemm", "H3FFNGateUpGemmOp"),
                ("h3_attention_o_gemm", "H3AttentionOGemmOp"),
            )
        ),
        OperatorBackendDescriptor(
            semantic_op="h3_ffn_down_gemm",
            backend_id="rlkernel.h3_ffn_down.triton.fp32_tiles.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies={"world_size": (1,), "tensor_parallel_size": (1,)},
            determinism_or_alignment_properties={
                "arithmetic": "bf16_mma_fp32_accumulation_ordered_fp32_adds_bf16_epilogue",
                "shape": "14336_to_5376",
                "weight_gradient_order": "canonical_logical_keys",
                "gpu_qualified": False,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=("rl_engine.ops.gemm.h3_ffn_down.H3FFNDownGemmOp"),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="h3-down-triton-fp32-tiles-candidate-v1",
            # Strict production resolution remains gated until runtime qualification.
            is_smoke_only=True,
        ),
        OperatorBackendDescriptor(
            semantic_op="h3_full_attention",
            backend_id="rlkernel.cuda.h3_full_attention.query_chunk.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies=_SINGLE_GPU,
            determinism_or_alignment_properties={
                "deterministic": True,
                "batch_invariant": True,
                "strict_observable": True,
                "arithmetic_profile": "h3-cuda-strict-v1",
                "layout": "BSHD",
                "heads": 56,
                "head_dim": 128,
                "causal": False,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.backends.cuda.attention.h3_full_attention.H3FullAttentionOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="h3-query-chunk-v1; binary profile checked at invocation",
        ),
        OperatorBackendDescriptor(
            semantic_op="video_input_projection_fp32",
            backend_id="triton-video-input-projection-fp32",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies=_SINGLE_GPU_UNSHARDED,
            determinism_or_alignment_properties={
                "algorithm": "fixed_fp32_gemm_canonical_parameter_vjp",
                "forward_bias": "fp32_epilogue",
                "direct_gemm_fp_fusion": "compiler_default",
                "chunked_gemm_fp_fusion": False,
                "tree_gemm_fp_fusion": False,
                "leaf_loop_bound": "max_logical_leaf_length",
                "input_width": 96,
                "output_width": 5376,
                "cuda_sm": 90,
                "batch_invariant": True,
                "deterministic": True,
                "strict_observable": True,
                "training_mode": "eager",
                "parameter_gradient_order": "logical_key",
                "reduction": "fixed_128_chunks_balanced_fp32_merge",
                "dx_dw_tile": (128, 32, 32),
                "dx_dw_num_warps": 4,
                "dx_dw_register_allocation": "compiler_default",
                "dx_dw_chunk_accumulation": "two_64_term_halves",
                "forward_aligned_tiles": True,
                "canonical_rows": "live_strict_order_proof_or_stable_sort",
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=OpBackend.TRITON_VIDEO_INPUT_PROJECTION_FP32.value,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint=(
                "rlkernel-triton-ieee-fp32-dot-chunk128-halves64-tile128x32-merge64-"
                "strided-aligned-forward-default-fusion-auto-canonical-proof-h3"
            ),
        ),
        OperatorBackendDescriptor(
            semantic_op="video_output_projection_fp32",
            backend_id="triton-video-output-projection-fp32",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies=_SINGLE_GPU_UNSHARDED,
            determinism_or_alignment_properties={
                "algorithm": "fixed_fp32_gemm_canonical_parameter_vjp",
                "input_width": 5376,
                "output_width": 96,
                "cuda_sm": 90,
                "batch_invariant": True,
                "deterministic": True,
                "strict_observable": True,
                "training_mode": "eager",
                "parameter_gradient_order": "logical_key",
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=OpBackend.TRITON_VIDEO_OUTPUT_PROJECTION_FP32.value,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel-h3-video-output-projection-fp32-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="video_patch_pack_unpack",
            backend_id="pytorch-video-patch-pack-unpack-v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cpu", "cuda"}),
            supported_dtypes=frozenset({"float32", "float16", "bfloat16"}),
            supported_topologies=_SINGLE_GPU_UNSHARDED,
            determinism_or_alignment_properties={
                "algorithm": "vllm_omni.reshape_einsum_contiguous",
                "channels": 24,
                "patch_size": {"t": 1, "h": 2, "w": 2},
                "batch_invariant": True,
                "deterministic": True,
                "bitwise": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=OpBackend.PYTORCH_VIDEO_PATCH_PACK_UNPACK.value,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint=(
                "vllm-omni-b1fc5fcfa3e1a4f76c6686eaf09242f0fc6464bc-h3-adapter-v1"
            ),
        ),
        OperatorBackendDescriptor(
            semantic_op="h3_ode_step",
            backend_id="rlkernel.triton.h3_ode_step.euler_fp32.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda", "rocm"}),
            supported_dtypes=frozenset({"float32", "float16", "bfloat16"}),
            supported_topologies=_SINGLE_GPU_UNSHARDED,
            determinism_or_alignment_properties={
                "deterministic": True,
                "batch_invariant": True,
                "strict_observable": True,
                "arithmetic_profile": "h3-triton-strict-v1",
                "accumulator_dtype": "float32",
                "epilogue_cast": "storage_dtype",
                "reduction": "none",
                "sigma_layout": "per_packed_row",
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=OpBackend.TRITON_H3_ODE_STEP.value,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="h3-euler-fp32-triton-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="h3_ode_step",
            backend_id="rlkernel.pytorch.h3_ode_step.euler_fp32.v1",
            supported_targets=frozenset({"rollout", "training"}),
            # The reference is the CPU/NPU path only: the GPU profiles keep the
            # strict Triton candidate and deliberately declare no reference
            # fallback ("no silent fallback" in the operator page), so advertising
            # CPU-only here keeps the declared capability resolvable.
            supported_devices=frozenset({"cpu"}),
            supported_dtypes=frozenset({"float32", "float16", "bfloat16"}),
            supported_topologies=_SINGLE_GPU_UNSHARDED,
            determinism_or_alignment_properties={
                "algorithm": "torch.elementwise_euler_blend, one declared fp32 program",
                "deterministic": True,
                "batch_invariant": True,
                "strict_observable": True,
                "arithmetic_profile": "h3-pytorch-strict-v1",
                "accumulator_dtype": "float32",
                "epilogue_cast": "storage_dtype",
                "reduction": "none",
                "sigma_layout": "per_packed_row",
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=OpBackend.PYTORCH_H3_ODE_STEP.value,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="h3-euler-fp32-reference-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="index_select",
            backend_id="pytorch-index-select",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda"}),
            supported_dtypes=frozenset({"float32", "float16", "bfloat16"}),
            supported_topologies=_SINGLE_GPU_UNSHARDED,
            determinism_or_alignment_properties={
                "algorithm": "torch.index_select with autograd's one-writer index_add backward",
                "layout": "strided_rank_ge_1_explicit_dim",
                "unique_indices_required": True,
                "gradient_compute_dtype": "input_dtype",
                "deterministic": True,
                "batch_invariant": True,
                "strict_observable": True,
                "split_policy": "none",
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=OpBackend.PYTORCH_NATIVE_INDEX_SELECT.value,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="NativeIndexSelectOp-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="selected_logprob",
            backend_id="rlkernel.reference_logp",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cpu", "cuda", "rocm"}),
            supported_dtypes=frozenset({"float32", "bfloat16", "float16"}),
            supported_topologies={
                "rollout": {
                    "world_size": (1,),
                    "tensor_parallel_size": (1,),
                    "context_parallel_size": (1,),
                },
                "training": {
                    "world_size": (1,),
                    "sharding": ("unsharded",),
                },
            },
            determinism_or_alignment_properties={
                "algorithm": "pytorch.log_softmax_gather",
                "numerical_contract_id": "contract.selected_logprob.strict.v1",
                "validated_workloads": {"cpu": logp_domain, "cuda": logp_domain},
                "workspace_bytes": logp_workspace,
                "batch_invariant": True,
                "deterministic": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.kernels.ops.pytorch.loss.logp.NativeLogpOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="NativeLogpOp-selected-logprob-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="selected_logprob",
            backend_id="native",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"*"}),
            supported_dtypes=frozenset({"*"}),
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "selection": "runtime_native",
                "strict_observable": False,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=None,
            fallback_policy=OperatorFallbackPolicy.RUNTIME_MANAGED,
            version_or_build_fingerprint="runtime-native-unresolved-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="selected_logprob",
            backend_id="pytorch-vocab-parallel-logp-ws2",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cpu", "cuda", "rocm"}),
            supported_dtypes=frozenset({"float32", "bfloat16", "float16"}),
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "algorithm": "fixed_global_vocab_tiles",
                "deterministic": True,
                "cross_tp_bitwise": True,
                "exports_vocab_lse": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.DISTRIBUTED_CONTEXT,
            implementation_class_or_factory=(
                "rl_engine.reference.logprob.vocab_parallel_logp.VocabParallelLogprobOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="VocabParallelLogprobOp-fixed-tiles-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="router_aux_loss",
            backend_id="rlkernel.router_aux_loss.preload.postcapacity.v1",
            supported_targets=frozenset({"training"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies={"training": {"tensor_parallel_size": (1,)}},
            determinism_or_alignment_properties={
                "graph": False,
                "optional_default_disabled": True,
                "normal_routing": True,
                "fixed_order_reduction": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory="rl_engine.ops.moe.router_aux_loss.RouterAuxLossOp",
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel.router_aux_loss.preload.postcapacity.v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="router_training",
            backend_id="rlkernel.router_training.selected_weights.records.v1",
            supported_targets=frozenset({"training", "rollout"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies={
                "training": {"tensor_parallel_size": (1,)},
                "rollout": {"tensor_parallel_size": (1,)},
            },
            determinism_or_alignment_properties={
                "graph": False,
                "discrete_indices_differentiable": False,
                "normal_routing_required_for_acceptance": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory="rl_engine.ops.moe.router_training.RouterTrainingOp",
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel.router_training.selected_weights.records.v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="learned_route",
            backend_id="rlkernel.learned_route.fp32.bias_selection.capacity_mask.v1",
            supported_targets=frozenset({"training", "rollout"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies={
                "training": {"tensor_parallel_size": (1,)},
                "rollout": {"tensor_parallel_size": (1,)},
            },
            determinism_or_alignment_properties={
                "batch_invariant": True,
                "output_dtype": "float32",
                "graph": False,
                "bias_role": "selection_only",
                "capacity_policy": "complete_domain.global_logical_token_id_ascending.v1",
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory="rl_engine.ops.moe.learned_route.LearnedRouteOp",
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel.learned_route.fp32.bias_selection.capacity_mask.v1",  # noqa: E501
        ),
        OperatorBackendDescriptor(
            semantic_op="hash_route",
            backend_id="rlkernel.hash_route.fp32.slot_order.clamp_min.v1",
            supported_targets=frozenset({"training", "rollout"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies={
                "training": {"tensor_parallel_size": (1,)},
                "rollout": {"tensor_parallel_size": (1,)},
            },
            determinism_or_alignment_properties={
                "batch_invariant": True,
                "output_dtype": "float32",
                "graph": False,
                "slot_order": "tid2eid_column_order",
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory="rl_engine.ops.moe.hash_route.HashRouteOp",
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel.hash_route.fp32.slot_order.clamp_min.v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="stable_topk6",
            backend_id="rlkernel.stable_topk6.fp32.global_id.v1",
            supported_targets=frozenset({"training", "rollout"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies={
                "training": {"tensor_parallel_size": (1,)},
                "rollout": {"tensor_parallel_size": (1,)},
            },
            determinism_or_alignment_properties={
                "batch_invariant": True,
                "output_dtype": "float32",
                "graph": False,
                "ordering": "score_descending.global_expert_id_ascending",
                "complete_global_coverage": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory="rl_engine.ops.moe.stable_topk6.StableTopK6Op",
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel.stable_topk6.fp32.global_id.v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="router_sqrt_softplus",
            backend_id="rlkernel.router_sqrt_softplus.fp32.stable_tail.v1",
            supported_targets=frozenset({"training", "rollout"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies={
                "training": {"tensor_parallel_size": (1,)},
                "rollout": {"tensor_parallel_size": (1,)},
            },
            determinism_or_alignment_properties={
                "batch_invariant": True,
                "graph": False,
                "output_dtype": "float32",
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.REQUEST,
            implementation_class_or_factory=(
                "rl_engine.ops.moe.router_sqrt_softplus.RouterSqrtSoftplusOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="rlkernel.router_sqrt_softplus.fp32.stable_tail.v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="attention",
            backend_id="rlkernel.attention.deterministic.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cpu", "cuda", "rocm"}),
            supported_dtypes=frozenset({"float32", "bfloat16", "float16"}),
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "algorithm": "standard_softmax_attention",
                "batch_invariant": True,
                "deterministic": True,
                "split_kv": "contract_bound",
                "reduction_order": "global_block_index",
                "strict_schedules": {
                    "cuda": "single_batch_fa4_kernel_sm100_no_splitkv",
                    "rocm": "single_batch_aiter_ck_dense_mha_no_splitkv",
                },
                "platform_runtimes": {
                    "cuda": "rlkernel.cuda.attention.fa4_ag_rs.v1",
                    "rocm": "rlkernel.rocm.attention.aiter_ck_ag_rs.v1",
                },
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.reference.attention.ablation.AttentionAblationOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="AttentionAblationOp-platform-runtime-v3",
        ),
        OperatorBackendDescriptor(
            semantic_op="attention",
            backend_id="native",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"*"}),
            supported_dtypes=frozenset({"*"}),
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "selection": "runtime_native",
                "strict_observable": False,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=None,
            fallback_policy=OperatorFallbackPolicy.RUNTIME_MANAGED,
            version_or_build_fingerprint="runtime-native-attention-unresolved-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="ffn",
            backend_id="rlkernel.ascend.ffn.qwen3.deterministic.v1",
            supported_targets=frozenset({"rollout"}),
            supported_devices=frozenset({"npu"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies={
                "world_size": 1,
                "tensor_parallel_size": 1,
                "context_parallel_size": 1,
            },
            determinism_or_alignment_properties={
                "algorithm": "qwen3_swiglu_fixed_reduction_gemm",
                "batch_invariant": True,
                "deterministic": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.DISTRIBUTED_CONTEXT,
            implementation_class_or_factory="rl_engine.backends.ascend.ffn.ffn.Qwen3FFNOp",
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="Qwen3FFNOp-ascend-tp1-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="ffn",
            backend_id="rlkernel.ffn.qwen3.deterministic.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cuda", "rocm"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "algorithm": "qwen3_swiglu_fixed_reduction_gemm",
                "batch_invariant": True,
                "deterministic": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.DISTRIBUTED_CONTEXT,
            implementation_class_or_factory=("rl_engine.ops.ffn.qwen3.Qwen3FFNOp"),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="Qwen3FFNOp-fixed-reduction-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="ffn",
            backend_id="native",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"*"}),
            supported_dtypes=frozenset({"*"}),
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "selection": "runtime_native",
                "strict_observable": False,
            },
            lifecycle=OperatorLifecycle.DISTRIBUTED_CONTEXT,
            implementation_class_or_factory=None,
            fallback_policy=OperatorFallbackPolicy.RUNTIME_MANAGED,
            version_or_build_fingerprint="runtime-native-ffn-unresolved-v1",
        ),
        OperatorBackendDescriptor(
            semantic_op="batch_invariant_linear",
            backend_id="rlkernel.rocm.triton_gemm_a16w16.batch_invariant.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies=_SINGLE_GPU_TP1,
            determinism_or_alignment_properties={
                "algorithm": "whole_k_fixed_mfma_launch_config_by_m",
                "batch_invariant": True,
                "deterministic": True,
                "backward": "triton_det_gemm_fp32",
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.backends.rocm.gemm.triton_gemm.TritonBatchInvariantLinearOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="TritonBatchInvariantLinearOp-whole-k-configs-table-v2",
        ),
        OperatorBackendDescriptor(
            semantic_op="mhc_pre",
            backend_id="rlkernel.rocm.triton_mhc_pre_dsv4.batch_invariant.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies=_SINGLE_GPU_TP1,
            determinism_or_alignment_properties={
                "algorithm": "four_k_splits_written_reduction_order_fp32_projection",
                "batch_invariant": True,
                "deterministic": True,
                # Input gradients: Triton kernels with a written reduction order;
                # fn, scale, base gradients through the canonical backward session.
                "backward_batch_invariant": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.backends.rocm.mhc.triton_mhc.TritonMHCPreOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="TritonMHCPreOp-four-k-splits-triton-backward-v2",
        ),
        OperatorBackendDescriptor(
            semantic_op="mhc_post",
            backend_id="rlkernel.rocm.triton_mhc_post_dsv4.batch_invariant.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies=_SINGLE_GPU_TP1,
            determinism_or_alignment_properties={
                "algorithm": "rowwise_stream_order",
                "batch_invariant": True,
                "deterministic": True,
                # Input gradients: Triton kernels with a written reduction order;
                # fn, scale, base gradients through the canonical backward session.
                "backward_batch_invariant": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.backends.rocm.mhc.triton_mhc.TritonMHCPostOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="TritonMHCPostOp-triton-backward-v2",
        ),
        OperatorBackendDescriptor(
            semantic_op="mhc_head",
            backend_id="rlkernel.rocm.triton_mhc_head_dsv4.batch_invariant.v1",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"rocm"}),
            supported_dtypes=frozenset({"bfloat16"}),
            supported_topologies=_SINGLE_GPU_TP1,
            determinism_or_alignment_properties={
                "algorithm": "four_k_splits_written_reduction_order_fp32_projection",
                "batch_invariant": True,
                "deterministic": True,
                # Input gradients: Triton kernels with a written reduction order;
                # fn, scale, base gradients through the canonical backward session.
                "backward_batch_invariant": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.backends.rocm.mhc.triton_mhc.TritonMHCHeadOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="TritonMHCHeadOp-four-k-splits-triton-backward-v2",
        ),
        # MiniMax-H3 sigma grid (RFC #420). Byte-frozen against the pinned
        # upstream construction; see rl_engine/reference/minimax_h3/.
        OperatorBackendDescriptor(
            semantic_op="sigma_schedule_h3",
            backend_id="rlkernel.h3_sigma_schedule.reference",
            supported_targets=frozenset({"rollout", "training"}),
            supported_devices=frozenset({"cpu", "cuda", "rocm"}),
            supported_dtypes=frozenset({"float32"}),
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "algorithm": "upstream MiniMaxH3Scheduler.set_timesteps, fp32 pinned",
                "batch_invariant": True,
                "deterministic": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.reference.minimax_h3.sigma_schedule.NativeH3SigmaScheduleOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="NativeH3SigmaScheduleOp-v1",
        ),
    )


def _triton_vocab_logprob_available() -> bool:
    """Return whether the Triton WS2 vocab-parallel kernels can run here."""

    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_logp_op_type(
    logp_backend: Optional[str] = None,
    *,
    require_batch_invariant: bool = False,
) -> str:
    """Normalize user-facing logp backend names to KernelRegistry op types."""

    normalized = (logp_backend or "auto").strip().lower().replace("-", "_")
    aliases = {
        "auto": "logp",
        "default": "logp",
        "fused": "logp",
        "fused_logp": "logp",
        "generic": "logp",
        "logp": "logp",
        "indexed": "logp_indexed",
        "logp_indexed": "logp_indexed",
        "online": "logp_online",
        "logp_online": "logp_online",
        "online_indexed": "logp_online_indexed",
        "logp_online_indexed": "logp_online_indexed",
        "deterministic": "logp_deterministic",
        "deterministic_cuda": "logp_deterministic",
        "batch_invariant": "logp_deterministic",
        "batch_invariant_deterministic": "logp_deterministic",
        "logp_deterministic": "logp_deterministic",
        "deterministic_indexed": "logp_deterministic_indexed",
        "deterministic_cuda_indexed": "logp_deterministic_indexed",
        "batch_invariant_indexed": "logp_deterministic_indexed",
        "logp_deterministic_indexed": "logp_deterministic_indexed",
    }
    if normalized not in aliases:
        valid = ", ".join(sorted(aliases))
        raise ValueError(f"unsupported logp backend {logp_backend!r}; valid values: {valid}")

    op_type = aliases[normalized]
    if require_batch_invariant:
        if normalized in {"auto", "default", "logp"}:
            return "logp_deterministic"
        if not op_type.startswith("logp_deterministic"):
            raise ValueError(
                "require_batch_invariant_logp=True requires a deterministic logp backend; "
                f"got {logp_backend!r}"
            )
    return op_type


def _rocm_strict_attention_available() -> bool:
    """Return whether the strict ROCm AITER/CK attention core can actually load.

    True only when this process can really execute the strict arithmetic, so an
    unavailable vendor stack leaves the backend unregistered rather than
    registered-but-failing at materialization time.
    """

    if torch.version.hip is None:
        return False
    try:
        from rl_engine.backends.rocm.attention.flash_attn import _load_aiter_ck_ops
    except ImportError:
        return False
    try:
        _load_aiter_ck_ops()
    except Exception:  # StrictRocmAttentionUnavailable and vendor import errors
        return False
    return True


class KernelRegistry:
    """
    Central dispatcher for high-performance kernels.
    Handles dynamic routing between CUDA, ROCm, and MUSA backends at runtime.
    """

    def __init__(self):
        """Initialize backend caches, capability contracts, and device-specific priorities."""
        self._instance_cache: Dict[str, Any] = {}
        self._failed_backends: Set[str] = set()
        self.semantic = SemanticOperatorCatalog(_default_semantic_descriptors())

        common_roles = frozenset({AttentionRole.TRAIN, AttentionRole.INFER})
        common_dtypes = frozenset({AttentionDType.BF16, AttentionDType.FP16, AttentionDType.FP32})
        self._attention_capabilities = {
            OpBackend.PYTORCH_NATIVE_ATTENTION: AttentionBackendCapability(
                backend_id="pytorch-native-attention-ws1",
                roles=common_roles,
                modes=frozenset({AttentionMode.PREFILL, AttentionMode.CHUNKED_PREFILL}),
                dtypes=common_dtypes,
                cp_world_sizes=(1,),
                exports_attention_lse=False,
                deterministic_cp_merge=False,
                supports_packed_varlen=False,
                supports_kv_cache=False,
                implementation_kind="reference",
            ),
            OpBackend.PYTORCH_NATIVE_KV_CACHE_ATTN: AttentionBackendCapability(
                backend_id="pytorch-native-kv-cache-attention-ws1",
                roles=common_roles,
                modes=frozenset({AttentionMode.DECODE}),
                dtypes=common_dtypes,
                cp_world_sizes=(1,),
                exports_attention_lse=False,
                deterministic_cp_merge=False,
                supports_packed_varlen=False,
                supports_kv_cache=False,
                implementation_kind="reference",
            ),
            OpBackend.PYTORCH_CP_ATTENTION: AttentionBackendCapability(
                backend_id="pytorch-deterministic-cp-attention-reference",
                roles=common_roles,
                modes=frozenset({AttentionMode.PREFILL, AttentionMode.CHUNKED_PREFILL}),
                dtypes=common_dtypes,
                tp_world_sizes=(1, 2),
                cp_world_sizes=(1, 2),
                exports_attention_lse=True,
                deterministic_cp_merge=True,
                supports_packed_varlen=False,
                supports_kv_cache=False,
                supports_rope_metadata=False,
                supports_fused_rope_attention=False,
                supports_split_kv_disabled=True,
                supports_split_kv_fixed=True,
                supports_split_kv_auto=False,
                reports_actual_split_kv_plan=True,
                implementation_kind="deterministic",
            ),
        }

        # Truthful descriptors for the existing WS1 batch-invariant logp
        # implementations: single-shard (TP=1), ignore-index masking only, no
        # vocab-shard metadata, no vocab-domain LSE export.
        common_logprob_roles = frozenset({LogprobRole.TRAIN, LogprobRole.INFER})
        common_logprob_dtypes = frozenset({LogprobDType.BF16, LogprobDType.FP16, LogprobDType.FP32})
        base_logprob_capabilities = {
            OpBackend.PYTORCH_BATCH_INVARIANT_LOGP: LogprobBackendCapability(
                backend_id="pytorch-batch-invariant-logp-ws1",
                roles=common_logprob_roles,
                dtypes=common_logprob_dtypes,
                tp_world_sizes=(1,),
                supports_vocab_padding=False,
                mask_modes=frozenset({MaskMode.IGNORE_INDEX}),
                exports_vocab_lse=False,
                determinism_scopes=frozenset({DeterminismScope.FIXED_TOPOLOGY}),
                implementation_kind="reference",
            ),
            OpBackend.TRITON_BATCH_INVARIANT_LOGP: LogprobBackendCapability(
                backend_id="triton-batch-invariant-logp-ws1",
                roles=common_logprob_roles,
                dtypes=common_logprob_dtypes,
                tp_world_sizes=(1,),
                supports_vocab_padding=False,
                mask_modes=frozenset({MaskMode.IGNORE_INDEX}),
                exports_vocab_lse=False,
                determinism_scopes=frozenset({DeterminismScope.FIXED_TOPOLOGY}),
                implementation_kind="production",
            ),
            OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90: LogprobBackendCapability(
                backend_id="cuda-batch-invariant-logp-sm90-ws1",
                roles=common_logprob_roles,
                dtypes=frozenset({LogprobDType.BF16, LogprobDType.FP32}),
                tp_world_sizes=(1,),
                supports_vocab_padding=False,
                mask_modes=frozenset({MaskMode.IGNORE_INDEX}),
                exports_vocab_lse=False,
                determinism_scopes=frozenset({DeterminismScope.FIXED_TOPOLOGY}),
                implementation_kind="production",
            ),
        }

        self._priority_map = {
            "cuda": {
                "logp": [
                    OpBackend.CUDA_FUSED_LOGP_GENERIC,
                    OpBackend.FLASHINFER,
                    OpBackend.TRITON_GENERIC,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "logp_indexed": [
                    OpBackend.CUDA_FUSED_LOGP_GENERIC,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "logp_online": [
                    OpBackend.CUDA_FUSED_LOGP_GENERIC,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "logp_online_indexed": [
                    OpBackend.CUDA_FUSED_LOGP_GENERIC,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "logp_deterministic": [
                    OpBackend.CUDA_DETERMINISTIC_LOGP,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "logp_deterministic_indexed": [
                    OpBackend.CUDA_DETERMINISTIC_LOGP,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "attn": [
                    OpBackend.FLASH_ATTN,
                    OpBackend.TRITON_GENERIC,
                    OpBackend.PYTORCH_ATTN,
                ],
                "h3_full_attention": [OpBackend.CUDA_H3_FULL_ATTENTION],
                "attention": [
                    OpBackend.CUDA_DETERMINISTIC_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "cp_attention": [OpBackend.PYTORCH_CP_ATTENTION],
                "ws2_attention": [
                    OpBackend.PYTORCH_CP_ATTENTION,
                    OpBackend.CUDA_DETERMINISTIC_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "kv_cache_attention": [OpBackend.PYTORCH_NATIVE_KV_CACHE_ATTN],
                "grpo_loss": [OpBackend.TRITON_GRPO_LOSS, OpBackend.PYTORCH_GRPO_LOSS],
                "linear_logp": [
                    OpBackend.TRITON_LINEAR_LOGP,
                    OpBackend.PYTORCH_LINEAR_LOGP,
                ],
                "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
                "packed_index_copy": [OpBackend.CUDA_PACKED_INDEX_COPY],
                "video_patch_pack_unpack": [OpBackend.PYTORCH_VIDEO_PATCH_PACK_UNPACK],
                "h3_ode_step": [OpBackend.TRITON_H3_ODE_STEP],
                "det_gemm": [OpBackend.CUDA_DET_GEMM, OpBackend.TRITON_DET_GEMM],
                "video_input_projection_fp32": [OpBackend.TRITON_VIDEO_INPUT_PROJECTION_FP32],
                "video_output_projection_fp32": [OpBackend.TRITON_VIDEO_OUTPUT_PROJECTION_FP32],
                "batch_invariant_logp": [
                    OpBackend.TRITON_BATCH_INVARIANT_LOGP,
                    OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
                ],
                "rms_norm": [OpBackend.PYTORCH_NATIVE_RMS_NORM],
                # No batch-invariant linear or mHC backend: an empty list makes
                # get_op raise instead of falling back to the default
                # PYTORCH_NATIVE (logp) op.
                "batch_invariant_linear": [],
                "mhc_pre": [],
                "mhc_post": [],
                "mhc_head": [],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
                "index_select": [OpBackend.PYTORCH_NATIVE_INDEX_SELECT],
                "silu": [
                    OpBackend.CUDA_SILU,
                    OpBackend.TRITON_SILU,
                    OpBackend.PYTORCH_NATIVE_SILU,
                ],
                "swiglu": [
                    OpBackend.CUDA_SWIGLU,
                    OpBackend.TRITON_SWIGLU,
                    OpBackend.PYTORCH_NATIVE_SWIGLU,
                ],
                "final_logit_softcap": [
                    OpBackend.TRITON_FINAL_LOGIT_SOFTCAP,
                    OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP,
                ],
                "conditioning_noise_mix": [OpBackend.CUDA_CONDITIONING_NOISE_MIX],
                # Default dispatch logic for new operators
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rope": [
                    OpBackend.CUDA_ROPE_SM90,
                    OpBackend.TRITON_ROPE,
                    OpBackend.PYTORCH_NATIVE_ROPE,
                ],
                "sigma_schedule_h3": [OpBackend.PYTORCH_H3_SIGMA_SCHEDULE],
                "timestep_sinusoid_h3": [
                    OpBackend.CUDA_H3_TIMESTEP_SINUSOID,
                    OpBackend.PYTORCH_H3_TIMESTEP_SINUSOID,
                ],
                "timestep_mlp_fp32": [
                    OpBackend.CUDA_H3_TIMESTEP_MLP,
                    OpBackend.PYTORCH_H3_TIMESTEP_MLP,
                ],
                "audio_input_projection_fp32": [
                    OpBackend.CUDA_H3_AUDIO_INPUT_PROJECTION
                ],  # strict row: no cuBLAS reference behind it
                "audio_output_projection_fp32": [
                    OpBackend.CUDA_H3_AUDIO_OUTPUT_PROJECTION
                ],  # strict row: no cuBLAS reference behind it
                "text_context_projection": [
                    OpBackend.CUDA_H3_TEXT_CONTEXT_PROJECTION
                ],  # strict row: no cuBLAS reference behind it
                "h3_qkv_gemm": [
                    OpBackend.CUDA_H3_QKV_GEMM
                ],  # strict row: no cuBLAS reference behind it
                "adaln_projection_3mod": [
                    OpBackend.CUDA_H3_ADALN_PROJECTION,
                    OpBackend.PYTORCH_H3_ADALN_PROJECTION,
                ],
                "adaln_row_gather": [
                    OpBackend.CUDA_H3_ADALN_ROW_GATHER,
                    OpBackend.PYTORCH_H3_ADALN_ROW_GATHER,
                ],
                "h3_rmsnorm": [OpBackend.CUDA_H3_RMSNORM, OpBackend.PYTORCH_H3_RMSNORM],
                "h3_qk_rmsnorm_d128": [
                    OpBackend.CUDA_H3_QK_RMSNORM,
                    OpBackend.PYTORCH_H3_QK_RMSNORM,
                ],
                "h3_mm_rope_3axis_partial": [
                    OpBackend.TRITON_H3_MM_ROPE,
                    OpBackend.PYTORCH_H3_MM_ROPE,
                ],
                "adaln_gate_residual": [
                    OpBackend.CUDA_H3_GATE_RESIDUAL,
                    OpBackend.PYTORCH_H3_GATE_RESIDUAL,
                ],
                "final_adaln_out": [
                    OpBackend.CUDA_H3_FINAL_ADALN_OUT,
                    OpBackend.PYTORCH_H3_FINAL_ADALN_OUT,
                ],
            },
            "rocm": {
                "logp": [
                    OpBackend.ROCM_AITER,
                    OpBackend.TRITON_GENERIC,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "logp_deterministic": [OpBackend.PYTORCH_NATIVE],
                "logp_deterministic_indexed": [OpBackend.PYTORCH_NATIVE],
                "attn": [
                    OpBackend.ROCM_FLASH_ATTN,
                    OpBackend.PYTORCH_ATTN,
                    OpBackend.TRITON_GENERIC,
                ],
                "attention": [OpBackend.PYTORCH_NATIVE_ATTENTION],
                "cp_attention": [OpBackend.PYTORCH_CP_ATTENTION],
                "ws2_attention": [
                    OpBackend.PYTORCH_CP_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "kv_cache_attention": [OpBackend.PYTORCH_NATIVE_KV_CACHE_ATTN],
                "grpo_loss": [OpBackend.TRITON_GRPO_LOSS, OpBackend.PYTORCH_GRPO_LOSS],
                "rope": [OpBackend.TRITON_ROPE, OpBackend.PYTORCH_NATIVE_ROPE],
                "sigma_schedule_h3": [OpBackend.PYTORCH_H3_SIGMA_SCHEDULE],
                "linear_logp": [
                    OpBackend.TRITON_LINEAR_LOGP,
                    OpBackend.PYTORCH_LINEAR_LOGP,
                ],
                "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
                "packed_index_copy": [],
                "video_patch_pack_unpack": [OpBackend.PYTORCH_VIDEO_PATCH_PACK_UNPACK],
                "h3_ode_step": [OpBackend.TRITON_H3_ODE_STEP],
                "det_gemm": [OpBackend.TRITON_DET_GEMM],
                "batch_invariant_logp": [
                    OpBackend.TRITON_BATCH_INVARIANT_LOGP,
                    OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
                ],
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rms_norm": [OpBackend.PYTORCH_NATIVE_RMS_NORM],
                # No fallback: a failing op must raise, not fall back to one
                # whose bits change with the batch. The ops raise on any GPU
                # architecture other than gfx942 (their constructors).
                "batch_invariant_linear": [OpBackend.ROCM_TRITON_BATCH_INVARIANT_LINEAR],
                "mhc_pre": [OpBackend.ROCM_TRITON_MHC_PRE],
                "mhc_post": [OpBackend.ROCM_TRITON_MHC_POST],
                "mhc_head": [OpBackend.ROCM_TRITON_MHC_HEAD],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
                "index_select": [OpBackend.PYTORCH_NATIVE_INDEX_SELECT],
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                **{op: [reference] for op, reference in _H3_REFERENCES.items()},
                "final_logit_softcap": [
                    OpBackend.TRITON_FINAL_LOGIT_SOFTCAP,
                    OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP,
                ],
                "conditioning_noise_mix": [],
            },
            "musa": {
                "logp": [
                    OpBackend.MUSA_FUSED_LOGP_GENERIC,
                    OpBackend.TRITON_LOGP,
                    OpBackend.PYTORCH_NATIVE,
                ],
                "logp_indexed": [OpBackend.PYTORCH_NATIVE],
                "logp_online": [OpBackend.PYTORCH_NATIVE],
                "logp_online_indexed": [OpBackend.PYTORCH_NATIVE],
                "logp_deterministic": [OpBackend.PYTORCH_NATIVE],
                "logp_deterministic_indexed": [OpBackend.PYTORCH_NATIVE],
                "attn": [OpBackend.PYTORCH_ATTN],
                "attention": [OpBackend.PYTORCH_NATIVE_ATTENTION],
                "cp_attention": [OpBackend.PYTORCH_CP_ATTENTION],
                "ws2_attention": [
                    OpBackend.PYTORCH_CP_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "kv_cache_attention": [OpBackend.PYTORCH_NATIVE_KV_CACHE_ATTN],
                "grpo_loss": [
                    OpBackend.TRITON_GRPO_LOSS,
                    OpBackend.PYTORCH_GRPO_LOSS,
                ],
                "rope": [OpBackend.TRITON_ROPE, OpBackend.PYTORCH_NATIVE_ROPE],
                "sigma_schedule_h3": [OpBackend.PYTORCH_H3_SIGMA_SCHEDULE],
                "linear_logp": [
                    OpBackend.TRITON_LINEAR_LOGP,
                    OpBackend.PYTORCH_LINEAR_LOGP,
                ],
                "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
                "packed_index_copy": [],
                "video_patch_pack_unpack": [OpBackend.PYTORCH_VIDEO_PATCH_PACK_UNPACK],
                "h3_ode_step": [OpBackend.TRITON_H3_ODE_STEP],
                "det_gemm": [OpBackend.MUSA_DET_GEMM, OpBackend.TRITON_DET_GEMM],
                "batch_invariant_logp": [
                    OpBackend.TRITON_BATCH_INVARIANT_LOGP,
                    OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
                ],
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rms_norm": [
                    OpBackend.TRITON_RMS_NORM,
                    OpBackend.PYTORCH_NATIVE_RMS_NORM,
                ],
                # No batch-invariant linear or mHC backend; see the CUDA entries.
                "batch_invariant_linear": [],
                "mhc_pre": [],
                "mhc_post": [],
                "mhc_head": [],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [
                    OpBackend.TRITON_EMBEDDING,
                    OpBackend.PYTORCH_NATIVE_EMBEDDING,
                ],
                "index_select": [OpBackend.PYTORCH_NATIVE_INDEX_SELECT],
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                **{op: [reference] for op, reference in _H3_REFERENCES.items()},
                "final_logit_softcap": [OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP],
                "conditioning_noise_mix": [],
            },
            "cpu": {
                "logp": [OpBackend.PYTORCH_NATIVE],
                "logp_deterministic": [OpBackend.PYTORCH_NATIVE],
                "logp_deterministic_indexed": [OpBackend.PYTORCH_NATIVE],
                "attn": [OpBackend.PYTORCH_ATTN],
                "attention": [OpBackend.PYTORCH_NATIVE_ATTENTION],
                "cp_attention": [OpBackend.PYTORCH_CP_ATTENTION],
                "ws2_attention": [
                    OpBackend.PYTORCH_CP_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "kv_cache_attention": [OpBackend.PYTORCH_NATIVE_KV_CACHE_ATTN],
                "grpo_loss": [OpBackend.PYTORCH_GRPO_LOSS],
                "rope": [OpBackend.PYTORCH_NATIVE_ROPE],
                "sigma_schedule_h3": [OpBackend.PYTORCH_H3_SIGMA_SCHEDULE],
                "linear_logp": [OpBackend.PYTORCH_LINEAR_LOGP],
                "ratio_kl": [OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
                "packed_index_copy": [OpBackend.PYTORCH_NATIVE_PACKED_INDEX_COPY],
                "video_patch_pack_unpack": [OpBackend.PYTORCH_VIDEO_PATCH_PACK_UNPACK],
                "h3_ode_step": [OpBackend.PYTORCH_H3_ODE_STEP],
                "batch_invariant_logp": [OpBackend.PYTORCH_BATCH_INVARIANT_LOGP],
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rms_norm": [OpBackend.PYTORCH_NATIVE_RMS_NORM],
                # No batch-invariant linear or mHC backend; see the CUDA entries.
                "batch_invariant_linear": [],
                "mhc_pre": [],
                "mhc_post": [],
                "mhc_head": [],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
                "index_select": [OpBackend.PYTORCH_NATIVE_INDEX_SELECT],
                "silu": [OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.PYTORCH_NATIVE_SWIGLU],
                **{op: [reference] for op, reference in _H3_REFERENCES.items()},
                "final_logit_softcap": [OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP],
                "conditioning_noise_mix": [OpBackend.PYTORCH_NATIVE_CONDITIONING_NOISE_MIX],
            },
            # Ascend NPU: op types without an entry fall back to their CPU
            # candidates (see the runtime override below), so only
            # Ascend-accelerated ops are listed.
            "npu": {
                "batch_invariant_logp": [
                    OpBackend.ASCEND_BATCH_INVARIANT_LOGP,
                    OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
                ],
                "attention": [
                    OpBackend.ASCEND_DETERMINISTIC_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
            },
        }
        # Preserve the former CPU fallback behavior for every operator on NPU,
        # then override only the operators with an Ascend-specific backend.
        self._priority_map["npu"] = {
            op_type: candidates.copy() for op_type, candidates in self._priority_map["cpu"].items()
        }
        self._priority_map["npu"]["batch_invariant_logp"] = [
            OpBackend.ASCEND_BATCH_INVARIANT_LOGP,
            OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
        ]
        self._priority_map["npu"]["rope"] = [
            OpBackend.ASCEND_ROPE,
            OpBackend.PYTORCH_NATIVE_ROPE,
        ]
        self._priority_map["npu"]["attention"] = [
            OpBackend.ASCEND_DETERMINISTIC_ATTENTION,
            OpBackend.PYTORCH_NATIVE_ATTENTION,
        ]
        self._priority_map["npu"]["rms_norm"] = [
            OpBackend.ASCEND_RMS_NORM,
            OpBackend.PYTORCH_NATIVE_RMS_NORM,
        ]
        self._priority_map["npu"]["embedding"] = [
            OpBackend.ASCEND_EMBEDDING,
            OpBackend.PYTORCH_NATIVE_EMBEDDING,
        ]
        self._priority_map["npu"]["logp"] = [
            OpBackend.ASCEND_FUSED_LOGP,
            OpBackend.PYTORCH_NATIVE,
        ]
        self._priority_map["npu"]["lm_head"] = [
            OpBackend.ASCEND_LM_HEAD,
            OpBackend.PYTORCH_NATIVE_LM_HEAD,
        ]
        self._priority_map["npu"]["linear_logp"] = [
            OpBackend.ASCEND_FUSED_LINEAR_LOGP,
            OpBackend.PYTORCH_LINEAR_LOGP,
        ]
        self._priority_map["npu"]["swiglu"] = [
            OpBackend.ASCEND_SWIGLU,
            OpBackend.PYTORCH_NATIVE_SWIGLU,
        ]
        self._priority_map["npu"]["silu"] = [
            OpBackend.ASCEND_SILU,
            OpBackend.PYTORCH_NATIVE_SILU,
        ]
        self._priority_map["npu"]["packed_index_copy"] = []
        self._priority_map["npu"]["det_gemm"] = [
            OpBackend.ASCEND_DET_GEMM,
        ]
        # No mHC backend on NPU.
        for op_type in ("mhc_pre", "mhc_post", "mhc_head"):
            self._priority_map["npu"][op_type] = []
        # No batch-invariant linear backend on NPU either.
        self._priority_map["npu"]["batch_invariant_linear"] = []
        self._priority_map["npu"]["conditioning_noise_mix"] = []

        logger.info(f"KernelRegistry initialized for {device_ctx.device_type}")
        self._adjust_priority_for_hardware()
        self._adjust_priority_from_env()

        # WS2 dispatch owns its candidate list, seeded from the legacy
        # batch_invariant_logp priority but decoupled afterwards: neither
        # path's registrations may affect the other.
        self._logprob_candidates: Dict[str, list] = {
            platform: list(ops.get("batch_invariant_logp", []))
            for platform, ops in self._priority_map.items()
        }
        # Capabilities are scoped per platform: the same backend enum may
        # truthfully declare different support on cuda vs rocm vs cpu.
        self._logprob_capabilities: Dict[str, Dict[OpBackend, LogprobBackendCapability]] = {
            platform: {
                backend: base_logprob_capabilities[backend]
                for backend in candidates
                if backend in base_logprob_capabilities
            }
            for platform, candidates in self._logprob_candidates.items()
        }

        # deterministic vocab-parallel TP logprob reference.
        ws2_tp_logprob_capability = LogprobBackendCapability(
            backend_id="pytorch-vocab-parallel-logp-ws2",
            roles=common_logprob_roles,
            dtypes=common_logprob_dtypes,
            tp_world_sizes=None,
            cp_world_sizes=None,
            supports_vocab_padding=True,
            mask_modes=frozenset({MaskMode.EXPLICIT_ACTIVE_MASK, MaskMode.IGNORE_INDEX}),
            exports_vocab_lse=True,
            determinism_scopes=frozenset(
                {DeterminismScope.CROSS_TP_BITWISE, DeterminismScope.FIXED_TOPOLOGY}
            ),
            implementation_kind="reference",
        )
        for ws2_platform in self._priority_map:
            self.register_logprob_backend(
                OpBackend.PYTORCH_VOCAB_PARALLEL_LOGP,
                ws2_tp_logprob_capability,
                platform=ws2_platform,
                prepend=True,
            )

        # Triton WS2 vocab-parallel production backend: one source for CUDA and
        # ROCm, registered ahead of the reference wherever Triton can run.
        triton_vocab_logprob_capability = LogprobBackendCapability(
            backend_id="triton-vocab-parallel-logp-ws2",
            roles=common_logprob_roles,
            dtypes=common_logprob_dtypes,
            tp_world_sizes=None,
            cp_world_sizes=None,
            supports_vocab_padding=True,
            mask_modes=frozenset({MaskMode.EXPLICIT_ACTIVE_MASK, MaskMode.IGNORE_INDEX}),
            exports_vocab_lse=True,
            determinism_scopes=frozenset(
                {DeterminismScope.CROSS_TP_BITWISE, DeterminismScope.FIXED_TOPOLOGY}
            ),
            implementation_kind="production",
        )
        if _triton_vocab_logprob_available():
            for triton_platform in ("cuda", "rocm"):
                if triton_platform in self._priority_map:
                    self.register_logprob_backend(
                        OpBackend.TRITON_VOCAB_PARALLEL_LOGP,
                        triton_vocab_logprob_capability,
                        platform=triton_platform,
                        prepend=True,
                    )

        rocm_vocab_logprob_capability = LogprobBackendCapability(
            backend_id="rocm-vocab-parallel-logp-ws2",
            roles=common_logprob_roles,
            dtypes=common_logprob_dtypes,
            tp_world_sizes=None,
            cp_world_sizes=None,
            supports_vocab_padding=True,
            mask_modes=frozenset({MaskMode.EXPLICIT_ACTIVE_MASK, MaskMode.IGNORE_INDEX}),
            exports_vocab_lse=True,
            determinism_scopes=frozenset(
                {DeterminismScope.CROSS_TP_BITWISE, DeterminismScope.FIXED_TOPOLOGY}
            ),
            implementation_kind="production",
        )
        if _rocm_vocab_logprob_native_available():
            self.register_logprob_backend(
                OpBackend.ROCM_VOCAB_PARALLEL_LOGP,
                rocm_vocab_logprob_capability,
                platform="rocm",
                prepend=True,
            )

        # Strict ROCm production core: AITER/CK dense MHA, Split-KV disabled.
        # Registered only when the vendor entry points genuinely load, so an
        # explicit request on a machine without AITER fails loudly in
        # ``get_attention_op`` instead of resolving to different arithmetic.
        if _rocm_strict_attention_available():
            self.register_attention_backend(
                OpBackend.ROCM_STRICT_ATTENTION,
                AttentionBackendCapability(
                    backend_id="aiter.rocm.ck_dense_mha",
                    roles=frozenset({AttentionRole.TRAIN, AttentionRole.INFER}),
                    # DECODE is deliberately absent. StrictRocmAttentionRuntime
                    # has a paged entry point, but no caller routes to it: the
                    # Vime request carries no page table and builds its contract
                    # with kv_cache=None. Declaring the mode before a dispatch
                    # path reaches it would let the binding layer pass on a
                    # decode path nothing executes.
                    modes=frozenset({AttentionMode.PREFILL, AttentionMode.CHUNKED_PREFILL}),
                    dtypes=frozenset({AttentionDType.BF16, AttentionDType.FP16}),
                    # The core itself is single-rank arithmetic. CP is supplied
                    # by StrictRocmAttentionRuntime, which wraps this core in
                    # the RCCL AG/RS transport; the sizes mirror the world
                    # sizes RCCLDeterministicCollective accepts. The merge
                    # order is that collective's fixed balanced rank tree, not
                    # RCCL's own reduction, so the CP merge is deterministic.
                    cp_world_sizes=(1, 2, 4, 8),
                    tp_world_sizes=None,
                    exports_attention_lse=True,
                    deterministic_cp_merge=True,
                    supports_packed_varlen=False,
                    supports_kv_cache=False,
                    supports_rope_metadata=True,
                    supports_fused_rope_attention=False,
                    supports_split_kv_disabled=True,
                    supports_split_kv_fixed=False,
                    supports_split_kv_auto=False,
                    reports_actual_split_kv_plan=True,
                    implementation_kind="production",
                ),
                platform="rocm",
                prepend=True,
            )

    def register_attention_backend(
        self,
        backend: OpBackend,
        capability: AttentionBackendCapability,
        *,
        platform: Optional[str] = None,
        prepend: bool = False,
    ) -> None:
        """Register (or replace) a backend for WS2 contract-aware attention dispatch.

        The supported seam for a backend that only exists on some machines: the
        static ``ws2_attention`` priority lists cannot express "present only when
        the vendor stack loads", so a conditional backend registers itself here.
        Re-registering the same backend replaces its capability without
        duplicating the candidate entry.
        """

        if not isinstance(backend, OpBackend):
            raise AttentionContractError("backend must be an OpBackend")
        if not isinstance(capability, AttentionBackendCapability):
            raise AttentionContractError("capability must be an AttentionBackendCapability")
        resolved_platform = platform if platform is not None else self._platform()
        if resolved_platform not in self._priority_map:
            raise AttentionContractError(
                f"unsupported platform {resolved_platform!r}; expected one of "
                f"{sorted(self._priority_map)}"
            )
        self._attention_capabilities[backend] = capability
        candidates = self._priority_map[resolved_platform].setdefault("ws2_attention", [])
        if backend not in candidates:
            if prepend:
                candidates.insert(0, backend)
            else:
                candidates.append(backend)

    def _adjust_priority_from_env(self):
        rocm_attn_backend = os.getenv("RL_KERNEL_ROCM_ATTN_BACKEND", "").strip().lower()
        if rocm_attn_backend in {"flash_attn", "flash-attn", "flash_attention"}:
            self._priority_map["rocm"]["attn"] = [
                OpBackend.ROCM_FLASH_ATTN,
                OpBackend.PYTORCH_ATTN,
                OpBackend.TRITON_GENERIC,
            ]
        elif rocm_attn_backend in {"native", "pytorch", "sdpa"}:
            self._priority_map["rocm"]["attn"] = [
                OpBackend.PYTORCH_ATTN,
                OpBackend.ROCM_FLASH_ATTN,
                OpBackend.TRITON_GENERIC,
            ]
        elif rocm_attn_backend and rocm_attn_backend not in {
            "native",
            "pytorch",
            "sdpa",
        }:
            logger.warning(
                "Unknown RL_KERNEL_ROCM_ATTN_BACKEND=%s; using default ROCm attention priority.",
                rocm_attn_backend,
            )

    def _adjust_priority_for_hardware(self):
        """Adjust CUDA priorities for hardware-gated kernels."""

        if device_ctx.device_type != "cuda" or not torch.cuda.is_available():
            return
        try:
            from rl_engine.backends.extension import _C, _EXT_AVAILABLE

            cc_major, cc_minor = torch.cuda.get_device_capability()
            cc = cc_major * 10 + cc_minor
            tma_compiled = _EXT_AVAILABLE and hasattr(_C, "fused_logp_sm90")

            sm90_logp_enabled = os.getenv("RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP") == "1"
            if sm90_logp_enabled and tma_compiled and cc_major in (9, 10, 12):
                logger.info(
                    f"Detected TMA-capable architecture (SM{cc}); "
                    "prioritizing experimental fused TMA LogP kernel."
                )
                logp_list = self._priority_map["cuda"]["logp"]
                if OpBackend.CUDA_FUSED_LOGP_SM90 not in logp_list:
                    logp_list.insert(0, OpBackend.CUDA_FUSED_LOGP_SM90)

            linear_logp_compiled = _EXT_AVAILABLE and hasattr(_C, "fused_linear_logp_sm90")
            if linear_logp_compiled and cc_major == 9:
                ll_list = self._priority_map["cuda"]["linear_logp"]
                if OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90 not in ll_list:
                    ll_list.insert(0, OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90)

            # Batch-invariant logp SM90 kernel: same sm_90a TMA gating (Hopper only).
            batch_inv_compiled = _EXT_AVAILABLE and hasattr(_C, "batch_invariant_logp_sm90")
            if batch_inv_compiled and cc_major == 9:
                bi_list = self._priority_map["cuda"]["batch_invariant_logp"]
                if OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90 not in bi_list:
                    bi_list.insert(0, OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90)
            elif cc >= 90:
                logger.debug(
                    f"SM{cc}: fused linear-logp SM90 kernel not compiled into _C; "
                    "using generic linear-logp backend."
                )
            sm90_embedding_compiled = _EXT_AVAILABLE and hasattr(_C, "embedding_sm90_forward")
            if sm90_embedding_compiled and cc_major == 9:
                embedding_list = self._priority_map["cuda"]["embedding"]
                if OpBackend.CUDA_SM90_EMBEDDING not in embedding_list:
                    embedding_list.insert(0, OpBackend.CUDA_SM90_EMBEDDING)

            sm90_lm_head_compiled = _EXT_AVAILABLE and hasattr(_C, "lm_head_sm90_forward")
            if sm90_lm_head_compiled and cc_major == 9:
                lm_head_list = self._priority_map["cuda"]["lm_head"]
                if OpBackend.CUDA_SM90_LM_HEAD not in lm_head_list:
                    lm_head_list.insert(0, OpBackend.CUDA_SM90_LM_HEAD)

            # RMSNormCudaOp checks for the extension only when called, so add it
            # only when the two kernels it calls are compiled in (its dW is a
            # Python row fold, not rmsnorm_backward_dw); otherwise keep native.
            rmsnorm_compiled = _EXT_AVAILABLE and all(
                hasattr(_C, name) for name in ("rmsnorm_forward", "rmsnorm_backward_dx")
            )
            if rmsnorm_compiled:
                rms_norm_list = self._priority_map["cuda"]["rms_norm"]
                if OpBackend.CUDA_RMS_NORM not in rms_norm_list:
                    rms_norm_list.insert(0, OpBackend.CUDA_RMS_NORM)
        except Exception as exc:
            logger.warning(f"Failed to probe device capability: {exc}")

    def get_op(self, op_type: str, device: torch.device | str | None = None) -> Any:
        """Select the best legacy operator for the requested device."""

        platform = self._platform_for_device(device)
        if op_type == "h3_full_attention" and platform != "cuda":
            raise RuntimeError("h3_full_attention requires NVIDIA CUDA; no fallback")
        if op_type == "video_input_projection_fp32" and platform != "cuda":
            raise RuntimeError("video input projection is qualified on CUDA SM90 only")
        if op_type == "video_output_projection_fp32" and platform != "cuda":
            raise RuntimeError("video output projection is qualified on CUDA SM90 only")
        candidates = self._priority_map.get(platform, {}).get(op_type, [OpBackend.PYTORCH_NATIVE])

        for backend in candidates:
            op_instance = self._get_or_create_backend(backend)
            if op_instance is not None:
                return op_instance

        raise RuntimeError(f"No functional backend found for {op_type} on {platform}")

    def _platform_for_device(self, device: torch.device | str | None) -> str:
        if device is None:
            return self._platform()
        resolved = torch.device(device)
        if resolved.type == "cuda":
            return "rocm" if torch.version.hip is not None else "cuda"
        if resolved.type == "musa":
            return "musa"
        if resolved.type in self._priority_map:
            return resolved.type
        return "cpu"

    def register_logprob_backend(
        self,
        backend: OpBackend,
        capability: LogprobBackendCapability,
        *,
        platform: Optional[str] = None,
        prepend: bool = False,
    ) -> None:
        """Register (or replace) a backend for WS2 contract-aware logprob dispatch.

        This is the supported seam for making a new backend selectable by
        ``get_logprob_op`` (e.g. the deterministic vocab-parallel TP reference
        from issue #241 PR 3) without touching the legacy ``get_op`` priority
        lists.  Registering the same backend again replaces its capability
        without duplicating the candidate entry.
        """

        if not isinstance(backend, OpBackend):
            raise LogprobContractError("backend must be an OpBackend")
        if not isinstance(capability, LogprobBackendCapability):
            raise LogprobContractError("capability must be a LogprobBackendCapability")
        resolved_platform = platform if platform is not None else self._platform()
        if resolved_platform not in self._priority_map:
            raise LogprobContractError(
                f"unsupported platform {resolved_platform!r}; expected one of "
                f"{sorted(self._priority_map)}"
            )
        candidates = self._logprob_candidates.setdefault(resolved_platform, [])
        self._logprob_capabilities.setdefault(resolved_platform, {})[backend] = capability
        if backend not in candidates:
            if prepend:
                candidates.insert(0, backend)
            else:
                candidates.append(backend)

    def get_logprob_op(
        self,
        contract: LogprobContract,
        *,
        requested_backend: str = "auto",
    ) -> LogprobDispatchResult:
        """Resolve only a backend that explicitly supports the WS2 logprob contract.

        This entry point is intentionally separate from legacy ``get_op`` so
        existing callers retain their current behavior while WS2 callers cannot
        silently fall back to a backend with different distributed semantics.

        ``requested_backend`` is either a case-insensitive policy keyword
        (``auto`` | ``production`` | ``reference`` | ``deterministic``) or an
        exact, case-sensitive stable backend id.  Strictness comes from the
        contract's capability checks, not from this policy string, so the
        default is ``auto``.
        """

        if not isinstance(contract, LogprobContract):
            raise LogprobContractError("contract must be a LogprobContract")
        if not isinstance(requested_backend, str) or not requested_backend.strip():
            raise LogprobContractError("requested_backend must be a non-empty string")
        requested_backend = requested_backend.strip()
        if requested_backend.lower() == "deterministic":
            raise LogprobContractError(
                'requested_backend="deterministic" is not a dispatch policy; request '
                "determinism through ReductionSpec.determinism_scope and match it against "
                "backend determinism_scopes instead"
            )

        platform = self._platform()
        candidates = self._logprob_candidates.get(platform, [])
        rejected: list[str] = []
        # provenance["fallback"] reports only capability/load rejections of
        # otherwise-eligible candidates; skips caused purely by the caller's
        # own requested_backend policy filter are not fallbacks.
        capability_rejections = 0

        platform_capabilities = self._logprob_capabilities.get(platform, {})
        for backend in candidates:
            capability = platform_capabilities.get(backend)
            if capability is None:
                rejected.append(f"{backend.name}: no LogprobBackendCapability declared")
                # Without a declared capability there is no backend_id or
                # implementation_kind, so any explicit request excludes it.
                if requested_backend.lower() == "auto":
                    capability_rejections += 1
                continue
            policy_mismatch = self._logprob_policy_mismatch(requested_backend, capability)
            if policy_mismatch is not None:
                # Excluded by the caller's own policy: never a fallback, even
                # if the candidate would also have failed capability checks.
                rejected.append(f"{backend.name}: {policy_mismatch}")
                continue
            capability_incompat = list(capability.incompatibilities(contract))
            if capability_incompat:
                rejected.append(f"{backend.name}: " + "; ".join(capability_incompat))
                capability_rejections += 1
                continue

            op = self._get_or_create_backend(backend)
            if op is None:
                rejected.append(f"{backend.name}: backend could not be loaded or instantiated")
                capability_rejections += 1
                continue

            provenance = {
                "requested_backend": requested_backend,
                "actual_backend": capability.backend_id,
                "backend_enum": backend.name,
                "platform": platform,
                "fallback": capability_rejections > 0,
                "prior_rejections": list(rejected),
                "contract": contract.to_dict(),
                "capability": capability.to_dict(),
            }
            return LogprobDispatchResult(
                op=op,
                capability=capability,
                provenance=provenance,
            )

        details = " | ".join(rejected) if rejected else "no candidates registered"
        requested = contract.to_dict()
        raise RuntimeError(
            "No logprob backend supports the requested WS2 contract on "
            f"{platform}: role={requested['role']}, dtype={requested['dtype']}, "
            f"TP={contract.sharding.tp_world_size}, CP={contract.sharding.cp_world_size}, "
            f"padded_vocab={contract.sharding.padded_vocab_size}, "
            f"real_vocab={contract.sharding.real_vocab_size}. Rejections: {details}"
        )

    @staticmethod
    def _logprob_policy_mismatch(
        requested_backend: str,
        capability: LogprobBackendCapability,
    ) -> str | None:
        policy = requested_backend.lower()
        if policy == "auto":
            return None
        if policy in IMPLEMENTATION_KINDS:
            if capability.implementation_kind == policy:
                return None
            return (
                f"implementation_kind={capability.implementation_kind} does not satisfy "
                f"requested_backend={policy}"
            )
        if capability.backend_id == requested_backend:
            return None
        return (
            f"backend_id={capability.backend_id} does not match "
            f"requested_backend={requested_backend}"
        )

    def get_attention_op(
        self,
        contract: AttentionContract,
        *,
        requested_backend: str = "deterministic",
    ) -> AttentionDispatchResult:
        """Resolve only a backend that explicitly supports the WS2 contract."""

        if not isinstance(contract, AttentionContract):
            raise AttentionContractError("contract must be an AttentionContract")
        if not isinstance(requested_backend, str) or not requested_backend.strip():
            raise AttentionContractError("requested_backend must be a non-empty string")
        requested_backend = requested_backend.strip().lower()
        if requested_backend == "auto" and contract.sharding.cp_world_size > 1:
            raise AttentionContractError(
                "Unsafe dispatch: requested_backend='auto' is not permitted when "
                "cp_world_size > 1 without explicit cross-rank preflighting; name a "
                "policy or backend id and agree on "
                "AttentionContract.cross_rank_fingerprint() across ranks."
            )

        platform = self._platform()
        candidates = self._priority_map.get(platform, {}).get("ws2_attention", [])
        rejected: list[str] = []
        # A candidate skipped only because it does not satisfy the caller's
        # explicit backend/policy request is not a fallback. Count only an
        # otherwise eligible candidate that failed capability or loading.
        capability_rejections = 0

        for backend in candidates:
            capability = self._attention_capabilities.get(backend)
            if capability is None:
                rejected.append(f"{backend.name}: no AttentionBackendCapability declared")
                # Without a declared capability there is no backend_id or
                # implementation_kind, so any explicit request excludes it.
                if requested_backend == "auto":
                    capability_rejections += 1
                continue
            policy_mismatch = self._attention_policy_mismatch(requested_backend, capability)
            incompatibilities = list(capability.incompatibilities(contract))
            if policy_mismatch is not None:
                # Still report capability details for diagnostics, but this
                # candidate was excluded by the caller's policy, so those
                # details must not turn the selected backend into a fallback.
                incompatibilities.append(policy_mismatch)
                rejected.append(f"{backend.name}: " + "; ".join(incompatibilities))
                continue
            if incompatibilities:
                rejected.append(f"{backend.name}: " + "; ".join(incompatibilities))
                capability_rejections += 1
                continue

            op = self._get_or_create_backend(backend)
            if op is None:
                rejected.append(f"{backend.name}: backend could not be loaded or instantiated")
                capability_rejections += 1
                continue

            return AttentionDispatchResult(
                op=op,
                capability=capability,
                provenance={
                    "requested_backend": requested_backend,
                    "actual_backend": capability.backend_id,
                    "backend_enum": backend.name,
                    "platform": platform,
                    "fallback": capability_rejections > 0,
                    "prior_rejections": list(rejected),
                    "contract": contract.to_dict(),
                    "capability": capability.to_dict(),
                },
            )

        details = " | ".join(rejected) if rejected else "no candidates registered"
        requested = contract.to_dict()
        raise RuntimeError(
            "No attention backend supports the requested WS2 contract on "
            f"{platform}: role={requested['role']}, mode={requested['mode']}, "
            f"dtype={requested['dtype']}, TP={contract.sharding.tp_world_size}, "
            f"CP={contract.sharding.cp_world_size}. Rejections: {details}"
        )

    @staticmethod
    def _attention_policy_mismatch(
        requested_backend: str,
        capability: AttentionBackendCapability,
    ) -> Optional[str]:
        if requested_backend == "auto":
            return None
        if requested_backend in {"production", "reference", "deterministic"}:
            if capability.implementation_kind == requested_backend:
                return None
            return (
                f"implementation_kind={capability.implementation_kind} does not satisfy "
                f"requested_backend={requested_backend}"
            )
        if capability.backend_id == requested_backend:
            return None
        return (
            f"backend_id={capability.backend_id} does not match "
            f"requested_backend={requested_backend}"
        )

    @staticmethod
    def _platform() -> str:
        if device_ctx.is_rocm:
            return "rocm"
        if device_ctx.device_type == "cuda":
            return "cuda"
        if device_ctx.device_type == "npu":
            return "npu"
        if device_ctx.is_musa or device_ctx.device_type == "musa":
            return "musa"
        return "cpu"

    def _get_or_create_backend(self, backend: OpBackend) -> Optional[Any]:
        if backend.name in self._instance_cache:
            return self._instance_cache[backend.name]
        if backend.name in self._failed_backends:
            return None

        op_class = self._load_backend(backend)
        if op_class is None:
            self._failed_backends.add(backend.name)
            return None
        try:
            op = op_class()
        except Exception as exc:
            logger.error(f"Failed to instantiate {backend.name}: {exc}")
            self._failed_backends.add(backend.name)
            return None
        self._instance_cache[backend.name] = op
        return op

    def _load_backend(self, backend: OpBackend) -> Optional[Type]:
        """Import a legacy backend and distinguish wrapper bugs from absence."""

        module_path, class_name = backend.value.rsplit(".", 1)
        try:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)
        except (ImportError, AttributeError, ModuleNotFoundError) as exc:
            missing_module = str(exc.name) if hasattr(exc, "name") else ""
            is_missing_backend = missing_module and (
                missing_module == module_path or module_path.startswith(missing_module)
            )
            if missing_module and "rl_engine" in missing_module and not is_missing_backend:
                logger.critical(f"Internal wrapper implementation bug in '{module_path}': {exc}")
                raise
            logger.warning(f"Backend {backend.name} unavailable: {exc}. Falling back...")
            return None


kernel_registry = KernelRegistry()


__all__ = [
    "KernelRegistry",
    "OpBackend",
    "kernel_registry",
    "resolve_logp_op_type",
]
