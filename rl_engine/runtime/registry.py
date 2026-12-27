# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
import os
from copy import copy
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
from rl_engine.runtime.adaln import IndexedAdaLNQualification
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
    CUDA_LATENT_NORMALIZE = "rl_engine.backends.cuda.norm.latent_normalize.LatentNormalizeCudaOp"
    CUDA_LATENT_DENORMALIZE = (
        "rl_engine.backends.cuda.norm.latent_normalize.LatentDenormalizeCudaOp"
    )
    PYTORCH_LATENT_NORMALIZE = "rl_engine.reference.norm.latent_normalize.NativeLatentNormalizeOp"
    PYTORCH_LATENT_DENORMALIZE = (
        "rl_engine.reference.norm.latent_normalize.NativeLatentDenormalizeOp"
    )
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
    CUDA_JOINT_ATTN_SOFTMAX = (
        "rl_engine.backends.cuda.attention.joint_attn_softmax.JointAttnSoftmaxCudaOp"
    )
    TRITON_JOINT_ATTN_SOFTMAX = (
        "rl_engine.backends.cuda.attention.joint_attn_softmax_triton.TritonJointAttnSoftmaxOp"
    )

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
    # Qwen-Image conditioning (RFC #386).
    CUDA_QWENIMAGE_ADALN_MOD_PROJECTION = (
        "rl_engine.backends.cuda.model_specific.qwenimage."
        "adaln_mod_projection.QwenImageAdaLNModProjectionCudaOp"
    )
    CUDA_QWENIMAGE_FINAL_ADALN_OUT = (
        "rl_engine.backends.cuda.model_specific.qwenimage."
        "final_adaln_out.QwenImageFinalAdaLNOutCudaOp"
    )
    PYTORCH_QWENIMAGE_ADALN_MOD_PROJECTION = (
        "rl_engine.reference.model_specific.qwenimage."
        "adaln_mod_projection.QwenImageAdaLNModProjectionReference"
    )
    PYTORCH_QWENIMAGE_FINAL_ADALN_OUT = (
        "rl_engine.reference.model_specific.qwenimage."
        "final_adaln_out.QwenImageFinalAdaLNOutReference"
    )
    PYTORCH_LATENT_PACK = (
        "rl_engine.reference.model_specific.qwenimage.latent_pack_unpack.NativeLatentPackOp"
    )
    PYTORCH_LATENT_UNPACK = (
        "rl_engine.reference.model_specific.qwenimage.latent_pack_unpack.NativeLatentUnpackOp"
    )
    CUDA_LATENT_PACK = (
        "rl_engine.backends.cuda.model_specific.qwenimage.latent_pack_unpack.CudaLatentPackOp"
    )
    CUDA_LATENT_UNPACK = (
        "rl_engine.backends.cuda.model_specific.qwenimage.latent_pack_unpack.CudaLatentUnpackOp"
    )
    TRITON_LATENT_PACK = (
        "rl_engine.backends.shared.triton.model_specific.qwenimage."
        "latent_pack_unpack.TritonLatentPackOp"
    )
    TRITON_LATENT_UNPACK = (
        "rl_engine.backends.shared.triton.model_specific.qwenimage."
        "latent_pack_unpack.TritonLatentUnpackOp"
    )
    CUDA_QWENIMAGE_TP_QKV_BIAS_GEMM = (
        "rl_engine.backends.cuda.model_specific.qwenimage."
        "tp_qkv_bias_gemm.QwenImageTPQKVBiasGemmCudaOp"
    )
    CUDA_QWENIMAGE_TP_ATTN_OUT_BIAS_GEMM = (
        "rl_engine.backends.cuda.model_specific.qwenimage."
        "tp_attn_out_bias_gemm.QwenImageTPAttnOutBiasGemmCudaOp"
    )
    CUDA_QWENIMAGE_TP_MLP_GEMM_GELU = (
        "rl_engine.backends.cuda.model_specific.qwenimage."
        "tp_mlp_gemm_gelu.QwenImageTPMlpGemmGeluCudaOp"
    )
    PYTORCH_QWENIMAGE_TP_MLP_GEMM_GELU = (
        "rl_engine.reference.model_specific.qwenimage."
        "tp_mlp_gemm_gelu.QwenImageTPMlpGemmGeluReference"
    )
    PYTORCH_QWENIMAGE_TP_ATTN_OUT_BIAS_GEMM = (
        "rl_engine.reference.model_specific.qwenimage."
        "tp_attn_out_bias_gemm.QwenImageTPAttnOutBiasGemmReference"
    )
    PYTORCH_QWENIMAGE_TP_QKV_BIAS_GEMM = (
        "rl_engine.reference.model_specific.qwenimage."
        "tp_qkv_bias_gemm.QwenImageTPQKVBiasGemmReference"
    )
    # Batch-invariant deterministic GEMM (WS1 #146)
    CUDA_DET_GEMM = "rl_engine.kernels.ops.cuda.matmul.det_gemm.DetGemmOp"
    TRITON_DET_GEMM = "rl_engine.kernels.ops.triton.matmul.det_gemm.TritonDetGemmOp"
    ASCEND_DET_GEMM = "rl_engine.kernels.ops.ascend.matmul.det_gemm.DetGemmAscendOp"
    # NON-deterministic reference (torch.matmul); reference/benchmark ONLY,
    # intentionally excluded from det_gemm dispatch (cuBLAS breaks invariance).
    PYTORCH_GEMM = "rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp"
    # Qwen-Image WS1 MLP down projection (pinned tensor-core schedule)
    CUDA_MLP_DOWN_GEMM = "rl_engine.backends.cuda.gemm.mlp_down_gemm.CudaMlpDownGemmOp"
    PYTORCH_MLP_DOWN_GEMM = "rl_engine.reference.gemm.mlp_down_gemm.NativeMlpDownGemmOp"
    TRITON_MLP_DOWN_GEMM = "rl_engine.backends.shared.triton.gemm.mlp_down_gemm.TritonMlpDownGemmOp"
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
    PYTORCH_NATIVE_RMS_NORM = "rl_engine.kernels.ops.pytorch.norm.rms_norm.NativeRMSNormOp"

    # Generic fallback
    TRITON_GENERIC = "rl_engine.kernels.ops.triton.generic.TritonOp"
    PYTORCH_ATTN = "rl_engine.kernels.ops.pytorch.attention.NativeAttentionOp"
    TRITON_LOGP = "rl_engine.kernels.ops.triton.loss.logp.TritonLogpOp"
    PYTORCH_NATIVE = "rl_engine.kernels.ops.pytorch.loss.logp.NativeLogpOp"
    PYTORCH_NATIVE_MATMUL = "rl_engine.kernels.ops.pytorch.linear.matmul.NativeMatmulOp"
    # Qwen-Image attn-out bias GEMM (frozen tree contract, issue #386)
    PYTORCH_ATTN_OUT_BIAS_GEMM = (
        "rl_engine.reference.gemm.attn_out_bias_gemm.NativeAttnOutBiasGemmOp"
    )
    TRITON_ATTN_OUT_BIAS_GEMM = (
        "rl_engine.backends.shared.triton.gemm.attn_out_bias_gemm.TritonAttnOutBiasGemmOp"
    )
    CUDA_ATTN_OUT_BIAS_GEMM = (
        "rl_engine.backends.cuda.gemm.attn_out_bias_gemm.CudaAttnOutBiasGemmOp"
    )
    # Qwen-Image txt_in RMSNorm->Linear (frozen contract txt-in-rmsnorm-linear-v1)
    PYTORCH_TXT_IN_RMSNORM_LINEAR = (
        "rl_engine.reference.norm.txt_in_rmsnorm_linear.NativeTxtInRMSNormLinearOp"
    )
    TRITON_TXT_IN_RMSNORM_LINEAR = (
        "rl_engine.backends.shared.triton.norm.txt_in_rmsnorm_linear.TritonTxtInRMSNormLinearOp"
    )
    CUDA_TXT_IN_RMSNORM_LINEAR = (
        "rl_engine.backends.cuda.norm.txt_in_rmsnorm_linear.CudaTxtInRMSNormLinearOp"
    )
    PYTORCH_NATIVE_ROPE = "rl_engine.kernels.ops.pytorch.rotary_embedding.rope.NativeRoPEOp"
    TRITON_ROPE = "rl_engine.kernels.ops.triton.rotary_embedding.rope.TritonRoPEOp"
    CUDA_ROPE_SM90 = "rl_engine.kernels.ops.cuda.rotary_embedding.rope.RoPESM90Op"
    CUDA_MULTI_AXIS_ROPE = "rl_engine.backends.cuda.rope.multi_axis_rope.MultiAxisRoPECudaOp"
    TRITON_MULTI_AXIS_ROPE = (
        "rl_engine.backends.shared.triton.rope.multi_axis_rope.MultiAxisRoPETritonOp"
    )
    PYTORCH_MULTI_AXIS_ROPE = "rl_engine.reference.rope.multi_axis_rope.NativeMultiAxisRoPEOp"
    ASCEND_ROPE = "rl_engine.kernels.ops.ascend.rotary_embedding.rope.RoPEAscendOp"
    PYTORCH_NATIVE_SILU = "rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSiLUOp"
    PYTORCH_NATIVE_SWIGLU = "rl_engine.kernels.ops.pytorch.activation.swiglu.NativeSwiGLUOp"
    PYTORCH_JOINT_ATTN_SOFTMAX = (
        "rl_engine.reference.attention.joint_attn_softmax.NativeJointAttnSoftmaxOp"
    )
    CUDA_SILU = "rl_engine.kernels.ops.cuda.activation.swiglu.SiLUCudaOp"
    CUDA_SWIGLU = "rl_engine.kernels.ops.cuda.activation.swiglu.SwiGLUCudaOp"
    ASCEND_SWIGLU = "rl_engine.kernels.ops.ascend.activation.swiglu.SwiGLUAscendOp"
    ASCEND_SILU = "rl_engine.kernels.ops.ascend.activation.silu.SiLUAscendOp"
    TRITON_SILU = "rl_engine.kernels.ops.triton.activation.swiglu.TritonSiLUOp"
    TRITON_SWIGLU = "rl_engine.kernels.ops.triton.activation.swiglu.TritonSwiGLUOp"

    PYTORCH_ADALN_MODULATION = "rl_engine.reference.norm.adaln_modulation.NativeAdaLNModulationOp"
    TRITON_ADALN_MODULATION = (
        "rl_engine.backends.shared.triton.norm.adaln_modulation.TritonAdaLNModulationOp"
    )
    CUDA_ADALN_MODULATION = "rl_engine.backends.cuda.norm.adaln_modulation.CudaAdaLNModulationOp"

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
    CUDA_SM90_LM_HEAD = "rl_engine.kernels.ops.cuda.linear.lm_head.SM90LMHeadOp"
    CUDA_SM90_EMBEDDING = "rl_engine.kernels.ops.cuda.linear.embedding.SM90EmbeddingOp"
    # Qwen-Image WS1 MLP up projection + tanh GELU (pinned tensor-core schedule)
    CUDA_MLP_UP_GEMM_GELU = "rl_engine.backends.cuda.gemm.mlp_up_gemm_gelu.CudaMlpUpGemmGeluOp"
    PYTORCH_MLP_UP_GEMM_GELU = "rl_engine.reference.gemm.mlp_up_gemm_gelu.NativeMlpUpGemmGeluOp"
    TRITON_MLP_UP_GEMM_GELU = (
        "rl_engine.backends.shared.triton.gemm.mlp_up_gemm_gelu.TritonMlpUpGemmGeluOp"
    )


_CUDA_OP_CPU_REFERENCES = {
    "attn_out_bias_gemm": OpBackend.PYTORCH_ATTN_OUT_BIAS_GEMM,
    "txt_in_rmsnorm_linear": OpBackend.PYTORCH_TXT_IN_RMSNORM_LINEAR,
}


def _default_semantic_descriptors() -> tuple[OperatorBackendDescriptor, ...]:
    return (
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
                "attention": [
                    OpBackend.CUDA_DETERMINISTIC_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "joint_attn_softmax": [
                    OpBackend.CUDA_JOINT_ATTN_SOFTMAX,
                    OpBackend.TRITON_JOINT_ATTN_SOFTMAX,
                    OpBackend.PYTORCH_JOINT_ATTN_SOFTMAX,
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
                "det_gemm": [OpBackend.CUDA_DET_GEMM, OpBackend.TRITON_DET_GEMM],
                "latent_normalize": [OpBackend.CUDA_LATENT_NORMALIZE],
                "latent_denormalize": [OpBackend.CUDA_LATENT_DENORMALIZE],
                "attn_out_bias_gemm": [
                    OpBackend.TRITON_ATTN_OUT_BIAS_GEMM,
                    OpBackend.CUDA_ATTN_OUT_BIAS_GEMM,
                    OpBackend.PYTORCH_ATTN_OUT_BIAS_GEMM,
                ],
                "txt_in_rmsnorm_linear": [
                    OpBackend.TRITON_TXT_IN_RMSNORM_LINEAR,
                    OpBackend.CUDA_TXT_IN_RMSNORM_LINEAR,
                    OpBackend.PYTORCH_TXT_IN_RMSNORM_LINEAR,
                ],
                # Qwen-Image WS1 MLP up projection + GELU. Triton first: on
                # Hopper it lowers the same pinned schedule to wgmma (measured
                # byte-identical to the hand-written sm90 kernel); the native
                # CUDA backend is the tree/mma pair, then the fp32 reference.
                "mlp_up_gemm_gelu": [
                    OpBackend.TRITON_MLP_UP_GEMM_GELU,
                    OpBackend.CUDA_MLP_UP_GEMM_GELU,
                    OpBackend.PYTORCH_MLP_UP_GEMM_GELU,
                ],
                # Triton first: on Hopper it lowers the same pinned schedule to
                # wgmma, which is measured byte-identical to the hand-written
                # kernel and ~2.5x its forward throughput; the native kernel is
                # the no-Triton fallback. On pre-Hopper parts Triton lowers the
                # same pinned k-chunk order to mma.sync, but byte-parity with the
                # hand-written path is not measured there, so that slot is
                # covered by the tolerance gate rather than a byte-equality
                # claim (pin `general` for the reference-equal tree contract).
                # The fp32 reference is the gold/benchmark target and
                # deliberately not a dispatch candidate (WS1 standard:
                # reference-as-candidate is a hard fail), so a build with neither
                # backend fails closed.
                "mlp_down_gemm": [
                    OpBackend.TRITON_MLP_DOWN_GEMM,
                    OpBackend.CUDA_MLP_DOWN_GEMM,
                ],
                "batch_invariant_logp": [
                    OpBackend.TRITON_BATCH_INVARIANT_LOGP,
                    OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
                ],
                "rms_norm": [OpBackend.PYTORCH_NATIVE_RMS_NORM],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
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
                "adaln_modulation": [
                    OpBackend.CUDA_ADALN_MODULATION,
                    OpBackend.TRITON_ADALN_MODULATION,
                    OpBackend.PYTORCH_ADALN_MODULATION,
                ],
                # Default dispatch logic for new operators
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rope": [
                    OpBackend.CUDA_ROPE_SM90,
                    OpBackend.TRITON_ROPE,
                    OpBackend.PYTORCH_NATIVE_ROPE,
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
                "joint_attn_softmax": [OpBackend.PYTORCH_JOINT_ATTN_SOFTMAX],
                "cp_attention": [OpBackend.PYTORCH_CP_ATTENTION],
                "ws2_attention": [
                    OpBackend.PYTORCH_CP_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "kv_cache_attention": [OpBackend.PYTORCH_NATIVE_KV_CACHE_ATTN],
                "grpo_loss": [OpBackend.TRITON_GRPO_LOSS, OpBackend.PYTORCH_GRPO_LOSS],
                "rope": [OpBackend.TRITON_ROPE, OpBackend.PYTORCH_NATIVE_ROPE],
                "linear_logp": [
                    OpBackend.TRITON_LINEAR_LOGP,
                    OpBackend.PYTORCH_LINEAR_LOGP,
                ],
                "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
                "det_gemm": [OpBackend.TRITON_DET_GEMM],
                # The CUDA sources are NVIDIA PTX; Triton serves ROCm/MUSA.
                "mlp_up_gemm_gelu": [
                    OpBackend.TRITON_MLP_UP_GEMM_GELU,
                    OpBackend.PYTORCH_MLP_UP_GEMM_GELU,
                ],
                # The CUDA sources are NVIDIA PTX; Triton serves ROCm. The
                # fp32 reference is not a dispatch candidate (see the CUDA
                # entry): without Triton this row fails closed.
                "mlp_down_gemm": [OpBackend.TRITON_MLP_DOWN_GEMM],
                "batch_invariant_logp": [
                    OpBackend.TRITON_BATCH_INVARIANT_LOGP,
                    OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
                ],
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rms_norm": [OpBackend.PYTORCH_NATIVE_RMS_NORM],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                "adaln_modulation": [OpBackend.PYTORCH_ADALN_MODULATION],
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
                "joint_attn_softmax": [OpBackend.PYTORCH_JOINT_ATTN_SOFTMAX],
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
                "linear_logp": [
                    OpBackend.TRITON_LINEAR_LOGP,
                    OpBackend.PYTORCH_LINEAR_LOGP,
                ],
                "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
                "det_gemm": [OpBackend.TRITON_DET_GEMM],
                # The CUDA sources are NVIDIA PTX; Triton serves ROCm/MUSA.
                "mlp_up_gemm_gelu": [
                    OpBackend.TRITON_MLP_UP_GEMM_GELU,
                    OpBackend.PYTORCH_MLP_UP_GEMM_GELU,
                ],
                # The CUDA sources are NVIDIA PTX; Triton serves MUSA. The
                # fp32 reference is not a dispatch candidate (see the CUDA
                # entry): without Triton this row fails closed.
                "mlp_down_gemm": [OpBackend.TRITON_MLP_DOWN_GEMM],
                "batch_invariant_logp": [
                    OpBackend.TRITON_BATCH_INVARIANT_LOGP,
                    OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
                ],
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rms_norm": [
                    OpBackend.TRITON_RMS_NORM,
                    OpBackend.PYTORCH_NATIVE_RMS_NORM,
                ],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [
                    OpBackend.TRITON_EMBEDDING,
                    OpBackend.PYTORCH_NATIVE_EMBEDDING,
                ],
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                "adaln_modulation": [OpBackend.PYTORCH_ADALN_MODULATION],
            },
            "cpu": {
                "latent_normalize": [OpBackend.PYTORCH_LATENT_NORMALIZE],
                "latent_denormalize": [OpBackend.PYTORCH_LATENT_DENORMALIZE],
                "logp": [OpBackend.PYTORCH_NATIVE],
                "logp_deterministic": [OpBackend.PYTORCH_NATIVE],
                "logp_deterministic_indexed": [OpBackend.PYTORCH_NATIVE],
                "attn": [OpBackend.PYTORCH_ATTN],
                "attention": [OpBackend.PYTORCH_NATIVE_ATTENTION],
                "joint_attn_softmax": [OpBackend.PYTORCH_JOINT_ATTN_SOFTMAX],
                "cp_attention": [OpBackend.PYTORCH_CP_ATTENTION],
                "ws2_attention": [
                    OpBackend.PYTORCH_CP_ATTENTION,
                    OpBackend.PYTORCH_NATIVE_ATTENTION,
                ],
                "kv_cache_attention": [OpBackend.PYTORCH_NATIVE_KV_CACHE_ATTN],
                "grpo_loss": [OpBackend.PYTORCH_GRPO_LOSS],
                "rope": [OpBackend.PYTORCH_NATIVE_ROPE],
                "linear_logp": [OpBackend.PYTORCH_LINEAR_LOGP],
                "ratio_kl": [OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
                "batch_invariant_logp": [OpBackend.PYTORCH_BATCH_INVARIANT_LOGP],
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rms_norm": [OpBackend.PYTORCH_NATIVE_RMS_NORM],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
                "silu": [OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.PYTORCH_NATIVE_SWIGLU],
                "adaln_modulation": [OpBackend.PYTORCH_ADALN_MODULATION],
                "mlp_up_gemm_gelu": [OpBackend.PYTORCH_MLP_UP_GEMM_GELU],
                # CPU has no device kernel for this row: the fp32 reference
                # *is* the CPU implementation, not an accelerator fallback. This
                # is runtime dispatch only; `operator_specs` deliberately keeps
                # it out of `candidate_paths`, so validation never compares the
                # gold with itself.
                "mlp_down_gemm": [OpBackend.PYTORCH_MLP_DOWN_GEMM],
            },
            # Ascend NPU is filled from the CPU candidates immediately below,
            # then the Ascend-accelerated rows are overridden. Dispatch preserves
            # an explicitly empty list (fail closed) instead of falling back.
            "npu": {},
        }
        # CUDA qualification for the new interleaved Qwen-Image contract.
        # Other platforms retain an explicit diagnostic reference, not logp.
        for candidates in self._priority_map.values():
            candidates["multi_axis_rope"] = [OpBackend.PYTORCH_MULTI_AXIS_ROPE]
        self._priority_map["cuda"]["multi_axis_rope"] = [
            OpBackend.CUDA_MULTI_AXIS_ROPE,
            OpBackend.TRITON_MULTI_AXIS_ROPE,
            OpBackend.PYTORCH_MULTI_AXIS_ROPE,
        ]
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
        self._priority_map["npu"]["det_gemm"] = [
            OpBackend.ASCEND_DET_GEMM,
        ]
        # CUDA strict operators deliberately have no reference fallback.
        for platform in ("rocm", "npu", "musa"):
            self._priority_map[platform]["qwenimage_adaln_mod_projection"] = []
            self._priority_map[platform]["qwenimage_final_adaln_out"] = []
        # The MLP down row is a device operator with no NPU kernel: do not
        # inherit the CPU row's reference as an NPU fallback (fail closed).
        self._priority_map["npu"]["mlp_down_gemm"] = []
        self._priority_map["cuda"]["qwenimage_adaln_mod_projection"] = [
            OpBackend.CUDA_QWENIMAGE_ADALN_MOD_PROJECTION
        ]
        self._priority_map["cuda"]["qwenimage_final_adaln_out"] = [
            OpBackend.CUDA_QWENIMAGE_FINAL_ADALN_OUT
        ]
        self._priority_map["cpu"]["qwenimage_adaln_mod_projection"] = [
            OpBackend.PYTORCH_QWENIMAGE_ADALN_MOD_PROJECTION
        ]
        self._priority_map["cpu"]["qwenimage_final_adaln_out"] = [
            OpBackend.PYTORCH_QWENIMAGE_FINAL_ADALN_OUT
        ]
        # Qwen-Image latent pack/unpack are exact permutations; every platform
        # keeps the bit-identical PyTorch reference as the final fallback.
        for platform, ops in self._priority_map.items():
            for direction in ("PACK", "UNPACK"):
                backends = [OpBackend[f"PYTORCH_LATENT_{direction}"]]
                if platform in ("cuda", "rocm"):
                    backends.insert(0, OpBackend[f"TRITON_LATENT_{direction}"])
                if platform == "cuda":
                    backends.insert(0, OpBackend[f"CUDA_LATENT_{direction}"])
                ops[f"latent_{direction.lower()}"] = backends
        for platform in ("rocm", "npu", "musa"):
            self._priority_map[platform]["qwenimage_tp_qkv_bias_gemm"] = []
        self._priority_map["cuda"]["qwenimage_tp_qkv_bias_gemm"] = [
            OpBackend.CUDA_QWENIMAGE_TP_QKV_BIAS_GEMM
        ]
        self._priority_map["cpu"]["qwenimage_tp_qkv_bias_gemm"] = [
            OpBackend.PYTORCH_QWENIMAGE_TP_QKV_BIAS_GEMM
        ]
        for platform in ("rocm", "npu", "musa"):
            self._priority_map[platform]["qwenimage_tp_attn_out_bias_gemm"] = []
        self._priority_map["cuda"]["qwenimage_tp_attn_out_bias_gemm"] = [
            OpBackend.CUDA_QWENIMAGE_TP_ATTN_OUT_BIAS_GEMM
        ]
        self._priority_map["cpu"]["qwenimage_tp_attn_out_bias_gemm"] = [
            OpBackend.PYTORCH_QWENIMAGE_TP_ATTN_OUT_BIAS_GEMM
        ]
        for platform in ("rocm", "npu", "musa"):
            self._priority_map[platform]["qwenimage_tp_mlp_gemm_gelu"] = []
        self._priority_map["cuda"]["qwenimage_tp_mlp_gemm_gelu"] = [
            OpBackend.CUDA_QWENIMAGE_TP_MLP_GEMM_GELU
        ]
        self._priority_map["cpu"]["qwenimage_tp_mlp_gemm_gelu"] = [
            OpBackend.PYTORCH_QWENIMAGE_TP_MLP_GEMM_GELU
        ]
        logger.info(f"KernelRegistry initialized for {device_ctx.device_type}")
        # Hardware eligibility runs first; snapshot the row's resulting static
        # order before any pin narrows it. The pin rebuilds candidate lists from
        # here, so repeated pins stay idempotent, `auto` restores the order, and
        # no pin can resurrect a backend the hardware pass dropped.
        self._adjust_priority_for_hardware()
        self._mlp_up_gemm_gelu_baseline: Dict[str, tuple[OpBackend, ...]] = {
            platform: tuple(ops["mlp_up_gemm_gelu"])
            for platform, ops in self._priority_map.items()
            if "mlp_up_gemm_gelu" in ops
        }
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

    # The mlp_up_gemm_gelu row's path switch names a *contract*, not a backend:
    # ``general`` is the portable fp32 tree, ``hopper`` the hardware (mma) order.
    # The Triton backend implements only the mma order and the fp32 reference
    # only the tree, so a pinned contract maps to the backends that can produce
    # it, in dispatch order. Under ``hopper`` Triton comes first because it can
    # serve every CUDA arch with that order, while the native CUDA op only
    # satisfies it at call time on cc 9.0 with the sm90 build; ordering the
    # native op first would make a non-Hopper pin fail instead of reaching the
    # registered Triton producer (``get_op`` only falls back on load/instantiate
    # failures). ``auto`` is not a producer set: it restores the static
    # (pre-pin) order recorded in ``_mlp_up_gemm_gelu_baseline``.
    _MLP_UP_GEMM_GELU_CONTRACT_BACKENDS = {
        "general": (
            OpBackend.CUDA_MLP_UP_GEMM_GELU,
            OpBackend.PYTORCH_MLP_UP_GEMM_GELU,
        ),
        "hopper": (
            OpBackend.TRITON_MLP_UP_GEMM_GELU,
            OpBackend.CUDA_MLP_UP_GEMM_GELU,
        ),
    }

    def _pin_mlp_up_gemm_gelu_contract(self, requested: str) -> None:
        """Narrow this row's candidates to the backends that implement ``requested``.

        ``RL_KERNEL_MLP_UP_GEMM_GELU_BACKEND`` is read by the CUDA backend to
        pick between its two kernels, but dispatch happens *before* that, and
        the static order puts Triton first (on Hopper it lowers to a kernel
        byte-identical to the hand-written one). Triton cannot produce the
        portable tree, so without this filter a ``general`` request would run
        the mma arithmetic anyway -- the pin silently doing nothing.

        A candidate that cannot produce the requested contract is dropped, not
        demoted: if nothing is left, ``get_op`` raises instead of running a
        different arithmetic order. The reference keeps its slot under
        ``general`` because it *is* the tree; it has none under ``hopper``.

        Each call rebuilds the lists from ``_mlp_up_gemm_gelu_baseline`` and
        assigns a fresh list, so the pin is idempotent and never filters an
        already-narrowed list: a later ``hopper`` after ``general`` still keeps
        Triton, and ``auto`` restores the static order.
        """

        if requested == "auto":
            for platform, baseline in self._mlp_up_gemm_gelu_baseline.items():
                self._priority_map[platform]["mlp_up_gemm_gelu"] = list(baseline)
            return
        producers = self._MLP_UP_GEMM_GELU_CONTRACT_BACKENDS.get(requested)
        if producers is None:
            raise ValueError(
                "RL_KERNEL_MLP_UP_GEMM_GELU_BACKEND must be one of "
                f"{('auto',) + tuple(self._MLP_UP_GEMM_GELU_CONTRACT_BACKENDS)}; "
                f"got {requested!r}"
            )
        for platform, baseline in self._mlp_up_gemm_gelu_baseline.items():
            self._priority_map[platform]["mlp_up_gemm_gelu"] = [
                backend for backend in producers if backend in baseline
            ]

    def _adjust_priority_from_env(self):
        mlp_up_gemm_gelu_backend = (
            os.getenv("RL_KERNEL_MLP_UP_GEMM_GELU_BACKEND", "").strip().lower()
        )
        if mlp_up_gemm_gelu_backend:
            self._pin_mlp_up_gemm_gelu_contract(mlp_up_gemm_gelu_backend)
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

        # The MLP down row's contract selector (auto/hopper/general) lives in the
        # CUDA backend, but CUDA dispatch tries Triton first. `get_op` re-reads
        # the selector at dispatch time (for the device it actually dispatches
        # to), so the priority map keeps its default: parsing the env here as
        # well would make a construction-time snapshot that can disagree with
        # the live environment (a "sticky" pin).
        mlp_down_backend = os.getenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", "").strip().lower()
        if mlp_down_backend in {"hopper", "general"} and device_ctx.device_type != "cuda":
            # Valid pin, but this process's default platform is not CUDA: the
            # pin is still honored by `get_op(device="cuda")`, so this is a
            # diagnostic rather than a misconfiguration error.
            logger.info(
                "RL_KERNEL_MLP_DOWN_GEMM_BACKEND=%s selects the CUDA backend; this "
                "process defaults to %s, so the pin applies to explicit CUDA dispatch "
                "only.",
                mlp_down_backend,
                device_ctx.device_type,
            )
        elif mlp_down_backend not in {"", "auto", "hopper", "general"}:
            logger.warning(
                "Unknown RL_KERNEL_MLP_DOWN_GEMM_BACKEND=%s; using the default "
                "Triton-first CUDA priority.",
                mlp_down_backend,
            )

    @staticmethod
    def _mlp_down_gemm_pin() -> Optional[str]:
        """The row's CUDA-only selector (``hopper``/``general``), parsed at dispatch.

        The pin is a property of the CUDA backend, not of the process's default
        device: a process that initializes on CPU can still dispatch this row to
        CUDA through ``get_op(device="cuda")``, and that call must honor the
        pin too. Callers use the returned value for both the branch and the
        diagnostic, so the two cannot disagree.

        Unlike the logp rows adjusted by :meth:`_adjust_priority_for_hardware`,
        this row has no arch-gated registry priority: its hardware, dtype and
        alignment gate is per call inside ``CudaMlpDownGemmOp``. The registry's
        only eligibility check is therefore that the backend instantiates at
        all; when it cannot, ``get_op`` raises the pin-specific error instead of
        falling through to another backend.
        """

        pin = os.getenv("RL_KERNEL_MLP_DOWN_GEMM_BACKEND", "").strip().lower()
        return pin if pin in {"hopper", "general"} else None

    def _adjust_priority_for_hardware(self):
        """Adjust CUDA priorities for hardware-gated kernels."""

        if device_ctx.device_type != "cuda":
            return
        try:
            import torch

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
        except Exception as exc:
            logger.warning(f"Failed to probe device capability: {exc}")

    def get_op(self, op_type: str, device: torch.device | str | None = None) -> Any:
        """Select the best legacy operator for the requested device."""

        if op_type in ("latent_normalize", "latent_denormalize") and device is not None:
            if torch.device(device).type not in ("cpu", "cuda"):
                raise RuntimeError(f"{op_type} is unsupported on {device}; no implicit fallback")
        platform = self._platform_for_device(device)
        if op_type == "mlp_down_gemm":
            pin = self._mlp_down_gemm_pin()
            if pin is not None:
                if platform != "cuda":
                    # `general` on CPU is served by the fp32 reference itself (the
                    # tree contract), so that pair stays valid; every other
                    # non-CUDA dispatch would silently serve a different
                    # backend/contract under a pin, which must fail closed.
                    if not (platform == "cpu" and pin == "general"):
                        raise RuntimeError(
                            f"mlp_down_gemm: RL_KERNEL_MLP_DOWN_GEMM_BACKEND={pin} selects "
                            f"the CUDA backend, which platform '{platform}' cannot serve; "
                            "unset the selector for that platform's own backend."
                        )
                else:
                    op_instance = self._get_or_create_backend(OpBackend.CUDA_MLP_DOWN_GEMM)
                    if op_instance is None:
                        # The pin names the contract, so an unavailable native
                        # backend must fail closed here with the reason rather
                        # than fall back to Triton (a different backend) or to a
                        # generic "no backend".
                        raise RuntimeError(
                            f"mlp_down_gemm: RL_KERNEL_MLP_DOWN_GEMM_BACKEND={pin} selects "
                            "the native CUDA backend, which this build cannot serve; build "
                            "the extension for sm_80+ or unset the selector to use Triton."
                        )
                    return op_instance
        if op_type in ("latent_normalize", "latent_denormalize") and platform not in (
            "cpu",
            "cuda",
        ):
            raise RuntimeError(f"{op_type} is unsupported on {platform}; no implicit fallback")
        platform_ops = self._priority_map.get(platform, {})
        cpu_reference = _CUDA_OP_CPU_REFERENCES.get(op_type)
        if cpu_reference is not None:
            requested = torch.device(device).type if device is not None else platform
            if platform == "cpu" and requested == "cpu":
                # The CPU gold is callable directly without exporting it to NPU's inherited map.
                candidates = [cpu_reference]
            elif platform == "cuda":
                candidates = platform_ops.get(op_type, [])
            else:
                raise RuntimeError(
                    f"{op_type} requires NVIDIA CUDA or a CPU reference: "
                    f"{requested} ({platform})"
                )
        else:
            candidates = platform_ops.get(op_type, [OpBackend.PYTORCH_NATIVE])
        trace_selection = cpu_reference is not None or op_type == "joint_attn_softmax"
        rejected: list[str] = []

        for backend in candidates:
            op_instance = self._get_or_create_backend(backend)
            if op_instance is not None:
                if trace_selection:
                    # The backend is cached; keep this dispatch trace local to
                    # the selection without changing its class-level metadata.
                    selected = copy(op_instance)
                    selected.provenance = {
                        **op_instance.provenance,
                        "actual_backend": op_instance.backend_id,
                        "backend_enum": backend.name,
                        "platform": platform,
                        "fallback": bool(rejected),
                        "prior_rejections": list(rejected),
                    }
                    return selected
                return op_instance
            if trace_selection:
                rejected.append(f"{backend.name}: backend could not be loaded or instantiated")

        raise RuntimeError(f"No functional backend found for {op_type} on {platform}")

    def get_adaln_modulation_op(
        self,
        device: torch.device | str | None = None,
        *,
        hidden: int,
        modulate_index: torch.Tensor | None = None,
        strict: bool = False,
        indexed_qualification: IndexedAdaLNQualification | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Resolve AdaLN; indexed strict requires an explicit AdaLN-local scope."""

        from rl_engine.runtime.adaln import (
            INDEXED_PROFILE,
            SELECT01_PROFILE,
            SHARED_PROFILE,
            AdaLNDispatch,
            adaln_backend,
        )

        if hidden <= 0:
            raise ValueError("hidden must be positive")
        if modulate_index is not None:
            if modulate_index.ndim != 2 or min(modulate_index.shape) == 0:
                raise ValueError("modulate_index must have nonempty shape [B, S] or [1, S]")
            if modulate_index.dtype not in (
                torch.bool,
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise TypeError("modulate_index must have boolean or integer dtype")
        profile = SELECT01_PROFILE if modulate_index is not None else SHARED_PROFILE
        platform = self._platform_for_device(device)
        resolved_device = device if device is not None else device_ctx.device
        if modulate_index is not None:
            backend = OpBackend.PYTORCH_ADALN_MODULATION
            # Resolution is provisional; execution checks actual geometry, device and eps.
            if platform == "cuda" and hidden <= 4096:
                for candidate in (
                    OpBackend.CUDA_ADALN_MODULATION,
                    OpBackend.TRITON_ADALN_MODULATION,
                ):
                    implementation = self._get_or_create_backend(candidate)
                    if implementation is not None and getattr(
                        implementation, "indexed_available", False
                    ):
                        backend = candidate
                        break
            op = self._get_or_create_backend(backend)
            if op is None:
                raise RuntimeError("PyTorch select01 AdaLN fallback is unavailable")
            accelerated = backend is not OpBackend.PYTORCH_ADALN_MODULATION
            actual = adaln_backend(op)
            if strict:
                if not accelerated or indexed_qualification is None:
                    raise RuntimeError(
                        "strict AdaLN rejects unqualified indexed/select01 execution"
                    )
                indexed_qualification.check(actual, resolved_device)
            trace = {
                "selected_backend": backend.name,
                "fallback": not accelerated,
                "fallback_reason": None if accelerated else "modulate_index_requires_select01",
                "rejected_backends": [],
                "reduction_order": (
                    "pairwise_lower_upper_H; ascending_selected_token_S_per_bank"
                    if accelerated
                    else "pairwise_lower_upper_H; framework_select01_backward"
                ),
                "accumulator_dtype": "fp32",
                "split_k": False,
                "stream_k": False,
                "tf32": False,
                "kernel_fingerprint": (
                    f"adaln_indexed_{actual}_v1"
                    if accelerated
                    else "adaln_modulation_select01_native_v1"
                ),
                "requested_backend": actual,
                "arithmetic_profile": INDEXED_PROFILE if accelerated else profile,
            }
            return (
                AdaLNDispatch(
                    op,
                    trace,
                    hidden=hidden,
                    strict=strict,
                    indexed_qualification=indexed_qualification,
                    device=resolved_device,
                ),
                trace,
            )
        candidates = self._priority_map[platform]["adaln_modulation"]
        rejected: list[str] = []
        for backend in candidates:
            if backend is OpBackend.CUDA_ADALN_MODULATION and hidden > 4096:
                rejected.append("CUDA_ADALN_MODULATION: H > 4096")
                continue
            op = self._get_or_create_backend(backend)
            if op is None:
                rejected.append(backend.name)
                continue
            actual = adaln_backend(op)
            if strict and (actual is None or (actual == "pytorch" and platform != "cpu")):
                rejected.append(f"{backend.name}: no declared strict replay profile")
                continue
            trace = {
                "selected_backend": backend.name,
                "fallback": bool(rejected),
                "rejected_backends": rejected,
                "reduction_order": "pairwise_lower_upper_H; ascending_logical_token_S",
                "accumulator_dtype": "fp32",
                "split_k": False,
                "stream_k": False,
                "tf32": False,
                "kernel_fingerprint": f"adaln_modulation_v1:{backend.name}",
                "arithmetic_profile": profile,
                "requested_backend": candidates[0].name.split("_")[0].lower(),
                "fallback_reason": "; ".join(rejected) if rejected else None,
            }
            return (
                AdaLNDispatch(
                    op,
                    trace,
                    hidden=hidden,
                    strict=strict,
                    indexed_qualification=indexed_qualification,
                    device=resolved_device,
                ),
                trace,
            )
        raise RuntimeError(f"No functional adaln_modulation backend on {platform}: {rejected}")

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
