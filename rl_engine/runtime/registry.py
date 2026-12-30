# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
import math
import os
from collections import deque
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
from rl_engine.ops.sampling.policy import (
    TIE_BREAKING_RULE,
    TRANSFORM_RULES,
    SamplingBackendCapability,
    SamplingDispatchResult,
)
from rl_engine.platforms.device import device_ctx
from rl_engine.runtime.policy import strict_contract_enabled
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
    CHUNKED_GRPO = "rl_engine.ops.loss.chunked_grpo.ChunkedGRPO"
    ASCEND_CHUNKED_GRPO = "rl_engine.backends.ascend.loss.chunked_grpo.AscendChunkedGRPO"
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
    TRAINING_PACK = "rl_engine.ops.packing.training.TrainingPack"
    ASCEND_TRAINING_PACK = "rl_engine.backends.ascend.packing.training.AscendTrainingPack"
    PYTORCH_PACK = "rl_engine.kernels.ops.pytorch.packing.pack.NativePackOp"
    # Batch-invariant deterministic GEMM (WS1 #146)
    CUDA_DET_GEMM = "rl_engine.kernels.ops.cuda.matmul.det_gemm.DetGemmOp"
    MUSA_DET_GEMM = "rl_engine.backends.musa.gemm.det_gemm.MusaDetGemmOp"
    TRITON_DET_GEMM = "rl_engine.kernels.ops.triton.matmul.det_gemm.TritonDetGemmOp"
    ASCEND_DET_GEMM = "rl_engine.kernels.ops.ascend.matmul.det_gemm.DetGemmAscendOp"
    ASCEND_DET_GEMM_FP32_ACCUM = "rl_engine.backends.ascend.gemm.det_gemm.DetGemmAscendFP32AccumOp"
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
    CUDA_SILU = "rl_engine.kernels.ops.cuda.activation.swiglu.SiLUCudaOp"
    CUDA_SWIGLU = "rl_engine.kernels.ops.cuda.activation.swiglu.SwiGLUCudaOp"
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
    CUDA_SM90_LM_HEAD = "rl_engine.kernels.ops.cuda.linear.lm_head.SM90LMHeadOp"
    CUDA_SM90_EMBEDDING = "rl_engine.kernels.ops.cuda.linear.embedding.SM90EmbeddingOp"
    # Deterministic sampling backends (Issue #563 Task 49)
    ASCEND_DETERMINISTIC_SAMPLING = (
        "rl_engine.backends.ascend.sampling.deterministic_sampling.DeterministicSamplingAscendOp"
    )
    PYTORCH_SAMPLING = (
        "rl_engine.backends.cpu.sampling.deterministic_sampling.PyTorchDeterministicSamplingOp"
    )


# The topology of the batch-invariant linear and the mHC descriptors: they are tested
# on one GPU without tensor parallelism only.
_SINGLE_GPU_TP1 = {
    "rollout": {"world_size": (1,), "tensor_parallel_size": (1,)},
    "training": {"world_size": (1,), "tensor_parallel_size": (1,)},
}


_ASCEND_TRAINING_CHIP_FAMILIES = ("ascend_910b", "ascend_910c", "ascend_c310")
_ASCEND_TASK30_VALIDATION_STATUS = "verified_910b2c_single_npu"
_ASCEND_ALL_PHASES = ("train", "prefill", "decode", "verify")
_ASCEND_FWD_BWD = ("forward", "forward_backward")
_ASCEND_SINGLE_CARD_TOPOLOGIES = {
    "rollout": {
        "world_size": (1,),
        "tensor_parallel_size": (1,),
        "context_parallel_size": (1,),
    },
    "training": {
        "world_size": (1,),
        "sharding": ("unsharded",),
    },
}


def _ascend_platform_caps(*required_capabilities: str) -> dict[str, Any]:
    return {
        "required_capabilities": tuple(required_capabilities),
        "allowed_device_kinds": ("npu",),
        "allowed_chip_families": _ASCEND_TRAINING_CHIP_FAMILIES,
    }


def _ascend_npu_descriptors(
    logp_shapes: tuple[tuple[int, ...], ...],
    logp_workspace: int,
) -> tuple[OperatorBackendDescriptor, ...]:
    """Build Ascend NPU semantic descriptors with 1-to-1 verified capability & workload domains."""
    del logp_shapes, logp_workspace
    fp32 = torch.float32.itemsize
    # CANN/torch_npu workspace allocator floor (16 MiB) + conservative per-domain VJP scratch.
    cann_floor = 24 * 1024 * 1024
    npu_logp_shapes = ((1, 2, 17), (2, 16, 257))
    npu_logp_ws = max(cann_floor, 4 * fp32 * max(map(math.prod, npu_logp_shapes)))
    gemm_shapes = ((16, 256), (64, 2048))
    gemm_ws = max(cann_floor, 8 * fp32 * max(map(math.prod, gemm_shapes)))
    sampling_shapes = ((4, 256), (8, 4096))
    sampling_ws = max(cann_floor, 8 * fp32 * max(map(math.prod, sampling_shapes)))
    hidden_shapes = ((4, 1024), (16, 2048))
    vocab_slab_ws = max(cann_floor, 4 * fp32 * 16 * 151936)
    grpo_shapes = ((1, 16, 128), (2, 32, 1024))
    grpo_ws = max(cann_floor, 6 * fp32 * max(map(math.prod, grpo_shapes)))
    embed_shapes = ((1, 16, 128), (2, 64, 2048))
    embed_ws = max(cann_floor, 4 * fp32 * max(map(math.prod, embed_shapes)))
    rmsnorm_shapes = ((16, 1024), (64, 2048))
    rmsnorm_ws = max(cann_floor, 4 * fp32 * max(map(math.prod, rmsnorm_shapes)))
    rope_shapes = ((1, 4, 16, 128), (2, 8, 64, 128))
    rope_ws = max(cann_floor, 4 * fp32 * max(map(math.prod, rope_shapes)))
    act_shapes = ((16, 2048), (64, 4096))
    act_ws = max(cann_floor, 4 * fp32 * max(map(math.prod, act_shapes)))
    attn_shapes = ((1, 4, 16, 128), (2, 8, 64, 128))
    attn_ws = max(cann_floor, 8 * fp32 * max(map(math.prod, attn_shapes)))
    all_dtypes = frozenset({"float32", "bfloat16", "float16"})
    bf16_fp32 = frozenset({"bfloat16", "float32"})
    both_targets = frozenset({"rollout", "training"})
    tp_1248 = {t: {"tensor_parallel_size": (1, 2, 4, 8)} for t in ("rollout", "training")}

    def _ascend(
        semantic_op: str,
        backend_id: str,
        factory: str,
        fingerprint: str,
        *,
        algorithm: str,
        contract_id: str,
        shapes: tuple[tuple[int, ...], ...],
        workspace_bytes: int,
        dtypes: frozenset[str] = all_dtypes,
        targets: frozenset[str] = both_targets,
        topologies: dict[str, Any] | None = None,
        phases: tuple[str, ...] = _ASCEND_ALL_PHASES,
        directions: tuple[str, ...] = _ASCEND_FWD_BWD,
        implementation_kind: str = "ascend_c",
        execution_audit: str = "fail_closed_native",
        required_caps: tuple[str, ...] = ("native_npu_ops",),
        supports_backward: bool = True,
        uniform_float_dtype: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> OperatorBackendDescriptor:
        props: dict[str, Any] = {
            "algorithm": algorithm,
            "implementation_kind": implementation_kind,
            "execution_audit": execution_audit,
            "numerical_contract_id": contract_id,
            "validated_workloads": {
                "npu": {
                    "phases": phases,
                    "directions": directions,
                    "layouts": ("contiguous",),
                    "shapes": shapes,
                }
            },
            "workspace_bytes": workspace_bytes,
            "platform_capabilities": _ascend_platform_caps(*required_caps),
            "validation_status": _ASCEND_TASK30_VALIDATION_STATUS,
            "supports_backward": supports_backward,
            "batch_invariant": True,
            "deterministic": True,
            "strict_observable": True,
            **(
                {"uniform_floating_input_dtype": True}
                if uniform_float_dtype
                else {}
            ),
            **(extra or {}),
        }
        return OperatorBackendDescriptor(
            semantic_op=semantic_op,
            backend_id=backend_id,
            supported_targets=targets,
            supported_devices=frozenset({"npu"}),
            supported_dtypes=dtypes,
            supported_topologies=topologies or {"*": "*"},
            determinism_or_alignment_properties=props,
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=factory,
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint=fingerprint,
        )

    return (
        _ascend(
            "selected_logprob", "rlkernel.ascend.fused_logp.v1",
            "rl_engine.backends.ascend.logprob.logp.FusedLogpAscendOp", "FusedLogpAscendOp-v1",
            algorithm="ascend_c_two_pass_fp32_tile_logp",
            contract_id="contract.selected_logprob.strict.v1",
            shapes=npu_logp_shapes, workspace_bytes=npu_logp_ws,
            topologies=_ASCEND_SINGLE_CARD_TOPOLOGIES,
            execution_audit="per_call_telemetry",
            extra={
                "expected_kernels": ("fused_logp_ascend", "fused_logp_ascend_with_lse"),
                "output_contract": "reduce_last_dim",
                "output_dtypes": ("float32", "bfloat16", "float16"),
            },
        ),
        _ascend(
            "selected_logprob", "rlkernel.ascend.batch_invariant_logp.v1",
            "rl_engine.backends.ascend.logprob.batch_invariant_logp.BatchInvariantLogpAscendOp",
            "BatchInvariantLogpAscendOp-v1",
            algorithm="ascend_c_fixed_tile_logp_with_lse",
            contract_id="contract.selected_logprob.strict.v1",
            shapes=npu_logp_shapes, workspace_bytes=npu_logp_ws,
            dtypes=bf16_fp32, topologies=_ASCEND_SINGLE_CARD_TOPOLOGIES,
            execution_audit="per_call_telemetry",
            extra={
                "expected_kernels": ("batch_invariant_logp_ascend",),
                "output_contract": "reduce_last_dim",
                "output_dtypes": ("float32",),
            },
        ),
        _ascend(
            "linear_logprob", "rlkernel.ascend.fused_linear_logp.v1",
            "rl_engine.backends.ascend.logprob.linear_logp.FusedLinearLogpAscendOp",
            "FusedLinearLogpAscendOp-v1",
            algorithm="ascend_c_tiled_vocab_linear_logp_fp32",
            contract_id="contract.linear_logprob.strict.v1",
            shapes=hidden_shapes, workspace_bytes=vocab_slab_ws, topologies=tp_1248,
            execution_audit="per_call_telemetry", uniform_float_dtype=True,
            extra={
                "allowed_methods": ("apply",),
                "output_contract": "reduce_last_dim",
                "output_dtypes": ("float32",),
            },
        ),
        _ascend(
            "det_gemm", "rlkernel.ascend.det_gemm.bf16_tree.v1",
            "rl_engine.backends.ascend.gemm.det_gemm.DetGemmAscendOp",
            "DetGemmAscendOp-bf16-tree-v1",
            algorithm="ascending_32_leaf_midsplit_tree",
            contract_id="contract.det_gemm.bf16_tree.strict.v1",
            shapes=gemm_shapes, workspace_bytes=gemm_ws,
            dtypes=frozenset({"bfloat16"}), required_caps=("bf16", "native_npu_ops"),
            extra={
                "accumulation_dtype": "float32_leaf_bf16_node", "k_chunk_size": 32,
                "max_reduction_len": 33554432, "supports_bias": True,
                "supports_empty_inputs": True, "tp_half_k_bitwise": True, "split_k": False,
                "output_contract": "matmul", "output_dtypes": ("bfloat16", "float32"),
                "auxiliary_float_dtypes": ("float32",),
            },
        ),
        _ascend(
            "det_gemm", "rlkernel.ascend.det_gemm.fp32_accum.v1",
            "rl_engine.backends.ascend.gemm.det_gemm.DetGemmAscendFP32AccumOp",
            "DetGemmAscendFP32AccumOp-fp32-accum-v1",
            algorithm="ascending_cube_k64_fp32_or_vec_k32_fp32",
            contract_id="contract.det_gemm.fp32_accum.strict.v1",
            shapes=gemm_shapes, workspace_bytes=gemm_ws, required_caps=("fp32", "native_npu_ops"),
            extra={
                "accumulation_dtype": "float32", "k_chunk_size": 64,
                "supports_bias": True, "supports_empty_inputs": True, "split_k": False,
                "output_contract": "matmul", "output_dtypes": ("float32", "bfloat16", "float16"),
            },
        ),
        _ascend(
            "sampling", "ascend.sampling.deterministic.v1",
            "rl_engine.backends.ascend.sampling.deterministic_sampling."
            "DeterministicSamplingAscendOp",
            "DeterministicSamplingAscendOp-v1",
            algorithm="fp32_stable_sort_inverse_cdf",
            contract_id="contract.sampling.fp32_stable_sort.strict.v1",
            shapes=sampling_shapes, workspace_bytes=sampling_ws,
            phases=("prefill", "decode", "verify"), directions=("forward",),
            implementation_kind="reference", required_caps=("fp32",), supports_backward=False,
            extra={
                "tie_breaking_rule": TIE_BREAKING_RULE, "transform_rules": TRANSFORM_RULES,
                "allowed_methods": (
                    "__call__", "sample_with_logprobs", "apply_policy", "sample",
                ),
                "output_contract": "structured_sampling",
            },
        ),
        OperatorBackendDescriptor(
            semantic_op="sampling",
            backend_id="pytorch.sampling.deterministic.v1",
            supported_targets=both_targets,
            supported_devices=frozenset({"cpu", "cuda", "rocm", "musa", "npu"}),
            supported_dtypes=all_dtypes,
            supported_topologies={"*": "*"},
            determinism_or_alignment_properties={
                "algorithm": "fp32_stable_sort_inverse_cdf",
                "implementation_kind": "reference",
                "execution_audit": "fail_closed_native",
                "numerical_contract_id": "contract.sampling.fp32_stable_sort.strict.v1",
                "validated_workloads": {
                    dev: {
                        "phases": ("prefill", "decode", "verify"), "directions": ("forward",),
                        "layouts": ("contiguous",), "shapes": sampling_shapes,
                    }
                    for dev in ("cpu", "cuda", "rocm", "musa", "npu")
                },
                "workspace_bytes": sampling_ws,
                "tie_breaking_rule": TIE_BREAKING_RULE,
                "transform_rules": TRANSFORM_RULES,
                "supports_backward": False,
                "batch_invariant": True,
                "deterministic": True,
                "strict_observable": True,
            },
            lifecycle=OperatorLifecycle.ENGINE_CONSTRUCTION,
            implementation_class_or_factory=(
                "rl_engine.backends.cpu.sampling.deterministic_sampling."
                "PyTorchDeterministicSamplingOp"
            ),
            fallback_policy=OperatorFallbackPolicy.ERROR,
            version_or_build_fingerprint="PyTorchDeterministicSamplingOp-v1",
        ),
        _ascend(
            "chunked_grpo", "rlkernel.ascend.chunked_grpo.v1",
            "rl_engine.backends.ascend.loss.chunked_grpo.AscendChunkedGRPO", "AscendChunkedGRPO-v1",
            algorithm="ascend_chunked_grpo_fp32_stats",
            contract_id="contract.chunked_grpo.strict.v1",
            shapes=grpo_shapes, workspace_bytes=grpo_ws,
            dtypes=bf16_fp32, targets=frozenset({"training"}),
            phases=("train",), implementation_kind="hybrid_torch_npu_and_ascend_c",
            required_caps=("fp32",),
            extra={
                "output_contract": "structured_loss",
                "auxiliary_float_dtypes": ("float32",),
            },
        ),
        _ascend(
            "embedding", "rlkernel.ascend.embedding.v1",
            "rl_engine.backends.ascend.embedding.embedding.AscendEmbeddingOp",
            "AscendEmbeddingOp-v1",
            algorithm="ascend_c_row_gather_sorted_segment_dweight",
            contract_id="contract.embedding.strict.v1",
            shapes=embed_shapes, workspace_bytes=embed_ws,
            extra={"output_contract": "embedding"},
        ),
        _ascend(
            "lm_head", "rlkernel.ascend.lm_head.v1",
            "rl_engine.backends.ascend.embedding.lm_head.AscendLMHeadOp", "AscendLMHeadOp-v1",
            algorithm="ascend_c_fixed_tile_fp32_lm_head",
            contract_id="contract.lm_head.strict.v1",
            shapes=hidden_shapes, workspace_bytes=vocab_slab_ws,
            topologies=_ASCEND_SINGLE_CARD_TOPOLOGIES, uniform_float_dtype=True,
            extra={
                "output_contract": "linear",
                "output_dtypes": ("float32", "bfloat16", "float16"),
            },
        ),
        _ascend(
            "rmsnorm", "rlkernel.ascend.rmsnorm.v1",
            "rl_engine.backends.ascend.norm.rmsnorm.RMSNormAscendOp", "RMSNormAscendOp-v1",
            algorithm="ascend_c_fixed_pair_tree_fp32_rmsnorm",
            contract_id="contract.rmsnorm.strict.v1",
            shapes=rmsnorm_shapes, workspace_bytes=rmsnorm_ws,
            execution_audit="per_call_telemetry", uniform_float_dtype=True,
            extra={"expected_kernels": ("rmsnorm_ascend",)},
        ),
        _ascend(
            "rope", "rlkernel.ascend.rope.v1",
            "rl_engine.backends.ascend.rope.rope.RoPEAscendOp", "RoPEAscendOp-v1",
            algorithm="ascend_c_canonical_fp32_cos_sin_rope",
            contract_id="contract.rope.strict.v1",
            shapes=rope_shapes, workspace_bytes=rope_ws,
        ),
        _ascend(
            "swiglu", "rlkernel.ascend.swiglu.v1",
            "rl_engine.backends.ascend.activation.swiglu.SwiGLUAscendOp", "SwiGLUAscendOp-v1",
            algorithm="ascend_c_fp32_elementwise_swiglu",
            contract_id="contract.swiglu.strict.v1",
            shapes=act_shapes, workspace_bytes=act_ws, uniform_float_dtype=True,
        ),
        _ascend(
            "silu", "rlkernel.ascend.silu.v1",
            "rl_engine.backends.ascend.activation.silu.SiLUAscendOp", "SiLUAscendOp-v1",
            algorithm="ascend_c_fp32_elementwise_silu",
            contract_id="contract.silu.strict.v1",
            shapes=act_shapes, workspace_bytes=act_ws,
        ),
        _ascend(
            "attention", "rlkernel.ascend.deterministic_attention.v1",
            "rl_engine.backends.ascend.attention.deterministic_attn.DeterministicAttentionAscendOp",
            "DeterministicAttentionAscendOp-v1",
            algorithm="ascend_c_standard_softmax_64key_tile_no_splitkv",
            contract_id="contract.attention.deterministic.strict.v1",
            shapes=attn_shapes, workspace_bytes=attn_ws,
            dtypes=frozenset({"bfloat16", "float16"}), uniform_float_dtype=True,
            extra={"supported_head_dims": (128, 256), "split_kv": False},
        ),
    )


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
        *_ascend_npu_descriptors(logp_shapes, logp_workspace),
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

    SAMPLING_DISPATCH_HISTORY_MAXLEN: int = 1024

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
                # Default dispatch logic for new operators
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rope": [
                    OpBackend.CUDA_ROPE_SM90,
                    OpBackend.TRITON_ROPE,
                    OpBackend.PYTORCH_NATIVE_ROPE,
                ],
                "sampling": [OpBackend.PYTORCH_SAMPLING],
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
                "linear_logp": [
                    OpBackend.TRITON_LINEAR_LOGP,
                    OpBackend.PYTORCH_LINEAR_LOGP,
                ],
                "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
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
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                "final_logit_softcap": [
                    OpBackend.TRITON_FINAL_LOGIT_SOFTCAP,
                    OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP,
                ],
                "sampling": [OpBackend.PYTORCH_SAMPLING],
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
                "linear_logp": [
                    OpBackend.TRITON_LINEAR_LOGP,
                    OpBackend.PYTORCH_LINEAR_LOGP,
                ],
                "ratio_kl": [OpBackend.TRITON_RATIO_KL, OpBackend.PYTORCH_RATIO_KL],
                "pack": [OpBackend.PYTORCH_PACK],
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
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                "final_logit_softcap": [OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP],
                "sampling": [OpBackend.PYTORCH_SAMPLING],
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
                "linear_logp": [OpBackend.PYTORCH_LINEAR_LOGP],
                "ratio_kl": [OpBackend.PYTORCH_RATIO_KL],
                "training_pack": [OpBackend.TRAINING_PACK],
                "pack": [OpBackend.PYTORCH_PACK],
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
                "silu": [OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.PYTORCH_NATIVE_SWIGLU],
                "final_logit_softcap": [OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP],
                "sampling": [OpBackend.PYTORCH_SAMPLING],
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
        self._priority_map["cpu"]["chunked_grpo"] = [OpBackend.CHUNKED_GRPO]
        # Preserve the former CPU fallback behavior for every operator on NPU,
        # then override only the operators with an Ascend-specific backend.
        self._priority_map["npu"] = {
            op_type: candidates.copy() for op_type, candidates in self._priority_map["cpu"].items()
        }
        self._priority_map["npu"]["chunked_grpo"] = [OpBackend.ASCEND_CHUNKED_GRPO]
        self._priority_map["npu"]["batch_invariant_logp"] = [
            OpBackend.ASCEND_BATCH_INVARIANT_LOGP,
            OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
        ]
        self._priority_map["npu"]["training_pack"] = [OpBackend.ASCEND_TRAINING_PACK]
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
        self._priority_map["npu"]["det_gemm_fp32_accum"] = [
            OpBackend.ASCEND_DET_GEMM_FP32_ACCUM,
        ]
        self._priority_map["npu"]["sampling"] = [
            OpBackend.ASCEND_DETERMINISTIC_SAMPLING,
            OpBackend.PYTORCH_SAMPLING,
        ]
        # No mHC backend on NPU.
        for op_type in ("mhc_pre", "mhc_post", "mhc_head"):
            self._priority_map["npu"][op_type] = []
        # No batch-invariant linear backend on NPU either.
        self._priority_map["npu"]["batch_invariant_linear"] = []
        logger.info(f"KernelRegistry initialized for {device_ctx.device_type}")
        self._adjust_priority_for_hardware()
        self._adjust_priority_from_env()

        # Sampling dispatch candidates, capabilities, and provenance history (#563 Task 49).
        self._sampling_candidates: Dict[str, list[OpBackend]] = {
            platform: list(ops.get("sampling", []))
            for platform, ops in self._priority_map.items()
        }
        base_sampling_caps = {
            OpBackend.ASCEND_DETERMINISTIC_SAMPLING: SamplingBackendCapability(
                backend_id="ascend.sampling.deterministic.v1",
                platforms=frozenset({"npu"}),
                implementation_kind="reference",
            ),
            OpBackend.PYTORCH_SAMPLING: SamplingBackendCapability(
                backend_id="pytorch.sampling.deterministic.v1",
                platforms=frozenset({"cpu", "cuda", "rocm", "musa", "npu"}),
                implementation_kind="reference",
            ),
        }
        self._sampling_capabilities: Dict[str, Dict[OpBackend, SamplingBackendCapability]] = {
            platform: {b: base_sampling_caps[b] for b in cands if b in base_sampling_caps}
            for platform, cands in self._sampling_candidates.items()
        }
        self._sampling_dispatch_history: deque[dict[str, Any]] = deque(
            maxlen=self.SAMPLING_DISPATCH_HISTORY_MAXLEN
        )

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
        except Exception as exc:
            logger.warning(f"Failed to probe device capability: {exc}")

    def get_op(self, op_type: str, device: torch.device | str | None = None) -> Any:
        """Select the best legacy operator for the requested device."""

        platform = self._platform_for_device(device)
        candidates = self._priority_map.get(platform, {}).get(op_type, [OpBackend.PYTORCH_NATIVE])

        for backend in candidates:
            op_instance = self._get_or_create_backend(backend)
            if op_instance is not None:
                return op_instance

        raise RuntimeError(f"No functional backend found for {op_type} on {platform}")

    def _platform_for_device(self, device: torch.device | str | None) -> str:
        if device is None:
            return self._platform()
        if isinstance(device, str):
            prefix = device.strip().lower().split(":", 1)[0]
            if prefix == "npu":
                return "npu"
            if prefix == "rocm":
                return "rocm"
            if prefix == "musa":
                return "musa"
        resolved = torch.device(device)
        if resolved.type == "cuda":
            return "rocm" if torch.version.hip is not None else "cuda"
        if resolved.type == "musa":
            return "musa"
        if resolved.type in self._priority_map:
            return resolved.type
        return "cpu"

    def register_sampling_backend(
        self,
        backend: OpBackend,
        capability: SamplingBackendCapability,
        *,
        platform: Optional[str] = None,
        prepend: bool = False,
    ) -> None:
        """Register (or replace) a sampling backend candidate and its capability."""
        if not isinstance(backend, OpBackend):
            raise TypeError("backend must be an OpBackend")
        if not isinstance(capability, SamplingBackendCapability):
            raise TypeError("capability must be a SamplingBackendCapability")
        resolved_platform = platform.strip().lower() if platform is not None else self._platform()
        if resolved_platform not in self._priority_map:
            raise ValueError(
                f"unsupported platform {resolved_platform!r}; expected one of "
                f"{sorted(self._priority_map)}"
            )
        candidates = self._sampling_candidates.setdefault(resolved_platform, [])
        self._sampling_capabilities.setdefault(resolved_platform, {})[backend] = capability
        if backend not in candidates:
            if prepend:
                candidates.insert(0, backend)
            else:
                candidates.append(backend)

    def get_sampling_op(
        self,
        *,
        device: torch.device | str | None = None,
        platform: Optional[str] = None,
        requested_backend: str = "auto",
        deterministic: bool = True,
        strict: Optional[bool] = None,
    ) -> SamplingDispatchResult:
        """Resolve a sampling backend with traceable provenance and strict-mode fail-closed."""
        if not isinstance(requested_backend, str) or not requested_backend.strip():
            raise ValueError("requested_backend must be a non-empty string")
        if not isinstance(deterministic, bool):
            raise TypeError(
                f"deterministic must be a bool, got {type(deterministic).__name__}"
            )
        if strict is not None and not isinstance(strict, bool):
            raise TypeError(f"strict must be a bool or None, got {type(strict).__name__}")

        requested_backend = requested_backend.strip()
        if platform is not None:
            if not isinstance(platform, str) or not platform.strip():
                raise ValueError("platform must be a non-empty string")
            resolved_platform = platform.strip().lower()
            if resolved_platform not in self._priority_map:
                raise ValueError(f"unsupported platform {resolved_platform!r}")
            if device is not None and self._platform_for_device(device) != resolved_platform:
                raise ValueError(
                    f"device platform conflicts with explicit platform {resolved_platform!r}"
                )
        else:
            resolved_platform = self._platform_for_device(device)

        effective_strict = strict_contract_enabled() if strict is None else strict
        candidates = self._sampling_candidates.get(resolved_platform, [])
        platform_caps = self._sampling_capabilities.get(resolved_platform, {})
        rejected: list[str] = []
        capability_rejections = 0

        for backend in candidates:
            capability = platform_caps.get(backend)
            if capability is None:
                rejected.append(f"{backend.name}: no SamplingBackendCapability declared")
                capability_rejections += 1
                continue
            policy_mismatch = self._sampling_policy_mismatch(requested_backend, capability)
            if policy_mismatch is not None:
                rejected.append(f"{backend.name}: {policy_mismatch}")
                continue
            incompat = []
            if resolved_platform not in capability.platforms:
                incompat.append(f"platform={resolved_platform} is unsupported")
            if deterministic and not capability.deterministic:
                incompat.append("deterministic=True is unsupported")
            if incompat:
                rejected.append(f"{backend.name}: " + "; ".join(incompat))
                capability_rejections += 1
                continue
            if capability_rejections > 0 and effective_strict:
                raise RuntimeError(
                    f"Strict sampling dispatch forbids silent fallback on {resolved_platform}: "
                    + " | ".join(rejected)
                )
            op = self._get_or_create_backend(backend)
            if op is None:
                rejected.append(f"{backend.name}: backend could not be loaded or instantiated")
                capability_rejections += 1
                if effective_strict:
                    raise RuntimeError(
                        f"Strict sampling dispatch failed closed on {resolved_platform}: "
                        + " | ".join(rejected)
                    )
                continue

            provenance = {
                "requested_backend": requested_backend,
                "actual_backend": capability.backend_id,
                "backend_enum": backend.name,
                "platform": resolved_platform,
                "strict": effective_strict,
                "fallback": capability_rejections > 0,
                "prior_rejections": list(rejected),
                "deterministic": capability.deterministic,
                "tie_breaking_rule": capability.tie_breaking_rule,
                "transform_rules": list(capability.transform_rules),
                "capability": capability.to_dict(),
            }
            self._sampling_dispatch_history.append(dict(provenance))
            return SamplingDispatchResult(op=op, capability=capability, provenance=provenance)

        details = " | ".join(rejected) if rejected else "no candidates registered"
        raise RuntimeError(
            f"No sampling backend supports {resolved_platform} "
            f"(requested_backend={requested_backend!r}, deterministic={deterministic}, "
            f"strict={effective_strict}). Rejections: {details}"
        )

    @staticmethod
    def _sampling_policy_mismatch(
        requested_backend: str,
        capability: SamplingBackendCapability,
    ) -> Optional[str]:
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

    @property
    def sampling_dispatch_history(self) -> tuple[dict[str, Any], ...]:
        """Return recorded sampling dispatch provenance entries."""
        return tuple(dict(entry) for entry in self._sampling_dispatch_history)

    def last_sampling_provenance(
        self,
        platform: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Return the most recent recorded sampling dispatch provenance."""
        normalized = platform.strip().lower() if platform is not None else None
        for entry in reversed(self._sampling_dispatch_history):
            if normalized is None or entry.get("platform") == normalized:
                return dict(entry)
        return None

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
