# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
import os
from contextlib import nullcontext
from dataclasses import dataclass, field
from enum import Enum, EnumMeta
from typing import Any, Callable, Dict, List, Optional, Set, Type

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
from rl_engine.platforms import cuda_arch as _cuda_arch
from rl_engine.platforms.cuda_arch import ArchRequirement, CudaArch, requires_arch
from rl_engine.platforms.device import device_ctx
from rl_engine.runtime.policy import fail_on_fallback_enabled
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
    # Batch-invariant deterministic GEMM (WS1 #146)
    CUDA_DET_GEMM = "rl_engine.kernels.ops.cuda.matmul.det_gemm.DetGemmOp"
    MUSA_DET_GEMM = "rl_engine.backends.musa.gemm.det_gemm.MusaDetGemmOp"
    TRITON_DET_GEMM = "rl_engine.kernels.ops.triton.matmul.det_gemm.TritonDetGemmOp"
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
    PYTORCH_NATIVE_RMS_NORM = "rl_engine.kernels.ops.pytorch.norm.rms_norm.NativeRMSNormOp"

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


# Architecture rules for CUDA backends (applied on NVIDIA CUDA only, see
# ``KernelRegistry._adjust_priority_for_hardware``). A backend listed here is
# kept in a cuda priority list only when its requirement holds for the device;
# every backend without a rule (Triton, PyTorch) is always kept, so each list
# keeps its portable tail. ``binary_modules`` additionally requires that the
# compiled module contains SASS/PTX for the device (``rl_engine._C`` is built
# for exactly one arch, the build host's; build_tools/extensions.py:304-307).
# Evidence for each rule: docs/architecture/sm120-sm103-portability.md.
_EXT = ("rl_engine._C",)
CUDA_BACKEND_ARCH_RULES: Dict[OpBackend, ArchRequirement] = {
    # SM90 kernels, built only with KERNEL_ALIGN_FORCE_SM90=1
    # (build_tools/extensions.py:386-404). Their Python wrappers check for SM90
    # at call time, except FusedLogpSM90Op: this table keeps it to Hopper too.
    OpBackend.CUDA_FUSED_LOGP_SM90: requires_arch(
        families=("hopper",), binary_modules=_EXT, reason="SM90 TMA logp, Hopper only"
    ),
    OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90: requires_arch(
        families=("hopper",), binary_modules=_EXT, reason="SM90 TMA linear-logp, Hopper only"
    ),
    OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90: requires_arch(
        families=("hopper",), binary_modules=_EXT, reason="wrapper rejects cc != 9"
    ),
    OpBackend.CUDA_ROPE_SM90: requires_arch(
        families=("hopper",), binary_modules=_EXT, reason="RoPESM90Op raises on non-SM90"
    ),
    OpBackend.CUDA_SM90_EMBEDDING: requires_arch(
        families=("hopper",), binary_modules=_EXT, reason="SM90 embedding, Hopper only"
    ),
    OpBackend.CUDA_SM90_LM_HEAD: requires_arch(
        families=("hopper",), binary_modules=_EXT, reason="SM90 LM head, Hopper only"
    ),
    # mma.sync + non-multicast TMA, 24.6 KB smem: needs sm_90+, nothing
    # Hopper-exclusive. Without KERNEL_ALIGN_DET_GEMM_SM90=1 the op fails
    # closed at construction off Hopper and the Triton tail is used.
    OpBackend.CUDA_DET_GEMM: requires_arch(
        min_cc=90, binary_modules=_EXT, reason="TMA det_gemm needs sm_90+"
    ),
    # FlashAttention-2 needs Ampere+; its binary must carry code for the device.
    OpBackend.FLASH_ATTN: requires_arch(
        min_cc=80, binary_modules=("flash_attn_2_cuda",), reason="FlashAttention-2"
    ),
    # Arch-portable CUDA C++ (static smem <= 48 KB, no TMA/wgmma/tcgen05):
    # usable wherever the single-arch ``_C`` build carries code for the device.
    OpBackend.CUDA_FUSED_LOGP_GENERIC: requires_arch(binary_modules=_EXT),
    OpBackend.CUDA_DETERMINISTIC_LOGP: requires_arch(binary_modules=_EXT),
    OpBackend.CUDA_DETERMINISTIC_ATTENTION: requires_arch(binary_modules=_EXT),
    OpBackend.CUDA_SILU: requires_arch(binary_modules=_EXT),
    OpBackend.CUDA_SWIGLU: requires_arch(binary_modules=_EXT),
}


def build_cuda_priority(
    base: Dict[str, list],
    arch: CudaArch,
    extension: Any = None,
    *,
    sm90_logp_enabled: bool = False,
    binary_probe: Optional[Callable[[str, CudaArch], Optional[bool]]] = None,
) -> tuple[Dict[str, list], List[Dict[str, str]]]:
    """Return the cuda priority lists for ``arch`` and the entries filtered out.

    Pure function (``base`` is not mutated). ``extension`` is the loaded
    ``rl_engine._C`` (or ``None``): arch-specific backends are inserted at the
    front only when ``_C`` exports their entry point and their rule allows
    ``arch``; then every list is filtered through ``CUDA_BACKEND_ARCH_RULES``.

    Each filtered entry names the ``next_candidate`` that moved up into its place,
    so dispatch can tell whether the gate changed a selection.
    """

    priority = {op_type: list(candidates) for op_type, candidates in base.items()}

    def has(symbol: str) -> bool:
        return extension is not None and hasattr(extension, symbol)

    def rule_allows(backend: OpBackend) -> bool:
        rule = CUDA_BACKEND_ARCH_RULES.get(backend)
        return rule is None or rule.allows(arch)

    insertions = (
        ("logp", OpBackend.CUDA_FUSED_LOGP_SM90, has("fused_logp_sm90") and sm90_logp_enabled),
        (
            "linear_logp",
            OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90,
            has("fused_linear_logp_sm90"),
        ),
        (
            "batch_invariant_logp",
            OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90,
            has("batch_invariant_logp_sm90"),
        ),
        ("embedding", OpBackend.CUDA_SM90_EMBEDDING, has("embedding_sm90_forward")),
        ("lm_head", OpBackend.CUDA_SM90_LM_HEAD, has("lm_head_sm90_forward")),
    )
    filtered: List[Dict[str, str]] = []
    for op_type, backend, compiled in insertions:
        if not compiled or op_type not in priority:
            continue
        if not rule_allows(backend):
            mismatch = CUDA_BACKEND_ARCH_RULES[backend].check(arch, binary_probe=binary_probe)
            filtered.append(
                {"op_type": op_type, "backend": backend.name, "reason": f"not inserted: {mismatch}"}
            )
        elif backend not in priority[op_type]:
            priority[op_type].insert(0, backend)

    for op_type, candidates in priority.items():
        kept: List[OpBackend] = []
        # Dropped entries still waiting for the next surviving candidate.
        pending = [item for item in filtered if item["op_type"] == op_type]
        for backend in candidates:
            rule = CUDA_BACKEND_ARCH_RULES.get(backend)
            reason = None if rule is None else rule.check(arch, binary_probe=binary_probe)
            if reason is None:
                kept.append(backend)
                for item in pending:
                    item["next_candidate"] = backend.name
                pending = []
            else:
                item = {"op_type": op_type, "backend": backend.name, "reason": reason}
                filtered.append(item)
                pending.append(item)
        priority[op_type] = kept
    return priority, filtered


@dataclass
class _CudaGate:
    """The cuda priority lists for one architecture, and what gating dropped."""

    arch: Optional[CudaArch]
    priority: Dict[str, list]
    filtered: List[Dict[str, str]] = field(default_factory=list)

    def dropped(self, op_type: str) -> Set[str]:
        return {item["backend"] for item in self.filtered if item["op_type"] == op_type}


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
        self._arch_filtered_instantiates: Dict[str, bool] = {}
        self._arch_fallback_warned: Set[tuple[str, Optional[str]]] = set()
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
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                "final_logit_softcap": [
                    OpBackend.TRITON_FINAL_LOGIT_SOFTCAP,
                    OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP,
                ],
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
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [
                    OpBackend.TRITON_EMBEDDING,
                    OpBackend.PYTORCH_NATIVE_EMBEDDING,
                ],
                "silu": [OpBackend.TRITON_SILU, OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.TRITON_SWIGLU, OpBackend.PYTORCH_NATIVE_SWIGLU],
                "final_logit_softcap": [OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP],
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
                "pack": [OpBackend.PYTORCH_PACK],
                "batch_invariant_logp": [OpBackend.PYTORCH_BATCH_INVARIANT_LOGP],
                "matmul": [OpBackend.PYTORCH_NATIVE_MATMUL],
                "rms_norm": [OpBackend.PYTORCH_NATIVE_RMS_NORM],
                "lm_head": [OpBackend.PYTORCH_NATIVE_LM_HEAD],
                "embedding": [OpBackend.PYTORCH_NATIVE_EMBEDDING],
                "silu": [OpBackend.PYTORCH_NATIVE_SILU],
                "swiglu": [OpBackend.PYTORCH_NATIVE_SWIGLU],
                "final_logit_softcap": [OpBackend.PYTORCH_NATIVE_FINAL_LOGIT_SOFTCAP],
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
        self._priority_map["npu"]["det_gemm"] = [
            OpBackend.ASCEND_DET_GEMM,
        ]
        logger.info(f"KernelRegistry initialized for {device_ctx.device_type}")
        self._arch_fallbacks: Dict[str, Dict[str, Any]] = {}
        self._cuda_base: Dict[str, list] = {
            op_type: list(candidates) for op_type, candidates in self._priority_map["cuda"].items()
        }
        self._cuda_gates: Dict[tuple[int, int], _CudaGate] = {}
        self._cuda_default_gate = _CudaGate(None, self._priority_map["cuda"])
        self._adjust_priority_for_hardware()
        self._adjust_priority_from_env()

        # WS2 dispatch owns its candidate list, seeded from the legacy
        # batch_invariant_logp priority but decoupled afterwards: neither
        # path's registrations may affect the other.
        self._logprob_candidates: Dict[str, list] = {
            platform: list(ops.get("batch_invariant_logp", []))
            for platform, ops in self._priority_map.items()
        }
        # An SM90 kernel compiled into _C stays a candidate even when the current
        # device is not Hopper: get_logprob_op drops it per selected device.
        sm90_logp = OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90
        if sm90_logp.name in self._cuda_default_gate.dropped("batch_invariant_logp"):
            self._logprob_candidates["cuda"].insert(0, sm90_logp)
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
        registered = [self._priority_map[resolved_platform].setdefault("ws2_attention", [])]
        if resolved_platform == "cuda":
            registered.append(self._cuda_base.setdefault("ws2_attention", []))
            self._cuda_gates.clear()  # rebuilt from _cuda_base on the next dispatch
        for candidates in registered:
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
        """Gate the CUDA priorities for the current device and keep the ungated lists.

        ``_priority_map["cuda"]`` holds the lists for the device that is current
        now. Dispatch resolves the architecture of the device it selects for and
        uses ``_cuda_gate_for_device``, so another CUDA architecture in the same
        process gets its own lists.
        """

        if device_ctx.device_type != "cuda" or not torch.cuda.is_available():
            return
        # Outside the try: a malformed RL_KERNEL_FORCE_CC must raise, not leave
        # the registry ungated.
        arch = _cuda_arch.current_arch()
        if arch is None:
            if torch.version.hip is None:
                logger.warning(
                    "Could not read the CUDA compute capability; CUDA backends are not gated "
                    "for this device."
                )
            return
        self._cuda_default_gate.arch = arch
        try:
            gate = self._build_cuda_gate(arch)
        except Exception as exc:
            logger.warning(f"Failed to probe device capability: {exc}")
            return
        for op_type, candidates in gate.priority.items():
            self._priority_map["cuda"][op_type][:] = candidates
        self._cuda_default_gate.filtered = gate.filtered

    def _build_cuda_gate(self, arch: CudaArch) -> _CudaGate:
        """Gate the CUDA lists on ``arch`` and the ``_C`` build.

        Inserts the arch-specific CUDA kernels compiled into ``_C`` and allowed
        on this arch, then drops every cuda candidate whose
        ``CUDA_BACKEND_ARCH_RULES`` entry rejects the device (SM90-only
        kernels on SM100/SM103/SM120, ``_C`` built for another arch, ...).
        Triton/PyTorch candidates have no rule and are always kept. When a
        dropped backend would otherwise have been selected, dispatch reports it
        (see ``_report_arch_fallback``).
        """

        from rl_engine.backends.extension import _C, _EXT_AVAILABLE

        if arch.is_simulated:
            logger.warning(
                f"{_cuda_arch.FORCE_CC_ENV}={os.getenv(_cuda_arch.FORCE_CC_ENV)!r} overrides "
                f"the detected CUDA device: CUDA backends are gated for {arch.sm}, not for "
                "the real GPU. Unset it unless you are simulating another architecture."
            )
        priority, filtered = build_cuda_priority(
            self._cuda_base,
            arch,
            _C if _EXT_AVAILABLE else None,
            sm90_logp_enabled=os.getenv("RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP") == "1",
            binary_probe=_cuda_arch.module_binary_runs_on,
        )
        if priority.get("logp") and priority["logp"][0] is OpBackend.CUDA_FUSED_LOGP_SM90:
            logger.info(
                f"Detected TMA-capable architecture ({arch.sm}); "
                "prioritizing experimental fused TMA LogP kernel."
            )
        if filtered:
            summary = ", ".join(f"{item['op_type']}:{item['backend']}" for item in filtered)
            logger.info(
                f"{arch.sm} ({arch.family}, smem opt-in {arch.max_smem_optin_bytes} B): "
                f"filtered CUDA backends not built for this arch: {summary}"
            )
            for item in filtered:
                logger.debug(
                    f"{arch.sm}: dropped {item['backend']} from '{item['op_type']}': "
                    f"{item['reason']}"
                )
        elif arch.cc >= 90 and OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90 not in priority.get(
            "linear_logp", []
        ):
            logger.debug(
                f"{arch.sm}: fused linear-logp SM90 kernel not compiled into _C; "
                "using generic linear-logp backend."
            )
        return _CudaGate(arch, priority, filtered)

    def _cuda_gate_for_device(self, device: torch.device | str | None) -> _CudaGate:
        """The CUDA lists for ``device`` (default: the current device), by architecture."""

        default = self._cuda_default_gate
        if not torch.cuda.is_available():
            return default
        arch = _cuda_arch.current_arch(device)
        if arch is None:
            if device is not None and torch.version.hip is None:
                # An ordinal that does not exist raises torch's error here, also
                # when the backend for the current device is already cached.
                torch.cuda.get_device_capability(device)
            if default.arch is not None:
                logger.warning(
                    f"Could not read the CUDA compute capability of device {device}; using the "
                    f"CUDA backends gated for {default.arch.sm}."
                )
            return default
        if default.arch is not None and arch.capability == default.arch.capability:
            return default
        gate = self._cuda_gates.get(arch.capability)
        if gate is None:
            gate = self._cuda_gates[arch.capability] = self._build_cuda_gate(arch)
        return gate

    @property
    def cuda_arch(self) -> Optional[CudaArch]:
        """CUDA arch of the device that was current at construction (``None`` off CUDA).

        Dispatch gates for the device it selects for, which may differ.
        """

        return self._cuda_default_gate.arch

    @property
    def arch_filtered_backends(self) -> List[Dict[str, str]]:
        """Cuda candidates dropped by ``CUDA_BACKEND_ARCH_RULES`` for ``cuda_arch``."""

        return [dict(item) for item in self._cuda_default_gate.filtered]

    @property
    def arch_fallbacks(self) -> Dict[str, Dict[str, Any]]:
        """Per op type, the last dispatch whose selection the arch gate changed."""

        return {op: dict(record) for op, record in self._arch_fallbacks.items()}

    def _arch_displaced(
        self,
        op_type: str,
        selected: OpBackend,
        gate: _CudaGate,
        device: torch.device | str | None,
    ) -> List[Dict[str, str]]:
        """Arch-filtered backends that would have been selected before ``selected``.

        A filtered backend counts only if it ranked ahead of ``selected`` and it
        instantiates here: one that is not compiled or installed would have been
        skipped without the gate too.
        """

        displaced = []
        candidates = gate.priority[op_type]
        for item in gate.filtered:
            if item["op_type"] != op_type or "next_candidate" not in item:
                continue
            successor = OpBackend[item["next_candidate"]]
            if successor not in candidates:
                continue
            if candidates.index(selected) < candidates.index(successor):
                continue
            backend = OpBackend[item["backend"]]
            if self._instantiates(backend, gate.arch, device):
                displaced.append({"backend": backend.name, "reason": item["reason"]})
        return displaced

    def _instantiates(
        self, backend: OpBackend, arch: Optional[CudaArch], device: torch.device | str | None
    ) -> bool:
        key = self._cache_key(backend, arch)
        if key not in self._arch_filtered_instantiates:
            with self._construction_device(device):
                try:
                    op_class = self._load_backend(backend)
                    usable = op_class is not None and op_class() is not None
                except Exception as exc:
                    logger.debug(f"Arch-filtered {backend.name} is not usable here: {exc}")
                    usable = False
            self._arch_filtered_instantiates[key] = usable
        return self._arch_filtered_instantiates[key]

    def _report_arch_fallback(
        self,
        op_type: str,
        selected: OpBackend,
        displaced: List[Dict[str, str]],
        arch: Optional[CudaArch],
    ) -> None:
        """Record a selection the arch gate changed; raise in strict mode, else warn once.

        The replacement may use different arithmetic, so a trainer and a rollout
        on different GPUs could disagree without either failing.
        """

        if not displaced:
            return
        self._arch_fallbacks[op_type] = {
            "selected": selected.name,
            "displaced": displaced,
            "arch": arch.to_dict() if arch is not None else None,
        }
        reasons = "; ".join(f"{item['backend']} ({item['reason']})" for item in displaced)
        message = (
            f"'{op_type}' uses {selected.name} on {arch.sm if arch is not None else 'cuda'} "
            f"because the architecture gate dropped {reasons}. A process on another GPU may "
            "run different arithmetic for this op."
        )
        if fail_on_fallback_enabled():
            raise RuntimeError(
                f"{message} RL_KERNEL_MODE=strict does not allow this; rebuild the extension for "
                "this GPU, or use RL_KERNEL_MODE=audit to only warn."
            )
        warned = (op_type, arch.sm if arch is not None else None)
        if warned not in self._arch_fallback_warned:
            self._arch_fallback_warned.add(warned)
            logger.warning(message)

    def cuda_candidates_for_arch(
        self,
        arch: CudaArch,
        *,
        extension: Any = None,
        sm90_logp_enabled: bool = False,
        binary_probe: Optional[Callable[[str, CudaArch], Optional[bool]]] = None,
    ) -> tuple[Dict[str, list], List[Dict[str, str]]]:
        """What the cuda lists would be on ``arch`` (simulation; mutates nothing).

        Starts from the ungated lists, whatever arch this registry was built on.
        """

        return build_cuda_priority(
            self._cuda_base,
            arch,
            extension,
            sm90_logp_enabled=sm90_logp_enabled,
            binary_probe=binary_probe,
        )

    def get_op(self, op_type: str, device: torch.device | str | None = None) -> Any:
        """Select the best legacy operator for ``device`` (default: the current device).

        On CUDA the candidates are those allowed on that device's architecture.
        """

        platform = self._platform_for_device(device)
        gate = self._cuda_gate_for_device(device) if platform == "cuda" else None
        lists = gate.priority if gate is not None else self._priority_map.get(platform, {})
        candidates = lists.get(op_type, [OpBackend.PYTORCH_NATIVE])

        for backend in candidates:
            op_instance = self._get_or_create_backend(backend, gate, device)
            if op_instance is not None:
                if gate is not None and op_type in gate.priority:
                    displaced = self._arch_displaced(op_type, backend, gate, device)
                    self._report_arch_fallback(op_type, backend, displaced, gate.arch)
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
        device: torch.device | str | None = None,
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

        ``device`` is the CUDA device to select for (default: the current one).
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
        gate = self._cuda_gate_for_device(device) if platform == "cuda" else None
        if gate is not None:
            dropped = gate.dropped("batch_invariant_logp")
            candidates = [backend for backend in candidates if backend.name not in dropped]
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
                "cuda_arch": gate.arch.to_dict() if gate is not None and gate.arch else None,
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
        device: torch.device | str | None = None,
    ) -> AttentionDispatchResult:
        """Resolve only a backend that explicitly supports the WS2 contract.

        ``device`` is the CUDA device to select for (default: the current one).
        """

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
        gate = self._cuda_gate_for_device(device) if platform == "cuda" else None
        lists = gate.priority if gate is not None else self._priority_map.get(platform, {})
        candidates = lists.get("ws2_attention", [])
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
                    "cuda_arch": gate.arch.to_dict() if gate is not None and gate.arch else None,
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

    @staticmethod
    def _cache_key(backend: OpBackend, arch: Optional[CudaArch]) -> str:
        """Arch-gated backends may construct on one architecture and not on another."""

        if arch is None or backend not in CUDA_BACKEND_ARCH_RULES:
            return backend.name
        return f"{backend.name}@{arch.sm}"

    @staticmethod
    def _construction_device(device: torch.device | str | None) -> Any:
        """Make ``device`` current while a backend is constructed for it.

        Constructors that check the GPU (``DetGemmOp``) read the current device. Enter
        this outside the constructor's ``try``: an invalid ``device`` must raise, not
        mark the backend as failed.
        """

        if device is None or not torch.cuda.is_available():
            return nullcontext()
        return torch.cuda.device(device)

    def _get_or_create_backend(
        self,
        backend: OpBackend,
        gate: Optional[_CudaGate] = None,
        device: torch.device | str | None = None,
    ) -> Optional[Any]:
        key = self._cache_key(backend, gate.arch if gate is not None else None)
        if key in self._instance_cache:
            return self._instance_cache[key]
        if key in self._failed_backends:
            return None

        op_class = self._load_backend(backend)
        if op_class is None:
            self._failed_backends.add(key)
            return None
        with self._construction_device(device if gate is not None else None):
            try:
                op = op_class()
            except Exception as exc:
                logger.error(f"Failed to instantiate {backend.name}: {exc}")
                self._failed_backends.add(key)
                return None
        self._instance_cache[key] = op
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
    "CUDA_BACKEND_ARCH_RULES",
    "KernelRegistry",
    "OpBackend",
    "build_cuda_priority",
    "kernel_registry",
    "resolve_logp_op_type",
]
