# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Numerical contract of the strict Kimi-K3.1 MoonViT-V2 path (RFC #924 item 58).

Pure data, no torch import. The narrative lives in ``docs/contracts/moonvit_vision_trace.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Identity of the strict (batch-invariant) path; a different value is a different contract.
STRICT_MOONVIT_ID = "k31-moonvit-strict-v1"
#: Identity of the new CUDA glue kernels (patchify, pos-emb, 2D RoPE, merge pool).
GLUE_KERNEL_ID = "k31-moonvit-glue-cuda-v1"
#: Identity of the HF-transcription reference (a different contract: it is not batch invariant).
REFERENCE_ID = "k31-moonvit-hf-transcription-v1"

#: ``nn.RMSNorm(hidden_dim)`` without ``eps``: PyTorch 2.8 ATen then uses the FP32 opmath epsilon
#: 2**-23 for BF16 inputs (measured; the docs say finfo(input dtype).eps = 2**-7: NOT what runs).
VISION_RMS_EPS = 2.0**-23

#: Columns of the int64 meta table shared by the four glue kernels (see k31_moonvit.cu).
META_FIELDS = 8

#: deterministic-backend only: images with more tokens are attended in query chunks of this size.
#: (the flash backend needs no chunking). Depends on the image's own token count only.
ATTENTION_QUERY_CHUNK = 1024

#: Batch-invariant GEMM environment of the cuBLASLt no-split-K contract (needed before CUDA init).
GEMM_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":16:8", "CUBLASLT_WORKSPACE_SIZE": "1"}

#: Strict GEMMs accept only K % 8 == 0 (cuBLASLt no-split-K is M-dependent otherwise, measured);
#: the K=588 patch embedding is zero-padded to a multiple of GEMM_K_PAD.
GEMM_K_ALIGN = 8
GEMM_K_PAD = 64

#: Stage identifiers, in execution order, as recorded by the trace hooks.
STAGES = ("patch_embed", *(f"layer{i}" for i in range(27)), "final_norm", "projector")

GEMM_MODES = ("strict", "cublas")
POSADD_MODES = ("bf16", "fp32")
MERGE_ORDERS = ("canonical", "transposed")
ATTENTION_BACKENDS = ("flash", "deterministic")


@dataclass(frozen=True)
class StrictConfig:
    """Knobs of the strict encoder. The defaults are the contract; the others are controls."""

    gemm: str = "strict"
    align_corners: bool = False
    posadd: str = "bf16"
    merge_order: str = "canonical"
    attention: str = "flash"

    def __post_init__(self) -> None:
        if self.gemm not in GEMM_MODES:
            raise ValueError(f"gemm must be one of {GEMM_MODES}, got {self.gemm!r}")
        if self.posadd not in POSADD_MODES:
            raise ValueError(f"posadd must be one of {POSADD_MODES}, got {self.posadd!r}")
        if self.merge_order not in MERGE_ORDERS:
            raise ValueError(f"merge_order must be one of {MERGE_ORDERS}, got {self.merge_order!r}")
        if self.attention not in ATTENTION_BACKENDS:
            raise ValueError(
                f"attention must be one of {ATTENTION_BACKENDS}, got {self.attention!r}"
            )
        if not isinstance(self.align_corners, bool):
            raise ValueError("align_corners must be bool")

    @property
    def is_contract(self) -> bool:
        return self == StrictConfig()
