# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA DSv4 mHC (profile ``dsv4-mhc-v1``)."""

from .dsv4_mhc import (
    PROFILE,
    hc_head,
    hc_head_backward_cuda,
    hc_head_cuda,
    mhc_post,
    mhc_post_backward_cuda,
    mhc_post_cuda,
    mhc_pre,
    mhc_pre_backward_cuda,
    mhc_pre_cuda,
)
from .magi2_mhc import BACKEND_ID as MAGI2_BACKEND_ID
from .magi2_mhc import PROFILE as MAGI2_PROFILE
from .magi2_mhc import mhc_apply_post as magi2_mhc_apply_post
from .magi2_mhc import mhc_apply_post_backward_cuda as magi2_mhc_apply_post_backward_cuda
from .magi2_mhc import mhc_apply_post_cuda as magi2_mhc_apply_post_cuda
from .magi2_mhc import mhc_apply_pre as magi2_mhc_apply_pre
from .magi2_mhc import mhc_apply_pre_backward_cuda as magi2_mhc_apply_pre_backward_cuda
from .magi2_mhc import mhc_apply_pre_cuda as magi2_mhc_apply_pre_cuda
from .magi2_mhc import mhc_post_affine as magi2_mhc_post_affine
from .magi2_mhc import mhc_post_affine_backward_cuda as magi2_mhc_post_affine_backward_cuda
from .magi2_mhc import mhc_post_affine_cuda as magi2_mhc_post_affine_cuda
from .magi2_mhc import mhc_pre_affine as magi2_mhc_pre_affine
from .magi2_mhc import mhc_pre_affine_backward_cuda as magi2_mhc_pre_affine_backward_cuda
from .magi2_mhc import mhc_pre_affine_cuda as magi2_mhc_pre_affine_cuda
from .magi2_mhc import mhc_res_sinkhorn as magi2_mhc_res_sinkhorn
from .magi2_mhc import mhc_res_sinkhorn_backward_cuda as magi2_mhc_res_sinkhorn_backward_cuda
from .magi2_mhc import mhc_res_sinkhorn_cuda as magi2_mhc_res_sinkhorn_cuda

__all__ = [
    "PROFILE",
    "hc_head",
    "hc_head_backward_cuda",
    "hc_head_cuda",
    "mhc_post",
    "mhc_post_backward_cuda",
    "mhc_post_cuda",
    "mhc_pre",
    "mhc_pre_backward_cuda",
    "mhc_pre_cuda",
    "MAGI2_BACKEND_ID",
    "MAGI2_PROFILE",
    "magi2_mhc_apply_post",
    "magi2_mhc_apply_post_backward_cuda",
    "magi2_mhc_apply_post_cuda",
    "magi2_mhc_apply_pre",
    "magi2_mhc_apply_pre_backward_cuda",
    "magi2_mhc_apply_pre_cuda",
    "magi2_mhc_post_affine",
    "magi2_mhc_post_affine_backward_cuda",
    "magi2_mhc_post_affine_cuda",
    "magi2_mhc_pre_affine",
    "magi2_mhc_pre_affine_backward_cuda",
    "magi2_mhc_pre_affine_cuda",
    "magi2_mhc_res_sinkhorn",
    "magi2_mhc_res_sinkhorn_backward_cuda",
    "magi2_mhc_res_sinkhorn_cuda",
]
