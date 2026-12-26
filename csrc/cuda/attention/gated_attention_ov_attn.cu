// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Muse overlay op "gated_attn": the kernel loop's gated attention at commit
// 6ceb637edf4809ac1c00ec1ce4b30b544113d93a (kv2/gated_attn/i3-v6), compiled next to the
// reference csrc/cuda/attention/gated_attention.cu under its own names.
//
// overlay/gated_attention_6ceb637ed.cuh is a byte copy of that commit's
// csrc/cuda/attention/gated_attention.cu (git blob 12800f75164004d6c2f199898dba9c9ee0cf5c36;
// check with `git hash-object`). This file only renames it: namespace rlk_gated_attention ->
// rlk_gated_attention_ov_attn and gated_attention_<entry> -> gated_attention_ov_attn_<entry>, so
// both versions link into one _C and the reference symbols and bytes stay untouched.
// The kernel loop's bit gates (183/183 vs 68edae5c7, v2/i3.json and v2/i4.json) ran this source.
//
// Python selects it only with RL_KERNEL_MUSE_OVERLAY=1 (rl_engine/ops/muse_overlay.py).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <string>

// The pinned commit defines KERNEL_ALIGN_WITH_SM90 for every nvcc source of an sm_90a build.
// Here it is scoped to this translation unit: build_tools/extensions.py passes
// RLK_OV_ATTN_SM90A exactly when it emits sm_90a code (KERNEL_ALIGN_FORCE_SM90=1).
#if defined(RLK_OV_ATTN_SM90A) && !defined(KERNEL_ALIGN_WITH_SM90)
#define KERNEL_ALIGN_WITH_SM90
#define RLK_OV_ATTN_DEFINED_SM90
#endif

#define rlk_gated_attention rlk_gated_attention_ov_attn
#define gated_attention_check_pages gated_attention_ov_attn_check_pages
#define gated_attention_forward gated_attention_ov_attn_forward
#define gated_attention_backward gated_attention_ov_attn_backward
#define gated_attention_write_kv_cache gated_attention_ov_attn_write_kv_cache

#include "overlay/gated_attention_6ceb637ed.cuh"

#undef rlk_gated_attention
#undef gated_attention_check_pages
#undef gated_attention_forward
#undef gated_attention_backward
#undef gated_attention_write_kv_cache

// Build identity the Python switch checks before it selects these kernels.
std::string gated_attention_ov_attn_build_id() {
#if defined(RL_KERNEL_ENABLE_SM100)
  // KERNEL_ALIGN_SM100=1 build: the mma.sync schedule of the same source, compiled for sm_100a.
  return "gated_attn@6ceb637edf4809ac1c00ec1ce4b30b544113d93a;sm100a=1";
#elif defined(KERNEL_ALIGN_WITH_SM90)
  return "gated_attn@6ceb637edf4809ac1c00ec1ce4b30b544113d93a;sm90a=1";
#else
  return "gated_attn@6ceb637edf4809ac1c00ec1ce4b30b544113d93a;sm90a=0";
#endif
}

#if defined(RLK_OV_ATTN_DEFINED_SM90)
#undef KERNEL_ALIGN_WITH_SM90
#undef RLK_OV_ATTN_DEFINED_SM90
#endif
