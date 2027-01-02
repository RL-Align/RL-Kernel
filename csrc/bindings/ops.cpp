// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <limits>

#include "gdn_packing.h"

// Fused LogP Declarations
torch::Tensor fused_logp_forward(torch::Tensor logits, torch::Tensor token_ids);
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
// The fused backward remains CUDA-only until it is validated on ROCm.
torch::Tensor fused_logp_backward(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor grad_output);
std::vector<torch::Tensor> ordered_logp_merge(torch::Tensor lse, torch::Tensor target);
#endif

#if defined(__CUDACC__) || defined(KERNEL_ALIGN_WITH_SM90)
torch::Tensor fused_logp_sm90_forward(torch::Tensor logits, torch::Tensor labels);
std::vector<torch::Tensor> fused_linear_logp_sm90_forward(torch::Tensor hidden,
                                                          torch::Tensor weight,
                                                          torch::Tensor target,
                                                          torch::optional<torch::Tensor> bias,
                                                          torch::optional<torch::Tensor> temperature,
                                                          bool return_logits,
                                                          int64_t real_vocab_size);
std::vector<torch::Tensor> batch_invariant_logp_sm90_forward(torch::Tensor logits,
                                                             torch::Tensor target,
                                                             int64_t ignore_index);
std::vector<torch::Tensor> fused_linear_logp_sm90_global_target_forward(
    torch::Tensor hidden,
    torch::Tensor weight,
    torch::Tensor target,
    torch::optional<torch::Tensor> bias,
    int64_t vocab_start_index,
    torch::optional<torch::Tensor> temperature,
    int64_t real_vocab_size);
std::vector<torch::Tensor> fused_linear_logp_sm90_backward(torch::Tensor grad_logp,
                                                           torch::Tensor hidden,
                                                           torch::Tensor weight,
                                                           torch::Tensor target,
                                                           torch::Tensor lse,
                                                           torch::optional<torch::Tensor> bias,
                                                           int64_t vocab_start_index,
                                                           bool compute_grad_hidden,
                                                           bool compute_grad_weight,
                                                           bool compute_grad_bias,
                                                           bool use_global_lse);
std::vector<torch::Tensor> linear_logp_probs_bf16_forward(torch::Tensor logits,
                                                          torch::Tensor target,
                                                          int64_t vocab_start_index);
std::vector<torch::Tensor> linear_logp_bf16_forward(torch::Tensor logits,
                                                    torch::Tensor target,
                                                    int64_t vocab_start_index);
std::vector<torch::Tensor> linear_logp_local_probs_bf16_forward(torch::Tensor logits,
                                                                torch::Tensor target,
                                                                int64_t vocab_start_index);
std::vector<torch::Tensor> linear_logp_local_bf16_forward(torch::Tensor logits,
                                                          torch::Tensor target,
                                                          int64_t vocab_start_index);
std::vector<torch::Tensor> linear_logp_top_p_local_bf16_forward(
    torch::Tensor logits,
    torch::Tensor target,
    torch::Tensor replay_ids,
    torch::Tensor replay_logprobs,
    torch::Tensor temperature,
    int64_t vocab_start_index);
torch::Tensor linear_logp_probs_bf16_to_dlogits_(torch::Tensor probs,
                                                 torch::Tensor target,
                                                 torch::Tensor grad_logp,
                                                 int64_t vocab_start_index);
torch::Tensor linear_logp_local_probs_bf16_to_dlogits_(torch::Tensor probs,
                                                       torch::Tensor target,
                                                       torch::Tensor grad_logp,
                                                       torch::Tensor local_lse,
                                                       torch::Tensor global_lse,
                                                       int64_t vocab_start_index);
torch::Tensor linear_logp_logits_bf16_to_dlogits(torch::Tensor logits,
                                                 torch::Tensor dlogits,
                                                 torch::Tensor target,
                                                 torch::Tensor grad_logp,
                                                 torch::Tensor lse,
                                                 int64_t vocab_start_index);
// RoPE (rotate-half) apply for SM90; cos/sin precomputed fp32, sin_sign = +1 fwd / -1 bwd.
// seq_len/heads default to 0 (1-D positions table indexing); both > 0 select the
// [batch, head, seq] row -> [batch, seq] table mapping.
torch::Tensor rope_apply_sm90(torch::Tensor x,
                              torch::Tensor cos,
                              torch::Tensor sin,
                              double sin_sign,
                              int64_t seq_len,
                              int64_t heads);
std::vector<torch::Tensor> rope_build_cos_sin(torch::Tensor positions, torch::Tensor inv_freq);
torch::Tensor rope_apply_sm90_inline(torch::Tensor x,
                                     torch::Tensor positions,
                                     torch::Tensor inv_freq,
                                     double sin_sign,
                                     int64_t seq_len,
                                     int64_t heads);
torch::Tensor embedding_sm90_forward(torch::Tensor token_ids, torch::Tensor weight);
torch::Tensor embedding_sm90_forward_fp32(torch::Tensor token_ids, torch::Tensor weight);
torch::Tensor lm_head_sm90_forward(torch::Tensor hidden,
                                   torch::Tensor weight,
                                   torch::optional<torch::Tensor> bias);
torch::Tensor lm_head_sm90_forward_fp32(torch::Tensor hidden,
                                        torch::Tensor weight,
                                        torch::optional<torch::Tensor> bias);
#endif

#if defined(__CUDACC__) || defined(KERNEL_ALIGN_WITH_CUDA) || defined(KERNEL_ALIGN_WITH_ROCM)
torch::Tensor fused_logp_forward_out(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor output);
torch::Tensor fused_logp_forward_fp32(torch::Tensor logits, torch::Tensor token_ids);
torch::Tensor fused_logp_forward_indexed_out(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor row_indices, torch::Tensor output);
torch::Tensor fused_logp_forward_indexed_fp32(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor row_indices);
torch::Tensor fused_logp_forward_online_out(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor output);
torch::Tensor fused_logp_forward_online_fp32(torch::Tensor logits, torch::Tensor token_ids);
torch::Tensor fused_logp_forward_online_indexed_out(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor row_indices, torch::Tensor output);
torch::Tensor fused_logp_forward_online_indexed_fp32(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor row_indices);
torch::Tensor deterministic_logp_forward(torch::Tensor logits, torch::Tensor token_ids);
torch::Tensor deterministic_logp_forward_out(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor output);
torch::Tensor deterministic_logp_forward_fp32(torch::Tensor logits, torch::Tensor token_ids);
std::vector<torch::Tensor> deterministic_logp_forward_fp64(
    torch::Tensor logits, torch::Tensor token_ids, torch::optional<torch::Tensor> row_indices, bool save_lse);
torch::Tensor deterministic_logp_backward_fp64(
    torch::Tensor logits, torch::Tensor lse, torch::Tensor g, torch::Tensor labels);
torch::Tensor deterministic_logp_probability(torch::Tensor logits, torch::Tensor lse, torch::Tensor active);
torch::Tensor deterministic_logp_row_sum(torch::Tensor values);
torch::Tensor deterministic_logp_selection(torch::Tensor indices, int64_t rows);
std::vector<torch::Tensor> deterministic_logp_triple_backward(
    torch::Tensor logits, torch::Tensor lse, torch::Tensor g, torch::Tensor labels,
    torch::Tensor h, torch::Tensor a, torch::Tensor b);
std::vector<torch::Tensor> deterministic_logp_double_backward(
    torch::Tensor logits, torch::Tensor lse, torch::Tensor g, torch::Tensor labels, torch::Tensor h);
std::vector<torch::Tensor> deterministic_logp_forward_with_lse(
    torch::Tensor logits, torch::Tensor token_ids, torch::optional<torch::Tensor> row_indices);
torch::Tensor deterministic_logp_forward_indexed_out(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor row_indices, torch::Tensor output);
torch::Tensor deterministic_logp_forward_indexed_fp32(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor row_indices);
std::vector<torch::Tensor> deterministic_logp_tile_stats(
    torch::Tensor logits,
    int64_t vocab_start,
    int64_t real_vocab,
    int64_t num_tiles);
torch::Tensor deterministic_logp_backward(
    torch::Tensor logits,
    torch::Tensor lse,
    torch::Tensor coef_logp,
    torch::Tensor coef_lse,
    torch::Tensor target_local,
    int64_t vocab_start,
    int64_t real_vocab,
    bool has_lse_grad);

// ROCm-tuned WS2 vocab-parallel logprob kernels (csrc/rocm/logprob/hip_deterministic_logp_kernel.hip).
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
std::vector<torch::Tensor> hip_deterministic_logp_tile_stats(
    torch::Tensor logits,
    int64_t vocab_start,
    int64_t real_vocab,
    int64_t num_tiles);
torch::Tensor hip_deterministic_logp_backward(
    torch::Tensor logits,
    torch::Tensor lse,
    torch::Tensor coef_logp,
    torch::Tensor coef_lse,
    torch::Tensor target_local,
    int64_t vocab_start,
    int64_t real_vocab,
    bool has_lse_grad);
std::vector<torch::Tensor> hip_sparse_nucleus_logp_forward(
    torch::Tensor logits,
    torch::Tensor ids,
    torch::Tensor valid,
    torch::Tensor targets,
    torch::Tensor inverse_temperature);
std::vector<torch::Tensor> hip_replicated_sparse_nucleus_logp(
    torch::Tensor logits, torch::Tensor ids, torch::Tensor targets,
    double inverse_temperature, bool transport_sum);
torch::Tensor hip_sparse_nucleus_logp_backward(
    torch::Tensor logits,
    torch::Tensor ids,
    torch::Tensor valid,
    torch::Tensor targets,
    torch::Tensor inverse_temperature,
    torch::Tensor lse,
    torch::Tensor grad_result,
    torch::Tensor grad_lse);
#endif

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
// Single-node TP=8 deterministic CUDA IPC collectives. ROCm uses the
// rank-ordered RCCL transport in rl_engine.distributed.algorithms.collectives.
std::tuple<std::vector<int64_t>, int64_t> deterministic_collective_ipc_meta(
    torch::Tensor& tensor);
int64_t deterministic_collective_create(
    torch::Tensor& staging,
    const std::vector<std::vector<int64_t>>& handles,
    const std::vector<int64_t>& offsets,
    int64_t rank);
void deterministic_collective_destroy(int64_t handle);
void deterministic_collective_stage(int64_t handle, torch::Tensor& input);
void deterministic_collective_all_reduce(int64_t handle, torch::Tensor& output);
void deterministic_collective_prepare_staged(int64_t handle, torch::Tensor& input);
void deterministic_collective_all_reduce_staged(
    int64_t handle, torch::Tensor& input, torch::Tensor& output);
void deterministic_collective_all_reduce_fused(
    int64_t handle, torch::Tensor& input, torch::Tensor& output);
void deterministic_collective_reduce_scatter(int64_t handle, torch::Tensor& output);
void deterministic_collective_all_gather(int64_t handle, torch::Tensor& output);
void deterministic_collective_all_gather_fused(
    int64_t handle, torch::Tensor& input, torch::Tensor& output);
void deterministic_collective_all_gather_many(
    int64_t handle,
    std::vector<torch::Tensor> inputs,
    std::vector<torch::Tensor> outputs);
#endif

#if defined(KERNEL_ALIGN_WITH_ROCM)
// ROCm keeps arithmetic in a fixed balanced tree while using either RCCL or
// HIP IPC for rank-ordered transport. These kernels expose the local and IPC
// reduction paths without changing the CUDA implementation.
void deterministic_collective_rocm_all_reduce(
    torch::Tensor rank_inputs,
    torch::Tensor output);
void deterministic_collective_rocm_reduce_scatter(
    torch::Tensor rank_inputs,
    torch::Tensor output);
torch::Tensor deterministic_collective_rocm_ipc_allocate(int64_t size_bytes);
std::tuple<std::vector<int64_t>, int64_t>
deterministic_collective_rocm_ipc_meta(torch::Tensor tensor);
int64_t deterministic_collective_rocm_ipc_create(
    torch::Tensor staging,
    const std::vector<std::vector<int64_t>>& handles,
    const std::vector<int64_t>& offsets,
    int64_t rank);
void deterministic_collective_rocm_ipc_synchronize(int64_t handle);
void deterministic_collective_rocm_ipc_destroy(int64_t handle);
void deterministic_collective_rocm_ipc_stage(int64_t handle, torch::Tensor input);
void deterministic_collective_rocm_ipc_prepare_staged(
    int64_t handle,
    torch::Tensor input);
void deterministic_collective_rocm_ipc_all_reduce_staged(
    int64_t handle,
    torch::Tensor input,
    torch::Tensor output);
void deterministic_collective_rocm_ipc_all_reduce(
    int64_t handle,
    torch::Tensor output);
void deterministic_collective_rocm_ipc_all_reduce_input(
    int64_t handle,
    torch::Tensor input,
    torch::Tensor output);
void deterministic_collective_rocm_ipc_reduce_scatter(
    int64_t handle,
    torch::Tensor output);
void deterministic_collective_rocm_ipc_reduce_scatter_input(
    int64_t handle,
    torch::Tensor input,
    torch::Tensor output);
void deterministic_collective_rocm_ipc_reduce_scatter_many(
    int64_t handle,
    const std::vector<torch::Tensor>& inputs,
    const std::vector<torch::Tensor>& outputs);
void deterministic_collective_rocm_ipc_all_gather(
    int64_t handle,
    torch::Tensor output);
void deterministic_collective_rocm_ipc_all_gather_input(
    int64_t handle,
    torch::Tensor input,
    torch::Tensor output);
#endif

// Batch-Invariant Deterministic GEMM Declarations
bool det_gemm_sm90_compiled();
torch::Tensor det_gemm_fwd(torch::Tensor a, torch::Tensor b);
torch::Tensor det_gemm_fwd_rhs_transposed(torch::Tensor a, torch::Tensor bt);
torch::Tensor det_gemm_da(torch::Tensor dc, torch::Tensor b);
torch::Tensor det_gemm_db(torch::Tensor a, torch::Tensor dc);
torch::Tensor det_gemm_db_transposed(torch::Tensor a, torch::Tensor dc);
// SiLU / SwiGLU Declarations (elementwise activation, general CUDA)
torch::Tensor silu_forward_cuda(torch::Tensor x);
torch::Tensor silu_backward_cuda(torch::Tensor dy, torch::Tensor x);
torch::Tensor swiglu_forward_cuda(torch::Tensor gate, torch::Tensor up);
std::vector<torch::Tensor> swiglu_backward_cuda(
    torch::Tensor dy,
    torch::Tensor gate,
    torch::Tensor up);
torch::Tensor swiglu_packed_forward_cuda(torch::Tensor gate_up);
std::vector<torch::Tensor> swiglu_packed_backward_cuda(
    torch::Tensor dy,
    torch::Tensor gate_up);

// Fused shared-expert fc1 + SwiGLU (csrc/cuda/moe/fused_shared_expert_mlp.cu)
torch::Tensor fused_shared_expert_fc1_swiglu(torch::Tensor x, torch::Tensor w_fc1);

// SM90 fused routed-expert MLP (MXFP8 x MXFP4, FP8 WGMMA): csrc/cuda/moe/sm90_fused_moe_mlp.cu
// Compiled and bound only with KERNEL_ALIGN_MOE_SM90=1, so the Python provider's
// symbol check fails closed on other builds.
#if defined(RL_KERNEL_ENABLE_MOE_SM90)
std::vector<torch::Tensor> sm90_moe_prepare_weight_ref(torch::Tensor w_scales);
torch::Tensor sm90_moe_fc1_forward(torch::Tensor a_codes, torch::Tensor a_scales,
                                   torch::Tensor w1_codes, torch::Tensor w1_scales,
                                   torch::Tensor w_ref, torch::Tensor w_res, torch::Tensor expert_offsets,
                                   c10::optional<torch::Tensor> w8);
std::vector<torch::Tensor> sm90_moe_fc1_swiglu_quant_forward(
    torch::Tensor a_codes, torch::Tensor a_scales, torch::Tensor w1_codes,
    torch::Tensor w1_scales, torch::Tensor w_ref, torch::Tensor w_res, torch::Tensor expert_offsets, torch::Tensor p_s,
    c10::optional<torch::Tensor> w8);
torch::Tensor sm90_moe_fc3_forward(torch::Tensor h_codes, torch::Tensor h_scales,
                                   torch::Tensor w2_codes, torch::Tensor w2_scales,
                                   torch::Tensor w_ref, torch::Tensor w_res, torch::Tensor expert_offsets,
                                   c10::optional<torch::Tensor> w8);
torch::Tensor sm90_moe_expand_w8(torch::Tensor w_codes, torch::Tensor w_res,
                                 torch::Tensor expert_offsets);
// SM90 routed-expert backward (csrc/cuda/moe/sm90_moe_mlp_backward.cu)
torch::Tensor sm90_moe_bwd_dx(torch::Tensor a, torch::Tensor w_codes, torch::Tensor w_scales,
                              torch::Tensor expert_offsets, c10::optional<torch::Tensor> w_t);
std::vector<torch::Tensor> sm90_moe_bwd_dh_swiglu(torch::Tensor dy, torch::Tensor w2_codes,
                                                  torch::Tensor w2_scales,
                                                  torch::Tensor expert_offsets, torch::Tensor z,
                                                  torch::Tensor p_s,
                                                  c10::optional<torch::Tensor> w2_t,
                                                  c10::optional<torch::Tensor> dh_add);
torch::Tensor sm90_moe_dequant_t(torch::Tensor w_codes, torch::Tensor w_scales,
                                 torch::Tensor expert_offsets);
#endif  // RL_KERNEL_ENABLE_MOE_SM90

// RMSNorm Declarations & Wrappers

void rmsnorm_forward_cuda(
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor y,
  torch::Tensor rstd,
  double eps,
  double weight_offset);

void rmsnorm_backward_dx_cuda(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor rstd,
  torch::Tensor dx,
  double weight_offset);

void rmsnorm_forward_vec_cuda(
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor y,
  torch::Tensor rstd,
  double eps,
  double weight_offset);

void rmsnorm_backward_dx_vec_cuda(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor rstd,
  torch::Tensor dx,
  double weight_offset);

void rmsnorm_backward_partial_dw_cuda(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor rstd,
  torch::Tensor mask,
  torch::Tensor partial_dw);

void rmsnorm_backward_reduce_dw_cuda(
  torch::Tensor partial_dw,
  torch::Tensor dw);

int64_t rmsnorm_backward_dw_chunks_cuda(int64_t rows);

void rmsnorm_gated_forward_cuda(
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  torch::Tensor y,
  torch::Tensor rstd,
  double eps);

void rmsnorm_gated_backward_cuda(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  torch::Tensor rstd,
  torch::Tensor dx,
  torch::Tensor dgate,
  torch::Tensor dw_rows);

void gdn_gates_l2norm_cuda(
  torch::Tensor mixed_qkv,
  torch::Tensor a,
  torch::Tensor b,
  torch::Tensor A_log,
  torch::Tensor dt_bias,
  torch::Tensor q_out,
  torch::Tensor k_out,
  torch::Tensor g_out,
  torch::Tensor beta_out,
  int64_t heads,
  int64_t head_dim,
  double scale,
  bool normalize);

#if !defined(USE_ROCM)
void reduce_rows_fp32_left_fold_cuda(
  torch::Tensor rows,
  torch::Tensor output);

void rmsnorm_backward_dw_fused_cuda(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor rstd,
  torch::Tensor mask,
  torch::Tensor dw);
#endif

void causal_conv1d_packed_forward_cuda(
  torch::Tensor x,
  torch::Tensor weight,
  c10::optional<torch::Tensor> bias,
  torch::Tensor state,
  torch::Tensor cu_seqlens,
  torch::Tensor slots,
  torch::Tensor out,
  torch::Tensor new_state,
  bool silu,
  int64_t product_round);

static void rmsnorm_check_input(const torch::Tensor& x, const char* name) {
  TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
}

static void rmsnorm_check_weight(const torch::Tensor& x, const torch::Tensor& weight) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) > 0, "x must be 2D with positive hidden size");
  // The scalar kernels address rows as int row * H.
  TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(),
              "x must have at most INT_MAX elements (32-bit row offsets)");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kFloat16 ||
              x.scalar_type() == torch::kBFloat16, "x must be float32, float16 or bfloat16");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [H]");
  TORCH_CHECK(weight.device() == x.device(), "weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type() || weight.scalar_type() == torch::kFloat32,
              "weight must have x dtype or float32");
}

static void rmsnorm_check_backward(const torch::Tensor& dy,
                                   const torch::Tensor& x,
                                   const torch::Tensor& rstd) {
  TORCH_CHECK(dy.device() == x.device() && rstd.device() == x.device(),
              "dy and rstd must be on the same device as x");
  TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy must have the same dtype as x");
  TORCH_CHECK(rstd.scalar_type() == torch::kFloat32, "rstd must be float32");
}

std::vector<torch::Tensor> rmsnorm_forward(
  torch::Tensor x,
  torch::Tensor weight,
  double eps,
  double weight_offset)
{
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_weight(x, weight);

  auto T = x.size(0);
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({T}, x.options().dtype(torch::kFloat32));

  rmsnorm_forward_cuda(x, weight, y, rstd, eps, weight_offset);

  return {y, rstd};
}

torch::Tensor rmsnorm_backward_dx(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor rstd,
  double weight_offset)
{
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_weight(x, weight);
  rmsnorm_check_input(rstd, "rstd");
  rmsnorm_check_backward(dy, x, rstd);

  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have same shape");
  TORCH_CHECK(rstd.dim() == 1, "rstd must be 1D [T]");
  TORCH_CHECK(rstd.size(0) == x.size(0), "rstd.size(0) must equal x.size(0)");

  auto dx = torch::empty_like(x);

  rmsnorm_backward_dx_cuda(dy, x, weight, rstd, dx, weight_offset);

  return dx;
}

// Explicit opt-in staged 128-bit path: bitwise identical to the scalar kernels
// above, and fail-closed on unsupported alignment / H / shared-memory demand.
std::vector<torch::Tensor> rmsnorm_forward_staged(
  torch::Tensor x,
  torch::Tensor weight,
  double eps,
  double weight_offset)
{
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_weight(x, weight);

  auto T = x.size(0);
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({T}, x.options().dtype(torch::kFloat32));

  rmsnorm_forward_vec_cuda(x, weight, y, rstd, eps, weight_offset);

  return {y, rstd};
}

torch::Tensor rmsnorm_backward_dx_staged(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor rstd,
  double weight_offset)
{
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_weight(x, weight);
  rmsnorm_check_input(rstd, "rstd");
  rmsnorm_check_backward(dy, x, rstd);

  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have same shape");
  TORCH_CHECK(rstd.dim() == 1, "rstd must be 1D [T]");
  TORCH_CHECK(rstd.size(0) == x.size(0), "rstd.size(0) must equal x.size(0)");

  auto dx = torch::empty_like(x);

  rmsnorm_backward_dx_vec_cuda(dy, x, weight, rstd, dx, weight_offset);

  return dx;
}

torch::Tensor rmsnorm_backward_dw(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor rstd,
  torch::Tensor mask)
{
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(rstd, "rstd");
  rmsnorm_check_backward(dy, x, rstd);
  rmsnorm_check_input(mask, "mask");

  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have same shape");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
  TORCH_CHECK(rstd.dim() == 1, "rstd must be 1D [T]");
  TORCH_CHECK(mask.dim() == 1, "mask must be 1D [T]");
  TORCH_CHECK(mask.scalar_type() == torch::kBool, "mask must be bool");
  TORCH_CHECK(mask.device() == x.device(), "mask must be on the same device as x");
  TORCH_CHECK(rstd.size(0) == x.size(0), "rstd.size(0) must equal x.size(0)");
  TORCH_CHECK(mask.size(0) == x.size(0), "mask.size(0) must equal x.size(0)");

  auto T = x.size(0);
  auto H = x.size(1);
  auto chunks = rmsnorm_backward_dw_chunks_cuda(T);

  auto partial_dw = torch::empty({chunks, H}, x.options().dtype(torch::kFloat32));
  auto dw = torch::empty({H}, x.options().dtype(torch::kFloat32));

  rmsnorm_backward_partial_dw_cuda(dy, x, rstd, mask, partial_dw);
  rmsnorm_backward_reduce_dw_cuda(partial_dw, dw);

  return dw;
}

std::vector<torch::Tensor> rmsnorm_gated_forward(
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  double eps)
{
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_input(gate, "gate");
  TORCH_CHECK(weight.device() == x.device() && gate.device() == x.device(),
              "x, weight and gate must be on the same device");

  TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
  TORCH_CHECK(weight.dim() == 1, "weight must be 1D [H]");
  TORCH_CHECK(x.size(1) == weight.size(0), "x.size(1) must equal weight.size(0)");
  TORCH_CHECK(gate.sizes() == x.sizes(), "gate and x must have same shape");
  TORCH_CHECK(gate.scalar_type() == x.scalar_type(), "gate and x must have the same dtype");

  auto y = torch::empty_like(x);
  auto rstd = torch::empty({x.size(0)}, x.options().dtype(torch::kFloat32));

  rmsnorm_gated_forward_cuda(x, weight, gate, y, rstd, eps);

  return {y, rstd};
}

std::vector<torch::Tensor> rmsnorm_gated_backward(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  torch::Tensor rstd)
{
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_input(gate, "gate");
  rmsnorm_check_input(rstd, "rstd");
  for (const auto& t : {std::make_pair(dy, "dy"), std::make_pair(weight, "weight"),
                        std::make_pair(gate, "gate"), std::make_pair(rstd, "rstd")}) {
    TORCH_CHECK(t.first.device() == x.device(), t.second, " must be on the device of x");
  }

  TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
  TORCH_CHECK(weight.dim() == 1, "weight must be 1D [H]");
  TORCH_CHECK(x.size(1) == weight.size(0), "x.size(1) must equal weight.size(0)");
  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have same shape");
  TORCH_CHECK(gate.sizes() == x.sizes(), "gate and x must have same shape");
  TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy and x must have the same dtype");
  TORCH_CHECK(gate.scalar_type() == x.scalar_type(), "gate and x must have the same dtype");
  TORCH_CHECK(rstd.dim() == 1 && rstd.size(0) == x.size(0), "rstd must be [T]");
  TORCH_CHECK(rstd.scalar_type() == torch::kFloat32, "rstd must be float32");

  auto dx = torch::empty_like(x);
  auto dgate = torch::empty_like(x);
  auto dw_rows = torch::empty(x.sizes(), x.options().dtype(torch::kFloat32));

  rmsnorm_gated_backward_cuda(dy, x, weight, gate, rstd, dx, dgate, dw_rows);

  return {dx, dgate, dw_rows};
}

// Gated DeltaNet gates and Q/K L2 norm (RFC #954 row 19).
// mixed_qkv [T, 2*H*K + HV*V] (q|k|v), a / b [T, HV] in the input dtype, A_log / dt_bias [HV]
// (FP32, BF16 or FP16, widened exactly). Returns {q [T, H, K] (normalized, times scale),
// k [T, H, K] (normalized), g [T, HV], beta [T, HV]}, all FP32.
std::vector<torch::Tensor> gdn_gates_l2norm(
  torch::Tensor mixed_qkv,
  torch::Tensor a,
  torch::Tensor b,
  torch::Tensor A_log,
  torch::Tensor dt_bias,
  int64_t heads,
  int64_t head_dim,
  double scale,
  bool normalize)
{
  rmsnorm_check_input(mixed_qkv, "mixed_qkv");
  rmsnorm_check_input(a, "a");
  rmsnorm_check_input(b, "b");
  rmsnorm_check_input(A_log, "A_log");
  rmsnorm_check_input(dt_bias, "dt_bias");
  TORCH_CHECK(a.device() == mixed_qkv.device() && b.device() == mixed_qkv.device() &&
              A_log.device() == mixed_qkv.device() && dt_bias.device() == mixed_qkv.device(),
              "all inputs must be on the same CUDA device");
  TORCH_CHECK(mixed_qkv.dim() == 2 && a.dim() == 2 && a.sizes() == b.sizes(),
              "mixed_qkv must be [T, W] and a / b must be [T, HV]");
  TORCH_CHECK(a.size(0) == mixed_qkv.size(0), "a and mixed_qkv must have the same T");
  TORCH_CHECK(A_log.dim() == 1 && A_log.size(0) == a.size(1) && dt_bias.sizes() == A_log.sizes() &&
              A_log.scalar_type() == dt_bias.scalar_type(), "A_log and dt_bias must be [HV] of one dtype");
  TORCH_CHECK(a.scalar_type() == mixed_qkv.scalar_type() && b.scalar_type() == mixed_qkv.scalar_type(),
              "a and b must have the dtype of mixed_qkv");
  TORCH_CHECK(mixed_qkv.is_contiguous() && a.is_contiguous() && b.is_contiguous() &&
              A_log.is_contiguous() && dt_bias.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(heads > 0 && head_dim > 0 && head_dim % 32 == 0, "head_dim must be a positive multiple of 32");
  TORCH_CHECK(a.size(1) > 0 && a.size(1) % heads == 0,
              "HV must be a positive multiple of the q/k head count");
  TORCH_CHECK(mixed_qkv.size(1) == 2 * heads * head_dim + a.size(1) * head_dim,
              "mixed_qkv width must be 2*H*K + HV*V with V == K");
  for (const auto& t : {std::make_pair(mixed_qkv, "mixed_qkv"), std::make_pair(A_log, "A_log")}) {
    TORCH_CHECK(t.first.scalar_type() == torch::kFloat32 ||
                t.first.scalar_type() == torch::kBFloat16 || t.first.scalar_type() == torch::kHalf,
                t.second, " must be FP32, BF16 or FP16");
  }
  auto f32 = mixed_qkv.options().dtype(torch::kFloat32);
  auto q = torch::empty({mixed_qkv.size(0), heads, head_dim}, f32);
  auto k = torch::empty({mixed_qkv.size(0), heads, head_dim}, f32);
  auto g = torch::empty(a.sizes(), f32);
  auto beta = torch::empty(a.sizes(), f32);
  gdn_gates_l2norm_cuda(mixed_qkv, a, b, A_log, dt_bias, q, k, g, beta, heads, head_dim, scale, normalize);
  return {q, k, g, beta};
}

#if !defined(USE_ROCM)
torch::Tensor reduce_rows_fp32_left_fold(torch::Tensor rows)
{
  rmsnorm_check_input(rows, "rows");
  TORCH_CHECK(rows.dim() == 2, "rows must be 2D [R, C]");
  TORCH_CHECK(rows.scalar_type() == torch::kFloat32, "rows must be float32");

  auto output = torch::empty({rows.size(1)}, rows.options());
  if (rows.size(1) != 0) {
    reduce_rows_fp32_left_fold_cuda(rows, output);
  }
  return output;
}

torch::Tensor rmsnorm_backward_dw_fused(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor rstd,
  torch::Tensor mask)
{
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(rstd, "rstd");
  rmsnorm_check_backward(dy, x, rstd);
  rmsnorm_check_input(mask, "mask");

  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have same shape");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
  TORCH_CHECK(rstd.dim() == 1, "rstd must be 1D [T]");
  TORCH_CHECK(mask.dim() == 1, "mask must be 1D [T]");
  TORCH_CHECK(mask.scalar_type() == torch::kBool, "mask must be bool");
  TORCH_CHECK(mask.device() == x.device(), "mask must be on the same device as x");
  TORCH_CHECK(rstd.size(0) == x.size(0), "rstd.size(0) must equal x.size(0)");
  TORCH_CHECK(mask.size(0) == x.size(0), "mask.size(0) must equal x.size(0)");

  auto dw = torch::empty({x.size(1)}, x.options().dtype(torch::kFloat32));
  if (x.size(1) != 0) {
    rmsnorm_backward_dw_fused_cuda(dy, x, rstd, mask, dw);
  }
  return dw;
}
#endif

// Packed causal depthwise conv1d with a boundary-state bank (RFC #954 row 18).
// x [T, C], weight [C, W], state [slots, C, W-1] (cache dtype), cu_seqlens [N + 1] int32,
// slots [N] int64. Returns {out [T, C] in x.dtype, new_state}: the state is out of place.
std::vector<torch::Tensor> causal_conv1d_packed_forward(
  torch::Tensor x,
  torch::Tensor weight,
  c10::optional<torch::Tensor> bias,
  torch::Tensor state,
  torch::Tensor cu_seqlens,
  torch::Tensor slots,
  bool silu)
{
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_input(state, "state");
  rmsnorm_check_input(cu_seqlens, "cu_seqlens");
  rmsnorm_check_input(slots, "slots");
  for (const auto& t : {std::make_pair(x, "x"), std::make_pair(weight, "weight"),
                        std::make_pair(state, "state")}) {
    TORCH_CHECK(t.first.scalar_type() == torch::kFloat32 ||
                t.first.scalar_type() == torch::kBFloat16 || t.first.scalar_type() == torch::kHalf,
                t.second, " must be FP32, BF16 or FP16");
  }
  for (const auto& t : {std::make_pair(weight, "weight"), std::make_pair(state, "state"),
                        std::make_pair(cu_seqlens, "cu_seqlens"), std::make_pair(slots, "slots")}) {
    TORCH_CHECK(t.first.device() == x.device(), t.second, " must be on the device of x");
  }
  TORCH_CHECK(x.dim() == 2 && x.size(1) > 0, "x must be 2D [T, C] with C > 0");
  TORCH_CHECK(weight.dim() == 2 && weight.size(0) == x.size(1), "weight must be [C, W]");
  TORCH_CHECK(state.dim() == 3 && state.size(1) == x.size(1) && state.size(2) == weight.size(1) - 1,
              "state must be [slots, C, W-1]");
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.scalar_type() == torch::kInt32,
              "cu_seqlens must be a 1D int32 CUDA tensor");
  TORCH_CHECK(slots.dim() == 1 && slots.scalar_type() == torch::kInt64 &&
              slots.size(0) + 1 == cu_seqlens.size(0),
              "slots must be a 1D int64 CUDA tensor with one entry per sequence");
  TORCH_CHECK(x.size(0) == 0 || slots.size(0) > 0, "tokens need at least one sequence");
  gdn_check_packing(cu_seqlens, slots, x.size(0), state.size(0));
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && state.is_contiguous(),
              "x, weight and state must be contiguous");
  if (bias.has_value()) {
    rmsnorm_check_input(*bias, "bias");
    TORCH_CHECK(bias->is_contiguous() && bias->dim() == 1 && bias->size(0) == x.size(1) &&
                bias->scalar_type() == weight.scalar_type(),
                "bias must be [C] with the weight dtype");
    TORCH_CHECK(bias->device() == x.device(), "bias must be on the device of x");
  }
  const auto promoted = at::promote_types(state.scalar_type(), weight.scalar_type());
  int64_t product_round = 0;
  if (promoted == torch::kBFloat16) product_round = 1;
  else if (promoted == torch::kHalf) product_round = 2;
  auto out = torch::empty_like(x);
  auto new_state = state.clone();
  causal_conv1d_packed_forward_cuda(
      x, weight, bias, state, cu_seqlens, slots, out, new_state, silu, product_round);
  return {out, new_state};
}

// SiLU / SwiGLU wrappers (WS1 elementwise activations)
torch::Tensor silu_forward(torch::Tensor x) {
  return silu_forward_cuda(x);
}

torch::Tensor silu_backward(torch::Tensor dy, torch::Tensor x) {
  return silu_backward_cuda(dy, x);
}

torch::Tensor swiglu_forward(torch::Tensor gate, torch::Tensor up) {
  return swiglu_forward_cuda(gate, up);
}

std::vector<torch::Tensor> swiglu_backward(
    torch::Tensor dy,
    torch::Tensor gate,
    torch::Tensor up) {
  return swiglu_backward_cuda(dy, gate, up);
}

torch::Tensor swiglu_packed_forward(torch::Tensor gate_up) {
  return swiglu_packed_forward_cuda(gate_up);
}

std::vector<torch::Tensor> swiglu_packed_backward(
    torch::Tensor dy,
    torch::Tensor gate_up) {
  return swiglu_packed_backward_cuda(dy, gate_up);
}

void gdn_recurrence_backward_cuda(
  torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
  torch::Tensor dout, torch::Tensor ckpt, c10::optional<torch::Tensor> dnew, torch::Tensor cu_seqlens,
  torch::Tensor slots, torch::Tensor scratch_s, torch::Tensor scratch_a, torch::Tensor dq_hv,
  torch::Tensor dk_hv, torch::Tensor dv, torch::Tensor dg, torch::Tensor dbeta, torch::Tensor dstate,
  int64_t interval, int64_t nchunks);

void gdn_conv_backward_cuda(
  torch::Tensor x, torch::Tensor weight, c10::optional<torch::Tensor> bias, torch::Tensor state,
  torch::Tensor cu_seqlens, torch::Tensor slots, torch::Tensor dout, torch::Tensor dnew_state_f32,
  torch::Tensor dacc, torch::Tensor dx, torch::Tensor dstate, torch::Tensor dweight_f32,
  torch::Tensor dbias_f32, bool silu, int64_t product_round);

void gdn_gates_l2norm_backward_cuda(
  torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
  torch::Tensor dt_bias, torch::Tensor dq, torch::Tensor dk, torch::Tensor dg, torch::Tensor dbeta,
  torch::Tensor dqkv, torch::Tensor da, torch::Tensor db, torch::Tensor dA_rows,
  torch::Tensor ddt_rows, int64_t heads, int64_t head_dim, double scale, bool normalize);

void gdn_recurrence_token_serial_cuda(
  torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
  torch::Tensor state, torch::Tensor cu_seqlens, torch::Tensor slots, torch::Tensor out,
  torch::Tensor new_state, torch::Tensor ckpt, int64_t interval, int64_t nchunks);

// The backward kernels read raw pointers: every tensor must be a contiguous CUDA tensor on the
// device of the first input.
static void gdn_check_on(const torch::Tensor& x, const torch::Device& device, const char* name) {
  rmsnorm_check_input(x, name);
  TORCH_CHECK(x.device() == device, name, " must be on the device of the first input");
}

// Deterministic backward of the token-serial recurrence (RFC #954 row 21). Needs the checkpoints of
// gdn_recurrence_token_serial(..., ckpt_interval). v and dout are widened to FP32 by the caller.
// Returns {dq_hv, dk_hv [T, HV, K] (per value head), dv [T, HV, V], dg, dbeta [T, HV], dstate
// [slots, HV, V, K]} all FP32; dstate passes dnew_state through for untouched slots.
std::vector<torch::Tensor> gdn_recurrence_backward(
  torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
  torch::Tensor dout, torch::Tensor ckpt, c10::optional<torch::Tensor> dnew_state,
  torch::Tensor cu_seqlens, torch::Tensor slots, int64_t interval)
{
  for (const auto& t : {std::make_pair(q, "q"), std::make_pair(k, "k"), std::make_pair(v, "v"),
                        std::make_pair(g, "g"), std::make_pair(beta, "beta"),
                        std::make_pair(dout, "dout"), std::make_pair(ckpt, "ckpt"),
                        std::make_pair(cu_seqlens, "cu_seqlens"), std::make_pair(slots, "slots")}) {
    rmsnorm_check_input(t.first, t.second);
    TORCH_CHECK(t.first.is_contiguous(), t.second, " must be contiguous");
  }
  for (const auto& t : {k, v, g, beta, dout, ckpt, cu_seqlens, slots}) {
    TORCH_CHECK(t.device() == q.device(), "all inputs must be on the device of q");
  }
  TORCH_CHECK(q.dim() == 3 && q.size(1) > 0 && q.sizes() == k.sizes() && v.dim() == 3 &&
              v.size(0) == q.size(0) && v.size(1) > 0 && v.size(2) == q.size(2) &&
              v.size(1) % q.size(1) == 0,
              "q and k must be [T, H, K], v must be [T, HV, K] with HV a positive multiple of H");
  TORCH_CHECK(g.dim() == 2 && g.sizes() == beta.sizes() && g.size(0) == v.size(0) &&
              g.size(1) == v.size(1), "g and beta must be [T, HV]");
  TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
              g.scalar_type() == torch::kFloat32 && beta.scalar_type() == torch::kFloat32,
              "q, k, g and beta must be FP32");
  TORCH_CHECK(q.size(2) == 128 && v.size(2) == 128, "the recurrence backward supports K = V = 128");
  TORCH_CHECK(v.scalar_type() == torch::kFloat32 && dout.scalar_type() == torch::kFloat32 &&
              dout.sizes() == v.sizes(), "v and dout must be FP32 [T, HV, V]");
  TORCH_CHECK(dnew_state.has_value(), "dnew_state is required; pass zeros for a final-state gradient of 0");
  const int64_t tokens = v.size(0), hv = v.size(1);
  TORCH_CHECK(dnew_state->is_cuda() && dnew_state->device() == q.device() && dnew_state->dim() == 4 &&
              dnew_state->size(1) == hv && dnew_state->size(2) == v.size(2) &&
              dnew_state->size(3) == q.size(2), "dnew_state must be [slots, HV, V, K] on the device of q");
  TORCH_CHECK(interval > 0, "interval must be positive");
  const int64_t max_len = gdn_check_packing(cu_seqlens, slots, tokens, dnew_state->size(0));
  const int64_t nchunks = (max_len + interval - 1) / interval;
  TORCH_CHECK(ckpt.dim() == 5 && ckpt.size(0) == slots.size(0) && ckpt.size(1) == nchunks &&
              ckpt.size(2) == hv && ckpt.size(3) == v.size(2) && ckpt.size(4) == q.size(2),
              "ckpt must be [N, ceil(max_len / interval), HV, V, K]");
  TORCH_CHECK(ckpt.scalar_type() == torch::kFloat32 || ckpt.scalar_type() == torch::kBFloat16,
              "ckpt must be FP32 or BF16");
  auto f32 = q.options().dtype(torch::kFloat32);
  auto dq_hv = torch::empty({tokens, hv, q.size(2)}, f32);
  auto dk_hv = torch::empty({tokens, hv, q.size(2)}, f32);
  auto dv = torch::empty(v.sizes(), f32);
  auto dg = torch::empty({tokens, hv}, f32);
  auto dbeta = torch::empty({tokens, hv}, f32);
  c10::optional<torch::Tensor> dnew = dnew_state->to(torch::kFloat32).contiguous();
  torch::Tensor dstate = dnew->clone(at::MemoryFormat::Contiguous);
  auto scratch_s = torch::empty({slots.size(0) * hv, interval, v.size(2), q.size(2)}, f32);
  auto scratch_a = torch::empty({slots.size(0) * hv, interval, v.size(2)}, f32);
  gdn_recurrence_backward_cuda(q, k, v, g, beta, dout, ckpt, dnew, cu_seqlens, slots, scratch_s,
                               scratch_a, dq_hv, dk_hv, dv, dg, dbeta, dstate, interval, nchunks);
  return {dq_hv, dk_hv, dv, dg, dbeta, dstate};
}

// Deterministic backward of the packed causal conv (RFC #954 row 21).
// Returns {dx [T, C] (x dtype), dstate (state dtype, pass-through for untouched slots),
// dweight [C, W] FP32, dbias [C] FP32}; the caller casts dweight / dbias to the weight dtype.
std::vector<torch::Tensor> gdn_conv_backward(
  torch::Tensor x, torch::Tensor weight, c10::optional<torch::Tensor> bias, torch::Tensor state,
  torch::Tensor cu_seqlens, torch::Tensor slots, torch::Tensor dout,
  c10::optional<torch::Tensor> dnew_state, bool silu)
{
  rmsnorm_check_input(x, "x");
  gdn_check_on(weight, x.device(), "weight");
  gdn_check_on(state, x.device(), "state");
  gdn_check_on(cu_seqlens, x.device(), "cu_seqlens");
  gdn_check_on(slots, x.device(), "slots");
  gdn_check_on(dout, x.device(), "dout");
  for (const auto& t : {std::make_pair(x, "x"), std::make_pair(weight, "weight"),
                        std::make_pair(state, "state")}) {
    TORCH_CHECK(t.first.scalar_type() == torch::kFloat32 ||
                t.first.scalar_type() == torch::kBFloat16 || t.first.scalar_type() == torch::kHalf,
                t.second, " must be FP32, BF16 or FP16");
  }
  TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && state.dim() == 3 && weight.size(0) == x.size(1) &&
              state.size(1) == x.size(1) && state.size(2) == weight.size(1) - 1,
              "expected x [T, C], weight [C, W] and state [slots, C, W - 1]");
  TORCH_CHECK(dout.sizes() == x.sizes() && dout.scalar_type() == x.scalar_type(), "dout must match x");
  if (bias.has_value()) {
    gdn_check_on(*bias, x.device(), "bias");
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == x.size(1) &&
                bias->scalar_type() == weight.scalar_type(), "bias must be [C] with the weight dtype");
  }
  TORCH_CHECK(!dnew_state.has_value() ||
              (dnew_state->device() == x.device() && dnew_state->sizes() == state.sizes()),
              "dnew_state must match the state bank");
  gdn_check_packing(cu_seqlens, slots, x.size(0), state.size(0));
  const auto promoted = at::promote_types(state.scalar_type(), weight.scalar_type());
  int64_t product_round = 0;
  if (promoted == torch::kBFloat16) product_round = 1;
  else if (promoted == torch::kHalf) product_round = 2;
  auto f32 = x.options().dtype(torch::kFloat32);
  torch::Tensor dnew_f32 = dnew_state.has_value() ? dnew_state->to(torch::kFloat32).contiguous()
                                                  : torch::zeros(state.sizes(), f32);
  torch::Tensor dstate = dnew_state.has_value() ? dnew_state->to(state.scalar_type()).clone(at::MemoryFormat::Contiguous)
                                                : torch::zeros_like(state);
  auto dacc = torch::empty(x.sizes(), f32);
  auto dx = torch::empty_like(x);
  auto dweight = torch::zeros({weight.size(0), weight.size(1)}, f32);
  auto dbias = torch::zeros({weight.size(0)}, f32);
  gdn_conv_backward_cuda(x, weight, bias, state, cu_seqlens, slots, dout, dnew_f32, dacc, dx, dstate,
                         dweight, dbias, silu, product_round);
  return {dx, dstate, dweight, dbias};
}

// Backward of the gates and the Q/K L2 norm (RFC #954 row 21). Returns {dqkv [T, W] (q / k segments
// filled, v segment zero), da, db, dA_rows [T, HV] FP32, ddt_rows [T, HV] FP32}; the caller folds
// the two row tensors over tokens (ascending left fold) into dA_log and ddt_bias.
std::vector<torch::Tensor> gdn_gates_l2norm_backward(
  torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
  torch::Tensor dt_bias, torch::Tensor dq, torch::Tensor dk, torch::Tensor dg, torch::Tensor dbeta,
  int64_t heads, int64_t head_dim, double scale, bool normalize)
{
  rmsnorm_check_input(mixed_qkv, "mixed_qkv");
  const auto device = mixed_qkv.device();
  gdn_check_on(a, device, "a");
  gdn_check_on(b, device, "b");
  gdn_check_on(A_log, device, "A_log");
  gdn_check_on(dt_bias, device, "dt_bias");
  gdn_check_on(dq, device, "dq");
  gdn_check_on(dk, device, "dk");
  gdn_check_on(dg, device, "dg");
  gdn_check_on(dbeta, device, "dbeta");
  TORCH_CHECK(mixed_qkv.dim() == 2 && a.dim() == 2 && a.sizes() == b.sizes() &&
              a.size(0) == mixed_qkv.size(0), "mixed_qkv must be [T, W] and a / b must be [T, HV]");
  TORCH_CHECK(A_log.dim() == 1 && A_log.size(0) == a.size(1) && dt_bias.sizes() == A_log.sizes() &&
              A_log.scalar_type() == dt_bias.scalar_type(), "A_log and dt_bias must be [HV] of one dtype");
  TORCH_CHECK(a.scalar_type() == mixed_qkv.scalar_type() && b.scalar_type() == mixed_qkv.scalar_type(),
              "a and b must have the dtype of mixed_qkv");
  for (const auto& t : {std::make_pair(mixed_qkv, "mixed_qkv"), std::make_pair(A_log, "A_log")}) {
    TORCH_CHECK(t.first.scalar_type() == torch::kFloat32 ||
                t.first.scalar_type() == torch::kBFloat16 || t.first.scalar_type() == torch::kHalf,
                t.second, " must be FP32, BF16 or FP16");
  }
  TORCH_CHECK(heads > 0 && head_dim > 0 && mixed_qkv.size(1) == (2 * heads + a.size(1)) * head_dim,
              "mixed_qkv width must be 2*H*K + HV*K");
  TORCH_CHECK(dq.dim() == 3 && dq.size(0) == a.size(0) && dq.size(1) == heads && dq.size(2) == head_dim &&
              dk.sizes() == dq.sizes() && dg.sizes() == a.sizes() && dbeta.sizes() == a.sizes(),
              "dq / dk must be [T, H, K] and dg / dbeta [T, HV]");
  TORCH_CHECK(dq.scalar_type() == torch::kFloat32 && dk.scalar_type() == torch::kFloat32 &&
              dg.scalar_type() == torch::kFloat32 && dbeta.scalar_type() == torch::kFloat32,
              "gradients must be FP32");
  auto f32 = mixed_qkv.options().dtype(torch::kFloat32);
  auto dqkv = torch::zeros_like(mixed_qkv);
  auto da = torch::empty_like(a);
  auto db = torch::empty_like(b);
  auto dA_rows = torch::empty(a.sizes(), f32);
  auto ddt_rows = torch::empty(a.sizes(), f32);
  gdn_gates_l2norm_backward_cuda(mixed_qkv, a, b, A_log, dt_bias, dq, dk, dg, dbeta, dqkv, da, db,
                                 dA_rows, ddt_rows, heads, head_dim, scale, normalize);
  return {dqkv, da, db, dA_rows, ddt_rows};
}

// Gated DeltaNet FP32 token-serial canonical recurrence (RFC #954 row 20).
// q, k [T, H, K] FP32 (normalized, q scaled); v [T, HV, V] (FP32 / BF16 / FP16); g, beta [T, HV] FP32;
// state [slots, HV, V, K] (FP32 or BF16, V-major); cu_seqlens [N + 1] int32; slots [N] int64.
// Returns {out [T, HV, V] (FP32 if out_fp32 else the dtype of v), new_state (out of place), ckpt}.
// ckpt_interval > 0 also saves the state before token j * interval of every sequence, as
// [N, ceil(max_len / interval), HV, V, K] in the state dtype (row 21 backward); 0 gives an empty ckpt.
std::vector<torch::Tensor> gdn_recurrence_token_serial(
  torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
  torch::Tensor state, torch::Tensor cu_seqlens, torch::Tensor slots, bool out_fp32,
  int64_t ckpt_interval)
{
  for (const auto& t : {std::make_pair(q, "q"), std::make_pair(k, "k"), std::make_pair(v, "v"),
                        std::make_pair(g, "g"), std::make_pair(beta, "beta"),
                        std::make_pair(state, "state"), std::make_pair(cu_seqlens, "cu_seqlens"),
                        std::make_pair(slots, "slots")}) {
    rmsnorm_check_input(t.first, t.second);
    TORCH_CHECK(t.first.is_contiguous(), t.second, " must be contiguous");
    TORCH_CHECK(t.first.device() == q.device(), t.second, " must be on the device of q");
  }
  TORCH_CHECK(q.dim() == 3 && q.size(1) > 0 && q.sizes() == k.sizes() && q.scalar_type() == torch::kFloat32 &&
              k.scalar_type() == torch::kFloat32, "q and k must be FP32 [T, H, K]");
  TORCH_CHECK(v.dim() == 3 && v.size(0) == q.size(0) && v.size(1) > 0 && v.size(1) % q.size(1) == 0 &&
              v.size(2) == q.size(2), "v must be [T, HV, V] with V == K and HV a multiple of H");
  TORCH_CHECK(g.sizes() == beta.sizes() && g.dim() == 2 && g.size(0) == v.size(0) &&
              g.size(1) == v.size(1) && g.scalar_type() == torch::kFloat32 &&
              beta.scalar_type() == torch::kFloat32, "g and beta must be FP32 [T, HV]");
  TORCH_CHECK(state.dim() == 4 && state.size(1) == v.size(1) && state.size(2) == v.size(2) &&
              state.size(3) == q.size(2), "state must be [slots, HV, V, K]");
  TORCH_CHECK(state.scalar_type() == torch::kFloat32 || state.scalar_type() == torch::kBFloat16,
              "state must be FP32 or BF16");
  TORCH_CHECK(cu_seqlens.scalar_type() == torch::kInt32 && cu_seqlens.dim() == 1 &&
              slots.scalar_type() == torch::kInt64 && slots.dim() == 1 &&
              slots.size(0) + 1 == cu_seqlens.size(0), "cu_seqlens int32 [N + 1], slots int64 [N]");
  TORCH_CHECK(q.size(0) == 0 || slots.size(0) > 0, "tokens need at least one sequence");
  const int64_t max_len = gdn_check_packing(cu_seqlens, slots, q.size(0), state.size(0));
  auto out = torch::empty(v.sizes(), v.options().dtype(out_fp32 ? torch::kFloat32 : v.scalar_type()));
  auto new_state = state.clone();
  torch::Tensor ckpt = torch::empty({0}, state.options());
  int64_t nchunks = 0;
  if (ckpt_interval > 0) {
    nchunks = (max_len + ckpt_interval - 1) / ckpt_interval;
    ckpt = torch::zeros({slots.size(0), nchunks, v.size(1), v.size(2), q.size(2)}, state.options());
  }
  gdn_recurrence_token_serial_cuda(q, k, v, g, beta, state, cu_seqlens, slots, out, new_state, ckpt,
                                   ckpt_interval, nchunks);
  return {out, new_state, ckpt};
}

// Deterministic standard-softmax attention (issue #147)
std::vector<torch::Tensor> deterministic_attention_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    bool causal,
    double scale,
    torch::optional<torch::Tensor> key_padding_mask);

std::vector<torch::Tensor> deterministic_attention_backward(
    torch::Tensor grad_output,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor P,
    bool causal,
    double scale,
    torch::optional<torch::Tensor> key_padding_mask);

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
// Strict D256 / GQA-6 paged attention core (Qwen3.8-27B, RFC #954 row 14)
std::vector<torch::Tensor> deterministic_attention_d256_forward(
    torch::Tensor q,
    torch::Tensor k_pages,
    torch::Tensor v_pages,
    torch::Tensor page_table,
    torch::Tensor token_req,
    torch::Tensor token_pos,
    bool output_fp32);

std::vector<torch::Tensor> deterministic_attention_d256_backward(
    torch::Tensor grad_output,
    torch::Tensor q,
    torch::Tensor k_pages,
    torch::Tensor v_pages,
    torch::Tensor page_table,
    torch::Tensor token_req,
    torch::Tensor token_pos,
    torch::Tensor query_start,
    torch::Tensor seq_lens,
    torch::Tensor jobs,
    torch::Tensor state);
#endif

#if defined(KERNEL_ALIGN_WITH_ROCM)
torch::Tensor deterministic_rope_apply_rocm(
    torch::Tensor x,
    torch::Tensor cos,
    torch::Tensor sin,
    double sin_sign);
torch::Tensor deterministic_rope_apply_token_major_rocm(
    torch::Tensor x,
    torch::Tensor positions,
    torch::Tensor cos,
    torch::Tensor sin,
    int64_t head_dim,
    double sin_sign);
#endif

#if !defined(USE_ROCM)
// Prefix-Shared Attention Declarations & Wrappers (NVIDIA PTX only).

void prefix_shared_attention_forward(
  const __nv_bfloat16 *Q,  // [bs, G, len_q, DIM]
  const __nv_bfloat16 *K,  // [bs, len_kv, DIM]
  const __nv_bfloat16 *V,  // [bs, len_kv, DIM]
  __nv_bfloat16 *O,        // [bs, G, len_q, DIM]
  int bs,
  int G,
  int len_q,
  int len_kv,
  int dim);

at::Tensor prefix_shared_attention(
  const at::Tensor& Q,
  const at::Tensor& K,
  const at::Tensor& V)
{
  TORCH_CHECK(Q.dim() == 4, "Q must be [bs, G, len_q, DIM]");
  TORCH_CHECK(K.dim() == 3, "K must be [bs, len_kv, DIM]");
  TORCH_CHECK(V.dim() == 3, "V must be [bs, len_kv, DIM]");

  TORCH_CHECK(Q.dtype() == torch::kBFloat16, "Only BFloat16 is supported");
  TORCH_CHECK(Q.is_cuda() && Q.is_contiguous(), "Tensors must be CUDA and contiguous");
  TORCH_CHECK(K.is_cuda() && K.is_contiguous(), "Tensors must be CUDA and contiguous");
  TORCH_CHECK(V.is_cuda() && V.is_contiguous(), "Tensors must be CUDA and contiguous");

  const int bs = Q.size(0);
  const int G = Q.size(1);
  const int len_q = Q.size(2);
  const int dim = Q.size(3);
  const int len_kv = K.size(1);

  at::Tensor O = at::empty_like(Q);

  auto Q_ptr = reinterpret_cast<const __nv_bfloat16 *>(Q.data_ptr());
  auto K_ptr = reinterpret_cast<const __nv_bfloat16 *>(K.data_ptr());
  auto V_ptr = reinterpret_cast<const __nv_bfloat16 *>(V.data_ptr());
  auto O_ptr = reinterpret_cast<__nv_bfloat16 *>(O.data_ptr());

  prefix_shared_attention_forward(Q_ptr, K_ptr, V_ptr, O_ptr, bs, G, len_q, len_kv, dim);

  return O;
}
#endif
#endif

#if defined(KERNEL_ALIGN_WITH_CUDA)
// DSv4 per-token-group FP8 activation quantization (csrc/cuda/quant/fp8_group_quant.cu)
std::vector<torch::Tensor> fp8_group_quant_forward(torch::Tensor x, bool scale_ue8m0);
std::vector<torch::Tensor> fp8_group_quant_tokens_forward(torch::Tensor x, bool scale_ue8m0);
// DSv4 indexer query RoPE + FP8 quant (csrc/cuda/indexer/indexer_q_rope_fp8.cu)
std::vector<torch::Tensor> indexer_q_rope_fp8_forward(torch::Tensor q, torch::Tensor positions,
                                                      torch::Tensor cos_sin_cache,
                                                      torch::Tensor weights, double softmax_scale,
                                                      double head_scale);
// DSv4 indexer compressor (csrc/cuda/compressor/compress_fp8.cu)
void compress_indexer_fp8_cuda(torch::Tensor state_cache, torch::Tensor block_table,
                               torch::Tensor token_to_req, torch::Tensor positions,
                               torch::Tensor rms_weight, double eps,
                               torch::Tensor cos_sin_cache, torch::Tensor k_cache,
                               int64_t k_block_size, torch::Tensor k_slots, int64_t ratio,
                               bool overlap);
void compress_main_ds_mla_cuda(torch::Tensor state_cache, torch::Tensor block_table,
                               torch::Tensor token_to_req, torch::Tensor positions,
                               torch::Tensor rms_weight, double eps,
                               torch::Tensor cos_sin_cache, torch::Tensor k_cache,
                               int64_t k_block_size, torch::Tensor k_slots, int64_t ratio);
void dsv41_compress_main(torch::Tensor state_cache, torch::Tensor block_table,
                         torch::Tensor token_to_req, torch::Tensor positions,
                         torch::Tensor rms_weight, double eps, torch::Tensor cos_sin_cache,
                         torch::Tensor k_cache, int64_t k_block_size, torch::Tensor k_slots,
                         int64_t ratio, std::optional<torch::Tensor> latent);
void dsv41_store_rows(torch::Tensor rows, torch::Tensor positions, torch::Tensor rms_weight,
                      double eps, torch::Tensor cos_sin_cache, torch::Tensor k_cache,
                      int64_t k_block_size, torch::Tensor k_slots, int64_t ratio,
                      std::optional<torch::Tensor> latent);
// DSv4 attention query / output side (csrc/cuda/attention/dsv4_qo.cu)
torch::Tensor dsv41_q_rope_kv_insert(torch::Tensor q, torch::Tensor kv, torch::Tensor positions,
                                     torch::Tensor cos_sin_cache, torch::Tensor cache,
                                     int64_t cache_block_size, torch::Tensor slots,
                                     int64_t padded_heads);
torch::Tensor dsv4_q_norm_rope_kv_insert(torch::Tensor q, torch::Tensor kv,
                                         torch::Tensor positions, torch::Tensor cos_sin_cache,
                                         torch::Tensor cache, int64_t cache_block_size,
                                         torch::Tensor slots, int64_t padded_heads, double eps);
std::vector<torch::Tensor> dsv4_inv_rope_fp8(torch::Tensor o, torch::Tensor positions,
                                             torch::Tensor cos_sin_cache, int64_t groups);
// DSv4 cache helpers (csrc/cuda/attention/dsv4_cache.cu)
void dsv4_ds_mla_gather(torch::Tensor cache, int64_t block_size, torch::Tensor slots,
                        torch::Tensor out);
void dsv4_save_states(torch::Tensor kv, torch::Tensor score, torch::Tensor ape,
                      torch::Tensor positions, torch::Tensor state, torch::Tensor slots);
// DSv4 selected-token log-probability (csrc/cuda/logprob/dsv4_logprob.cu)
std::vector<torch::Tensor> dsv4_logprob_tile_stats(torch::Tensor z, int64_t tile_len,
                                                   double temperature);
std::vector<torch::Tensor> dsv4_logprob_merge(torch::Tensor m, torch::Tensor s, torch::Tensor zt,
                                              double temperature);
torch::Tensor dsv4_logprob_backward(torch::Tensor z, torch::Tensor targets, torch::Tensor lse,
                                    torch::Tensor grad, double temperature, int64_t col_offset);
// DSv4 mHC (csrc/cuda/mhc/dsv4_mhc.cu)
std::vector<torch::Tensor> dsv4_mhc_pre(torch::Tensor res, torch::Tensor pmix, torch::Tensor pss,
                                        torch::Tensor scale, torch::Tensor base, double rms_eps,
                                        double eps, int64_t iters, double post_mult,
                                        std::optional<torch::Tensor> norm_weight, double norm_eps);
std::vector<torch::Tensor> dsv4_mhc_head(torch::Tensor res, torch::Tensor pmix, torch::Tensor pss,
                                         torch::Tensor scale, torch::Tensor base, double rms_eps,
                                         double eps, std::optional<torch::Tensor> norm_weight,
                                         double norm_eps);
torch::Tensor dsv4_mhc_post(torch::Tensor x, torch::Tensor res, torch::Tensor post,
                            torch::Tensor comb);
std::vector<torch::Tensor> dsv4_mhc_post_backward(torch::Tensor dnew, torch::Tensor x,
                                                  torch::Tensor res, torch::Tensor post,
                                                  torch::Tensor comb, bool bf16_out);
torch::Tensor dsv4_mhc_pre_backward(torch::Tensor dy, torch::Tensor dpost, torch::Tensor dcomb,
                                    torch::Tensor res, torch::Tensor fn, torch::Tensor scale,
                                    torch::Tensor base, torch::Tensor raw, torch::Tensor ss,
                                    double rms_eps, double eps, int64_t iters, double post_mult,
                                    std::optional<torch::Tensor> norm_weight, double norm_eps,
                                    bool bf16_out);
torch::Tensor dsv4_mhc_head_backward(torch::Tensor dy, torch::Tensor res, torch::Tensor fn,
                                     torch::Tensor scale, torch::Tensor base, torch::Tensor raw,
                                     torch::Tensor ss, double rms_eps, double eps,
                                     std::optional<torch::Tensor> norm_weight, double norm_eps,
                                     bool bf16_out);
// DSv4.1 mHC (dsv41-mhc-v1, same file)
std::vector<torch::Tensor> dsv41_mhc_pre(torch::Tensor res, torch::Tensor pmix,
                                         torch::Tensor pss, torch::Tensor scale,
                                         torch::Tensor base, double rms_eps, double eps,
                                         int64_t iters, double post_mult,
                                         std::optional<torch::Tensor> pre_in,
                                         std::optional<torch::Tensor> norm_weight,
                                         double norm_eps);
torch::Tensor dsv41_mhc_collapse(torch::Tensor res, torch::Tensor pre,
                                 std::optional<torch::Tensor> norm_weight, double norm_eps);
std::vector<torch::Tensor> dsv41_mhc_pre_backward(
    torch::Tensor dy, torch::Tensor dpost, torch::Tensor dcomb, torch::Tensor dpre_out,
    torch::Tensor res, torch::Tensor fn, torch::Tensor scale, torch::Tensor base,
    torch::Tensor raw, torch::Tensor ss, std::optional<torch::Tensor> pre_in, double rms_eps,
    double eps, int64_t iters, double post_mult, std::optional<torch::Tensor> norm_weight,
    double norm_eps, bool bf16_out);
std::vector<torch::Tensor> dsv41_mhc_collapse_backward(torch::Tensor dy, torch::Tensor res,
                                                       torch::Tensor pre,
                                                       std::optional<torch::Tensor> norm_weight,
                                                       double norm_eps, bool bf16_out);
// DSv4.1 Engram gate (csrc/cuda/engram/dsv41_engram.cu)
std::vector<torch::Tensor> dsv41_engram_gate(torch::Tensor x, torch::Tensor kv, torch::Tensor qw,
                                             torch::Tensor kw, std::optional<torch::Tensor> mask,
                                             double eps, double clamp);
torch::Tensor dsv41_engram_gate_backward(torch::Tensor dout, torch::Tensor x, torch::Tensor kv,
                                         torch::Tensor qw, torch::Tensor kw,
                                         std::optional<torch::Tensor> mask, double eps,
                                         double clamp, bool bf16_out);
// DSv4 MoE router (csrc/cuda/router/dsv4_router.cu)
void dsv4_router_topk(torch::Tensor logits, std::optional<torch::Tensor> bias,
                      std::optional<torch::Tensor> input_ids, std::optional<torch::Tensor> tid2eid,
                      double routed_scaling_factor, torch::Tensor weights, torch::Tensor ids);
void dsv4_router_backward_dx(torch::Tensor logits, torch::Tensor ids, torch::Tensor d_weights,
                             torch::Tensor gate_weight, double routed_scaling_factor,
                             torch::Tensor dx);
// P5-1 MXFP8 activation quantization (csrc/cuda/moe/mxfp8_act_quant.cu)
std::vector<torch::Tensor> mxfp8_act_quant_forward_cuda(torch::Tensor x, bool check_finite);
torch::Tensor mxfp8_act_quant_ste_backward_cuda(torch::Tensor dy);
// DSv4 attention backward helpers (csrc/cuda/attention/dsv4_attn_bwd.cu)
void dsv4_norm_rope_backward(torch::Tensor dy, c10::optional<torch::Tensor> src_rows,
                             c10::optional<torch::Tensor> x, c10::optional<torch::Tensor> w,
                             c10::optional<torch::Tensor> positions, int64_t heads,
                             c10::optional<torch::Tensor> cos_sin, int64_t rope_sign, bool norm,
                             double eps, int64_t rows, torch::Tensor out, int64_t out_heads);
void dsv4_compressor_backward(torch::Tensor score, torch::Tensor ape, torch::Tensor d_src,
                              torch::Tensor meta, torch::Tensor norm_w, torch::Tensor cos_sin,
                              int64_t ratio, double eps, torch::Tensor d_score);
// P5 routed experts: standalone clamp-SwiGLU * p_s -> MXFP8 (csrc/cuda/moe/moe_swiglu_quant.cu)
std::vector<torch::Tensor> moe_swiglu_quant(torch::Tensor z, torch::Tensor p_s,
                                            c10::optional<torch::Tensor> z_add,
                                            c10::optional<torch::Tensor> token);
// DSv4 MoE route plan (csrc/cuda/moe/moe_route_plan.cu)
std::vector<torch::Tensor> moe_route_plan(torch::Tensor ids, int64_t num_experts);
// DSv4 MoE combine / backward fan-in (csrc/cuda/moe/moe_slot_sum.cu)
void moe_slot_sum(torch::Tensor rows, torch::Tensor inv, std::optional<torch::Tensor> shared,
                  std::optional<torch::Tensor> residual, torch::Tensor out);
// DSv4 indexer stable per-row top-k (csrc/cuda/topk/stable_topk.cu)
void stable_topk_per_row_out(torch::Tensor logits, torch::Tensor row_starts,
                             torch::Tensor row_ends, torch::Tensor indices, int64_t top_k,
                             int64_t threads);
// DSv4 shared-expert clamped SwiGLU (csrc/cuda/activation/silu_and_mul_clamp.cu)
std::vector<torch::Tensor> silu_and_mul_clamp_quant_forward(torch::Tensor z, double limit,
                                                            bool scale_ue8m0, bool write_h);
torch::Tensor silu_and_mul_clamp_backward_cuda(torch::Tensor dh, torch::Tensor z, double limit);
#endif

// PyBind11 Module Registration
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "RL-Kernel High-Performance Operator Extension Library";

    m.def("fused_logp", &fused_logp_forward, "Fused logp forward fallback");
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    m.def("fused_logp_backward", &fused_logp_backward,
          "Fused logp dlogits = grad * (one_hot - softmax), consistent with fused_logp");
    m.def("ordered_logp_merge", &ordered_logp_merge, "Rank-ordered FP32 logp merge");
#endif

#if defined(KERNEL_ALIGN_WITH_CUDA)
    m.def("fp8_group_quant_forward", &fp8_group_quant_forward,
          "Per-token 1x128 FP8 E4M3 quantization with DeepGEMM-layout FP32 scales");
    m.def("fp8_group_quant_tokens_forward", &fp8_group_quant_tokens_forward,
          "Token-direction 128-group FP8 quantization of x.T for wgrad");
    m.def("indexer_q_rope_fp8_forward", &indexer_q_rope_fp8_forward,
          "DSv4 indexer Q: RoPE + per-(token, head) FP8 quant, vLLM CuTe-DSL numerics");
    m.def("compress_indexer_fp8", &compress_indexer_fp8_cuda,
          "DSv4 indexer compressor: window softmax, RMSNorm, RoPE, FP8 entry into the K cache");
    m.def("compress_main_ds_mla", &compress_main_ds_mla_cuda,
          "DSv4 main-KV compressor (C4/C128): fp8_ds_mla entries into the paged KV cache");
    m.def("dsv41_compress_main", &dsv41_compress_main,
          "DSv4.1 main-KV compressor at ratio 2 into fp8_ds_mla (+ optional pre-RoPE latent)");
    m.def("dsv41_store_rows", &dsv41_store_rows,
          "DSv4.1 unpooled entries (ratio-1 main KV or indexer K): row -> RMSNorm -> RoPE -> FP8");
    m.def("dsv41_q_rope_kv_insert", &dsv41_q_rope_kv_insert,
          "DSv4.1 q RoPE (padded heads, no q-norm) and KV RoPE + fp8_ds_mla insert");
    m.def("dsv4_q_norm_rope_kv_insert", &dsv4_q_norm_rope_kv_insert,
          "DSv4 q-norm + RoPE (padded heads) and KV RoPE + fp8_ds_mla insert");
    m.def("dsv4_inv_rope_fp8", &dsv4_inv_rope_fp8,
          "DSv4 attention output: inverse RoPE + per-group FP8 A operands for wo_a");
    m.def("dsv4_ds_mla_gather", &dsv4_ds_mla_gather,
          "DSv4: dequantize fp8_ds_mla cache entries by slot into BF16 rows");
    m.def("dsv4_save_states", &dsv4_save_states,
          "DSv4 compressor: write [kv | score + ape] state rows by slot");
    m.def("dsv4_logprob_tile_stats", &dsv4_logprob_tile_stats,
          "DSv4 logprob (dsv4-logprob-v1): FP32 logits -> per-tile (max, sumexp) [n, tiles]");
    m.def("dsv4_logprob_merge", &dsv4_logprob_merge,
          "DSv4 logprob: 64 tile partials + target logits -> (logp, lse)");
    m.def("dsv4_logprob_backward", &dsv4_logprob_backward,
          "DSv4 logprob backward: dL/dlogits as BF16 from (logits, targets, lse, dL/dlogp)");
    m.def("dsv4_mhc_pre", &dsv4_mhc_pre,
          "DSv4 mHC pre (dsv4-mhc-v1): residual + GEMM partials -> (y, post, comb, raw, ss)");
    m.def("dsv4_mhc_head", &dsv4_mhc_head, "DSv4 mHC head: residual + GEMM partials -> (y, raw, ss)");
    m.def("dsv4_mhc_post", &dsv4_mhc_post, "DSv4 mHC post: (x, residual, post, comb) -> residual");
    m.def("dsv4_mhc_post_backward", &dsv4_mhc_post_backward,
          "DSv4 mHC post backward -> (dx, d_residual, d_post, d_comb)");
    m.def("dsv4_mhc_pre_backward", &dsv4_mhc_pre_backward,
          "DSv4 mHC pre backward (frozen params) -> d_residual");
    m.def("dsv4_mhc_head_backward", &dsv4_mhc_head_backward,
          "DSv4 mHC head backward (frozen params) -> d_residual");
    m.def("dsv41_mhc_pre", &dsv41_mhc_pre,
          "DSv4.1 mHC delayed pre (dsv41-mhc-v1): mix with pre_in (stream 0 if absent) -> "
          "(y, post, comb, pre_out, raw, ss)");
    m.def("dsv41_mhc_collapse", &dsv41_mhc_collapse,
          "DSv4.1 mHC final collapse: (residual, pre) -> y (normed if a weight is given)");
    m.def("dsv41_mhc_pre_backward", &dsv41_mhc_pre_backward,
          "DSv4.1 mHC delayed pre backward (frozen params) -> (d_residual, d_pre_in)");
    m.def("dsv41_mhc_collapse_backward", &dsv41_mhc_collapse_backward,
          "DSv4.1 mHC collapse backward -> (d_residual, d_pre)");
    m.def("dsv41_engram_gate", &dsv41_engram_gate,
          "DSv4.1 Engram gate (dsv41-engram-v1): streams + wkv rows -> (out, gate)");
    m.def("dsv41_engram_gate_backward", &dsv41_engram_gate_backward,
          "DSv4.1 Engram gate backward (frozen tables / wkv / q / k) -> dX");
    m.def("dsv4_router_topk", &dsv4_router_topk,
          "DSv4 router: sqrt-softplus, top-6 (or hash) routing and scaled weights",
          py::arg("logits"), py::arg("bias"), py::arg("input_ids"), py::arg("tid2eid"),
          py::arg("routed_scaling_factor"), py::arg("weights"), py::arg("ids"));
    m.def("dsv4_router_backward_dx", &dsv4_router_backward_dx,
          "DSv4 router backward: dL/dweights -> dX through the frozen gate (six-row gather)");
    m.def("mxfp8_act_quant_forward", &mxfp8_act_quant_forward_cuda,
          "MXFP8 (E4M3 + block-32 E8M0) activation quantization; "
          "returns {codes, scales, nonfinite_flag}",
          py::arg("x"), py::arg("check_finite") = true);
    m.def("mxfp8_act_quant_ste_backward", &mxfp8_act_quant_ste_backward_cuda,
          "Straight-through estimator backward for mxfp8_act_quant (dX = dY)");
    m.def("dsv4_norm_rope_backward", &dsv4_norm_rope_backward,
          "DSv4 attention backward: (gathered) rows -> RoPE transpose -> RMSNorm backward",
          py::arg("dy"), py::arg("src_rows"), py::arg("x"), py::arg("w"), py::arg("positions"),
          py::arg("heads"), py::arg("cos_sin"), py::arg("rope_sign"), py::arg("norm"),
          py::arg("eps"), py::arg("rows"), py::arg("out"), py::arg("out_heads"));
    m.def("dsv4_compressor_backward", &dsv4_compressor_backward,
          "DSv4 attention backward: main KV compressor, entry grads -> d [wkv | wgate] score",
          py::arg("score"), py::arg("ape"), py::arg("d_src"), py::arg("meta"), py::arg("norm_w"),
          py::arg("cos_sin"), py::arg("ratio"), py::arg("eps"), py::arg("d_score"));
    m.def("moe_swiglu_quant", &moe_swiglu_quant,
          "P5 routed experts: FP32 z -> clamp-SwiGLU * p_s -> (MXFP8 codes, scales, BF16 h), "
          "byte-equal to the fused fc1 epilogue; optional per-token z_add (LoRA fc1 delta)",
          py::arg("z"), py::arg("p_s"), py::arg("z_add") = py::none(),
          py::arg("token") = py::none());
    m.def("moe_route_plan", &moe_route_plan,
          "DSv4 MoE route plan: stable counting sort of (token, slot) pairs by expert"
          " -> (perm, token, inv, expert_offsets)");
    m.def("moe_slot_sum", &moe_slot_sum,
          "DSv4 MoE combine / dX fan-in: slot-ordered FP32 sum + shared + residual",
          py::arg("rows"), py::arg("inv"), py::arg("shared"), py::arg("residual"),
          py::arg("out"));
    m.def("stable_topk_per_row_out", &stable_topk_per_row_out,
          "DSv4 indexer top-k: (score, local index) descending, vLLM ds4_bi order",
          py::arg("logits"), py::arg("row_starts"), py::arg("row_ends"),
          py::arg("indices"), py::arg("top_k"), py::arg("threads") = 0);
    m.def("silu_and_mul_clamp_quant_forward", &silu_and_mul_clamp_quant_forward,
          "vLLM silu_and_mul_with_clamp fused with per-token-group FP8 quantization");
    m.def("silu_and_mul_clamp_backward", &silu_and_mul_clamp_backward_cuda,
          "Deterministic backward of the clamped SwiGLU");
#endif

#if defined(__CUDACC__) || defined(KERNEL_ALIGN_WITH_SM90)
    m.def("fused_logp_sm90", &fused_logp_sm90_forward, "TMA-accelerated Online Softmax Fused LogP");
    m.def("fused_linear_logp_sm90", &fused_linear_logp_sm90_forward,
          "TMA+WGMMA fused linear log-prob (hidden @ W^T -> selected-token logp), SM90; "
          "frozen reduction contract with optional temperature, logits, and real-vocab mask",
          py::arg("hidden"), py::arg("weight"), py::arg("target"),
          py::arg("bias") = py::none(), py::arg("temperature") = py::none(),
          py::arg("return_logits") = false, py::arg("real_vocab_size") = -1);
    m.def("batch_invariant_logp_sm90", &batch_invariant_logp_sm90_forward,
          "TMA online-softmax batch-invariant selected-token log-prob from logits, SM90");
    m.def("fused_linear_logp_sm90_global_target", &fused_linear_logp_sm90_global_target_forward,
          "TMA+WGMMA local-shard target-logit/lse for vocab-parallel linear log-prob, SM90",
          py::arg("hidden"), py::arg("weight"), py::arg("target"),
          py::arg("bias") = py::none(), py::arg("vocab_start_index"),
          py::arg("temperature") = py::none(), py::arg("real_vocab_size") = -1);
    m.def("fused_linear_logp_sm90_backward", &fused_linear_logp_sm90_backward,
          "CUDA fused backward for linear log-prob, SM90 backend");
    m.def("linear_logp_probs_bf16_forward", &linear_logp_probs_bf16_forward,
          "Build bf16 softmax probabilities and selected log-prob from bf16 logits");
    m.def("linear_logp_bf16_forward", &linear_logp_bf16_forward,
          "Build selected log-prob and lse from bf16 logits without saving probabilities");
    m.def("linear_logp_local_probs_bf16_forward", &linear_logp_local_probs_bf16_forward,
          "Build local bf16 softmax probabilities, target logits, and lse from bf16 logits");
    m.def("linear_logp_local_bf16_forward", &linear_logp_local_bf16_forward,
          "Build local target logits and lse from bf16 logits without saving probabilities");
    m.def("linear_logp_top_p_local_bf16_forward",
          &linear_logp_top_p_local_bf16_forward,
          "Build local target logits and lse from a compact top-p replay set");
    m.def("linear_logp_probs_bf16_to_dlogits_", &linear_logp_probs_bf16_to_dlogits_,
          "In-place bf16 probs -> dlogits for selected log-prob backward");
    m.def("linear_logp_local_probs_bf16_to_dlogits_",
          &linear_logp_local_probs_bf16_to_dlogits_,
          "In-place local bf16 probs -> TP dlogits for selected log-prob backward");
    m.def("linear_logp_logits_bf16_to_dlogits", &linear_logp_logits_bf16_to_dlogits,
          "Build bf16 dlogits from bf16 logits and fp32 lse");
    // RoPE rotate-half apply, SM90 (forward and backward share the kernel via sin_sign)
    m.def("rope_apply_sm90", &rope_apply_sm90, "RoPE rotate-half apply (GPT-NeoX), SM90",
          py::arg("x"), py::arg("cos"), py::arg("sin"), py::arg("sin_sign"),
          py::arg("seq_len") = 0, py::arg("heads") = 0);
  m.def("rope_build_cos_sin", &rope_build_cos_sin,
        "Fused fp32 RoPE cos/sin builder (angle = float(pos) * inv_freq)");
  m.def("rope_apply_sm90_inline", &rope_apply_sm90_inline,
        "RoPE rotate-half apply with inline fp32 cos/sin build (SM90)",
        py::arg("x"), py::arg("positions"), py::arg("inv_freq"), py::arg("sin_sign"),
        py::arg("seq_len") = 0, py::arg("heads") = 0);
    m.def("embedding_sm90_forward", &embedding_sm90_forward,
          "Single-card SM90 batch-invariant embedding forward");
    m.def("embedding_sm90_forward_fp32", &embedding_sm90_forward_fp32,
          "Single-card SM90 batch-invariant embedding forward with fp32 output");
    m.def("lm_head_sm90_forward", &lm_head_sm90_forward,
          "Single-card SM90 batch-invariant LM-head forward");
    m.def("lm_head_sm90_forward_fp32", &lm_head_sm90_forward_fp32,
          "Single-card SM90 batch-invariant LM-head forward with fp32 output");
#endif

#if defined(__CUDACC__) || defined(KERNEL_ALIGN_WITH_CUDA) || defined(KERNEL_ALIGN_WITH_ROCM)
    m.def("fused_logp_forward_out", &fused_logp_forward_out, "Fused logp out");
    m.def("fused_logp_forward_fp32", &fused_logp_forward_fp32, "Fused logp fp32");
    m.def("fused_logp_forward_indexed_out", &fused_logp_forward_indexed_out, "Fused logp indexed out");
    m.def("fused_logp_forward_indexed_fp32", &fused_logp_forward_indexed_fp32, "Fused logp indexed fp32");
    m.def("fused_logp_forward_online_out", &fused_logp_forward_online_out, "Fused logp online out");
    m.def("fused_logp_forward_online_fp32", &fused_logp_forward_online_fp32, "Fused logp online fp32");
    m.def("fused_logp_forward_online_indexed_out", &fused_logp_forward_online_indexed_out, "Fused logp online indexed out");
    m.def("fused_logp_forward_online_indexed_fp32", &fused_logp_forward_online_indexed_fp32, "Fused logp online indexed fp32");
    m.def("deterministic_logp", &deterministic_logp_forward, "Batch-invariant deterministic logp");
    m.def("deterministic_logp_forward_out", &deterministic_logp_forward_out, "Batch-invariant deterministic logp out");
    m.def("deterministic_logp_forward_fp32", &deterministic_logp_forward_fp32, "Batch-invariant deterministic logp fp32");
    m.def("deterministic_logp_forward_indexed_out", &deterministic_logp_forward_indexed_out, "Batch-invariant deterministic logp indexed out");
    m.def("deterministic_logp_forward_indexed_fp32", &deterministic_logp_forward_indexed_fp32, "Batch-invariant deterministic logp indexed fp32");
    m.def("deterministic_logp_forward_fp64", &deterministic_logp_forward_fp64,
          "Full-precision FP64 deterministic LogP and optional LSE",
          py::arg("logits"), py::arg("token_ids"), py::arg("row_indices") = py::none(),
          py::arg("save_lse") = false);
    m.def("deterministic_logp_backward_fp64", &deterministic_logp_backward_fp64);
    m.def("deterministic_logp_probability", &deterministic_logp_probability);
    m.def("deterministic_logp_row_sum", &deterministic_logp_row_sum);
    m.def("deterministic_logp_selection", &deterministic_logp_selection);
    m.def("deterministic_logp_triple_backward", &deterministic_logp_triple_backward);
    m.def("deterministic_logp_double_backward", &deterministic_logp_double_backward);
    m.def("deterministic_logp_forward_with_lse", &deterministic_logp_forward_with_lse,
          "Deterministic logp and saved FP32 LSE for autograd",
          py::arg("logits"), py::arg("token_ids"), py::arg("row_indices") = py::none());
    m.def("deterministic_logp_tile_stats", &deterministic_logp_tile_stats,
          "Deterministic local vocab-tile FP32 max and sumexp partials");
    m.def("deterministic_logp_backward", &deterministic_logp_backward,
          "Fused vocab-parallel selected-logprob/LSE backward on the local shard");
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    m.def("hip_deterministic_logp_tile_stats", &hip_deterministic_logp_tile_stats,
          "ROCm-tuned vocab-tile FP32 max and sumexp partials read from the stored shard");
    m.def("hip_deterministic_logp_backward", &hip_deterministic_logp_backward,
          "ROCm fused vocab-parallel selected-logprob/LSE backward on the local shard");
    m.def("hip_sparse_nucleus_logp_forward", &hip_sparse_nucleus_logp_forward,
          "ROCm fixed-binary 128-candidate sparse nucleus logprob forward");
    m.def("hip_replicated_sparse_nucleus_logp", &hip_replicated_sparse_nucleus_logp,
          "ROCm sparse rollout scoring from already replicated raw logits");
    m.def("hip_sparse_nucleus_logp_backward", &hip_sparse_nucleus_logp_backward,
          "ROCm fixed-binary 128-candidate sparse nucleus logprob backward");
#endif

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    // Single-node TP=8 fixed-tree CUDA IPC collectives. ROCm dispatches to
    // the Python RCCL transport implementation instead.
    m.def(
        "deterministic_collective_ipc_meta",
        &deterministic_collective_ipc_meta,
        "Export a CUDA allocation for deterministic collectives");
    m.def(
        "deterministic_collective_create",
        &deterministic_collective_create,
        "Create a single-node TP=8 deterministic collective state");
    m.def(
        "deterministic_collective_destroy",
        &deterministic_collective_destroy,
        "Destroy a deterministic collective state");
    m.def(
        "deterministic_collective_stage",
        &deterministic_collective_stage,
        "Stage one rank's input in symmetric CUDA IPC memory");
    m.def(
        "deterministic_collective_all_reduce",
        &deterministic_collective_all_reduce,
        "Run the TP=8 deterministic fixed-tree all-reduce kernel");
    m.def(
        "deterministic_collective_prepare_staged",
        &deterministic_collective_prepare_staged,
        "Reserve the local IPC payload for direct GEMM output");
    m.def(
        "deterministic_collective_all_reduce_staged",
        &deterministic_collective_all_reduce_staged,
        "Reduce a GEMM result already resident in the local IPC payload");
    m.def(
        "deterministic_collective_all_reduce_fused",
        &deterministic_collective_all_reduce_fused,
        "Run a fused small-message deterministic fixed-tree all-reduce");
    m.def(
        "deterministic_collective_reduce_scatter",
        &deterministic_collective_reduce_scatter,
        "Run the TP=8 deterministic fixed-tree reduce-scatter kernel");
    m.def(
        "deterministic_collective_all_gather",
        &deterministic_collective_all_gather,
        "Run the TP=8 deterministic rank-ordered all-gather kernel");
    m.def(
        "deterministic_collective_all_gather_fused",
        &deterministic_collective_all_gather_fused,
        "Run a fused small-message deterministic rank-ordered all-gather");
    m.def(
        "deterministic_collective_all_gather_many",
        &deterministic_collective_all_gather_many,
        "Gather multiple tensors with one deterministic staging handshake");
#endif

#if defined(KERNEL_ALIGN_WITH_ROCM)
    m.def(
        "deterministic_collective_rocm_all_reduce",
        &deterministic_collective_rocm_all_reduce,
        "Run the ROCm fixed-tree all-reduce kernel");
    m.def(
        "deterministic_collective_rocm_reduce_scatter",
        &deterministic_collective_rocm_reduce_scatter,
        "Run the ROCm fixed-tree reduce-scatter kernel");
    m.def("deterministic_collective_rocm_ipc_meta",
          &deterministic_collective_rocm_ipc_meta,
          "Export a ROCm allocation for IPC deterministic collectives");
    m.def("deterministic_collective_rocm_ipc_allocate",
          &deterministic_collective_rocm_ipc_allocate,
          "Allocate ROCm memory that supports IPC export");
    m.def("deterministic_collective_rocm_ipc_create",
          &deterministic_collective_rocm_ipc_create,
          "Create a ROCm IPC deterministic collective state");
    m.def("deterministic_collective_rocm_ipc_destroy",
          &deterministic_collective_rocm_ipc_destroy,
          "Destroy a ROCm IPC deterministic collective state");
    m.def("deterministic_collective_rocm_ipc_synchronize",
          &deterministic_collective_rocm_ipc_synchronize,
          "Wait until every rank finishes reading ROCm IPC staging");
    m.def("deterministic_collective_rocm_ipc_stage",
          &deterministic_collective_rocm_ipc_stage,
          "Stage an input for ROCm IPC deterministic collectives");
    m.def("deterministic_collective_rocm_ipc_prepare_staged",
          &deterministic_collective_rocm_ipc_prepare_staged,
          "Reserve the direct-output ROCm IPC payload");
    m.def("deterministic_collective_rocm_ipc_all_reduce_staged",
          &deterministic_collective_rocm_ipc_all_reduce_staged,
          "Reduce a result already resident in the ROCm IPC payload");
    m.def("deterministic_collective_rocm_ipc_all_reduce",
          &deterministic_collective_rocm_ipc_all_reduce,
          "Run a direct ROCm IPC fixed-tree all-reduce");
    m.def("deterministic_collective_rocm_ipc_all_reduce_input",
          &deterministic_collective_rocm_ipc_all_reduce_input,
          "Stage and run a direct ROCm IPC fixed-tree all-reduce");
    m.def("deterministic_collective_rocm_ipc_reduce_scatter",
          &deterministic_collective_rocm_ipc_reduce_scatter,
          "Run a direct ROCm IPC fixed-tree reduce-scatter");
    m.def("deterministic_collective_rocm_ipc_reduce_scatter_input",
          &deterministic_collective_rocm_ipc_reduce_scatter_input,
          "Stage and run a direct ROCm IPC fixed-tree reduce-scatter");
    m.def("deterministic_collective_rocm_ipc_reduce_scatter_many",
          &deterministic_collective_rocm_ipc_reduce_scatter_many,
          "Run multiple ROCm IPC fixed-tree reduce-scatters with one synchronization");
    m.def("deterministic_collective_rocm_ipc_all_gather",
          &deterministic_collective_rocm_ipc_all_gather,
          "Run a direct ROCm IPC rank-ordered all-gather");
    m.def("deterministic_collective_rocm_ipc_all_gather_input",
          &deterministic_collective_rocm_ipc_all_gather_input,
          "Stage and run a direct ROCm IPC rank-ordered all-gather");
#endif

#if !defined(USE_ROCM)
    // Prefix-shared attention uses NVIDIA PTX; the declaration above carries the
    // same guard, so the registration must repeat it or a ROCm build fails on an
    // undeclared identifier.
    m.def("prefix_shared_attention", &prefix_shared_attention, "Prefix-Shared Fused Attention for GRPO");
#endif

    // registry Batch-Invariant Deterministic GEMM
    m.def("det_gemm_sm90_compiled", &det_gemm_sm90_compiled,
          "Whether the extension contains the SM90 deterministic GEMM implementation");
    m.def("det_gemm_fwd", &det_gemm_fwd, "Batch-invariant deterministic GEMM forward (C=A@B)");
    m.def(
        "det_gemm_fwd_rhs_transposed",
        &det_gemm_fwd_rhs_transposed,
        "Batch-invariant deterministic GEMM with physical Bt[N,K] (C=A@Bt^T)");
    m.def("det_gemm_da", &det_gemm_da, "Batch-invariant deterministic GEMM backward dA (dC@B^T)");
    m.def("det_gemm_db", &det_gemm_db, "Batch-invariant deterministic GEMM backward dB (A^T@dC)");
    m.def(
        "det_gemm_db_transposed",
        &det_gemm_db_transposed,
        "Batch-invariant deterministic GEMM backward in canonical [N,K] layout");
    // registry RMSNorm: API version 2 includes weight_offset in both entry
    // points (same signature as test-qwennext #467; weight_offset=1.0 is the
    // zero-centered gamma variant). The staged 128-bit path is an explicit,
    // bitwise-identical opt-in with its own binding names.
    m.attr("rmsnorm_api_version") = 2;
    m.def("rmsnorm_forward", &rmsnorm_forward, "Batch-invariant RMSNorm forward CUDA",
          py::arg("x"), py::arg("weight"), py::arg("eps"),
          py::arg("weight_offset") = 0.0);
    m.def("rmsnorm_backward_dx", &rmsnorm_backward_dx,
          "Batch-invariant RMSNorm backward dx CUDA",
          py::arg("dy"), py::arg("x"), py::arg("weight"), py::arg("rstd"),
          py::arg("weight_offset") = 0.0);
    m.def("rmsnorm_forward_staged", &rmsnorm_forward_staged,
          "Bitwise-identical staged 128-bit RMSNorm forward CUDA (fail-closed opt-in)",
          py::arg("x"), py::arg("weight"), py::arg("eps"),
          py::arg("weight_offset") = 0.0);
    m.def("rmsnorm_backward_dx_staged", &rmsnorm_backward_dx_staged,
          "Bitwise-identical staged 128-bit RMSNorm backward dx CUDA (fail-closed opt-in)",
          py::arg("dy"), py::arg("x"), py::arg("weight"), py::arg("rstd"),
          py::arg("weight_offset") = 0.0);
    m.def("rmsnorm_backward_dw", &rmsnorm_backward_dw, "Deterministic RMSNorm backward dweight CUDA");
    m.def("rmsnorm_gated_forward", &rmsnorm_gated_forward, "Gated RMSNorm (GDN output norm) forward CUDA");
    m.def("rmsnorm_gated_backward", &rmsnorm_gated_backward, "Gated RMSNorm backward CUDA: dx, dgate, FP32 dweight rows");
    m.def("gdn_gates_l2norm", &gdn_gates_l2norm,
          "Gated DeltaNet FP32 gates and Q/K L2 norm CUDA");
#if !defined(USE_ROCM)
    m.def(
        "reduce_rows_fp32_left_fold",
        &reduce_rows_fp32_left_fold,
        "Ascending-row FP32 left-fold reduction CUDA");
    m.def(
        "rmsnorm_backward_dw_fused",
        &rmsnorm_backward_dw_fused,
        "Fused bitwise-identical RMSNorm dweight (ascending-row FP32 left fold)");
#endif
    m.def("causal_conv1d_packed_forward", &causal_conv1d_packed_forward,
          "Packed causal depthwise conv1d with a boundary-state bank CUDA");

    // registry SiLU / SwiGLU (elementwise activation)
    m.def("silu_forward", &silu_forward, "Batch-invariant SiLU forward CUDA");
    m.def("silu_backward", &silu_backward, "Batch-invariant SiLU backward CUDA");
    m.def("swiglu_forward", &swiglu_forward, "Batch-invariant SwiGLU forward CUDA");
    m.def("swiglu_backward", &swiglu_backward, "Batch-invariant SwiGLU backward CUDA");
    m.def("swiglu_packed_forward", &swiglu_packed_forward,
          "Batch-invariant SwiGLU forward for [rows, 2 * intermediate]");
    m.def("swiglu_packed_backward", &swiglu_packed_backward,
          "Batch-invariant SwiGLU backward for [rows, 2 * intermediate]");
    m.def("gdn_recurrence_backward", &gdn_recurrence_backward,
          "Gated DeltaNet token-serial recurrence backward CUDA");
    m.def("gdn_conv_backward", &gdn_conv_backward, "Gated DeltaNet packed causal conv backward CUDA");
    m.def("gdn_gates_l2norm_backward", &gdn_gates_l2norm_backward,
          "Gated DeltaNet gates and Q/K L2 norm backward CUDA");
    m.def("gdn_recurrence_token_serial", &gdn_recurrence_token_serial,
          "Gated DeltaNet FP32 token-serial canonical recurrence CUDA");

    // SM90 fused routed-expert MLP (profile p5-sm90-fused-mlp-v1)
    m.def("fused_shared_expert_fc1_swiglu", &fused_shared_expert_fc1_swiglu,
          "Fused shared-expert fc1 + SwiGLU (det_gemm K-tree, BF16 h out)");
#if defined(RL_KERNEL_ENABLE_MOE_SM90)
    m.def("sm90_moe_prepare_weight_ref", &sm90_moe_prepare_weight_ref,
          "Per-column reference exponents + residuals for folded MXFP4 scales (fail-closed)");
    m.def("sm90_moe_fc1_forward", &sm90_moe_fc1_forward,
          "Grouped MXFP8 x MXFP4 fc1 -> FP32 z [M, 2F] (SM90 FP8 WGMMA)", py::arg("a_codes"),
          py::arg("a_scales"), py::arg("w1_codes"), py::arg("w1_scales"), py::arg("w_ref"),
          py::arg("w_res"), py::arg("expert_offsets"), py::arg("w8") = py::none());
    m.def("sm90_moe_fc1_swiglu_quant_forward", &sm90_moe_fc1_swiglu_quant_forward,
          "fc1 + clamp-SwiGLU * p_s + MX re-quant fused epilogue -> (h codes, h scales)",
          py::arg("a_codes"), py::arg("a_scales"), py::arg("w1_codes"), py::arg("w1_scales"),
          py::arg("w_ref"), py::arg("w_res"), py::arg("expert_offsets"), py::arg("p_s"),
          py::arg("w8") = py::none());
    m.def("sm90_moe_fc3_forward", &sm90_moe_fc3_forward,
          "Grouped MXFP8 x MXFP4 fc3 -> BF16 y [M, H]", py::arg("h_codes"), py::arg("h_scales"),
          py::arg("w2_codes"), py::arg("w2_scales"), py::arg("w_ref"), py::arg("w_res"),
          py::arg("expert_offsets"), py::arg("w8") = py::none());
    m.def("sm90_moe_expand_w8", &sm90_moe_expand_w8,
          "MXFP4 W + residuals -> folded E4M3 [E, N, K] for experts with rows (forward w8)");
    m.def("sm90_moe_bwd_dx", &sm90_moe_bwd_dx,
          "Grouped BF16 x MXFP4 dX: a [M, Nw] @ W[e] [Nw, Kw] -> FP32 [M, Kw] (frozen W)",
          py::arg("a"), py::arg("w_codes"), py::arg("w_scales"), py::arg("expert_offsets"),
          py::arg("w_t") = py::none());
    m.def("sm90_moe_bwd_dh_swiglu", &sm90_moe_bwd_dh_swiglu,
          "dh = BF16(dy @ W2[e] [+ dh_add]) fused with the clamp-SwiGLU backward -> (dz BF16, "
          "dp_s FP32)",
          py::arg("dy"), py::arg("w2_codes"), py::arg("w2_scales"), py::arg("expert_offsets"),
          py::arg("z"), py::arg("p_s"), py::arg("w2_t") = py::none(),
          py::arg("dh_add") = py::none());
    m.def("sm90_moe_dequant_t", &sm90_moe_dequant_t,
          "MXFP4 W [E, Nw, Kw] -> W^T BF16 [E, Kw, Nw] for experts with rows (backward w_t)");
#endif  // RL_KERNEL_ENABLE_MOE_SM90

    // Deterministic standard-softmax attention (issue #147)
    m.def(
        "deterministic_attention_forward",
        &deterministic_attention_forward,
        "Deterministic standard softmax attention forward (out, lse)");
    m.def(
        "deterministic_attention_backward",
        &deterministic_attention_backward,
        "Deterministic standard softmax attention backward (dQ, dK, dV)");
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    m.def(
        "deterministic_attention_d256_forward",
        &deterministic_attention_d256_forward,
        "Strict D256 paged causal attention forward (out, state = (m, Z))");
    m.def(
        "deterministic_attention_d256_backward",
        &deterministic_attention_d256_backward,
        "Strict D256 paged causal attention backward (dQ, dK pages, dV pages)");
#endif
#if defined(KERNEL_ALIGN_WITH_ROCM)
    m.def(
        "deterministic_rope_apply_rocm",
        &deterministic_rope_apply_rocm,
        "Deterministic GPT-NeoX RoPE apply for ROCm");
    m.def(
        "deterministic_rope_apply_token_major_rocm",
        &deterministic_rope_apply_token_major_rocm,
        "Deterministic GPT-NeoX token-major RoPE apply for ROCm");
#endif
#endif
}
