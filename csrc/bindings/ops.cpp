// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <variant>
#include <limits>
#include <limits>
#include <variant>

// Fused LogP Declarations
torch::Tensor fused_logp_forward(torch::Tensor logits, torch::Tensor token_ids);
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
// The fused backward remains CUDA-only until it is validated on ROCm.
torch::Tensor fused_logp_backward(torch::Tensor logits, torch::Tensor token_ids, torch::Tensor grad_output);
std::vector<torch::Tensor> ordered_logp_merge(torch::Tensor lse, torch::Tensor target);
// Per-row bitwise diff of two [R, N] word views (csrc/cuda/utils/bitwise_row_diff.cu)
std::vector<torch::Tensor> bitwise_row_diff(torch::Tensor a, torch::Tensor b, int64_t float_inf_abs);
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
std::vector<torch::Tensor> fused_linear_logp_sm90_split_partials(
    torch::Tensor hidden,
    torch::Tensor weight,
    torch::Tensor target,
    int64_t vocab_start_index,
    int64_t n_split,
    torch::optional<torch::Tensor> temperature,
    int64_t real_vocab_size,
    bool return_logits);
std::vector<torch::Tensor> fused_linear_logp_sm90_combine(torch::Tensor part_max,
                                                          torch::Tensor part_sum,
                                                          torch::Tensor part_zt);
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
torch::Tensor rope_apply_sm90(torch::Tensor x, torch::Tensor cos, torch::Tensor sin, double sin_sign);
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
torch::Tensor det_gemm_grouped_rhs_transposed(torch::Tensor a, torch::Tensor bt,
                                              torch::Tensor row_group);
int64_t det_gemm_group_row_tile();
torch::Tensor det_gemm_naive_rhs_transposed(torch::Tensor a, torch::Tensor bt);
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
  double eps);

void rmsnorm_backward_dx_cuda(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor rstd,
  torch::Tensor dx);

void rmsnorm_gated_forward_cuda(
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  torch::Tensor y,
  torch::Tensor rstd,
  double eps,
  double weight_offset,
  int64_t activation);

void rmsnorm_gated_backward_dx_cuda(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  torch::Tensor rstd,
  torch::Tensor dx,
  double weight_offset,
  int64_t activation);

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

#if !defined(USE_ROCM)
void reduce_rows_fp32_left_fold_cuda(
  torch::Tensor rows,
  torch::Tensor output);
void reduce_rows_fp32_tile_tree_cuda(
  torch::Tensor rows,
  torch::Tensor partials,
  torch::Tensor output,
  int64_t tile_rows);

// Kimi-K3.1 Miles mode switch & independent selected-logp audit (RFC #924 item 42)
std::vector<torch::Tensor> k31_miles_independent_selected_logp(
    torch::Tensor logits,
    torch::Tensor token_ids);
torch::Tensor k31_miles_logp_audit_compare(
    torch::Tensor trainer_logp,
    torch::Tensor rollout_logp,
    c10::optional<torch::Tensor> active_mask);
// Kimi-K3.1 Miles weight-sync audit (RFC #924 item 41)
torch::Tensor k31_miles_adapter_shard_audit(
    torch::Tensor cur_shard,
    c10::optional<torch::Tensor> prev_shard,
    int64_t salt);
torch::Tensor k31_miles_base_weight_freeze_guard(
    torch::Tensor base_weight,
    int64_t salt);

// Kimi-K3.1 parallel & batch schedule ablation (RFC #924 item 52)
torch::Tensor k31_det_fixed_order_reduce(
    torch::Tensor partials,
    c10::optional<torch::Tensor> rank_order,
    int64_t schedule_mode);
torch::Tensor k31_pack_unpack_reorder(torch::Tensor src, torch::Tensor row_map);
std::vector<torch::Tensor> k31_parallel_schedule_diff(torch::Tensor a, torch::Tensor b);
// Kimi-K3.1 distributed ownership & comm-order trace (RFC #924 item 36)
std::vector<torch::Tensor> k31_rank_slice_provenance_hash(
    torch::Tensor tensor,
    int64_t salt);
std::vector<torch::Tensor> k31_ep_token_ownership_map(
    torch::Tensor topk_ids,
    int64_t num_experts,
    int64_t ep_world);
#endif

#if defined(KERNEL_ALIGN_WITH_CUDA)
// Kimi-K3.1 RMSNorm k31-rmsnorm-v1 and embedding dW fold (csrc/cuda/norm/k31_rmsnorm.cu)
std::vector<torch::Tensor> k31_rmsnorm_forward_cuda(torch::Tensor x, torch::Tensor weight,
                                                    double eps, bool round_then_weight);
torch::Tensor k31_rmsnorm_backward_dx_cuda(torch::Tensor dy, torch::Tensor x, torch::Tensor weight,
                                           torch::Tensor rstd, bool round_then_weight);
void k31_embedding_dw_fold_cuda(torch::Tensor grad, torch::Tensor order, torch::Tensor starts,
                                torch::Tensor counts, torch::Tensor ids, torch::Tensor out);
#endif

static void rmsnorm_check_input(const torch::Tensor& x, const char* name) {
  TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
}

static void rmsnorm_check_weight(const torch::Tensor& x, const torch::Tensor& weight) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) > 0, "x must be 2D with positive hidden size");
  // The kernels address rows as int row * H.
  TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(),
              "x must have at most INT_MAX elements (32-bit row offsets)");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kFloat16 ||
              x.scalar_type() == torch::kBFloat16, "x must be float32, float16 or bfloat16");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(1), "weight must be [H]");
  TORCH_CHECK(weight.device() == x.device(), "weight must be on the same device as x");
  TORCH_CHECK(weight.scalar_type() == x.scalar_type() || weight.scalar_type() == torch::kFloat32,
              "weight must have x dtype or float32");
}

static void rmsnorm_check_backward(const torch::Tensor& dy, const torch::Tensor& x,
                                   const torch::Tensor& rstd) {
  TORCH_CHECK(dy.device() == x.device() && rstd.device() == x.device(),
              "dy and rstd must be on the same device as x");
  TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy must have the same dtype as x");
  TORCH_CHECK(rstd.scalar_type() == torch::kFloat32, "rstd must be float32");
}

std::vector<torch::Tensor> rmsnorm_forward(
  torch::Tensor x,
  torch::Tensor weight,
  double eps)
{
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");

  TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
  TORCH_CHECK(weight.dim() == 1, "weight must be 1D [H]");
  TORCH_CHECK(x.size(1) == weight.size(0), "x.size(1) must equal weight.size(0)");

  auto T = x.size(0);
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({T}, x.options().dtype(torch::kFloat32));

  rmsnorm_forward_cuda(x, weight, y, rstd, eps);

  return {y, rstd};
}

torch::Tensor rmsnorm_backward_dx(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor rstd)
{
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_input(rstd, "rstd");

  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have same shape");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
  TORCH_CHECK(weight.dim() == 1, "weight must be 1D [H]");
  TORCH_CHECK(rstd.dim() == 1, "rstd must be 1D [T]");
  TORCH_CHECK(rstd.size(0) == x.size(0), "rstd.size(0) must equal x.size(0)");

  auto dx = torch::empty_like(x);

  rmsnorm_backward_dx_cuda(dy, x, weight, rstd, dx);

  return dx;
}

static void rmsnorm_gated_check(
  const torch::Tensor& x,
  const torch::Tensor& weight,
  const torch::Tensor& gate,
  int64_t activation)
{
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(weight, "weight");
  rmsnorm_check_weight(x, weight);
  rmsnorm_check_input(gate, "gate");
  TORCH_CHECK(gate.device() == x.device(), "gate must be on the same device as x");
  TORCH_CHECK(gate.sizes() == x.sizes(), "gate must have the same shape as x");
  TORCH_CHECK(
    gate.scalar_type() == x.scalar_type(),
    "gate must have the same dtype as x");
  // 0 = silu/swish, 1 = sigmoid. Anything else fails closed rather than
  // silently computing a different activation (RFC #428 section 6, item 7).
  TORCH_CHECK(
    activation == 0 || activation == 1,
    "activation must be 0 (silu) or 1 (sigmoid), got ", activation);
}

std::vector<torch::Tensor> rmsnorm_gated_forward(
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  double eps,
  double weight_offset,
  int64_t activation)
{
  rmsnorm_gated_check(x, weight, gate, activation);

  auto T = x.size(0);
  auto y = torch::empty_like(x);
  auto rstd = torch::empty({T}, x.options().dtype(torch::kFloat32));

  rmsnorm_gated_forward_cuda(x, weight, gate, y, rstd, eps, weight_offset, activation);

  return {y, rstd};
}

torch::Tensor rmsnorm_gated_backward_dx(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor weight,
  torch::Tensor gate,
  torch::Tensor rstd,
  double weight_offset,
  int64_t activation)
{
  rmsnorm_gated_check(x, weight, gate, activation);
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(rstd, "rstd");
  rmsnorm_check_backward(dy, x, rstd);

  TORCH_CHECK(dy.sizes() == x.sizes(), "dy must have the same shape as x");
  TORCH_CHECK(rstd.dim() == 1 && rstd.size(0) == x.size(0), "rstd must be [T]");

  auto dx = torch::empty_like(x);

  rmsnorm_gated_backward_dx_cuda(
    dy, x, weight, gate, rstd, dx, weight_offset, activation);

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
  TORCH_CHECK(x.size(1) > 0, "hidden size must be positive");
  TORCH_CHECK(rstd.size(0) == x.size(0), "rstd.size(0) must equal x.size(0)");
  TORCH_CHECK(mask.size(0) == x.size(0), "mask.size(0) must equal x.size(0)");
  TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(),
              "x must have at most INT_MAX elements (32-bit row offsets)");

  auto T = x.size(0);
  auto H = x.size(1);
  auto chunks = rmsnorm_backward_dw_chunks_cuda(T);

  auto partial_dw = torch::empty({chunks, H}, x.options().dtype(torch::kFloat32));
  auto dw = torch::empty({H}, x.options().dtype(torch::kFloat32));

  rmsnorm_backward_partial_dw_cuda(dy, x, rstd, mask, partial_dw);
  rmsnorm_backward_reduce_dw_cuda(partial_dw, dw);

  return dw;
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

torch::Tensor reduce_rows_fp32_tile_tree(torch::Tensor rows, int64_t tile_rows)
{
  rmsnorm_check_input(rows, "rows");
  TORCH_CHECK(rows.dim() == 2, "rows must be 2D [R, C]");
  TORCH_CHECK(rows.scalar_type() == torch::kFloat32, "rows must be float32");
  TORCH_CHECK(tile_rows > 0, "tile_rows must be positive");

  // Ceiling division without rows + tile_rows - 1, which overflows for a huge tile_rows.
  int64_t tiles = rows.size(0) / tile_rows + (rows.size(0) % tile_rows != 0);
  auto output = torch::empty({rows.size(1)}, rows.options());
  if (rows.size(1) != 0) {
    auto partials = torch::empty({tiles, rows.size(1)}, rows.options());
    reduce_rows_fp32_tile_tree_cuda(rows, partials, output, tile_rows);
  }
  return output;
}
#endif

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

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
torch::Tensor k31_fixture_synth_bf16(
    int64_t num_rows,
    int64_t cols,
    int64_t seed,
    int64_t row_offset,
    int64_t col_offset,
    double scale);
std::vector<torch::Tensor> k31_fixture_synth_mxfp4(
    int64_t num_rows,
    int64_t cols,
    int64_t seed,
    int64_t row_offset,
    int64_t col_offset);
torch::Tensor k31_fixture_checksum_u64(torch::Tensor input, int64_t seed);
std::vector<torch::Tensor> k31_dsa_sparse_fwd_recompute(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor topk_idx,
    double scale,
    c10::optional<torch::Tensor> gate_opt);
std::vector<torch::Tensor> k31_dsa_sparse_bwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor topk_idx,
    torch::Tensor pre_gate_o,
    torch::Tensor lse,
    torch::Tensor dy,
    double scale,
    c10::optional<torch::Tensor> gate_opt);
std::vector<torch::Tensor> k31_lora_pack_expert_slice(
    torch::Tensor lora_a,
    torch::Tensor lora_b,
    torch::Tensor expert_ids,
    int64_t seed);
std::vector<torch::Tensor> k31_lora_unpack_verify_expert_slice(
    torch::Tensor packed_in,
    torch::Tensor expected_digests,
    torch::Tensor expert_ids,
    torch::Tensor dst_a,
    torch::Tensor dst_b,
    int64_t seed);
std::vector<torch::Tensor> k31_lora_delta_diff_stats(
    torch::Tensor train_out,
    torch::Tensor rollout_out);
// Kimi-K3.1 CP2/CP4 DSA global index mapping & KDA handoff (RFC #924 item 34)
std::vector<torch::Tensor> k31_cp_zigzag_index_map(
    torch::Tensor cu_seqlens,
    int64_t cp_world,
    int64_t cp_rank);
std::vector<torch::Tensor> k31_cp_exact_topk_merge(
    torch::Tensor cand_scores,
    torch::Tensor cand_global_ids,
    int64_t top_k,
    c10::optional<torch::Tensor> valid_min_id,
    c10::optional<torch::Tensor> valid_max_id);
std::vector<torch::Tensor> k31_cp_kda_state_handoff(
    torch::Tensor chunk_decay,
    torch::Tensor chunk_state,
    c10::optional<torch::Tensor> init_state);
#endif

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
// Strict attention-residual mix (csrc/cuda/norm/attn_res.cu)
void attn_res_fwd_cuda(torch::Tensor prefix, torch::Tensor block, torch::Tensor sw, double eps,
                       torch::Tensor out, torch::Tensor stats);
void attn_res_bwd_cuda(torch::Tensor prefix, torch::Tensor block, torch::Tensor sw,
                       torch::Tensor dout, torch::Tensor stats, torch::Tensor d_prefix,
                       torch::Tensor d_block, std::optional<torch::Tensor> dsw_rows);
torch::Tensor attn_res_reduce_rows_cuda(torch::Tensor rows);
// Fused strict AttnRes mix + RMSNorm forward (csrc/cuda/norm/attn_res_norm.cu)
void attn_res_norm_fwd_cuda(torch::Tensor prefix, torch::Tensor block, torch::Tensor sw,
                            torch::Tensor nw, double eps_mix, double eps_norm, torch::Tensor y);
// DSv4 indexer query RoPE + FP8 quant (csrc/cuda/indexer/indexer_q_rope_fp8.cu)
std::vector<torch::Tensor> indexer_q_rope_fp8_forward(torch::Tensor q, torch::Tensor positions,
                                                      torch::Tensor cos_sin_cache,
                                                      torch::Tensor weights, double softmax_scale,
                                                      double head_scale);
// Kimi-K3.1 DSA indexer (csrc/cuda/indexer/dsa_indexer_scores.cu)
torch::Tensor dsa_indexer_layer_norm_cuda(const torch::Tensor& raw, const torch::Tensor& weight,
                                         const torch::Tensor& bias);
std::vector<torch::Tensor> dsa_indexer_quantize_q_cuda(const torch::Tensor& q,
                                                      const torch::Tensor& gate);
std::vector<torch::Tensor> dsa_indexer_quantize_k_cuda(const torch::Tensor& k);
void dsa_indexer_store_k_cuda(const torch::Tensor& k, torch::Tensor cache,
                             const torch::Tensor& slots, int64_t page_size);
torch::Tensor dsa_indexer_scores_cuda(const torch::Tensor& q, const torch::Tensor& keys,
                                     const torch::Tensor& weights,
                                     const std::optional<torch::Tensor>& scales,
                                     const torch::Tensor& starts, const torch::Tensor& ends,
                                     int64_t width, const std::optional<torch::Tensor>& table,
                                     int64_t page_size,
                                     const std::optional<torch::Tensor>& out);
// DSv4 indexer compressor (csrc/cuda/compressor/compress_fp8.cu)
void compress_indexer_fp8_cuda(torch::Tensor state_cache, torch::Tensor block_table,
                               torch::Tensor token_to_req, torch::Tensor positions,
                               torch::Tensor rms_weight, double eps,
                               torch::Tensor cos_sin_cache, torch::Tensor k_cache,
                               int64_t k_block_size, torch::Tensor k_slots, int64_t ratio,
                               bool overlap);
// Kimi-K3.1 fused FP32 epilogue + MXFP8 re-quant (csrc/cuda/quant/k31_mx_epilogue.cu)
std::vector<torch::Tensor> k31_mx_epilogue_cuda(torch::Tensor acc,
                                                std::optional<torch::Tensor> delta,
                                                double lora_scale,
                                                std::optional<torch::Tensor> row_scale,
                                                std::optional<torch::Tensor> col_scale,
                                                double out_scale, bool requant);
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
// Kimi-K3.1 operator trace deterministic GPU row fingerprint (csrc/cuda/utils/k31_row_fingerprint.cu)
torch::Tensor k31_row_fingerprint_cuda(torch::Tensor x);
torch::Tensor k31_row_fingerprint_diff_cuda(torch::Tensor hash_a, torch::Tensor hash_b);
// Kimi-K3.1 hybrid state cache (csrc/cuda/attention/k31_hybrid_cache.cu)
void k31_kda_state_scatter_cuda(torch::Tensor src_recurrent, torch::Tensor src_conv,
                                torch::Tensor pool_recurrent, torch::Tensor pool_conv,
                                torch::Tensor slots);
void k31_kda_state_gather_cuda(torch::Tensor pool_recurrent, torch::Tensor pool_conv,
                               torch::Tensor slots, torch::Tensor out_recurrent,
                               torch::Tensor out_conv);
void k31_dsa_cache_scatter_cuda(torch::Tensor src_kv, torch::Tensor src_idx_k,
                                torch::Tensor src_idx_s, torch::Tensor paged_kv,
                                torch::Tensor paged_idx_k, torch::Tensor paged_idx_s,
                                torch::Tensor slots);
void k31_dsa_cache_gather_cuda(torch::Tensor paged_kv, torch::Tensor paged_idx_k,
                               torch::Tensor paged_idx_s, torch::Tensor slots,
                               torch::Tensor out_kv, torch::Tensor out_idx_k,
                               torch::Tensor out_idx_s);
// Kimi-K3.1 operator trace deterministic GPU row fingerprint (csrc/cuda/utils/k31_row_fingerprint.cu)
torch::Tensor k31_row_fingerprint_cuda(torch::Tensor x);
torch::Tensor k31_row_fingerprint_diff_cuda(torch::Tensor hash_a, torch::Tensor hash_b);
// Kimi-K3.1 unmerged all-linear & routed-expert LoRA (csrc/cuda/lora/k31_unmerged_lora.cu)
torch::Tensor k31_lora_epilogue_add_cuda(torch::Tensor y_base, torch::Tensor delta, double scale);
torch::Tensor k31_grouped_expert_lora_down_cuda(torch::Tensor x, torch::Tensor lora_a,
                                                torch::Tensor expert_ids);
torch::Tensor k31_grouped_expert_lora_up_add_cuda(torch::Tensor y_base, torch::Tensor h,
                                                  torch::Tensor lora_b, torch::Tensor expert_ids,
                                                  double scale);
// Kimi-K3.1 operator trace deterministic GPU row fingerprint (csrc/cuda/utils/k31_row_fingerprint.cu)
torch::Tensor k31_row_fingerprint_cuda(torch::Tensor x);
torch::Tensor k31_row_fingerprint_diff_cuda(torch::Tensor hash_a, torch::Tensor hash_b);
// Kimi-K3.1 strict sparse attention forward, trees in top-k slot order
// (csrc/cuda/attention/k31_sparse_attn_tree.cu)
torch::Tensor k31_sparse_attn_tree_fwd_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                            torch::Tensor idx, double scale,
                                            std::optional<torch::Tensor> k_extra);
// Kimi-K3.1 BF16 rank-ordered balanced tree (csrc/cuda/utils/k31_fixed_tree.cu)
torch::Tensor k31_fixed_tree_cuda(std::vector<torch::Tensor> parts,
                                  std::optional<torch::Tensor> live);
// Kimi-K3.1 routed experts: the rows one rank computes (csrc/cuda/moe/k31_expert_rows.cu)
std::vector<torch::Tensor> k31_expert_plan_cuda(torch::Tensor ids, int64_t experts,
                                                std::optional<torch::Tensor> mask);
torch::Tensor k31_gather_rows_cuda(torch::Tensor src, torch::Tensor perm, int64_t k,
                                   std::optional<torch::Tensor> live);
torch::Tensor k31_scatter_rows_cuda(std::vector<torch::Tensor> parts, torch::Tensor inv,
                                    torch::Tensor has, bool positive);
// Kimi-K3.1 strict LoRA add and slot combine (csrc/cuda/lora/k31_lora_combine.cu)
void k31_lora_add_rows_cuda(torch::Tensor base, std::vector<torch::Tensor> deltas,
                            torch::Tensor scale, torch::Tensor mask);
torch::Tensor k31_combine_slots_cuda(torch::Tensor slots, torch::Tensor w,
                                     std::optional<torch::Tensor> delta,
                                     std::optional<torch::Tensor> scale,
                                     std::optional<torch::Tensor> mask);
// Kimi-K3.1 strict DSA indexer scores (csrc/cuda/attention/k31_indexer_scores.cu)
torch::Tensor k31_indexer_scores_cuda(torch::Tensor q8, torch::Tensor w, torch::Tensor k8,
                                      torch::Tensor k_scale, torch::Tensor starts,
                                      torch::Tensor ends);
// DSv4 selected-token log-probability (csrc/cuda/logprob/dsv4_logprob.cu)
std::vector<torch::Tensor> dsv4_logprob_tile_stats(torch::Tensor z, int64_t tile_len,
                                                   double temperature);
std::vector<torch::Tensor> dsv4_logprob_merge(torch::Tensor m, torch::Tensor s, torch::Tensor zt,
                                              double temperature);
torch::Tensor dsv4_logprob_backward(torch::Tensor z, torch::Tensor targets, torch::Tensor lse,
                                    torch::Tensor grad, double temperature, int64_t col_offset);
// Kimi-K3.1 KDA q/k/v short convolution (csrc/cuda/linear_attn/k31_kda_short_conv.cu)
void k31_kda_short_conv_fwd_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor cu_seqlens,
                                 std::optional<torch::Tensor> initial_state, torch::Tensor y,
                                 std::optional<torch::Tensor> final_state);
void k31_kda_short_conv_decode_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor state_pool,
                                    torch::Tensor slots, torch::Tensor y);
std::vector<torch::Tensor> k31_kda_short_conv_bwd_cuda(
    torch::Tensor x, torch::Tensor w, torch::Tensor cu_seqlens,
    std::optional<torch::Tensor> initial_state, torch::Tensor dy, bool need_dx, bool need_dw);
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
// Kimi-K3.1 AttnRes block-history commit (csrc/cuda/norm/k31_attn_res_history.cu)
void k31_attn_res_history_commit_cuda(std::optional<torch::Tensor> hist, torch::Tensor prefix,
                                      torch::Tensor out);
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
// Kimi-K3.1 MoonViT vision glue (csrc/cuda/multimodal/k31_moonvit.cu)
torch::Tensor k31_moonvit_patchify(torch::Tensor pix, torch::Tensor lut, torch::Tensor meta,
                                   int64_t total_rows);
torch::Tensor k31_moonvit_pos_add(torch::Tensor x, torch::Tensor table, torch::Tensor time_w,
                                  torch::Tensor meta, bool align_corners);
torch::Tensor k31_moonvit_rope2d(torch::Tensor qkv, torch::Tensor cos_x, torch::Tensor sin_x,
                                 torch::Tensor cos_y, torch::Tensor sin_y, torch::Tensor meta,
                                 int64_t heads, int64_t head_dim);
torch::Tensor k31_moonvit_merge_pool(torch::Tensor h, torch::Tensor meta, int64_t total_out);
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
// Kimi-K3.1 vision soft-token injection (csrc/cuda/multimodal/k31_vision_merge.cu)
torch::Tensor k31_vision_merge_forward(torch::Tensor text_rows,
                                       torch::Tensor vision_feats,
                                       torch::Tensor src_map);
std::vector<torch::Tensor> k31_vision_merge_backward(torch::Tensor grad_out,
                                                     torch::Tensor inv_text,
                                                     torch::Tensor inv_feat);
// DSv4.1 Engram gate (csrc/cuda/engram/dsv41_engram.cu)
std::vector<torch::Tensor> dsv41_engram_gate(torch::Tensor x, torch::Tensor kv, torch::Tensor qw,
                                             torch::Tensor kw, std::optional<torch::Tensor> mask,
                                             double eps, double clamp);
torch::Tensor dsv41_engram_gate_backward(torch::Tensor dout, torch::Tensor x, torch::Tensor kv,
                                         torch::Tensor qw, torch::Tensor kw,
                                         std::optional<torch::Tensor> mask, double eps,
                                         double clamp, bool bf16_out);
// Kimi-K3.1 multimodal RL fused loss mask + clipped-PG loss + backward (csrc/cuda/loss/k31_mm_rl_loss.cu)
std::vector<torch::Tensor> k31_mm_rl_grpo_loss_cuda(torch::Tensor logp, torch::Tensor old_logp,
                                                    torch::Tensor labels, torch::Tensor cu,
                                                    torch::Tensor adv, double clip_lo,
                                                    double clip_hi);
// DSv4 MoE router (csrc/cuda/router/dsv4_router.cu)
void dsv4_router_topk(torch::Tensor logits, std::optional<torch::Tensor> bias,
                      std::optional<torch::Tensor> input_ids, std::optional<torch::Tensor> tid2eid,
                      double routed_scaling_factor, torch::Tensor weights, torch::Tensor ids);
void dsv4_router_backward_dx(torch::Tensor logits, torch::Tensor ids, torch::Tensor d_weights,
                             torch::Tensor gate_weight, double routed_scaling_factor,
                             torch::Tensor dx);
// Kimi-K3.1 router (same file; RFC #924 item 20)
torch::Tensor k31_gate_gemm(torch::Tensor hidden, torch::Tensor weight, int64_t config);
void k31_router_topk(torch::Tensor logits, torch::Tensor bias, double routed_scaling_factor,
                     torch::Tensor weights, torch::Tensor ids);
void k31_router_backward_dx(torch::Tensor logits, torch::Tensor ids, torch::Tensor d_weights,
                            torch::Tensor gate_weight, double routed_scaling_factor,
                            torch::Tensor dx);
// P5-1 MXFP8 activation quantization (csrc/cuda/moe/mxfp8_act_quant.cu)
std::vector<torch::Tensor> mxfp8_act_quant_forward_cuda(torch::Tensor x, bool check_finite);
torch::Tensor mxfp8_act_quant_ste_backward_cuda(torch::Tensor dy);
// Kimi K3.1 MXFP4 weight dequantization and reproducible epilogue.
torch::Tensor k31_mxfp4_dequant_bf16(const torch::Tensor& packed, const torch::Tensor& scales);
const char* k31_mxfp4_grouped_gemm_kernel_id();
void k31_mxfp4_dequant_selected(const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, torch::Tensor);
torch::Tensor k31_mxfp4_lora_vjp(const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&);
torch::Tensor k31_mxfp4_lora_grad(const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&);
torch::Tensor k31_mxfp4_dequant_fp32(const torch::Tensor& packed, const torch::Tensor& scales);
torch::Tensor k31_mxfp4_dequant_indexed(torch::Tensor packed, torch::Tensor scales,
                                        torch::Tensor index, std::optional<torch::Tensor> dst);
std::variant<torch::Tensor, std::vector<torch::Tensor>> k31_mxfp4_epilogue(
    const torch::Tensor& acc, const std::optional<torch::Tensor>& row_scale,
    const std::optional<torch::Tensor>& col_scale, const std::optional<torch::Tensor>& delta,
    float lora_scale, const std::optional<torch::Tensor>& out_scale_vec, float out_scale,
    bool requant, const std::optional<torch::Tensor>& out_nonfinite_flag);
// Kimi-K3.1 strict KDA recurrence, kda-recurrent-cuda-v1 (csrc/cuda/linear_attn/kda_recurrent.cu)
void kda_recurrent_fwd_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
                            torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
                            torch::Tensor cu_seqlens, torch::Tensor o,
                            std::optional<torch::Tensor> h0, std::optional<torch::Tensor> h0_idx,
                            std::optional<torch::Tensor> ht, std::optional<torch::Tensor> ht_idx,
                            std::optional<torch::Tensor> ckpt,
                            std::optional<torch::Tensor> ckpt_offsets, int64_t gate_mode,
                            double lower_bound, double scale, double eps, bool l2norm,
                            int64_t ckpt_interval);
void kda_recurrent_bwd_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
                            torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
                            torch::Tensor cu_seqlens, torch::Tensor dout, torch::Tensor ckpt,
                            torch::Tensor ckpt_offsets, std::optional<torch::Tensor> dht,
                            torch::Tensor scratch, torch::Tensor dqs, torch::Tensor dkn,
                            torch::Tensor dgk, torch::Tensor dbeta, torch::Tensor dv,
                            std::optional<torch::Tensor> dh0, int64_t gate_mode, double lower_bound,
                            double scale, double eps, bool l2norm, int64_t ckpt_interval);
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
// Kimi-K3.1 MoE combine / fan-in, any slot count <= 32 (csrc/cuda/moe/k31_moe_combine.cu)
void k31_moe_combine(torch::Tensor rows, torch::Tensor inv, torch::Tensor out);
// DSv4 indexer stable per-row top-k (csrc/cuda/topk/stable_topk.cu)
void stable_topk_per_row_out(torch::Tensor logits, torch::Tensor row_starts,
                             torch::Tensor row_ends, torch::Tensor indices, int64_t top_k,
                             int64_t threads);
// First-divergence locator for top-k index tensors (csrc/cuda/topk/topk_divergence.cu)
void topk_divergence_out(torch::Tensor a, torch::Tensor b, torch::Tensor first_rank,
                         torch::Tensor a_only, torch::Tensor b_only, torch::Tensor summary,
                         int64_t key_bits);
// Chunked strict top-k merge of per-chunk stable_topk candidates (csrc/cuda/topk/stable_topk_merge.cu)
void stable_topk_merge_out(torch::Tensor cand_scores, torch::Tensor cand_idx, torch::Tensor out,
                           int64_t top_k);
void stable_topk_merge_step_out(torch::Tensor tile, torch::Tensor local, torch::Tensor lo,
                                torch::Tensor shift, torch::Tensor acc, torch::Tensor out,
                                int64_t top_k, bool first, bool finalize);
// DSv4 shared-expert clamped SwiGLU (csrc/cuda/activation/silu_and_mul_clamp.cu)
std::vector<torch::Tensor> silu_and_mul_clamp_quant_forward(torch::Tensor z, double limit,
                                                            bool scale_ue8m0, bool write_h);
torch::Tensor silu_and_mul_clamp_backward_cuda(torch::Tensor dh, torch::Tensor z, double limit);
// Strict SiTU-GLU activation (csrc/cuda/activation/situ_glu.cu)
void situ_glu_fwd_cuda(torch::Tensor x, std::optional<torch::Tensor> w, double beta,
                       double linear_beta, torch::Tensor out, std::optional<torch::Tensor> live);
void situ_glu_bwd_cuda(torch::Tensor x, std::optional<torch::Tensor> w, torch::Tensor dout,
                       double beta, double linear_beta, torch::Tensor dx,
                       std::optional<torch::Tensor> dw);
// Kimi-K3.1 strict DSA sparse attention forward (csrc/cuda/attention/k31_dsa_sparse_fwd.cu)
std::vector<torch::Tensor> k31_dsa_sparse_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor idx, double scale,
    std::optional<torch::Tensor> block_table, std::optional<torch::Tensor> token_req,
    int64_t block_size, std::optional<torch::Tensor> workspace,
    std::optional<torch::Tensor> out_o, std::optional<torch::Tensor> out_lse);
int64_t k31_dsa_sparse_fwd_workspace_bytes(int64_t T, int64_t H, int64_t Hkv, int64_t K,
                                           int64_t Dv);
#endif

// PyBind11 Module Registration
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "RL-Kernel High-Performance Operator Extension Library";

    m.def("fused_logp", &fused_logp_forward, "Fused logp forward fallback");
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    m.def("fused_logp_backward", &fused_logp_backward,
          "Fused logp dlogits = grad * (one_hot - softmax), consistent with fused_logp");
    m.def("ordered_logp_merge", &ordered_logp_merge, "Rank-ordered FP32 logp merge");
    m.def("bitwise_row_diff", &bitwise_row_diff,
          "Per-row first-diff / count / max-ULP of two same-shape word views (bitwise-row-diff-v1)");
#endif

#if defined(KERNEL_ALIGN_WITH_CUDA)
    m.def("fp8_group_quant_forward", &fp8_group_quant_forward,
          "Per-token 1x128 FP8 E4M3 quantization with DeepGEMM-layout FP32 scales");
    m.def("fp8_group_quant_tokens_forward", &fp8_group_quant_tokens_forward,
          "Token-direction 128-group FP8 quantization of x.T for wgrad");
    m.def("attn_res_fwd", &attn_res_fwd_cuda, "Strict AttnRes mix forward (attn-res-cuda-v1)",
          py::arg("prefix"), py::arg("block"), py::arg("sw"), py::arg("eps"), py::arg("out"),
          py::arg("stats"));
    m.def("attn_res_bwd", &attn_res_bwd_cuda, "Strict AttnRes mix backward (attn-res-cuda-v1)",
          py::arg("prefix"), py::arg("block"), py::arg("sw"), py::arg("dout"), py::arg("stats"),
          py::arg("d_prefix"), py::arg("d_block"), py::arg("dsw_rows"));
    m.def("attn_res_reduce_rows", &attn_res_reduce_rows_cuda,
          "Left fold of FP32 rows over tokens (bit-identical to reduce_rows_fp32)");
    m.def("attn_res_norm_fwd", &attn_res_norm_fwd_cuda,
          "Fused strict AttnRes mix + RMSNorm forward (bit-identical to attn_res_fwd + rmsnorm)",
          py::arg("prefix"), py::arg("block"), py::arg("sw"), py::arg("nw"), py::arg("eps_mix"),
          py::arg("eps_norm"), py::arg("y"));
    m.def("indexer_q_rope_fp8_forward", &indexer_q_rope_fp8_forward,
          "DSv4 indexer Q: RoPE + per-(token, head) FP8 quant, vLLM CuTe-DSL numerics");
    m.def("dsa_indexer_layer_norm", &dsa_indexer_layer_norm_cuda,
          "Kimi-K3.1 DSA key LayerNorm with sequential FP32 reductions");
    m.def("dsa_indexer_quantize_q", &dsa_indexer_quantize_q_cuda,
          "Kimi-K3.1 DSA E4M3FN query quantization and rounded head-gate weights");
    m.def("dsa_indexer_quantize_k", &dsa_indexer_quantize_k_cuda,
          "Kimi-K3.1 DSA E4M3FN key quantization and FP32 scales");
    m.def("dsa_indexer_store_k", &dsa_indexer_store_k_cuda,
          "Kimi-K3.1 DSA fused BF16 to SGLang SoA FP8 key cache");
    m.def("dsa_indexer_scores", &dsa_indexer_scores_cuda,
          "Kimi-K3.1 DSA sequential non-FMA BF16 or FP8 scores",
          py::arg("q"), py::arg("keys"), py::arg("weights"), py::arg("scales"),
          py::arg("starts"), py::arg("ends"), py::arg("width"), py::arg("table"),
          py::arg("page_size"), py::arg("out") = py::none());
    m.def("compress_indexer_fp8", &compress_indexer_fp8_cuda,
          "DSv4 indexer compressor: window softmax, RMSNorm, RoPE, FP8 entry into the K cache");
    m.def("k31_mx_epilogue", &k31_mx_epilogue_cuda,
          "Kimi-K3.1 deterministic fused FP32 epilogue (E8M0 pre-scales, FP32 LoRA add, output "
          "scale, one BF16 rounding) with optional fused MXFP8 re-quant of the output",
          py::arg("acc"), py::arg("delta") = py::none(), py::arg("lora_scale") = 1.0,
          py::arg("row_scale") = py::none(), py::arg("col_scale") = py::none(),
          py::arg("out_scale") = 1.0, py::arg("requant") = true);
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
    m.def("k31_attn_res_history_commit", &k31_attn_res_history_commit_cuda,
          "Kimi-K3.1 AttnRes block-history commit: [T,k,H] + prefix [T,H] -> [T,k+1,H] (CUDA)",
          py::arg("hist"), py::arg("prefix"), py::arg("out"));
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
    m.def("k31_kda_short_conv_fwd", &k31_kda_short_conv_fwd_cuda,
          "Kimi-K3.1 KDA short conv prefill (k31-kda-short-conv-v1): packed causal conv + SiLU");
    m.def("k31_kda_short_conv_decode", &k31_kda_short_conv_decode_cuda,
          "Kimi-K3.1 KDA short conv decode: one token per sequence, in-place state pool");
    m.def("k31_kda_short_conv_bwd", &k31_kda_short_conv_bwd_cuda,
          "Kimi-K3.1 KDA short conv backward -> (dx, dw), deterministic");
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
    m.def("k31_moonvit_patchify", &k31_moonvit_patchify,
          "Kimi-K3.1 MoonViT: uint8 pixels -> normalised bf16 14x14x3 patch rows (LUT gather)");
    m.def("k31_moonvit_pos_add", &k31_moonvit_pos_add,
          "Kimi-K3.1 MoonViT: bilinear-interpolated divided pos-emb (+time) add, bf16");
    m.def("k31_moonvit_rope2d", &k31_moonvit_rope2d,
          "Kimi-K3.1 MoonViT: 2D RoPE on packed qkv + per-image head-major repack");
    m.def("k31_moonvit_merge_pool", &k31_moonvit_merge_pool,
          "Kimi-K3.1 MoonViT: 2x2 spatial merge + temporal mean (sd2_tpool) gather");
    m.def("dsv41_mhc_pre", &dsv41_mhc_pre,
          "DSv4.1 mHC delayed pre (dsv41-mhc-v1): mix with pre_in (stream 0 if absent) -> "
          "(y, post, comb, pre_out, raw, ss)");
    m.def("dsv41_mhc_collapse", &dsv41_mhc_collapse,
          "DSv4.1 mHC final collapse: (residual, pre) -> y (normed if a weight is given)");
    m.def("dsv41_mhc_pre_backward", &dsv41_mhc_pre_backward,
          "DSv4.1 mHC delayed pre backward (frozen params) -> (d_residual, d_pre_in)");
    m.def("dsv41_mhc_collapse_backward", &dsv41_mhc_collapse_backward,
          "DSv4.1 mHC collapse backward -> (d_residual, d_pre)");
    m.def("k31_vision_merge_forward", &k31_vision_merge_forward,
          "Kimi-K3.1 deterministic vision soft-token injection forward (gather by int32 map)");
    m.def("k31_vision_merge_backward", &k31_vision_merge_backward,
          "Kimi-K3.1 vision soft-token injection backward (text / feature grad split)");
    m.def("dsv41_engram_gate", &dsv41_engram_gate,
          "DSv4.1 Engram gate (dsv41-engram-v1): streams + wkv rows -> (out, gate)");
    m.def("dsv41_engram_gate_backward", &dsv41_engram_gate_backward,
          "DSv4.1 Engram gate backward (frozen tables / wkv / q / k) -> dX");
    m.def("k31_mm_rl_grpo_loss", &k31_mm_rl_grpo_loss_cuda,
          "Kimi-K3.1 multimodal RL fused loss mask + clipped-PG loss + dlogp (k31-mmrl-grpo-loss-v2)",
          py::arg("logp"), py::arg("old_logp"), py::arg("labels"), py::arg("cu"), py::arg("adv"),
          py::arg("clip_lo"), py::arg("clip_hi"));
    m.def("dsv4_router_topk", &dsv4_router_topk,
          "DSv4 router: sqrt-softplus, top-6 (or hash) routing and scaled weights",
          py::arg("logits"), py::arg("bias"), py::arg("input_ids"), py::arg("tid2eid"),
          py::arg("routed_scaling_factor"), py::arg("weights"), py::arg("ids"));
    m.def("dsv4_router_backward_dx", &dsv4_router_backward_dx,
          "DSv4 router backward: dL/dweights -> dX through the frozen gate (six-row gather)");
    m.def("k31_router_topk", &k31_router_topk,
          "Kimi-K3.1 router (k31-router-sigmoid-top16-v1): sigmoid, top-16 of 896 with the "
          "selection bias, renormalised weights",
          py::arg("logits"), py::arg("bias"), py::arg("routed_scaling_factor"), py::arg("weights"),
          py::arg("ids"));
    m.def("k31_gate_gemm", &k31_gate_gemm,
          "Kimi-K3.1 gate GEMM (k31-gate-gemm-fp32-v1): tile- and batch-invariant FP32 logits",
          py::arg("hidden"), py::arg("weight"), py::arg("config") = -1);
    m.def("k31_router_backward_dx", &k31_router_backward_dx,
          "Kimi-K3.1 router backward: dL/dweights -> dX through the frozen gate (16-row gather)");
    m.def("mxfp8_act_quant_forward", &mxfp8_act_quant_forward_cuda,
          "MXFP8 (E4M3 + block-32 E8M0) activation quantization; "
          "returns {codes, scales, nonfinite_flag}",
          py::arg("x"), py::arg("check_finite") = true);
    m.def("mxfp8_act_quant_ste_backward", &mxfp8_act_quant_ste_backward_cuda,
          "Straight-through estimator backward for mxfp8_act_quant (dX = dY)");
    m.attr("k31_mxfp4_grouped_gemm_kernel_id") = py::str(k31_mxfp4_grouped_gemm_kernel_id());
    m.def("k31_mxfp4_dequant_selected", &k31_mxfp4_dequant_selected);
    m.def("k31_mxfp4_lora_vjp", &k31_mxfp4_lora_vjp);
    m.def("k31_mxfp4_lora_grad", &k31_mxfp4_lora_grad);
    m.def("k31_mxfp4_dequant_bf16", &k31_mxfp4_dequant_bf16,
          py::arg("packed"), py::arg("scales"));
    m.def("k31_mxfp4_dequant_fp32", &k31_mxfp4_dequant_fp32,
          py::arg("packed"), py::arg("scales"));
    m.def("k31_mxfp4_dequant_indexed", &k31_mxfp4_dequant_indexed,
          "BF16 [G,R,C] of the experts index[G] (negative: left unwritten), into out if given",
          py::arg("packed"), py::arg("scales"), py::arg("index"), py::arg("out") = std::nullopt);
    m.def("k31_mxfp4_epilogue", &k31_mxfp4_epilogue,
          py::arg("acc"), py::arg("row_scale") = py::none(), py::arg("col_scale") = py::none(),
          py::arg("delta") = py::none(), py::arg("lora_scale") = 1.0f,
          py::arg("out_scale_vec") = py::none(), py::arg("out_scale") = 1.0f,
          py::arg("requant") = false, py::arg("out_nonfinite_flag") = py::none());
    m.def("kda_recurrent_fwd", &kda_recurrent_fwd_cuda,
          "Strict KDA recurrent forward (kda-recurrent-cuda-v1)");
    m.def("kda_recurrent_bwd", &kda_recurrent_bwd_cuda,
          "Strict KDA recurrent backward (kda-recurrent-cuda-v1)");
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
    m.def("k31_moe_combine", &k31_moe_combine,
          "Kimi-K3.1 MoE combine / dX fan-in: fixed slot-order FP32 sum of S dispatched rows",
          py::arg("rows"), py::arg("inv"), py::arg("out"));
    m.def("stable_topk_per_row_out", &stable_topk_per_row_out,
          "DSv4 indexer top-k: (score, local index) descending, vLLM ds4_bi order",
          py::arg("logits"), py::arg("row_starts"), py::arg("row_ends"),
          py::arg("indices"), py::arg("top_k"), py::arg("threads") = 0);
    m.def("topk_divergence_out", &topk_divergence_out,
          "First differing rank and set-difference counts of two top-k index tensors",
          py::arg("a"), py::arg("b"), py::arg("first_rank"), py::arg("a_only"),
          py::arg("b_only"), py::arg("summary"), py::arg("key_bits") = 32);
    m.def("stable_topk_merge_out", &stable_topk_merge_out,
          "Merge per-chunk stable_topk candidate lists into the exact one-shot top-k",
          py::arg("cand_scores"), py::arg("cand_idx"), py::arg("out"), py::arg("top_k"));
    m.def("stable_topk_merge_step_out", &stable_topk_merge_step_out,
          "Fold one chunk (tile + its stable_topk output) into a streaming top-k accumulator",
          py::arg("tile"), py::arg("local"), py::arg("lo"), py::arg("shift"), py::arg("acc"),
          py::arg("out"), py::arg("top_k"), py::arg("first"), py::arg("finalize"));
    m.def("silu_and_mul_clamp_quant_forward", &silu_and_mul_clamp_quant_forward,
          "vLLM silu_and_mul_with_clamp fused with per-token-group FP8 quantization");
    m.def("silu_and_mul_clamp_backward", &silu_and_mul_clamp_backward_cuda,
          "Deterministic backward of the clamped SwiGLU");
    m.def("k31_kda_state_scatter", &k31_kda_state_scatter_cuda,
          "Kimi-K3.1 bit-exact KDA recurrent+conv state scatter into slot pool (CUDA)");
    m.def("k31_kda_state_gather", &k31_kda_state_gather_cuda,
          "Kimi-K3.1 bit-exact KDA recurrent+conv state gather from slot pool (CUDA)");
    m.def("k31_dsa_cache_scatter", &k31_dsa_cache_scatter_cuda,
          "Kimi-K3.1 bit-exact DSA paged latent KV + FP8 index cache scatter (CUDA)");
    m.def("k31_dsa_cache_gather", &k31_dsa_cache_gather_cuda,
          "Kimi-K3.1 bit-exact DSA paged latent KV + FP8 index cache gather (CUDA)");
    m.def("situ_glu_fwd", &situ_glu_fwd_cuda, "Strict SiTU-GLU forward (situ-glu-cuda-v1)",
          py::arg("x"), py::arg("w"), py::arg("beta"), py::arg("linear_beta"), py::arg("out"),
          py::arg("live") = std::nullopt);
    m.def("situ_glu_bwd", &situ_glu_bwd_cuda, "Strict SiTU-GLU backward (situ-glu-cuda-v1)",
          py::arg("x"), py::arg("w"), py::arg("dout"), py::arg("beta"), py::arg("linear_beta"),
          py::arg("dx"), py::arg("dw"));
    m.def("k31_row_fingerprint", &k31_row_fingerprint_cuda,
          "Kimi-K3.1 bit-exact batch-invariant 64-bit per-row fingerprint (CUDA)");
    m.def("k31_row_fingerprint_diff", &k31_row_fingerprint_diff_cuda,
          "Kimi-K3.1 GPU row fingerprint diff: returns int64[2] = [mismatch_count, first_row]");
    m.def("k31_dsa_sparse_fwd", &k31_dsa_sparse_fwd,
          "Kimi-K3.1 strict DSA sparse attention forward (k31-sparse-attn-tree-fp32-v2): "
          "returns (o fp32 [T,H,Dv], lse fp32 [T,H])",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("idx"), py::arg("scale"),
          py::arg("block_table") = py::none(), py::arg("token_req") = py::none(),
          py::arg("block_size") = 1, py::arg("workspace") = py::none(),
          py::arg("out_o") = py::none(), py::arg("out_lse") = py::none());
    m.def("k31_dsa_sparse_fwd_workspace_bytes", &k31_dsa_sparse_fwd_workspace_bytes,
          "Workspace bytes of k31_dsa_sparse_fwd on the current device", py::arg("T"),
          py::arg("H"), py::arg("Hkv"), py::arg("K"), py::arg("Dv"));
    m.def("k31_lora_epilogue_add", &k31_lora_epilogue_add_cuda,
          "Kimi-K3.1 fused unmerged LoRA epilogue: BF16(FP32(y_base) + scale * delta)");
    m.def("k31_grouped_expert_lora_down", &k31_grouped_expert_lora_down_cuda,
          "Kimi-K3.1 batch-invariant grouped routed-expert LoRA down projection h = BF16(x @ A[e]^T)");
    m.def("k31_grouped_expert_lora_up_add", &k31_grouped_expert_lora_up_add_cuda,
          "Kimi-K3.1 batch-invariant grouped routed-expert LoRA up projection + residual epilogue");
    m.def("k31_sparse_attn_tree_fwd", &k31_sparse_attn_tree_fwd_cuda,
          "Kimi-K3.1 strict sparse attention forward (k31-sparse-attn-tree-fp32-v1), FP32 [T,H,Dv]",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("idx"), py::arg("scale"),
          py::arg("k_extra") = std::nullopt);
    m.def("k31_fixed_tree", &k31_fixed_tree_cuda,
          "Kimi-K3.1 rank-ordered balanced tree over 2 / 4 / 8 / 16 / 32 BF16 tensors, BF16 at every node",
          py::arg("parts"), py::arg("live") = std::nullopt);
    m.def("k31_expert_plan", &k31_expert_plan_cuda,
          "Kimi-K3.1 (token, slot) pairs of one rank's experts, sorted: (perm, inv, offsets, index, has)",
          py::arg("ids"), py::arg("experts"), py::arg("mask") = std::nullopt);
    m.def("k31_gather_rows", &k31_gather_rows_cuda,
          "Kimi-K3.1 BF16 rows src[perm / k], up to a device row count if there is one",
          py::arg("src"), py::arg("perm"), py::arg("k"), py::arg("live") = std::nullopt);
    m.def("k31_scatter_rows", &k31_scatter_rows_cuda,
          "Kimi-K3.1 rows of a k31_expert_plan back to (token, slot) order, +0 where it has none",
          py::arg("parts"), py::arg("inv"), py::arg("has"), py::arg("positive") = false);
    m.def("k31_lora_add_rows", &k31_lora_add_rows_cuda,
          "Kimi-K3.1 strict LoRA add in place on the rows of a mask, FP32 with one BF16 rounding",
          py::arg("base"), py::arg("deltas"), py::arg("scale"), py::arg("mask"));
    m.def("k31_combine_slots", &k31_combine_slots_cuda,
          "Kimi-K3.1 weighted sum of the routed-expert slots in router order, optional LoRA add",
          py::arg("slots"), py::arg("w"), py::arg("delta") = std::nullopt,
          py::arg("scale") = std::nullopt, py::arg("mask") = std::nullopt);
    m.def("k31_indexer_scores", &k31_indexer_scores_cuda,
          "Kimi-K3.1 strict DSA indexer scores (k31-indexer-fp8-payload-tree-fp32-v1), FP32 [T,S]");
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
    m.def("fused_linear_logp_sm90_split_partials", &fused_linear_logp_sm90_split_partials,
          "SM90 fused linear log-prob split partials (max, sumexp, target logit) of one "
          "vocab shard; the vocab-parallel half of the frozen reduction contract",
          py::arg("hidden"), py::arg("weight"), py::arg("target"),
          py::arg("vocab_start_index"), py::arg("n_split"),
          py::arg("temperature") = py::none(), py::arg("real_vocab_size") = -1,
          py::arg("return_logits") = false);
    m.def("fused_linear_logp_sm90_combine", &fused_linear_logp_sm90_combine,
          "Ascending-split fold of fused linear log-prob partials -> (logp, lse)",
          py::arg("part_max"), py::arg("part_sum"), py::arg("part_zt"));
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
    m.def("rope_apply_sm90", &rope_apply_sm90, "RoPE rotate-half apply (GPT-NeoX), SM90");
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
    m.def(
        "det_gemm_grouped_rhs_transposed",
        &det_gemm_grouped_rhs_transposed,
        "Grouped batch-invariant deterministic GEMM: row r uses Bt[row_group[r]] (BF16)");
    m.def("det_gemm_group_row_tile", &det_gemm_group_row_tile,
          "Rows per group tile the grouped GEMM needs on this device (1: no padding)");
    m.def("det_gemm_naive_rhs_transposed", &det_gemm_naive_rhs_transposed,
          "Scalar reference of det_gemm_fwd_rhs_transposed (tests)");
    m.def("det_gemm_da", &det_gemm_da, "Batch-invariant deterministic GEMM backward dA (dC@B^T)");
    m.def("det_gemm_db", &det_gemm_db, "Batch-invariant deterministic GEMM backward dB (A^T@dC)");
    m.def(
        "det_gemm_db_transposed",
        &det_gemm_db_transposed,
        "Batch-invariant deterministic GEMM backward in canonical [N,K] layout");
    // registry RMSNorm
    m.def("rmsnorm_forward", &rmsnorm_forward, "Batch-invariant RMSNorm forward CUDA");
    m.def("rmsnorm_backward_dx", &rmsnorm_backward_dx, "Batch-invariant RMSNorm backward dx CUDA");
    m.def("rmsnorm_backward_dw", &rmsnorm_backward_dw, "Deterministic RMSNorm backward dweight CUDA");
    m.def("rmsnorm_gated_forward", &rmsnorm_gated_forward,
          "Batch-invariant gated RMSNorm forward CUDA",
          py::arg("x"), py::arg("weight"), py::arg("gate"), py::arg("eps"),
          py::arg("weight_offset") = 0.0, py::arg("activation") = 0);
    m.def("rmsnorm_gated_backward_dx", &rmsnorm_gated_backward_dx,
          "Batch-invariant gated RMSNorm backward dx CUDA",
          py::arg("dy"), py::arg("x"), py::arg("weight"), py::arg("gate"),
          py::arg("rstd"), py::arg("weight_offset") = 0.0,
          py::arg("activation") = 0);
#if !defined(USE_ROCM)
    m.def(
        "reduce_rows_fp32_left_fold",
        &reduce_rows_fp32_left_fold,
        "Ascending-row FP32 left-fold reduction CUDA");
    m.def(
        "reduce_rows_fp32_tile_tree",
        &reduce_rows_fp32_tile_tree,
        "Fixed-shape FP32 row reduction CUDA: ascending fold per tile_rows tile, pairwise tree over tiles",
        py::arg("rows"),
        py::arg("tile_rows"));
#endif
#if defined(KERNEL_ALIGN_WITH_CUDA)
    m.def("k31_rmsnorm_forward", &k31_rmsnorm_forward_cuda,
          "Kimi-K3.1 RMSNorm forward (k31-rmsnorm-v1), returns (y, rstd)");
    m.def("k31_rmsnorm_backward_dx", &k31_rmsnorm_backward_dx_cuda,
          "Kimi-K3.1 RMSNorm backward dx (k31-rmsnorm-v1)");
    m.def("k31_embedding_dw_fold", &k31_embedding_dw_fold_cuda,
          "Deterministic embedding dW: FP32 left fold per id in token order, BF16 rows");
#endif

    // registry SiLU / SwiGLU (elementwise activation)
    m.def("silu_forward", &silu_forward, "Batch-invariant SiLU forward CUDA");
    m.def("silu_backward", &silu_backward, "Batch-invariant SiLU backward CUDA");
    m.def("swiglu_forward", &swiglu_forward, "Batch-invariant SwiGLU forward CUDA");
    m.def("swiglu_backward", &swiglu_backward, "Batch-invariant SwiGLU backward CUDA");
    m.def("swiglu_packed_forward", &swiglu_packed_forward,
          "Batch-invariant SwiGLU forward for [rows, 2 * intermediate]");
    m.def("swiglu_packed_backward", &swiglu_packed_backward,
          "Batch-invariant SwiGLU backward for [rows, 2 * intermediate]");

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
#if !defined(USE_ROCM)
    // Kimi-K3.1 Miles mode switch & independent selected-logp audit (RFC #924 item 42)
    m.def(
        "k31_miles_independent_selected_logp",
        &k31_miles_independent_selected_logp,
        "Kimi-K3.1 batch-invariant single-pass selected-token logp recompute CUDA");
    m.def(
        "k31_miles_logp_audit_compare",
        &k31_miles_logp_audit_compare,
        "Kimi-K3.1 trainer-vs-rollout independent selected-logp drift audit CUDA",
        py::arg("trainer_logp"),
        py::arg("rollout_logp"),
        py::arg("active_mask") = py::none());
    // Kimi-K3.1 Miles weight-sync audit (RFC #924 item 41)
    m.def(
        "k31_miles_adapter_shard_audit",
        &k31_miles_adapter_shard_audit,
        "Kimi-K3.1 single-pass fused adapter shard digest + delta + non-finite audit CUDA",
        py::arg("cur_shard"),
        py::arg("prev_shard") = py::none(),
        py::arg("salt") = 0);
    m.def(
        "k31_miles_base_weight_freeze_guard",
        &k31_miles_base_weight_freeze_guard,
        "Kimi-K3.1 frozen MXFP4/BF16 base weight digest + non-finite guard CUDA",
        py::arg("base_weight"),
        py::arg("salt") = 0);
#endif
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    // Kimi-K3.1 deterministic fixture synthesis & shard checksum (RFC #924 item 07)
    m.def(
        "k31_fixture_synth_bf16",
        &k31_fixture_synth_bf16,
        "Deterministic shard-invariant BF16 fixture synthesis CUDA kernel");
    m.def(
        "k31_fixture_synth_mxfp4",
        &k31_fixture_synth_mxfp4,
        "Deterministic shard-invariant MXFP4 (codes, scales) fixture synthesis CUDA kernel");
    m.def(
        "k31_fixture_checksum_u64",
        &k31_fixture_checksum_u64,
        "Deterministic 64-bit per-row fixture tensor checksum CUDA kernel");
#endif
#if !defined(USE_ROCM)
    // Kimi-K3.1 parallel & batch schedule ablation (RFC #924 item 52)
    m.def(
        "k31_det_fixed_order_reduce",
        &k31_det_fixed_order_reduce,
        "Kimi-K3.1 deterministic fixed-order / schedule-variant reduction CUDA",
        py::arg("partials"),
        py::arg("rank_order") = py::none(),
        py::arg("schedule_mode") = 0);
    m.def(
        "k31_pack_unpack_reorder",
        &k31_pack_unpack_reorder,
        "Kimi-K3.1 vectorized pack/unpack/batch-reorder CUDA");
    m.def(
        "k31_parallel_schedule_diff",
        &k31_parallel_schedule_diff,
        "Kimi-K3.1 fused bitwise/ULP/first-divergence parallel schedule diff CUDA");
#endif
#if !defined(USE_ROCM)
    // Kimi-K3.1 distributed ownership & comm-order trace (RFC #924 item 36)
    m.def(
        "k31_rank_slice_provenance_hash",
        &k31_rank_slice_provenance_hash,
        "Kimi-K3.1 streaming order-sensitive rank-slice provenance hash + non-finite guard CUDA",
        py::arg("tensor"),
        py::arg("salt") = 0);
    m.def(
        "k31_ep_token_ownership_map",
        &k31_ep_token_ownership_map,
        "Kimi-K3.1 EP 896-expert token ownership map, counts & routing digest CUDA");
    // Kimi-K3.1 zero-atomic deterministic DSA sparse backward (RFC #924 item 18)
    m.def(
        "k31_dsa_sparse_fwd_recompute",
        &k31_dsa_sparse_fwd_recompute,
        "Deterministic Kimi-K3.1 Gated DSA sparse attention forward recompute",
        py::arg("q"),
        py::arg("k"),
        py::arg("v"),
        py::arg("topk_idx"),
        py::arg("scale"),
        py::arg("gate") = py::none());
    m.def(
        "k31_dsa_sparse_bwd",
        &k31_dsa_sparse_bwd,
        "Zero-atomic deterministic Kimi-K3.1 Gated DSA sparse attention backward",
        py::arg("q"),
        py::arg("k"),
        py::arg("v"),
        py::arg("topk_idx"),
        py::arg("pre_gate_o"),
        py::arg("lse"),
        py::arg("dy"),
        py::arg("scale"),
        py::arg("gate") = py::none());
    // Kimi-K3.1 streamed LoRA sync & ablation diff kernels (RFC #924 item 50)
    m.def(
        "k31_lora_pack_expert_slice",
        &k31_lora_pack_expert_slice,
        "Fused pack + deterministic 64-bit digest for streamed K3.1 expert LoRA slices");
    m.def(
        "k31_lora_unpack_verify_expert_slice",
        &k31_lora_unpack_verify_expert_slice,
        "Fail-closed digest verification + scatter for streamed K3.1 expert LoRA slices");
    m.def(
        "k31_lora_delta_diff_stats",
        &k31_lora_delta_diff_stats,
        "Vectorized per-row bitwise mismatch, max_abs_diff, and sum_abs_diff CUDA kernel");
    // Kimi-K3.1 CP2/CP4 DSA global index mapping & KDA handoff (RFC #924 item 34)
    m.def(
        "k31_cp_zigzag_index_map",
        &k31_cp_zigzag_index_map,
        "Kimi-K3.1 CP zigzag/global-packed varlen index mapping CUDA");
    m.def(
        "k31_cp_exact_topk_merge",
        &k31_cp_exact_topk_merge,
        "Kimi-K3.1 zero-atomic cross-CP exact top-2048 DSA merge CUDA",
        py::arg("cand_scores"),
        py::arg("cand_global_ids"),
        py::arg("top_k"),
        py::arg("valid_min_id") = py::none(),
        py::arg("valid_max_id") = py::none());
    m.def(
        "k31_cp_kda_state_handoff",
        &k31_cp_kda_state_handoff,
        "Kimi-K3.1 deterministic CP KDA recurrent state partition handoff CUDA",
        py::arg("chunk_decay"),
        py::arg("chunk_state"),
        py::arg("init_state") = py::none());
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
