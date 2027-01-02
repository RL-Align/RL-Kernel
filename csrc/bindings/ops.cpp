// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <torch/extension.h>
#include <cuda_bf16.h>
#include <optional>

#if defined(KERNEL_ALIGN_WITH_LATENT_NORMALIZE)
torch::Tensor latent_normalize_forward_cuda(torch::Tensor x, torch::Tensor mean,
    torch::Tensor std_inv, bool inverse, int64_t block_size);
torch::Tensor latent_normalize_backward_cuda(torch::Tensor grad,
    torch::Tensor std_inv, bool inverse, int64_t block_size);
#endif


#ifdef KERNEL_ALIGN_WITH_CUDA
bool qwenimage_strict_math_compiled();
torch::Tensor qwenimage_attn_out_tree_gemm(torch::Tensor, torch::Tensor);
torch::Tensor qwenimage_attn_out_weight_grad(torch::Tensor, torch::Tensor);
torch::Tensor qwenimage_det_linear_backward_bias(torch::Tensor, c10::ScalarType);
std::vector<torch::Tensor> qwenimage_det_linear_forward(torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, int64_t, bool);
torch::Tensor qwenimage_det_linear_backward_input(torch::Tensor, torch::Tensor, c10::ScalarType);
torch::Tensor qwenimage_det_linear_input_partials(torch::Tensor, torch::Tensor);
torch::Tensor qwenimage_det_linear_fold_input_partials(torch::Tensor, c10::ScalarType);
std::vector<torch::Tensor> qwenimage_det_linear_backward_weight(torch::Tensor, torch::Tensor, c10::ScalarType, bool);
torch::Tensor qwenimage_token_sum(torch::Tensor);
torch::Tensor latent_pack_unpack_cuda(torch::Tensor x, int64_t B, int64_t C, int64_t H, int64_t W, bool unpack);
#endif

// Fused LogP Declarations
torch::Tensor fused_logp_forward(torch::Tensor logits, torch::Tensor token_ids);
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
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

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM) && \
    defined(KERNEL_ALIGN_WITH_MLP_UP_GEMM_GELU)
// Qwen-Image WS1 MLP up projection + tanh GELU. These entry points are the
// portable fp32 tree path (contract mlp-up-gemm-gelu-tree, whose pre-activation
// is byte-equal to the row's fp32 CPU reference) plus the gate/db folds both
// CUDA paths share; the *_sm90 entry points are the Hopper hardware-order path
// (contract mlp-up-gemm-gelu-mma). Not part of a ROCm build: the sources are
// NVIDIA CUDA, and ROCm uses the Triton backend.
std::vector<torch::Tensor> mlp_up_gemm_gelu_cuda_forward(torch::Tensor x, torch::Tensor weight,
                                                         std::optional<torch::Tensor> bias,
                                                         bool emit_pre);
torch::Tensor mlp_up_gemm_gelu_cuda_tree_fp32(torch::Tensor a, torch::Tensor b);
torch::Tensor mlp_up_gemm_gelu_cuda_gate(torch::Tensor grad, torch::Tensor pre);
torch::Tensor mlp_up_gemm_gelu_cuda_dx(torch::Tensor g, torch::Tensor weight);
torch::Tensor mlp_up_gemm_gelu_cuda_dw(torch::Tensor g, torch::Tensor x);
torch::Tensor mlp_up_gemm_gelu_cuda_db(torch::Tensor grad);
#if defined(KERNEL_ALIGN_WITH_SM90)
// Hopper (SM90) TMA + wgmma path for the same operator, with one extra output:
// the fp32 pre-activation the backward's gate needs. Defined in
// csrc/cuda/gemm/mlp_up_gemm_gelu_sm90.cu, which the build compiles only into
// the SM90 source set (setup.py, KERNEL_ALIGN_FORCE_SM90=1).
std::vector<torch::Tensor> mlp_up_gemm_gelu_cuda_forward_sm90(
    torch::Tensor x, torch::Tensor weight, std::optional<torch::Tensor> bias, bool emit_pre);
torch::Tensor mlp_up_gemm_gelu_cuda_dx_sm90(torch::Tensor g, torch::Tensor weight);
torch::Tensor mlp_up_gemm_gelu_cuda_dw_sm90(torch::Tensor g, torch::Tensor x);
#endif  // KERNEL_ALIGN_WITH_SM90
#endif  // !USE_ROCM && !KERNEL_ALIGN_WITH_ROCM && KERNEL_ALIGN_WITH_MLP_UP_GEMM_GELU

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
// Qwen-Image WS1 MLP down projection. These four entry points are the portable
// fp32 tree path (contract mlp-down-gemm-tree, byte-equal to the row's fp32
// CPU reference); the *_sm90 entry points below are the Hopper hardware-order
// path (contract mlp-down-gemm-mma). Not part of a ROCm build: the sources
// are NVIDIA CUDA, and ROCm uses the Triton backend.
torch::Tensor mlp_down_gemm_cuda_forward(torch::Tensor x, torch::Tensor weight,
                                        std::optional<torch::Tensor> bias);
torch::Tensor mlp_down_gemm_cuda_dx(torch::Tensor g, torch::Tensor weight);
torch::Tensor mlp_down_gemm_cuda_dw(torch::Tensor g, torch::Tensor x);
torch::Tensor mlp_down_gemm_cuda_db(torch::Tensor grad);
#if defined(KERNEL_ALIGN_WITH_SM90)
// Hopper (SM90) TMA + wgmma path for the same contract; identical signatures.
// Defined in csrc/cuda/gemm/mlp_down_gemm_sm90.cu, which the build compiles only
// into the SM90 source set (setup.py, KERNEL_ALIGN_FORCE_SM90=1).
torch::Tensor mlp_down_gemm_cuda_forward_sm90(torch::Tensor x, torch::Tensor weight,
                                             std::optional<torch::Tensor> bias);
torch::Tensor mlp_down_gemm_cuda_dx_sm90(torch::Tensor g, torch::Tensor weight);
torch::Tensor mlp_down_gemm_cuda_dw_sm90(torch::Tensor g, torch::Tensor x);
#endif  // KERNEL_ALIGN_WITH_SM90
#endif  // !USE_ROCM

// Batch-Invariant Deterministic GEMM Declarations
bool det_gemm_sm90_compiled();
torch::Tensor det_gemm_fwd(torch::Tensor a, torch::Tensor b);
// Qwen-Image attn-out bias GEMM (frozen tree contract)
#ifdef KERNEL_ALIGN_WITH_ATTN_OUT_BIAS_GEMM
torch::Tensor attn_out_bias_gemm_cuda_forward(
    torch::Tensor x, torch::Tensor weight, c10::optional<torch::Tensor> bias, bool bf16_out);
torch::Tensor attn_out_tree_gemm_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor attn_out_dw_left_fold_cuda(torch::Tensor grad, torch::Tensor x);
// Qwen-Image txt_in RMSNorm->Linear (frozen contract)
torch::Tensor txt_in_row_tree_reduce_cuda(torch::Tensor a, torch::Tensor b);
std::vector<torch::Tensor> txt_in_norm_stats_cuda(torch::Tensor x, torch::Tensor gamma);
torch::Tensor txt_in_dx_cuda(
    torch::Tensor dz, torch::Tensor gamma, torch::Tensor xhat, torch::Tensor rstd);
torch::Tensor txt_in_dgamma_fold_cuda(torch::Tensor du, torch::Tensor xhat);
#endif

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

#if defined(RLK_ADALN_CUDA_ENABLED)
std::vector<torch::Tensor> adaln_modulation_forward_cuda(
    torch::Tensor x, torch::Tensor modulation, double eps, int threads);
std::vector<torch::Tensor> adaln_modulation_backward_cuda(
    torch::Tensor dy, torch::Tensor dg, torch::Tensor x,
    torch::Tensor modulation, double eps, int threads);
std::vector<torch::Tensor> adaln_indexed_forward_cuda(
    torch::Tensor x, torch::Tensor modulation, torch::Tensor index, double eps, int threads);
std::vector<torch::Tensor> adaln_indexed_backward_cuda(
    c10::optional<torch::Tensor> dy, c10::optional<torch::Tensor> dg,
    torch::Tensor x, torch::Tensor modulation, torch::Tensor index, double eps, int threads);
#endif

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
#endif

static void rmsnorm_check_input(const torch::Tensor& x, const char* name) {
  TORCH_CHECK(x.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(x.is_contiguous(), name, " must be contiguous");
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

torch::Tensor rmsnorm_backward_dw(
  torch::Tensor dy,
  torch::Tensor x,
  torch::Tensor rstd,
  torch::Tensor mask)
{
  rmsnorm_check_input(dy, "dy");
  rmsnorm_check_input(x, "x");
  rmsnorm_check_input(rstd, "rstd");
  rmsnorm_check_input(mask, "mask");

  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have same shape");
  TORCH_CHECK(x.dim() == 2, "x must be 2D [T, H]");
  TORCH_CHECK(rstd.dim() == 1, "rstd must be 1D [T]");
  TORCH_CHECK(mask.dim() == 1, "mask must be 1D [T]");
  TORCH_CHECK(mask.scalar_type() == torch::kBool, "mask must be bool");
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

// Joint-attention online softmax (issue #386)
#if defined(KERNEL_ALIGN_WITH_JOINT_ATTN_SOFTMAX)
std::vector<torch::Tensor> joint_attn_softmax_build_key_mapping(
    torch::Tensor key_padding_mask);
torch::Tensor joint_attn_softmax_forward(
    torch::Tensor scores,
    torch::optional<torch::Tensor> logical_to_physical,
    torch::optional<torch::Tensor> valid_key_counts,
    int64_t rows_per_batch,
    bool assume_valid_key_layout);
torch::Tensor joint_attn_softmax_forward_fp32(
    torch::Tensor scores,
    torch::optional<torch::Tensor> logical_to_physical,
    torch::optional<torch::Tensor> valid_key_counts,
    int64_t rows_per_batch,
    bool assume_valid_key_layout);
std::vector<torch::Tensor> joint_attn_softmax_forward_with_state(
    torch::Tensor scores,
    torch::optional<torch::Tensor> logical_to_physical,
    torch::optional<torch::Tensor> valid_key_counts,
    int64_t rows_per_batch,
    bool assume_valid_key_layout);
torch::Tensor joint_attn_softmax_backward(
    torch::Tensor probabilities,
    torch::Tensor grad_probabilities,
    bool output_bf16,
    torch::optional<torch::Tensor> logical_to_physical,
    torch::optional<torch::Tensor> valid_key_counts,
    int64_t rows_per_batch,
    bool assume_valid_key_layout);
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

// PyBind11 Module Registration
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef KERNEL_ALIGN_WITH_CUDA
  m.def("qwenimage_attn_out_tree_gemm", &qwenimage_attn_out_tree_gemm);
  m.def("qwenimage_attn_out_weight_grad", &qwenimage_attn_out_weight_grad);
  m.def("qwenimage_det_linear_forward", &qwenimage_det_linear_forward);
  m.def("qwenimage_det_linear_backward_input", &qwenimage_det_linear_backward_input);
  m.def("qwenimage_det_linear_input_partials", &qwenimage_det_linear_input_partials);
  m.def("qwenimage_det_linear_fold_input_partials", &qwenimage_det_linear_fold_input_partials);
  m.def("qwenimage_det_linear_backward_weight", &qwenimage_det_linear_backward_weight);
  m.def("qwenimage_token_sum", &qwenimage_token_sum);
  m.def("qwenimage_strict_math_compiled", &qwenimage_strict_math_compiled);
  m.def("qwenimage_det_linear_backward_bias", &qwenimage_det_linear_backward_bias);
  m.def("latent_pack_unpack", &latent_pack_unpack_cuda, "Qwen-Image bitwise latent pack/unpack CUDA");
#endif

    m.doc() = "RL-Kernel High-Performance Operator Extension Library";

#if defined(KERNEL_ALIGN_WITH_LATENT_NORMALIZE)
    m.def("latent_normalize_forward", &latent_normalize_forward_cuda,
          "Strict latent normalization/inverse forward",
          pybind11::arg("x"), pybind11::arg("mean"), pybind11::arg("std_inv"),
          pybind11::arg("inverse") = false, pybind11::arg("block_size") = 256);
    m.def("latent_normalize_backward", &latent_normalize_backward_cuda,
          "Strict latent normalization/inverse input gradient",
          pybind11::arg("grad"), pybind11::arg("std_inv"),
          pybind11::arg("inverse") = false, pybind11::arg("block_size") = 256);
#endif

    m.def("fused_logp", &fused_logp_forward, "Fused logp forward fallback");
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    m.def("ordered_logp_merge", &ordered_logp_merge, "Rank-ordered FP32 logp merge");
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

    // registry Qwen-Image MLP up projection + tanh GELU (two frozen contracts)
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM) && \
    defined(KERNEL_ALIGN_WITH_MLP_UP_GEMM_GELU)
    // Identical guard to the declarations above (and to the source list in
    // build_tools/extensions.py): a ROCm build defines KERNEL_ALIGN_WITH_ROCM
    // even when the host compiler does not define USE_ROCM, so guarding on the
    // latter alone would reference undeclared entry points there. The MLP define
    // is absent when fast-math/relaxed NVCC flags exclude these sources, so the
    // registrations disappear with the definitions.
    m.def("mlp_up_gemm_gelu_cuda_forward", &mlp_up_gemm_gelu_cuda_forward,
          "MLP up bias GEMM + tanh GELU forward -> (out, pre) "
          "(portable fp32 tree, mlp-up-gemm-gelu-tree)");
    m.def("mlp_up_gemm_gelu_cuda_tree_fp32", &mlp_up_gemm_gelu_cuda_tree_fp32,
          "TP fixed-tree combine of fp32 subtree roots for MLP up GEMM+GELU");
    m.def("mlp_up_gemm_gelu_cuda_gate", &mlp_up_gemm_gelu_cuda_gate,
          "MLP up GELU gate grad * gelu'(pre) at the bf16 boundary (shared by both paths)");
    m.def("mlp_up_gemm_gelu_cuda_dx", &mlp_up_gemm_gelu_cuda_dx,
          "MLP up dx on the portable fp32 tree (mlp-up-gemm-gelu-tree)");
    m.def("mlp_up_gemm_gelu_cuda_dw", &mlp_up_gemm_gelu_cuda_dw,
          "MLP up dW ascending-row fp32 left fold (mlp-up-gemm-gelu-tree)");
    m.def("mlp_up_gemm_gelu_cuda_db", &mlp_up_gemm_gelu_cuda_db,
          "MLP up db ascending-row left fold (fp32; shared by both contracts)");
#if defined(KERNEL_ALIGN_WITH_SM90)
    // Hopper TMA + wgmma backend for the hardware-order contract: the reduction
    // order, the fp32 bias add, the GELU on the fp32 pre-activation and the single
    // bf16 cast match the Triton backend, so this is a drop-in for Triton but a
    // *different* arithmetic order from the tree entry points above. The
    // declarations above share this guard and the source is only compiled into the
    // SM90 set, so a plain build simply lacks these symbols.
    m.def("mlp_up_gemm_gelu_cuda_forward_sm90", &mlp_up_gemm_gelu_cuda_forward_sm90,
          "MLP up bias GEMM + tanh GELU forward -> (out, pre) "
          "(Hopper TMA + wgmma, mlp-up-gemm-gelu-mma)");
    m.def("mlp_up_gemm_gelu_cuda_dx_sm90", &mlp_up_gemm_gelu_cuda_dx_sm90,
          "MLP up dx (Hopper TMA + wgmma, mlp-up-gemm-gelu-mma)");
    m.def("mlp_up_gemm_gelu_cuda_dw_sm90", &mlp_up_gemm_gelu_cuda_dw_sm90,
          "MLP up dW (Hopper TMA + wgmma, mlp-up-gemm-gelu-mma)");
#endif  // KERNEL_ALIGN_WITH_SM90
#endif  // !USE_ROCM && !KERNEL_ALIGN_WITH_ROCM && KERNEL_ALIGN_WITH_MLP_UP_GEMM_GELU

    // registry Qwen-Image MLP down projection (two frozen contracts)
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    // The declarations above carry the same guard: on ROCm this source is not built,
    // so repeating it here is what keeps the ROCm extension linkable.
    m.def("mlp_down_gemm_cuda_forward", &mlp_down_gemm_cuda_forward,
          "MLP down bias GEMM forward (portable fp32 tree, mlp-down-gemm-tree)");
    m.def("mlp_down_gemm_cuda_dx", &mlp_down_gemm_cuda_dx,
          "MLP down dx on the portable fp32 tree (mlp-down-gemm-tree)");
    m.def("mlp_down_gemm_cuda_dw", &mlp_down_gemm_cuda_dw,
          "MLP down dW ascending-row fp32 left fold (mlp-down-gemm-tree)");
    m.def("mlp_down_gemm_cuda_db", &mlp_down_gemm_cuda_db,
          "MLP down db ascending-row left fold (fp32; shared by both contracts)");
#if defined(KERNEL_ALIGN_WITH_SM90)
    // Hopper TMA + wgmma backend for the hardware-order contract: the reduction
    // order, the fp32 bias add and the single bf16 cast match the Triton backend,
    // so this is a drop-in for Triton but a *different* arithmetic order from the
    // tree entry points above. The declarations above share this guard and the
    // source is only compiled into the SM90 set, so a plain build simply lacks
    // these symbols.
    m.def("mlp_down_gemm_cuda_forward_sm90", &mlp_down_gemm_cuda_forward_sm90,
          "MLP down bias GEMM forward (Hopper TMA + wgmma, mlp-down-gemm-mma)");
    m.def("mlp_down_gemm_cuda_dx_sm90", &mlp_down_gemm_cuda_dx_sm90,
          "MLP down dx (Hopper TMA + wgmma, mlp-down-gemm-mma)");
    m.def("mlp_down_gemm_cuda_dw_sm90", &mlp_down_gemm_cuda_dw_sm90,
          "MLP down dW (Hopper TMA + wgmma, mlp-down-gemm-mma)");
#endif  // KERNEL_ALIGN_WITH_SM90
#endif  // !USE_ROCM && !KERNEL_ALIGN_WITH_ROCM
    // registry Batch-Invariant Deterministic GEMM
    m.def("det_gemm_sm90_compiled", &det_gemm_sm90_compiled,
          "Whether the extension contains the SM90 deterministic GEMM implementation");
#ifdef KERNEL_ALIGN_WITH_ATTN_OUT_BIAS_GEMM
    m.def("attn_out_bias_gemm_cuda_forward", &attn_out_bias_gemm_cuda_forward,
          "Qwen-Image attn-out bias GEMM forward (frozen tree contract, FMA chain)");
    m.def("attn_out_tree_gemm_cuda", &attn_out_tree_gemm_cuda,
          "attn-out contract tree GEMM (fp32 in/out), used for dx");
    m.def("attn_out_dw_left_fold_cuda", &attn_out_dw_left_fold_cuda,
          "attn-out dW ascending-row left fold (fp32 in/out)");
    m.def("txt_in_row_tree_reduce_cuda", &txt_in_row_tree_reduce_cuda,
          "txt_in per-row H-dim tree of FMA(a,b) (sumsq when a==b, fp32 in/out)");
    m.def("txt_in_norm_stats_cuda", &txt_in_norm_stats_cuda,
          "txt_in frozen norm stats: returns (xhat, z, rstd), all fp32");
    m.def("txt_in_dx_cuda", &txt_in_dx_cuda,
          "txt_in frozen dx chain from dz (dot tree, isolated t2/t3 ops)");
    m.def("txt_in_dgamma_fold_cuda", &txt_in_dgamma_fold_cuda,
          "txt_in dgamma ascending-row left fold (fp32 in/out)");
#endif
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
    // registry RMSNorm
    m.def("rmsnorm_forward", &rmsnorm_forward, "Batch-invariant RMSNorm forward CUDA");
    m.def("rmsnorm_backward_dx", &rmsnorm_backward_dx, "Batch-invariant RMSNorm backward dx CUDA");
    m.def("rmsnorm_backward_dw", &rmsnorm_backward_dw, "Deterministic RMSNorm backward dweight CUDA");
#if !defined(USE_ROCM)
    m.def(
        "reduce_rows_fp32_left_fold",
        &reduce_rows_fp32_left_fold,
        "Ascending-row FP32 left-fold reduction CUDA");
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
#if defined(RLK_ADALN_CUDA_ENABLED)
    m.def("adaln_modulation_forward", &adaln_modulation_forward_cuda,
          "AdaLN modulation forward CUDA",
          py::arg("x"), py::arg("modulation"), py::arg("eps"), py::arg("threads") = 256);
    m.def("adaln_modulation_backward", &adaln_modulation_backward_cuda,
          "AdaLN modulation backward CUDA",
          py::arg("dy"), py::arg("dg"), py::arg("x"), py::arg("modulation"),
          py::arg("eps"), py::arg("threads") = 256);
    m.def("adaln_indexed_forward", &adaln_indexed_forward_cuda,
          "Indexed AdaLN small FP32 CUDA slice",
          py::arg("x"), py::arg("modulation"), py::arg("index"), py::arg("eps"),
          py::arg("threads") = 256);
    m.def("adaln_indexed_backward", &adaln_indexed_backward_cuda,
          "Indexed AdaLN FP32 ascending-token VJP",
          py::arg("dy"), py::arg("dg"), py::arg("x"), py::arg("modulation"),
          py::arg("index"), py::arg("eps"), py::arg("threads") = 256);
#endif

    // Deterministic standard-softmax attention (issue #147)
    m.def(
        "deterministic_attention_forward",
        &deterministic_attention_forward,
        "Deterministic standard softmax attention forward (out, lse)");
    m.def(
        "deterministic_attention_backward",
        &deterministic_attention_backward,
        "Deterministic standard softmax attention backward (dQ, dK, dV)");
#if defined(KERNEL_ALIGN_WITH_JOINT_ATTN_SOFTMAX)
    const auto checked_joint_attn_softmax_forward = [](
        torch::Tensor scores,
        torch::optional<torch::Tensor> logical_to_physical,
        torch::optional<torch::Tensor> valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_forward(
          scores,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          false);
    };
    const auto checked_joint_attn_softmax_forward_fp32 = [](
        torch::Tensor scores,
        torch::optional<torch::Tensor> logical_to_physical,
        torch::optional<torch::Tensor> valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_forward_fp32(
          scores,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          false);
    };
    const auto checked_joint_attn_softmax_forward_with_state = [](
        torch::Tensor scores,
        torch::optional<torch::Tensor> logical_to_physical,
        torch::optional<torch::Tensor> valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_forward_with_state(
          scores,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          false);
    };
    const auto checked_joint_attn_softmax_backward = [](
        torch::Tensor probabilities,
        torch::Tensor grad_probabilities,
        bool output_bf16,
        torch::optional<torch::Tensor> logical_to_physical,
        torch::optional<torch::Tensor> valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_backward(
          probabilities,
          grad_probabilities,
          output_bf16,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          false);
    };
    const auto trusted_joint_attn_softmax_forward = [](
        torch::Tensor scores,
        torch::Tensor logical_to_physical,
        torch::Tensor valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_forward(
          scores,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          true);
    };
    const auto trusted_joint_attn_softmax_forward_fp32 = [](
        torch::Tensor scores,
        torch::Tensor logical_to_physical,
        torch::Tensor valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_forward_fp32(
          scores,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          true);
    };
    const auto trusted_joint_attn_softmax_forward_with_state = [](
        torch::Tensor scores,
        torch::Tensor logical_to_physical,
        torch::Tensor valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_forward_with_state(
          scores,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          true);
    };
    const auto trusted_joint_attn_softmax_backward = [](
        torch::Tensor probabilities,
        torch::Tensor grad_probabilities,
        bool output_bf16,
        torch::Tensor logical_to_physical,
        torch::Tensor valid_key_counts,
        int64_t rows_per_batch) {
      return joint_attn_softmax_backward(
          probabilities,
          grad_probabilities,
          output_bf16,
          logical_to_physical,
          valid_key_counts,
          rows_per_batch,
          true);
    };
    m.def(
        "joint_attn_softmax_build_key_mapping",
        &joint_attn_softmax_build_key_mapping,
        "Build the joint-attention logical-to-physical key mapping");
    m.def(
        "joint_attn_softmax_forward",
        checked_joint_attn_softmax_forward,
        "Checked joint-attention online softmax forward with one final dtype cast",
        py::arg("scores"),
        py::arg("logical_to_physical") = py::none(),
        py::arg("valid_key_counts") = py::none(),
        py::arg("rows_per_batch") = 1);
    m.def(
        "joint_attn_softmax_forward_fp32",
        checked_joint_attn_softmax_forward_fp32,
        "Checked joint-attention online softmax forward with FP32 output",
        py::arg("scores"),
        py::arg("logical_to_physical") = py::none(),
        py::arg("valid_key_counts") = py::none(),
        py::arg("rows_per_batch") = 1);
    m.def(
        "joint_attn_softmax_forward_with_state",
        checked_joint_attn_softmax_forward_with_state,
        "Checked joint-attention online softmax forward with saved FP32 "
        "probabilities",
        py::arg("scores"),
        py::arg("logical_to_physical") = py::none(),
        py::arg("valid_key_counts") = py::none(),
        py::arg("rows_per_batch") = 1);
    m.def(
        "joint_attn_softmax_backward",
        checked_joint_attn_softmax_backward,
        "Checked joint-attention online softmax backward with a final dtype cast",
        py::arg("probabilities"),
        py::arg("grad_probabilities"),
        py::arg("output_bf16"),
        py::arg("logical_to_physical") = py::none(),
        py::arg("valid_key_counts") = py::none(),
        py::arg("rows_per_batch") = 1);
    m.def(
        "_joint_attn_softmax_forward_trusted",
        trusted_joint_attn_softmax_forward,
        "Internal forward for mappings returned by joint_attn_softmax_build_key_mapping");
    m.def(
        "_joint_attn_softmax_forward_fp32_trusted",
        trusted_joint_attn_softmax_forward_fp32,
        "Internal FP32 forward for mappings returned by "
        "joint_attn_softmax_build_key_mapping");
    m.def(
        "_joint_attn_softmax_forward_with_state_trusted",
        trusted_joint_attn_softmax_forward_with_state,
        "Internal stateful forward for mappings returned by "
        "joint_attn_softmax_build_key_mapping");
    m.def(
        "_joint_attn_softmax_backward_trusted",
        trusted_joint_attn_softmax_backward,
        "Internal backward for mappings returned by "
        "joint_attn_softmax_build_key_mapping");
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
