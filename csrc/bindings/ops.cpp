// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <torch/extension.h>
#include <cuda_bf16.h>

#if defined(KERNEL_ALIGN_WITH_CUDA)
std::vector<torch::Tensor> qknorm_scaled_rope_forward_cuda(
    torch::Tensor q, torch::Tensor k,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> cosine,
    c10::optional<torch::Tensor> sine, bool local);
std::vector<torch::Tensor> qknorm_scaled_rope_backward_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor gq, torch::Tensor gk,
    torch::Tensor rq, torch::Tensor rk,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> cosine,
    c10::optional<torch::Tensor> sine, bool local, bool saved_positions);
#endif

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
std::vector<torch::Tensor> fused_softcap_linear_logp_sm90_forward(
    torch::Tensor hidden,
    torch::Tensor weight,
    torch::Tensor target,
    torch::optional<torch::Tensor> bias,
    double output_multiplier,
    double softcap,
    bool partials_only, bool save_projection);
// Overlay (kernel/lmhead-logp a944346a, forward only): TMA + WGMMA softcap LM-head forward.
std::vector<torch::Tensor> fused_softcap_linear_logp_wgmma_sm90_forward(
    torch::Tensor hidden,
    torch::Tensor weight,
    torch::Tensor target,
    torch::optional<torch::Tensor> bias,
    double output_multiplier,
    double softcap,
    bool partials_only, bool save_projection);
void softcap_wgmma_set_device_targets(bool on);
std::vector<torch::Tensor> merge_softcap_linear_logp_sm90(
    torch::Tensor part_max, torch::Tensor part_sum, torch::Tensor part_zt);
// Overlay (kernel/lmhead-logp gen2/lmhead-bwd-bounded): bounded-scratch softcap LM-head backward.
torch::Tensor softcap_projection_wgmma_sm90(torch::Tensor hidden, torch::Tensor w_tile,
                                            torch::Tensor out);
torch::Tensor softcap_dw_wgmma_sm90(torch::Tensor dx, torch::Tensor x, torch::Tensor out,
                                    int64_t n_rows, c10::optional<torch::Tensor> carry,
                                    bool carry_in, bool final_store);
torch::Tensor softcap_dh_wgmma_sm90(torch::Tensor dx, torch::Tensor w_tile, torch::Tensor gh_f32,
                                    torch::Tensor out_bf16, bool first, bool last);
torch::Tensor softcap_z_bf16(torch::Tensor p, double multiplier, double cap);
torch::Tensor softcap_dz_vjp_bf16(torch::Tensor p, torch::Tensor z, torch::Tensor lse,
                                  torch::Tensor g, torch::Tensor target, torch::Tensor target_grad,
                                  int64_t v0, double multiplier, double cap, torch::Tensor dx,
                                  c10::optional<torch::Tensor> dx_t);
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

#if defined(RL_KERNEL_ENABLE_SM100)
// Strict Muse Glimmer kernels for SM100 (docs/contracts/seg8-fp32-sm100.md).
torch::Tensor seg8_gemm_sm100(torch::Tensor a, torch::Tensor w, int64_t segments, bool out_fp32,
                              bool a_mn, bool b_mn, double scale, bool plus_zero, int64_t k_total,
                              int64_t per_cta, int64_t cta_group);
bool seg8_sm100_constant_weights(bool on);
torch::Tensor seg8_lora_sm100(torch::Tensor a, torch::Tensor w, int64_t segments, bool b_mn,
                              torch::Tensor la, torch::Tensor lb, bool lb_mn, int64_t slices,
                              double scale, int64_t per_cta, int64_t cta_group);
torch::Tensor seg8_gemm_probe_sm100(torch::Tensor a, torch::Tensor w, int64_t segments);
std::vector<torch::Tensor> seg8_qkvg_f2_sm100(
    torch::Tensor h, torch::Tensor w, c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> cosine, c10::optional<torch::Tensor> sine, bool is_local,
    int64_t q_heads, int64_t kv_heads, int64_t per_cta, int64_t cta_group);
std::vector<torch::Tensor> seg8_gateup_swiglu_sm100(torch::Tensor x, torch::Tensor w_gu, bool train,
                                                    int64_t per_cta, int64_t cta_group);
std::vector<torch::Tensor> softcap_linear_logp_sm100_forward(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor target,
    torch::optional<torch::Tensor> bias, double output_multiplier, double softcap,
    bool partials_only, bool save_projection);
void softcap_sm100_set_device_targets(bool on);
std::vector<torch::Tensor> softcap_sample_sm100(torch::Tensor hidden, torch::Tensor weight,
                                                double output_multiplier, double softcap,
                                                torch::optional<torch::Tensor> z_out,
                                                torch::optional<torch::Tensor> partials_out);
std::vector<torch::Tensor> softcap_sampled_logp_sm100(torch::Tensor z, torch::Tensor partials,
                                                      torch::Tensor target,
                                                      torch::optional<torch::Tensor> flag,
                                                      int64_t flag_bit);
std::vector<torch::Tensor> muse_decode_tables_sm100(torch::Tensor meta, torch::Tensor slots,
                                                    torch::Tensor req, torch::Tensor req_to_token,
                                                    torch::Tensor flag, int64_t capacity,
                                                    int64_t full_pages, int64_t sliding_pages,
                                                    int64_t max_len, bool check_slots);
std::vector<torch::Tensor> muse_boundary_norms_sm100(torch::Tensor x,
                                                     torch::optional<torch::Tensor> ids,
                                                     torch::optional<torch::Tensor> residual,
                                                     torch::optional<torch::Tensor> w1,
                                                     torch::Tensor w2, double eps1, double eps2,
                                                     bool with_stats);
torch::Tensor softcap_projection_sm100(torch::Tensor hidden, torch::Tensor w_tile, torch::Tensor out);
torch::Tensor softcap_dh_sm100(torch::Tensor dx, torch::Tensor w_tile, torch::Tensor gh_f32,
                               torch::Tensor out_bf16, bool first, bool last);
torch::Tensor softcap_dw_sm100(torch::Tensor dx, torch::Tensor x, torch::Tensor out, int64_t n_rows,
                               c10::optional<torch::Tensor> carry, bool carry_in, bool final_store);
torch::Tensor softcap_sm100_epilogue_selftest(std::vector<double> multipliers, double softcap);
// Architecture-independent kernels and the mma.sync reference forward (also in SM90 builds).
std::vector<torch::Tensor> fused_softcap_linear_logp_sm90_forward(
    torch::Tensor hidden, torch::Tensor weight, torch::Tensor target,
    torch::optional<torch::Tensor> bias, double output_multiplier, double softcap,
    bool partials_only, bool save_projection);
std::vector<torch::Tensor> merge_softcap_linear_logp_sm90(
    torch::Tensor part_max, torch::Tensor part_sum, torch::Tensor part_zt);
torch::Tensor softcap_z_bf16(torch::Tensor p, double multiplier, double cap);
torch::Tensor softcap_dz_vjp_bf16(torch::Tensor p, torch::Tensor z, torch::Tensor lse,
                                  torch::Tensor g, torch::Tensor target, torch::Tensor target_grad,
                                  int64_t v0, double multiplier, double cap, torch::Tensor dx,
                                  c10::optional<torch::Tensor> dx_t);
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
torch::Tensor det_gemm_fwd(torch::Tensor a, torch::Tensor b, bool fixed_leaf_tree);
torch::Tensor det_gemm_fwd_rhs_transposed(torch::Tensor a, torch::Tensor bt, bool fixed_leaf_tree);
torch::Tensor det_gemm_da(torch::Tensor dc, torch::Tensor b);
torch::Tensor det_gemm_db(torch::Tensor a, torch::Tensor dc);
torch::Tensor det_gemm_db_transposed(torch::Tensor a, torch::Tensor dc, bool fixed_leaf_tree);
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
// seg8_fp32_sm90.v1 GEMM (csrc/cuda/gemm/seg8_gemm_sm90.cu)
bool seg8_gemm_sm90_compiled();
torch::Tensor seg8_gemm_sm90(torch::Tensor a, torch::Tensor w, int64_t segments, int64_t per_cta,
                             bool out_fp32, int64_t cluster_n, int64_t max_ctas, bool fused_fold);
torch::Tensor seg8_gemm_probe_sm90(torch::Tensor a, torch::Tensor w, int64_t segments);
// gen-2 op gateup: gate/up + F5 SwiGLU on seg8_fp32_sm90.v1 (seg8_gateup_gemm_sm90.cu, namespace
// seg8gu, from gen2/gateup-tail a82935e78)
torch::Tensor seg8_gemm_sm90_mn(torch::Tensor a, torch::Tensor w, bool a_mn, bool b_mn,
                                int64_t segments, int64_t per_cta, bool out_fp32,
                                int64_t cluster_n, int64_t cluster_m, int64_t max_ctas,
                                int64_t k_total);
torch::Tensor seg8_gemm_sm90_trim(torch::Tensor a, torch::Tensor w, bool a_mn, bool b_mn,
                                  int64_t segments, int64_t per_cta, bool out_fp32,
                                  int64_t cluster_n, int64_t k_total);
torch::Tensor seg8_gemm_probe_sm90(torch::Tensor a, torch::Tensor w, int64_t segments);
torch::Tensor seg8_gemm_sm90_mn_lanes(torch::Tensor a, torch::Tensor w, bool a_mn, bool b_mn,
                                      int64_t lanes, int64_t seg_per_lane, bool combine,
                                      int64_t cluster_n, int64_t cluster_m, bool trim);
// Fused gate/up GEMM + F5 SwiGLU epilogue on seg8_fp32_sm90.v1 (packed w_gu read in place)
std::vector<torch::Tensor> seg8_gateup_swiglu_sm90(torch::Tensor x, torch::Tensor w_gu,
                                                   int64_t per_cta, bool train, int64_t cluster_n,
                                                   int64_t max_ctas);
torch::Tensor seg8_gemm_sm90_partials(torch::Tensor a, torch::Tensor w, int64_t segments,
                                      int64_t per_cta, int64_t cluster_n, int64_t max_ctas,
                                      int64_t cluster_m);
// strict gate/up + F5 SwiGLU decode tail (csrc/cuda/gemm/seg8_gateup_swiglu_sm90.cu)
torch::Tensor seg8_tree_combine_swiglu_sm90(torch::Tensor part);
// Fused q|k|v|gate projection + F2 epilogue on seg8_fp32_sm90.v1 (seg8_qkvg_f2_sm90.cu, gen-2 op qkvg)
std::vector<torch::Tensor> seg8_qkvg_f2_sm90(torch::Tensor h, torch::Tensor w,
                                             c10::optional<torch::Tensor> positions,
                                             c10::optional<torch::Tensor> cosine,
                                             c10::optional<torch::Tensor> sine, bool is_local,
                                             int64_t q_heads, int64_t kv_heads, int64_t per_cta,
                                             int64_t cluster_n, int64_t tail_groups,
                                             int64_t tail_z, int64_t max_ctas);
// res_f1: F1 (residual + post/pre norm) consumer of the seg8 o_proj / down GEMMs
// (csrc/cuda/gemm/seg8_res_f1_sm90.cu)
bool seg8_res_f1_sm90_compiled();
std::vector<torch::Tensor> seg8_res_f1_persist_sm90(std::vector<torch::Tensor> src,
                                                    torch::Tensor residual, torch::Tensor post_w,
                                                    torch::Tensor pre_w, double post_eps,
                                                    double pre_eps);
// seg8_lora_fp32_sm90.v1 fold point (csrc/cuda/gemm/seg8_lora_base_sm90.cu, seg8_lora_fold_sm90.cu)
torch::Tensor seg8_tmap_sw128_sm90(torch::Tensor t, int64_t box_rows);
torch::Tensor seg8_gemm_sm90_foldpoint(torch::Tensor a, torch::Tensor w, torch::Tensor w_map,
                                       c10::optional<torch::Tensor> xw,
                                       c10::optional<torch::Tensor> xw_map, int64_t segments,
                                       int64_t per_cta, int64_t cluster_n);
std::vector<torch::Tensor> seg8_lora_fold_sm90(torch::Tensor planes, int64_t n_out,
                                               torch::Tensor up, int64_t u_col0, int64_t u_cols,
                                               torch::Tensor lw, torch::Tensor lw_map, double s,
                                               int64_t ns, int64_t win, bool scale_l,
                                               bool write_v);
#endif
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
torch::Tensor swiglu_packed_forward_vec_cuda(torch::Tensor gate_up);
torch::Tensor swiglu_packed_backward_dgu_vec_cuda(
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

// Muse-Glimmer [F1]: post-norm, residual add, pre-norm. csrc/cuda/norm/fused_add_norm.cu
void fused_add_norm_forward_cuda(
    torch::Tensor hidden, torch::Tensor residual,
    torch::Tensor post_w, torch::Tensor pre_w,
    torch::Tensor res_out, torch::Tensor pre_out,
    torch::Tensor rstd_post, torch::Tensor rstd_pre,
    double post_eps, double pre_eps);
void fused_add_norm_backward_cuda(
    torch::Tensor g_res, torch::Tensor g_pre,
    torch::Tensor hidden, torch::Tensor res_out,
    torch::Tensor post_w, torch::Tensor pre_w,
    torch::Tensor rstd_post, torch::Tensor rstd_pre,
    torch::Tensor d_hidden, torch::Tensor d_residual,
    torch::Tensor partial_post_w, torch::Tensor partial_pre_w);

// FP64 has to be rejected here. AT_DISPATCH_FLOATING_TYPES_AND2 instantiates
// double, and the kernel's generic load/store cast through float, so a FP64 call
// returned FP64 tensors carrying FP32 precision -- about 7e-07 of error -- with no
// error raised. The Python wrappers reject FP64 first, so this is only reachable
// by calling the binding directly, but failing open on precision is the wrong
// default for an operator whose whole contract is about where the casts are.
static void fused_add_norm_check_dtype(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(
      t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kFloat16 ||
          t.scalar_type() == torch::kBFloat16,
      name, " must have dtype fp16, bf16, or fp32, got ", t.scalar_type());
}

static void fused_add_norm_check_pair(
    const torch::Tensor& a, const char* an, const torch::Tensor& b, const char* bn) {
  rmsnorm_check_input(a, an);
  rmsnorm_check_input(b, bn);
  fused_add_norm_check_dtype(a, an);
  fused_add_norm_check_dtype(b, bn);
  TORCH_CHECK(a.sizes() == b.sizes(), an, " and ", bn, " must share shape");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), an, " and ", bn, " must share dtype");
  TORCH_CHECK(a.device() == b.device(), an, " and ", bn, " must be on the same device, got ",
              a.device(), " and ", b.device());
}

// Every tensor has to be on hidden's device, because the launchers take their
// CUDAGuard from hidden alone. A residual or a weight on another device is then
// dereferenced as if it lived on hidden's, which is an illegal access at best and
// silent garbage at worst, and neither says what went wrong.
static void fused_add_norm_check_device(
    const torch::Tensor& ref, const char* rn, const torch::Tensor& t, const char* tn) {
  TORCH_CHECK(t.device() == ref.device(), tn, " must be on the same device as ", rn,
              ", got ", t.device(), " and ", ref.device());
}

// rstd_post / rstd_pre come back from the forward and go into the backward, so a
// direct caller can hand over anything shaped [T]. The kernel reads them through
// data_ptr<float>() with an implicit stride of one: data_ptr throws on a wrong
// dtype, but a strided 1-D view such as rstd[::2] is read as if it were packed and
// silently produces different gradients. Measured on a 4x64 row: the two calls
// disagree.
static void fused_add_norm_check_rstd(
    const torch::Tensor& t, const char* name, int64_t rows, const torch::Tensor& ref) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32, got ",
              t.scalar_type());
  TORCH_CHECK(t.dim() == 1 && t.size(0) == rows, name, " must be [T] with T=", rows,
              ", got shape ", t.sizes());
  fused_add_norm_check_device(ref, "hidden", t, name);
}

std::vector<torch::Tensor> fused_add_norm_forward(
  torch::Tensor hidden, torch::Tensor residual,
  torch::Tensor post_w, torch::Tensor pre_w,
  double post_eps, double pre_eps)
{
  fused_add_norm_check_pair(hidden, "hidden", residual, "residual");
  fused_add_norm_check_pair(post_w, "post_weight", pre_w, "pre_weight");
  fused_add_norm_check_device(hidden, "hidden", post_w, "post_weight");
  fused_add_norm_check_device(hidden, "hidden", pre_w, "pre_weight");
  TORCH_CHECK(hidden.dim() == 2, "hidden must be 2D [T, H]");
  // A zero feature dimension passes every other check -- dim 2, weight 1-D, 0 == 0 --
  // and reaches the kernel, where the row mean is div_rn(sum, 0.0f) and every rstd
  // comes back NaN. Measured through this entry point: rstd_post was [nan, nan, nan,
  // nan]. The Python wrapper rejects it first; this binding is public.
  TORCH_CHECK(hidden.size(1) > 0, "hidden.size(1) must be non-zero");
  TORCH_CHECK(post_w.dim() == 1, "post_weight must be 1D [H]");
  TORCH_CHECK(hidden.size(1) == post_w.size(0), "hidden.size(1) must equal weight size");

  auto T = hidden.size(0);
  auto res_out = torch::empty_like(hidden);
  auto pre_out = torch::empty_like(hidden);
  auto f32 = hidden.options().dtype(torch::kFloat32);
  auto rstd_post = torch::empty({T}, f32);
  auto rstd_pre = torch::empty({T}, f32);

  fused_add_norm_forward_cuda(hidden, residual, post_w, pre_w,
                              res_out, pre_out, rstd_post, rstd_pre, post_eps, pre_eps);
  return {res_out, pre_out, rstd_post, rstd_pre};
}

std::vector<torch::Tensor> fused_add_norm_backward(
  torch::Tensor g_res, torch::Tensor g_pre,
  torch::Tensor hidden, torch::Tensor res_out,
  torch::Tensor post_w, torch::Tensor pre_w,
  torch::Tensor rstd_post, torch::Tensor rstd_pre)
{
  fused_add_norm_check_pair(g_res, "grad_residual_out", g_pre, "grad_pre_normed");
  fused_add_norm_check_pair(hidden, "hidden", res_out, "residual_out");
  fused_add_norm_check_pair(post_w, "post_weight", pre_w, "pre_weight");
  TORCH_CHECK(g_res.sizes() == hidden.sizes(), "cotangents and hidden must share shape");
  // The launcher dispatches on hidden.scalar_type() and then takes
  // g_res.data_ptr<x_t>(), so FP32 cotangents against BF16 hidden raised from the
  // pointer cast with a message about the cast and not about the input.
  TORCH_CHECK(g_res.scalar_type() == hidden.scalar_type(),
              "grad_residual_out must have hidden's dtype, got ", g_res.scalar_type(),
              " and ", hidden.scalar_type());
  TORCH_CHECK(g_pre.scalar_type() == hidden.scalar_type(),
              "grad_pre_normed must have hidden's dtype, got ", g_pre.scalar_type(),
              " and ", hidden.scalar_type());
  TORCH_CHECK(hidden.dim() == 2, "hidden must be 2D [T, H]");
  TORCH_CHECK(hidden.size(1) > 0, "hidden.size(1) must be non-zero");  // see the forward
  // The forward checked the weight rank and length and the backward did not, so a
  // weight shorter than the width was read past its allocation for every column:
  // the kernel indexes post_w + col and pre_w + col for all col < H. Measured with
  // a half-width weight at 4x64, the call returned without raising.
  TORCH_CHECK(post_w.dim() == 1, "post_weight must be 1D [H]");
  TORCH_CHECK(hidden.size(1) == post_w.size(0), "hidden.size(1) must equal weight size");
  fused_add_norm_check_device(hidden, "hidden", g_res, "grad_residual_out");
  fused_add_norm_check_device(hidden, "hidden", g_pre, "grad_pre_normed");
  fused_add_norm_check_device(hidden, "hidden", post_w, "post_weight");
  fused_add_norm_check_device(hidden, "hidden", pre_w, "pre_weight");
  fused_add_norm_check_rstd(rstd_post, "rstd_post", hidden.size(0), hidden);
  fused_add_norm_check_rstd(rstd_pre, "rstd_pre", hidden.size(0), hidden);

  auto f32 = hidden.options().dtype(torch::kFloat32);
  auto d_hidden = torch::empty(hidden.sizes(), f32);
  auto d_residual = torch::empty(hidden.sizes(), f32);
  auto partial_post = torch::empty(hidden.sizes(), f32);
  auto partial_pre = torch::empty(hidden.sizes(), f32);

  fused_add_norm_backward_cuda(g_res, g_pre, hidden, res_out, post_w, pre_w,
                               rstd_post, rstd_pre,
                               d_hidden, d_residual, partial_post, partial_pre);
  return {d_hidden, d_residual, partial_post, partial_pre};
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

torch::Tensor swiglu_packed_forward_vec(torch::Tensor gate_up) {
  return swiglu_packed_forward_vec_cuda(gate_up);
}

torch::Tensor swiglu_packed_backward_dgu_vec(
    torch::Tensor dy,
    torch::Tensor gate_up) {
  return swiglu_packed_backward_dgu_vec_cuda(dy, gate_up);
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

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
// Muse Glimmer gated attention (RFC #501 F4), NVIDIA PTX only.
std::vector<torch::Tensor> gated_attention_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor gate,
    torch::Tensor cu_seqlens_q, torch::Tensor seqlen_k, torch::optional<torch::Tensor> kv_start,
    torch::optional<torch::Tensor> block_table, torch::optional<torch::Tensor> seq_of_token,
    int64_t max_seqlen_q, int64_t max_seqlen_k, bool split, bool save_aux, double scale_log2,
    double log2e, bool local);
std::vector<torch::Tensor> gated_attention_backward(
    torch::Tensor dy, torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor gate,
    torch::Tensor ob, torch::Tensor lse, torch::Tensor cu_seqlens, int64_t max_seqlen,
    double scale_log2, double sm_scale, double log2e, bool local);
torch::Tensor gated_attention_check_pages(torch::Tensor cu, torch::Tensor lens,
                                          torch::Tensor table, int64_t pages);
void gated_attention_write_kv_cache(torch::Tensor k, torch::Tensor v, torch::Tensor k_cache,
                                    torch::Tensor v_cache, torch::Tensor slot_mapping);
// Muse overlay op gated_attn (kernel loop commit 6ceb637ed), same signatures.
std::vector<torch::Tensor> gated_attention_ov_attn_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor gate,
    torch::Tensor cu_seqlens_q, torch::Tensor seqlen_k, torch::optional<torch::Tensor> kv_start,
    torch::optional<torch::Tensor> block_table, torch::optional<torch::Tensor> seq_of_token,
    int64_t max_seqlen_q, int64_t max_seqlen_k, bool split, bool save_aux, double scale_log2,
    double log2e, bool local);
std::vector<torch::Tensor> gated_attention_ov_attn_backward(
    torch::Tensor dy, torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor gate,
    torch::Tensor ob, torch::Tensor lse, torch::Tensor cu_seqlens, int64_t max_seqlen,
    double scale_log2, double sm_scale, double log2e, bool local);
std::string gated_attention_ov_attn_build_id();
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
#if defined(KERNEL_ALIGN_WITH_CUDA)
    m.def("qknorm_scaled_rope_forward", &qknorm_scaled_rope_forward_cuda,
          "Muse Glimmer F2 fixed-tree BF16 forward (no autograd)");
    m.def("qknorm_scaled_rope_backward", &qknorm_scaled_rope_backward_cuda,
          py::arg("q"), py::arg("k"), py::arg("gq"), py::arg("gk"),
          py::arg("rq"), py::arg("rk"), py::arg("positions"), py::arg("cosine"),
          py::arg("sine"), py::arg("local"), py::arg("saved_positions") = false,
          "Muse Glimmer F2 fixed-tree BF16 first-order backward");
#endif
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
    m.def("fused_softcap_linear_logp_sm90", &fused_softcap_linear_logp_sm90_forward,
          "Muse softcap LM-head selected log-prob forward, SM90; canonical 128-tile partials",
          py::arg("hidden"), py::arg("weight"), py::arg("target"),
          py::arg("bias") = py::none(), py::arg("output_multiplier"), py::arg("softcap"),
          py::arg("partials_only") = false, py::arg("save_projection") = false);
    m.def("fused_softcap_linear_logp_wgmma_sm90", &fused_softcap_linear_logp_wgmma_sm90_forward,
          "Muse softcap LM-head selected log-prob forward on TMA + WGMMA, SM90; same canonical "
          "128-tile partials and arithmetic as fused_softcap_linear_logp_sm90 (bias-free)",
          py::arg("hidden"), py::arg("weight"), py::arg("target"),
          py::arg("bias") = py::none(), py::arg("output_multiplier"), py::arg("softcap"),
          py::arg("partials_only") = false, py::arg("save_projection") = false);
    m.def("softcap_wgmma_set_device_targets", &softcap_wgmma_set_device_targets,
          "Strict decode graphs: narrow the wgmma LM-head target ids on the device (caller-checked)",
          py::arg("on"));
    m.def("merge_softcap_linear_logp_sm90", &merge_softcap_linear_logp_sm90,
          "Merge Muse softcap FP32 partials in ascending global vocabulary order");
    m.def("softcap_projection_wgmma_sm90", &softcap_projection_wgmma_sm90,
          "Muse softcap LM-head BF16 projection of one vocabulary slice on the forward TMA + "
          "WGMMA engine, SM90: the forward's K-ascending FP32 chain and its BF16 projection "
          "store (save_projection words), no softcap, partials or host sync",
          py::arg("hidden"), py::arg("w_tile"), py::arg("out"));
    m.def("softcap_dw_wgmma_sm90", &softcap_dw_wgmma_sm90,
          "Muse softcap LM-head dW for one vocabulary tile on TMA + WGMMA, SM90: FP32 fold of "
          "256-row block chains in registers (first stored, later add.rn), one BF16 store; "
          "dx [n, Vt] and x [n, D] are read MN-major in place; row-chunked calls continue the "
          "fold from / store it to an FP32 carry (carry_in, final_store=False), same bits",
          py::arg("dx"), py::arg("x"), py::arg("out"), py::arg("n_rows"),
          py::arg("carry") = py::none(), py::arg("carry_in") = false,
          py::arg("final_store") = true);
    m.def("softcap_dh_wgmma_sm90", &softcap_dh_wgmma_sm90,
          "Muse softcap LM-head dHidden for one vocabulary tile on TMA + WGMMA, SM90: one "
          "K-ascending chain from +0, FP32 add.rn fold into gh_f32 (first: +0 + p), BF16 store on "
          "the last tile",
          py::arg("dx"), py::arg("w_tile"), py::arg("gh_f32"), py::arg("out_bf16"),
          py::arg("first"), py::arg("last"));
    m.def("softcap_z_bf16", &softcap_z_bf16,
          "Muse softcap of a BF16 projection with the PyTorch chain's BF16 stores (*multiplier, "
          "*fp32(1/cap), tanhf, *cap), SM90 build",
          py::arg("p"), py::arg("multiplier"), py::arg("cap"));
    m.def("softcap_dz_vjp_bf16", &softcap_dz_vjp_bf16,
          "Muse softcap LM-head backward of one vocabulary tile: target-excluded dz and the BF16 "
          "softcap VJP in one pass, writing dx and (optionally) dx^T for the dW kernel, SM90 build",
          py::arg("p"), py::arg("z"), py::arg("lse"), py::arg("g"), py::arg("target"),
          py::arg("target_grad"), py::arg("v0"), py::arg("multiplier"), py::arg("cap"),
          py::arg("dx"), py::arg("dx_t") = py::none());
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

#if defined(RL_KERNEL_ENABLE_SM100)
    m.def("seg8_gemm_sm100", &seg8_gemm_sm100,
          "seg8_fp32_sm100.v1: op(a) @ op(w)^T over fixed K segments, FP32 canonical tree; BF16 "
          "(one rounding) or FP32 root. per_cta / cta_group (0 = auto) are schedule only",
          py::arg("a"), py::arg("w"), py::arg("segments"), py::arg("out_fp32") = false,
          py::arg("a_mn") = false, py::arg("b_mn") = false, py::arg("scale") = 1.0,
          py::arg("plus_zero") = false, py::arg("k_total") = 0, py::arg("per_cta") = 0,
          py::arg("cta_group") = 0);
    m.def("seg8_sm100_constant_weights", &seg8_sm100_constant_weights,
          "Promise (this thread): no kernel in flight writes a weight operand. Returns the old value",
          py::arg("on"));
    m.def("seg8_lora_sm100", &seg8_lora_sm100,
          "seg8_lora_fp32_sm100.v1: bf16(root + fl32(scale * l)), the LoRA term at the FP32 root",
          py::arg("a"), py::arg("w"), py::arg("segments"), py::arg("b_mn"), py::arg("la"),
          py::arg("lb"), py::arg("lb_mn"), py::arg("slices"), py::arg("scale"),
          py::arg("per_cta") = 0, py::arg("cta_group") = 0);
    m.def("seg8_gemm_probe_sm100", &seg8_gemm_probe_sm100,
          "seg8_fp32_sm100.v1 probe: FP32 segment partials [segments, M, N] (mma.sync reference)",
          py::arg("a"), py::arg("w"), py::arg("segments"));
    m.def("seg8_qkvg_f2_sm100", &seg8_qkvg_f2_sm100,
          "seg8_fp32_sm100.v1 q|k|v|gate projection with the strict F2 epilogue: (q, k, v, gate)",
          py::arg("h"), py::arg("w"), py::arg("positions"), py::arg("cosine"), py::arg("sine"),
          py::arg("is_local"), py::arg("q_heads"), py::arg("kv_heads"), py::arg("per_cta") = 0,
          py::arg("cta_group") = 0);
    m.def("seg8_gateup_swiglu_sm100", &seg8_gateup_swiglu_sm100,
          "seg8_fp32_sm100.v1 gate/up GEMM on w_gu = cat[Wg; Wu] with the F5 SwiGLU epilogue: "
          "[s] or [s, gu] (train)",
          py::arg("x"), py::arg("w_gu"), py::arg("train"), py::arg("per_cta") = 0,
          py::arg("cta_group") = 0);
    m.def("seg8_res_f1_persist_sm100", &seg8_res_f1_persist_sm90,
          "res_f1: [BF16 hidden] or FP32 rank roots -> (residual_out, pre_normed), F1 bytes",
          py::arg("src"), py::arg("residual"), py::arg("post_w"), py::arg("pre_w"),
          py::arg("post_eps"), py::arg("pre_eps"));
    m.def("softcap_linear_logp_sm100", &softcap_linear_logp_sm100_forward,
          "Muse softcap LM-head selected log-prob forward on TMA + tcgen05, SM100; canonical "
          "128-column partials (bias-free)",
          py::arg("hidden"), py::arg("weight"), py::arg("target"), py::arg("bias") = py::none(),
          py::arg("output_multiplier"), py::arg("softcap"), py::arg("partials_only") = false,
          py::arg("save_projection") = false);
    m.def("softcap_sm100_set_device_targets", &softcap_sm100_set_device_targets,
          "Strict decode graphs: narrow the LM-head target ids on the device (caller-checked)",
          py::arg("on"));
    m.def("softcap_sample_sm100", &softcap_sample_sm100,
          "First half of a sampled step, SM100: (FP32 softcapped logits, the same in BF16, "
          "target-free canonical partials)",
          py::arg("hidden"), py::arg("weight"), py::arg("output_multiplier"), py::arg("softcap"),
          py::arg("z_out") = py::none(), py::arg("partials_out") = py::none());
    m.def("softcap_sampled_logp_sm100", &softcap_sampled_logp_sm100,
          "Second half: (logp, lse) of the sampled ids, the bits of softcap_linear_logp_sm100; with "
          "flag also (flag | flag_bit of a row whose id is outside the vocabulary)",
          py::arg("z"), py::arg("partials"), py::arg("target"), py::arg("flag") = py::none(),
          py::arg("flag_bit") = 0);
    m.def("muse_decode_tables_sm100", &muse_decode_tables_sm100,
          "Strict decode graph step: (seq_lens, sliding_lens, sliding_origins, full table, sliding "
          "table) int32; error bits are OR-ed into flag",
          py::arg("meta"), py::arg("slots"), py::arg("req"), py::arg("req_to_token"),
          py::arg("flag"), py::arg("capacity"), py::arg("full_pages"), py::arg("sliding_pages"),
          py::arg("max_len"), py::arg("check_slots"));
    m.def("muse_boundary_norms_sm100", &muse_boundary_norms_sm100,
          "The norms outside F1 in one kernel, PyTorch's bytes: ids -> (embedding norm, first input "
          "norm); residual, w1 -> (final norm of residual + post-norm); with_stats appends the FP32 "
          "means of squares [M, 2]",
          py::arg("x"), py::arg("ids"), py::arg("residual"), py::arg("w1"), py::arg("w2"),
          py::arg("eps1"), py::arg("eps2"), py::arg("with_stats") = false);
    m.def("softcap_projection_sm100", &softcap_projection_sm100,
          "Muse softcap LM-head BF16 projection of one vocabulary slice (the forward's chain), SM100",
          py::arg("hidden"), py::arg("w_tile"), py::arg("out"));
    m.def("softcap_dw_sm100", &softcap_dw_sm100,
          "Muse softcap LM-head dW of one vocabulary tile, SM100: FP32 fold of 256-row block "
          "chains, one BF16 store; row-chunked calls continue through an FP32 carry",
          py::arg("dx"), py::arg("x"), py::arg("out"), py::arg("n_rows"),
          py::arg("carry") = py::none(), py::arg("carry_in") = false,
          py::arg("final_store") = true);
    m.def("softcap_dh_sm100", &softcap_dh_sm100,
          "Muse softcap LM-head dHidden of one vocabulary tile, SM100: one K-ascending chain from "
          "+0, FP32 fold into gh_f32, BF16 store on the last tile",
          py::arg("dx"), py::arg("w_tile"), py::arg("gh_f32"), py::arg("out_bf16"),
          py::arg("first"), py::arg("last"));
    m.def("softcap_sm100_epilogue_selftest", &softcap_sm100_epilogue_selftest,
          "Mismatches of the LM-head epilogue's BF16 shortcuts over every BF16 input (all 0)",
          py::arg("multipliers"), py::arg("softcap"));
    // Architecture-independent kernels of the softcap LM head (also in the SM90 block above).
    m.def("merge_softcap_linear_logp_sm90", &merge_softcap_linear_logp_sm90,
          "Merge Muse softcap FP32 partials in ascending global vocabulary order");
    m.def("softcap_z_bf16", &softcap_z_bf16, "Muse softcap of a BF16 projection",
          py::arg("p"), py::arg("multiplier"), py::arg("cap"));
    m.def("softcap_dz_vjp_bf16", &softcap_dz_vjp_bf16,
          "Muse softcap LM-head backward of one vocabulary tile: target-excluded dz and BF16 VJP",
          py::arg("p"), py::arg("z"), py::arg("lse"), py::arg("g"), py::arg("target"),
          py::arg("target_grad"), py::arg("v0"), py::arg("multiplier"), py::arg("cap"),
          py::arg("dx"), py::arg("dx_t") = py::none());
    // Test reference only: the mma.sync forward the SM100 one must equal. No strict path calls it.
    m.def("softcap_linear_logp_reference_sm100", &fused_softcap_linear_logp_sm90_forward,
          "Reference mma.sync softcap LM-head forward compiled for SM100 (tests only)",
          py::arg("hidden"), py::arg("weight"), py::arg("target"), py::arg("bias") = py::none(),
          py::arg("output_multiplier"), py::arg("softcap"), py::arg("partials_only") = false,
          py::arg("save_projection") = false);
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
    m.def("det_gemm_fwd", &det_gemm_fwd, "Batch-invariant deterministic GEMM forward (C=A@B)",
          py::arg("a"), py::arg("b"), py::arg("fixed_leaf_tree") = false);
    m.def(
        "det_gemm_fwd_rhs_transposed",
        &det_gemm_fwd_rhs_transposed,
        "Batch-invariant deterministic GEMM with physical Bt[N,K] (C=A@Bt^T)",
        py::arg("a"), py::arg("bt"), py::arg("fixed_leaf_tree") = false);
    m.def("det_gemm_da", &det_gemm_da, "Batch-invariant deterministic GEMM backward dA (dC@B^T)");
    m.def("det_gemm_db", &det_gemm_db, "Batch-invariant deterministic GEMM backward dB (A^T@dC)");
    m.def(
        "det_gemm_db_transposed",
        &det_gemm_db_transposed,
        "Batch-invariant deterministic GEMM backward in canonical [N,K] layout",
        py::arg("a"), py::arg("dc"), py::arg("fixed_leaf_tree") = false);
#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    m.def("seg8_gemm_sm90_compiled", &seg8_gemm_sm90_compiled,
          "Whether the extension contains the seg8_fp32_sm90.v1 GEMM");
    m.def("seg8_gemm_sm90", &seg8_gemm_sm90,
          "seg8_fp32_sm90.v1: a[M,K] @ w[N,K]^T over fixed K segments, FP32 canonical tree",
          py::arg("a"), py::arg("w"), py::arg("segments"), py::arg("per_cta"),
          py::arg("out_fp32"), py::arg("cluster_n") = 0, py::arg("max_ctas") = -1,
          py::arg("fused_fold") = true);
    m.def("seg8_gemm_probe_sm90", &seg8_gemm_probe_sm90,
          "seg8_fp32_sm90.v1 probe: FP32 segment partials [segments, M, N] (simulated reference)",
          py::arg("a"), py::arg("w"), py::arg("segments"));
    m.def("seg8_qkvg_f2_sm90", &seg8_qkvg_f2_sm90,
          "seg8_fp32_sm90.v1 q|k|v|gate projection with the strict F2 epilogue: (q, k, v, gate)",
          py::arg("h"), py::arg("w"), py::arg("positions"), py::arg("cosine"), py::arg("sine"),
          py::arg("is_local"), py::arg("q_heads"), py::arg("kv_heads"), py::arg("per_cta"),
          py::arg("cluster_n"), py::arg("tail_groups") = 0, py::arg("tail_z") = 1,
          py::arg("max_ctas") = -1);
    m.def("seg8_gemm_sm90_mn", &seg8_gemm_sm90_mn,
          "seg8_fp32_sm90.v1 with MN-major (transposed) operands read in place: a [M,K] or [K,M] "
          "(a_mn), w [K,N] (b_mn); must give the bytes of seg8_gemm_sm90 on the transposed copies",
          py::arg("a"), py::arg("w"), py::arg("a_mn"), py::arg("b_mn"), py::arg("segments"),
          py::arg("per_cta"), py::arg("out_fp32"), py::arg("cluster_n") = 0,
          py::arg("cluster_m") = 0, py::arg("max_ctas") = 0, py::arg("k_total") = 0);
    m.def("seg8_gemm_sm90_trim", &seg8_gemm_sm90_trim,
          "seg8_fp32_sm90.v1, trimmed fixed-cost instances (cluster_m = 1): modes (a_mn, b_mn) = "
          "(false, false) w [N,K], (false, true) / (true, true) as seg8_gemm_sm90_mn; must give the "
          "bytes of the default instances",
          py::arg("a"), py::arg("w"), py::arg("a_mn"), py::arg("b_mn"), py::arg("segments"),
          py::arg("per_cta"), py::arg("out_fp32"), py::arg("cluster_n") = 0,
          py::arg("k_total") = 0);
    m.def("seg8_gemm_sm90_mn_lanes", &seg8_gemm_sm90_mn_lanes,
          "seg8_fp32_sm90.v1 MN-major call over `lanes` independent K-blocks side by side (lane l = "
          "K rows [l K/lanes, (l+1) K/lanes), seg_per_lane contract segments each) in one launch: "
          "FP32 lane roots [lanes, M, N], or with combine (2 lanes) bf16(root0 + root1); trim: the "
          "trimmed instances (cluster_m = 1)",
          py::arg("a"), py::arg("w"), py::arg("a_mn"), py::arg("b_mn"), py::arg("lanes"),
          py::arg("seg_per_lane"), py::arg("combine"), py::arg("cluster_n") = 0,
          py::arg("cluster_m") = 0, py::arg("trim") = false);
    m.def("seg8_gateup_swiglu_sm90", &seg8_gateup_swiglu_sm90,
          "seg8_fp32_sm90.v1 gate/up GEMM on the packed w_gu = cat[Wg; Wu] with the F5 SwiGLU "
          "epilogue: [s] or [s, gu] (train)",
          py::arg("x"), py::arg("w_gu"), py::arg("per_cta"), py::arg("train"),
          py::arg("cluster_n") = 0, py::arg("max_ctas") = -1);
    m.def("seg8_gemm_sm90_partials", &seg8_gemm_sm90_partials,
          "seg8_fp32_sm90.v1: the segments / per_cta FP32 subtree roots [z, M, N] of a @ w^T, "
          "unfolded, for a fused consumer of the canonical tree top",
          py::arg("a"), py::arg("w"), py::arg("segments"), py::arg("per_cta"),
          py::arg("cluster_n") = 0, py::arg("max_ctas") = 0, py::arg("cluster_m") = 0);
    m.def("seg8_tree_combine_swiglu_sm90", &seg8_tree_combine_swiglu_sm90,
          "strict gate/up + F5 SwiGLU: s [M, H] from the merged gate/up GEMM's FP32 subtree "
          "roots [z, M, 2H] (tree top, BF16 gate/up, F5); bytes of swiglu_packed_forward(combine)",
          py::arg("part"));
    m.def("seg8_res_f1_sm90_compiled", &seg8_res_f1_sm90_compiled,
          "Whether the extension contains the seg8 res_f1 (residual + F1 norm) consumer");
    m.def("seg8_res_f1_persist_sm90", &seg8_res_f1_persist_sm90,
          "res_f1: [BF16 hidden] or FP32 rank roots -> (residual_out, pre_normed), F1 bytes",
          py::arg("src"), py::arg("residual"), py::arg("post_w"), py::arg("pre_w"),
          py::arg("post_eps"), py::arg("pre_eps"));
    m.def("seg8_tmap_sw128_sm90", &seg8_tmap_sw128_sm90,
          "seg8: cached SWIZZLE_128B TMA map (CPU byte record) of a long-lived BF16 operand",
          py::arg("t"), py::arg("box_rows"));
    m.def("seg8_gemm_sm90_foldpoint", &seg8_gemm_sm90_foldpoint,
          "seg8_lora_fp32_sm90.v1: FP32 subtree planes [Z, M, N + U] of a@w^T and a@xw^T (extra N-tile)",
          py::arg("a"), py::arg("w"), py::arg("w_map"), py::arg("xw"), py::arg("xw_map"),
          py::arg("segments"), py::arg("per_cta"), py::arg("cluster_n") = 0);
    m.def("seg8_lora_fold_sm90", &seg8_lora_fold_sm90,
          "seg8_lora_fp32_sm90.v1 fold point: planes + LoRA term -> BF16 (y or dX) and the rounded u / v",
          py::arg("planes"), py::arg("n_out"), py::arg("up"), py::arg("u_col0"), py::arg("u_cols"),
          py::arg("lw"), py::arg("lw_map"), py::arg("s"), py::arg("ns"), py::arg("win"),
          py::arg("scale_l"), py::arg("write_v"));
#endif
    // registry RMSNorm
    m.def("rmsnorm_forward", &rmsnorm_forward, "Batch-invariant RMSNorm forward CUDA");
    m.def("rmsnorm_backward_dx", &rmsnorm_backward_dx, "Batch-invariant RMSNorm backward dx CUDA");
    m.def("rmsnorm_backward_dw", &rmsnorm_backward_dw, "Deterministic RMSNorm backward dweight CUDA");
    m.def("fused_add_norm_forward", &fused_add_norm_forward,
          "Muse-Glimmer post-norm + residual add + pre-norm forward CUDA");
    m.def("fused_add_norm_backward", &fused_add_norm_backward,
          "Muse-Glimmer post-norm + residual add + pre-norm backward CUDA");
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
    m.def("swiglu_packed_forward_vec", &swiglu_packed_forward_vec,
          "Vectorized packed SwiGLU forward (bf16, intermediate % 8 == 0); bytes equal "
          "swiglu_packed_forward");
    m.def("swiglu_packed_backward_dgu_vec", &swiglu_packed_backward_dgu_vec,
          "Vectorized packed SwiGLU backward (bf16, intermediate % 8 == 0) with a packed gradient "
          "d_gate_up [rows, 2 * intermediate]; bytes equal cat(swiglu_packed_backward, dim=1)");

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

#if !defined(USE_ROCM) && !defined(KERNEL_ALIGN_WITH_ROCM)
    // Muse Glimmer gated attention (RFC #501 F4)
    m.def("gated_attention_forward", &gated_attention_forward,
          "Muse Glimmer strict gated attention forward (y, O_b, lse2)");
    m.def("gated_attention_backward", &gated_attention_backward,
          "Muse Glimmer strict gated attention backward (dq, dk, dv, dgate)");
    m.def("gated_attention_check_pages", &gated_attention_check_pages,
          "Pack query offsets, KV lengths and per-sequence page validation flags");
    m.def("gated_attention_write_kv_cache", &gated_attention_write_kv_cache,
          "Copy K/V rows into the paged cache by slot");
    // Muse overlay op gated_attn: selected only by rl_engine/ops/muse_overlay.py.
    m.def("gated_attention_ov_attn_forward", &gated_attention_ov_attn_forward,
          "Overlay gated_attn (6ceb637ed) strict gated attention forward (y, O_b, lse2)");
    m.def("gated_attention_ov_attn_backward", &gated_attention_ov_attn_backward,
          "Overlay gated_attn (6ceb637ed) strict gated attention backward (dq, dk, dv, dgate)");
    m.def("gated_attention_ov_attn_build_id", &gated_attention_ov_attn_build_id,
          "Overlay gated_attn build identity (commit; sm90a)");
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
