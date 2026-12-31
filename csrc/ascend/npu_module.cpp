// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors

#include <torch/extension.h>

#include <vector>

torch::Tensor grpo_grad_ascend(torch::Tensor logits, torch::Tensor target,
                               torch::Tensor metadata, int64_t chunk_rows);
torch::Tensor grpo_stats_ascend(torch::Tensor logits, torch::Tensor target, int64_t chunk_rows);

std::vector<torch::Tensor> batch_invariant_logp_ascend_forward(torch::Tensor logits,
                                                               torch::Tensor target,
                                                               int64_t ignore_index);

torch::Tensor rope_apply_ascend_forward(torch::Tensor x,
                                        torch::Tensor cos,
                                        torch::Tensor sin,
                                        double sin_sign);

torch::Tensor deterministic_paged_decode_ascend(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor schedule,
    double scale, bool bnsd);

std::vector<torch::Tensor> deterministic_attention_ascend_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    bool causal,
    double scale,
    c10::optional<torch::Tensor> key_padding_mask,
    bool outFp32 = false);
std::vector<torch::Tensor> deterministic_attention_backward_ascend(
    torch::Tensor grad_out,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    bool causal,
    double scale,
    c10::optional<torch::Tensor> key_padding_mask);

torch::Tensor prefix_shared_attention_ascend_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v);

torch::Tensor embedding_ascend_forward(torch::Tensor token_ids,
                                       torch::Tensor weight,
                                       bool output_fp32);

torch::Tensor fused_logp_ascend_forward(torch::Tensor logits,
                                        torch::Tensor target);
std::vector<torch::Tensor> fused_logp_ascend_forward_with_lse(torch::Tensor logits,
                                                              torch::Tensor target);
torch::Tensor logprob_backward_ascend(torch::Tensor logits,
                                      torch::Tensor target,
                                      torch::Tensor lse,
                                      torch::Tensor grad_out,
                                      int64_t ignore_index,
                                      bool require_target_range,
                                      torch::optional<torch::Tensor> out_opt);

torch::Tensor lm_head_ascend_forward(torch::Tensor hidden,
                                     torch::Tensor weight,
                                     torch::optional<torch::Tensor> bias,
                                     bool output_fp32);

torch::Tensor det_gemm_rowwise_ascend_fwd_fp32(
    torch::Tensor a,
    torch::Tensor b,
    torch::optional<torch::Tensor> bias = torch::nullopt,
    bool rhs_transposed = false);

torch::Tensor fused_linear_logp_ascend_tiles(
    torch::Tensor hidden, torch::Tensor weight, torch::optional<torch::Tensor> bias,
    torch::Tensor target, torch::optional<torch::Tensor> inverse_temperature, torch::Tensor ranges);

torch::Tensor fused_linear_logp_ascend_stats(
    torch::Tensor hidden, torch::Tensor weight, torch::optional<torch::Tensor> bias,
    torch::Tensor target, torch::optional<torch::Tensor> inverse_temperature);

torch::Tensor fused_linear_logp_ascend_forward(torch::Tensor hidden,
                                               torch::Tensor weight,
                                               torch::optional<torch::Tensor> bias,
                                               torch::Tensor target);

torch::Tensor swiglu_ascend_forward(torch::Tensor gate, torch::Tensor up);
std::vector<torch::Tensor> swiglu_ascend_backward(
    torch::Tensor grad, torch::Tensor gate, torch::Tensor up);

torch::Tensor silu_ascend_forward(torch::Tensor x);
torch::Tensor silu_ascend_backward(torch::Tensor grad, torch::Tensor x);

torch::Tensor det_gemm_ascend_fwd(torch::Tensor a,
                                  torch::Tensor b,
                                  torch::optional<torch::Tensor> bias = torch::nullopt);
torch::Tensor det_gemm_ascend_fwd_rhs_transposed(
    torch::Tensor a,
    torch::Tensor bt,
    torch::optional<torch::Tensor> bias = torch::nullopt);
torch::Tensor det_gemm_ascend_fwd_fp32(torch::Tensor a,
                                       torch::Tensor b,
                                       torch::optional<torch::Tensor> bias = torch::nullopt);
torch::Tensor det_gemm_ascend_da(torch::Tensor dc, torch::Tensor b);
torch::Tensor det_gemm_ascend_db(torch::Tensor a, torch::Tensor dc);
torch::Tensor det_gemm_ascend_db_transposed(torch::Tensor a, torch::Tensor dc);

torch::Tensor reduce_rows_fp32_left_fold_ascend(torch::Tensor input);

torch::Tensor rmsnorm_ascend_forward(torch::Tensor x,
                                     torch::Tensor weight,
                                     torch::Tensor rstd);
std::vector<torch::Tensor> rmsnorm_ascend_forward_fused(torch::Tensor x,
                                                torch::Tensor weight,
                                                double eps);
std::vector<torch::Tensor> rmsnorm_ascend_backward_fused(torch::Tensor x,
                                                         torch::Tensor weight,
                                                         torch::Tensor rstd,
                                                         torch::Tensor dy);
std::vector<torch::Tensor> rmsnorm_ascend_backward(torch::Tensor x,
                                                   torch::Tensor weight,
                                                   torch::Tensor rstd,
                                                   torch::Tensor dy);

int64_t deterministic_collective_create(
    torch::Tensor staging, int64_t world_size, int64_t rank);
void deterministic_collective_destroy(int64_t handle);
void deterministic_collective_stage(int64_t handle, torch::Tensor input);
void deterministic_collective_reduce(
    int64_t handle, torch::Tensor gathered, torch::Tensor output, int64_t slice_offset);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("grpo_grad_ascend", &grpo_grad_ascend, "Chunked selected LogP and entropy VJP");
    m.def("grpo_stats_ascend", &grpo_stats_ascend, "Selected LogP, entropy and normalizer",
          pybind11::arg("logits"), pybind11::arg("target"), pybind11::arg("chunk_rows") = 48);
    m.def("batch_invariant_logp_ascend",
          &batch_invariant_logp_ascend_forward,
          "Batch-invariant selected-token log-probability (Ascend C forward)");
    m.def("rope_apply_ascend",
          &rope_apply_ascend_forward,
          "GPT-NeoX/HF rotate-half RoPE apply (Ascend C forward/backward primitive)");
    m.def("deterministic_paged_decode_ascend",
          &deterministic_paged_decode_ascend,
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("schedule"),
          py::arg("scale"), py::arg("bnsd"),
          "Deterministic one-query paged KV decode (Ascend C)");
    m.def("deterministic_attention_ascend",
          &deterministic_attention_ascend_forward,
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("causal"),
          py::arg("scale"),
          py::arg("key_padding_mask") = py::none(),
          py::arg("outFp32") = false,
          "Deterministic batch-invariant standard-softmax attention (Ascend C forward)");
    m.def("deterministic_attention_backward_ascend",
          &deterministic_attention_backward_ascend,
          py::arg("grad_out"),
          py::arg("q"),
          py::arg("k"),
          py::arg("v"),
          py::arg("causal"),
          py::arg("scale"),
          py::arg("key_padding_mask") = py::none(),
          "Deterministic batch-invariant standard-softmax attention backward (Ascend C)");
    m.def("prefix_shared_attention_ascend",
          &prefix_shared_attention_ascend_forward,
          "Prefix-shared fused attention (Ascend C forward)");
    m.def("deterministic_collective_create",
          &deterministic_collective_create,
          "Deterministic TP-invariant collective state (Ascend)");
    m.def("deterministic_collective_destroy",
          &deterministic_collective_destroy,
          "Release a deterministic collective state (Ascend)");
    m.def("deterministic_collective_stage",
          &deterministic_collective_stage,
          "Stage a tensor into the collective staging buffer (Ascend)");
    m.def("deterministic_collective_reduce",
          &deterministic_collective_reduce,
          "Fixed-tree ordered reduction over gathered rank tensors (Ascend)");
    m.def("rmsnorm_ascend",
          &rmsnorm_ascend_forward,
          py::arg("x"),
          py::arg("weight"),
          py::arg("rstd"),
          "Batch-invariant RMSNorm (Ascend C forward, rstd precomputed)");
    m.def("rmsnorm_ascend_forward_fused",
          &rmsnorm_ascend_forward_fused,
          py::arg("x"),
          py::arg("weight"),
          py::arg("eps"),
          "Batch-invariant RMSNorm (Ascend C forward, rstd computed in-kernel)");
    m.def("rmsnorm_ascend_backward_fused",
          &rmsnorm_ascend_backward_fused,
          py::arg("x"),
          py::arg("weight"),
          py::arg("rstd"),
          py::arg("dy"),
          "Batch-invariant RMSNorm backward: dx and folded fp32 dgamma in one op");
    m.def("rmsnorm_ascend_backward",
          &rmsnorm_ascend_backward,
          py::arg("x"),
          py::arg("weight"),
          py::arg("rstd"),
          py::arg("dy"),
          "Batch-invariant RMSNorm backward: dx and fp32 row dgamma contributions");
    m.def("embedding_ascend",
          &embedding_ascend_forward,
          "Batch-invariant token embedding (Ascend C forward)");
    m.def("fused_logp_ascend",
          &fused_logp_ascend_forward,
          "Batch-invariant fused selected-token log-probability (Ascend C forward)");
    m.def("fused_logp_ascend_with_lse",
          &fused_logp_ascend_forward_with_lse,
          py::arg("logits"),
          py::arg("target"),
          "Batch-invariant fused selected-token log-probability with LSE "
          "(Ascend C forward)");
    m.def("logprob_backward_ascend",
          &logprob_backward_ascend,
          py::arg("logits"),
          py::arg("target"),
          py::arg("lse"),
          py::arg("grad_out"),
          py::arg("ignore_index"),
          py::arg("require_target_range") = false,
          py::arg("out") = py::none(),
          "Deterministic fused selected-token log-probability backward (Ascend C)");
    m.def("lm_head_ascend",
          &lm_head_ascend_forward,
          "Batch-invariant LM-head projection (Ascend C forward)");
    m.def("fused_linear_logp_ascend_tiles", &fused_linear_logp_ascend_tiles,
          "Centered statistics for contiguous ranges of the local vocabulary");
    m.def("fused_linear_logp_ascend_stats", &fused_linear_logp_ascend_stats,
          "Local maximum, centered sum-exp and selected logit per row (Ascend C)");
    m.def("fused_linear_logp_ascend",
          &fused_linear_logp_ascend_forward,
          "Batch-invariant fused linear log-probability (Ascend C forward)");
    m.def("swiglu_forward", &swiglu_ascend_forward, "SwiGLU forward (Ascend C)");
    m.def("swiglu_backward", &swiglu_ascend_backward, "SwiGLU backward (Ascend C)");
    m.def("silu_forward", &silu_ascend_forward, "SiLU forward (Ascend C)");
    m.def("silu_backward", &silu_ascend_backward, "SiLU backward (Ascend C)");
    m.def("reduce_rows_fp32_left_fold",
          &reduce_rows_fp32_left_fold_ascend,
          "Sequential FP32 dim-0 reduction in physical row order (Ascend C)");
    m.def("det_gemm_rowwise_ascend_fwd_fp32",
          &det_gemm_rowwise_ascend_fwd_fp32,
          py::arg("a"),
          py::arg("b"),
          py::arg("bias") = py::none(),
          py::arg("rhs_transposed") = false,
          "Rowwise FP32-accumulation deterministic GEMM (Ascend C)");
    m.def("det_gemm_ascend_fwd",
          &det_gemm_ascend_fwd,
          py::arg("a"),
          py::arg("b"),
          py::arg("bias") = py::none(),
          "Batch-invariant deterministic GEMM (Ascend C forward, bf16)");
    m.def("det_gemm_ascend_fwd_rhs_transposed",
          &det_gemm_ascend_fwd_rhs_transposed,
          py::arg("a"),
          py::arg("bt"),
          py::arg("bias") = py::none(),
          "Batch-invariant deterministic GEMM with physical [N,K] rhs (Ascend C)");
    m.def("det_gemm_ascend_fwd_fp32",
          &det_gemm_ascend_fwd_fp32,
          py::arg("a"),
          py::arg("b"),
          py::arg("bias") = py::none(),
          "Batch-invariant deterministic GEMM with FP32 output (Ascend C)");
    m.def("det_gemm_ascend_da",
          &det_gemm_ascend_da,
          "Batch-invariant deterministic GEMM input gradient dA = dC @ B^T (Ascend C)");
    m.def("det_gemm_ascend_db",
          &det_gemm_ascend_db,
          "Batch-invariant deterministic GEMM weight gradient dB = A^T @ dC (Ascend C)");
    m.def("det_gemm_ascend_db_transposed",
          &det_gemm_ascend_db_transposed,
          "Batch-invariant deterministic GEMM weight gradient born [N,K] (Ascend C)");
}
