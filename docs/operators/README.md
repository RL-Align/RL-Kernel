# Operators

Each upstreamed operator must be documented in this section. Treat the documentation page
as part of the operator contract: inputs, outputs, supported backends, dispatch behavior,
accuracy expectations, and known limitations should be clear before merge.

## Required Page Content

Every operator page should include:

- Purpose and target workload.
- Public Python entry point.
- Backend implementations and fallback behavior.
- Input and output tensor shapes, dtypes, devices, and contiguity requirements.
- Accuracy or numerical tolerance expectations.
- Minimal usage example.
- Related tests and benchmarks.

## Current Pages

- [SiLU / SwiGLU Activation](activation.md)
- [Hash Routing](hash-route.md)
- [Stable Top-6 Expert Selection](stable-topk6.md)
- [Stable Top-4 Sigmoid Router](expert-router.md)
- [Router Sqrt-Softplus](router-sqrt-softplus.md)
- [Standard Attention](attention.md)
- [DSV4 RMSNorm with Residual Fork (ROCm)](dsv4-rmsnorm-residual.md)
- [Fused LogP](fused-logp.md)
- [Fused Linear LogP](linear-logp.md)
- [Batch-Invariant LogP](batch-invariant-logp.md)
- [DSv4 MoE Triton Fused Kernels (ROCm)](dsv4-moe-rocm.md)
- [Fused Linear LogP TP Test Runbook](linear-logp-tp-test.md)
- [GRPO Loss](grpo-loss.md)
- [RoPE](rope.md)
- [LM Head](lm_head.md)
- [Policy Ratio + KL Penalty](ratio-kl.md)
- [Pack and Pad](pack-and-pad.md)
- [Matmul](matmul.md)
- [Ordered Reductions](ordered-reduction.md)
- [FP32 Router Gate Projection](router-gate.md)
- [Sampling](sampling.md)
- [Token Embedding](embedding.md)
- [Vision Patch Embedding and 2D Rotation](vision-embed-rope.md)
- DSv4 (SM90 batch-invariant kernel set; start at the [DSv4 design](../architecture/dsv4-design.md)):
  - [DSv4 MoE](dsv4-moe.md)
  - [DSv4 FP8 Group Quant](fp8-group-quant.md)
  - [DSv4 Indexer Stable Top-K](stable-topk.md)
  - [DSv4 Indexer Query RoPE + FP8](indexer-q.md)
  - [DSv4 KV Compressor](compressor.md)
  - [DSv4 MoE Router](dsv4-router.md)
  - [DSv4 mHC](dsv4-mhc.md)
  - [DSv4 Decoder Layer and Model](dsv4-model.md)
  - [DSv4 Selected-Token Log-Probability](dsv4-logprob.md)
- [Final Logit Softcap](final-logit-softcap.md)
- [Learned Router Weights and Capacity](learned-route.md)
- [Router Backward and Result Records](router-training.md)
- [Router Auxiliary Loss](router-aux-loss.md)
- [DSV4 Batch-Invariant Linear (ROCm, task 9)](dsv4-batch-invariant-linear.md)
- [DSV4 mHC Pre, Post, Head and Layer End (ROCm, tasks 1–4 and 8)](dsv4-mhc-rocm.md)
- [Operator Doc Template](../contributing/operator-doc-template.md)
