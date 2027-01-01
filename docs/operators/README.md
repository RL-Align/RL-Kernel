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
- [Qwen-Image Latent Normalization](latent-normalize.md)
- [Standard Attention](attention.md)
- [Qwen-Image Joint-Attention Softmax](joint-attn-softmax.md)
- [Fused LogP](fused-logp.md)
- [Fused Linear LogP](linear-logp.md)
- [Batch-Invariant LogP](batch-invariant-logp.md)
- [Fused Linear LogP TP Test Runbook](linear-logp-tp-test.md)
- [GRPO Loss](grpo-loss.md)
- [MLP Down Bias GEMM](mlp-down-gemm.md)
- [RoPE](rope.md)
- [Qwen-Image Multi-Axis RoPE](multi-axis-rope.md)
- [LM Head](lm_head.md)
- [Policy Ratio + KL Penalty](ratio-kl.md)
- [Pack and Pad](pack-and-pad.md)
- [Matmul](matmul.md)
- [Attn-Out Bias GEMM](attn-out-bias-gemm.md)
- [txt_in RMSNorm → Linear](txt-in-rmsnorm-linear.md)
- [Sampling](sampling.md)
- [Token Embedding](embedding.md)
- [Qwen-Image AdaLN Modulation Projection](qwenimage-adaln-mod-projection.md)
- [Qwen-Image Architecture Fingerprint](qwenimage-arch-fingerprint.md)
- [Qwen-Image Final AdaLN Output](qwenimage-final-adaln-out.md)
- [Qwen-Image Sequence Sharding and Arbitrary Lengths](qwenimage-sp.md)
- [Operator Doc Template](../contributing/operator-doc-template.md)
