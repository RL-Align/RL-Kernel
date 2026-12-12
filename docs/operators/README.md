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
- [Standard Attention](attention.md)
- [Fused LogP](fused-logp.md)
- [Fused Linear LogP](linear-logp.md)
- [Batch-Invariant LogP](batch-invariant-logp.md)
- [Fused Linear LogP TP Test Runbook](linear-logp-tp-test.md)
- [GRPO Loss](grpo-loss.md)
- [RoPE](rope.md)
- [LM Head](lm_head.md)
- [Policy Ratio + KL Penalty](ratio-kl.md)
- [Pack and Pad](pack-and-pad.md)
- [Matmul](matmul.md)
- [Sampling](sampling.md)
- [Token Embedding](embedding.md)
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
- [Latent MoE Projections and Expert Mapping (Kimi K3.1)](latent-expert-mapping.md)
- [MXFP4 Grouped Expert GEMM (Kimi K3.1)](mxfp4-grouped-expert-gemm.md)
- [MXFP4 Weight Dequantization and Epilogue (Kimi K3.1)](mxfp4-weight-dequant.md)
- [Operator Doc Template](../contributing/operator-doc-template.md)
