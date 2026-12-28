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
- [Conditioning Noise Mix](conditioning-noise-mix.md)
- [Fused LogP](fused-logp.md)
- [Fused Linear LogP](linear-logp.md)
- [Batch-Invariant LogP](batch-invariant-logp.md)
- [Fused Linear LogP TP Test Runbook](linear-logp-tp-test.md)
- [GRPO Loss](grpo-loss.md)
- [RoPE](rope.md)
- [LM Head](lm_head.md)
- [Policy Ratio + KL Penalty](ratio-kl.md)
- [Pack and Pad](pack-and-pad.md)
- [Packed Index Copy](packed-index-copy.md)
- [Matmul](matmul.md)
- [Sampling](sampling.md)
- [Token Embedding](embedding.md)
- [Shared Index Select](index-select.md)
- [Final Logit Softcap](final-logit-softcap.md)
- [MiniMax-H3 Timestep Sinusoid](h3-timestep-sinusoid.md)
- [MiniMax-H3 FP32 Timestep MLP](h3-timestep-mlp.md)
- [MiniMax-H3 AdaLN Projection](h3-adaln-projection.md)
- [MiniMax-H3 AdaLN Row Gather](h3-adaln-row-gather.md)
- [MiniMax-H3 RMSNorm and AdaLN Modulation](h3-rmsnorm.md)
- [MiniMax-H3 Per-Head Q/K RMSNorm](h3-qk-rmsnorm-d128.md)
- [MiniMax-H3 Partial Multimodal RoPE](h3-mm-rope.md)
- [MiniMax-H3 AdaLN Gated Residual](h3-adaln-gate-residual.md)
- [MiniMax-H3 Final AdaLN Output](h3-final-adaln-out.md)
- [MiniMax-H3 Euler Step](h3-ode-step.md)
- [MiniMax-H3 Sigma Schedule](h3-sigma-schedule.md)
- [MiniMax-H3 Tensor-Parallel AdaLN Projection](h3-tp-adaln-3mod.md)
- [MiniMax-H3 Sequence-Parallel Norm and AdaLN](h3-sp-norm-adaln.md)
- [MiniMax-H3 Gate/Up and Attention Output Projections](h3-projections.md)
- [MiniMax-H3 FFN Down Projection](h3-ffn-down.md)
- [Video Input Projection FP32](video-input-projection-fp32.md)
- [Video Output Projection FP32](video-output-projection-fp32.md)
- [MiniMax-H3 Video Patch Pack/Unpack](video-patch-pack-unpack.md)
- [MiniMax-H3 One Block, Forward and Backward](h3-one-block.md)
- [MiniMax-H3 Architecture Fingerprint](h3-arch-fingerprint.md)
- [MiniMax-H3 Operator Trace](h3-operator-trace.md)
- [Operator Doc Template](../contributing/operator-doc-template.md)
- [MiniMax-H3 Trajectory Artifact](h3-trajectory-artifact.md)
- [MiniMax-H3 Projection Rows](h3-projection-rows.md)
- [MiniMax-H3 SGLang Rollout Adapter](h3-sglang-rollout.md)
- [MiniMax-H3 Checkpoint Mapper and vLLM-Omni Rollout Adapter](h3-checkpoint-mapper-vllm.md)
- [MiniMax-H3 Tensor/Sequence/Context Parallel Rows](h3-parallel.md)
- [MiniMax-H3 Token Refiner Block](h3-token-refiner.md)
- [MiniMax-H3 Qwen3-VL Layer-50 Text Feature Contract](h3-qwen3vl-layer50-contract.md)
- [MiniMax-H3 Full Transformer and Dual Trajectory](h3-full-transformer.md)
- [MiniMax-H3 Integration Rows](h3-integration.md)
- [MiniMax-H3 VisualVAE Contract](h3-visual-vae-contract.md)
- [MiniMax-H3 AudioVAE Contract](h3-audio-vae.md)
- [MiniMax-H3 FL2VA and Ref2VA Pipeline Contracts](h3-pipeline-contracts.md)
- [MiniMax-H3 Phase B Full Chain](h3-phase-b-full-chain.md)
