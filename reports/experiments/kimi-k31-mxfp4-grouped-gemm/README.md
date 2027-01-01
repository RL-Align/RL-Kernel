# Kimi K3.1 grouped expert measurements on H200

The [H200 results](h200-table.md) cover one NVIDIA H200 with the SM90 builds
of `3c9f2c6e` (scalar) and `68f4493f` (fixed-tile WGMMA). The
[operator guide](../../../docs/operators/mxfp4-grouped-expert-gemm.md)
describes the two precision profiles. The
[reproduction notes](../../../docs/assets/validation/kimi-k31-mxfp4-grouped-gemm/README.md#reproduction)
give the build flags, benchmark commands, checkpoint layout and procedure
for matching the two revisions. The H100 NVL measurements there are separate.

## Reading the results

- `ep32_rank0` uses 16 active experts from a bank of 28. Latency arrays
  follow `tokens` order. Each entry is the median of seven CUDA-event
  samples after three warmups. Peaks are additional PyTorch allocations
  above resident tensors in MiB. Timing covers the local MLP and combine
  with a retained graph for input and routing gradients. It excludes
  dispatch, communication and LoRA.
- `paired` compares the two revisions in separate processes with weighted
  SiTU in both. SHA-256 digests matched for weights, scales, inputs,
  probabilities and upstream gradients. The endpoint samples cover T=1
  and T=4096. `changed_bf16` counts elements with different bit patterns
  in the combined output of shape `[T, 3584]`. The BMM and CUDA Graph
  comparison used a separate run of the [benchmark](../../../benchmarks/benchmark_kimi_k31_mxfp4_grouped_gemm.py).
- `w4a16_ep1_training` uses a synthetic bank of 896 experts. Forward
  records autograd state. The rank-8 case uses both adapters with
  `alpha=8`. Outside timing, the three shuffled microbatches ran backward
  in reverse order with the original token IDs.
- The [checkpoint audit](../../../benchmarks/validate_kimi_k31_mxfp4_grouped_gemm.py)
  uses layer 1 expert 0 from the pinned checkpoint. The other 15 active
  experts use rotated rows. Counts for singleton and EP comparisons sum
  differences across the checked outputs and gradients. EP>1 uses
  sequential owners on one GPU. Multi-rank NCCL was not exercised.

## Supplemental block check

The synthetic EP=1 check composes latent down projection, routed experts,
home combine, latent RMSNorm and up projection, and the shared MLP.
The router IDs and probabilities stay fixed. Both projections have
per-expert rank-8 adapters. For each profile, the check compares a
4,096-token batch with shuffled groups of 1, 32, 2,048 and 2,015 tokens
in one canonical backward session. It compares the output and 12
gradients by raw bits after restoring token order. `no_grad_y` compares
the training and inference outputs on the full batch.

The block and historical comparison are supplemental measurements.
The standard benchmark commands cover the BMM, replay and full-owner
experiments. Full-model training and rollout were outside this run.
