# Kimi-K3.1 Distributed Ownership & Communication-Order Trace Contract (RFC #924 Item 36)

## Scope

This contract defines the per-rank distributed ownership validator, collective
communication-order provenance tracker, strict fail-closed unsupported-route gate,
and GPU provenance CUDA kernels for `moonshotai/Kimi-K3.1-Pro` (`93` layers,
`896` routed experts, `96` attention heads, `32` DSA indexer heads, `163840` vocab).

## Ownership & Fail-Closed Rules

`K31ParallelTopology` validates and partitions every rank into exact `(tp, cp, dp, pp, ep)`
coordinates with zero-gap, zero-overlap coverage checks:
- `dp * tp * pp * cp == world_size` and `world_size % ep == 0`
- `896 % ep == 0`, `96 % tp == 0`, `32 % tp == 0`, `163840 % tp == 0`
- `sequence_parallel=True` requires `tp > 1`
- Strict mode rejects:
  1. Executing a layer outside the rank's owned PP stage range.
  2. Non-canonical communication orders (outside `SUPPORTED_STRICT_COMM_ORDERS`).
  3. Any fallback kernel (`fallback_used=True`) or unqualified `kernel_id`.
  4. Any non-finite (`NaN`/`Inf`) value in traced tensor shards.
  5. Out-of-range routed expert IDs (`< 0` or `>= 896`).

## CUDA Kernels (`csrc/cuda/distributed/k31_distributed_ownership_trace.cu`)

1. `k31_rank_slice_provenance_hash(tensor, salt)`:
   - 2-stage deterministic, order-sensitive SplitMix64 streaming `uint4` (`__ldg`) hash
     with fused IEEE-754 non-finite (NaN/Inf) lane detection for `BF16`, `FP16`, `FP32`,
     and raw integer/byte tensors.
   - Detects any 1-bit flip, tensor-chunk swap, or rank/layer salt mismatch.
2. `k31_ep_token_ownership_map(topk_ids, num_experts, ep_world)`:
   - Maps `[T, 16]` routed experts to `(owner_ranks, local_expert_ids, rank_counts,
     rank_digests_u64, invalid_expert_count)` via shared-memory per-block histograms
     and position-salted SplitMix64 routing digests.
