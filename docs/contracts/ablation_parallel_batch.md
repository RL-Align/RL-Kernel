# Kimi-K3.1 Parallel & Batch Schedule Ablation Contract (RFC #924 Item 52)

## Scope

This contract defines the one-at-a-time parallel and batch schedule ablation suite
for `moonshotai/Kimi-K3.1-Pro` (`hidden_size=7168`, `93` layers, `896` routed experts,
`attn_res_block_size=12`), extending the repository's existing `A0-A7` / `C0-C2`
diagnostic matrix (`rl_engine.contracts.diagnostics.attention_matrix`) with dedicated
parallelism and batching controls (`P0`, `PC0-PC5`, `PA1-PA6`).

## Matrix Rows

| Row | Category | Extends | Expected | Semantics |
| --- | --- | --- | --- | --- |
| `P0` | `baseline` | `A0` | `baseline` | Strict canonical replay (FP32 fixed-tree reduction, canonical rank order) |
| `PC0` | `invariant_control` | `C0` | `exact_zero` | Batch-row permutation + inverse unpermutation invariance |
| `PC1` | `invariant_control` | `C1` | `exact_zero` | Padded `[B, S, H]` <-> varlen packed `[T, H]` round-trip invariance |
| `PC2` | `invariant_control` | `C2` | `exact_zero` | TP2/TP4/TP8 permuted rank arrival canonicalized by rank ID + fixed tree |
| `PC3` | `invariant_control` | `C2` | `exact_zero` | EP4/EP8/EP16/EP32 shuffled shard arrival canonicalized by shard ID |
| `PC4` | `invariant_control` | `C1` | `exact_zero` | CP2/CP4 zigzag gather/scatter canonicalization |
| `PC5` | `invariant_control` | `C0` | `exact_zero` | PP2/PP4 microbatch reorder across AttnRes block-12 stage boundaries |
| `PA1` | `root_cause` | `A3` | `diagnostic` | TP8 non-canonical rank arrival order (un-sorted tree drift) |
| `PA2` | `root_cause` | `A4` | `diagnostic` | Linear left-fold vs balanced binary fixed-tree reduction schedule |
| `PA3` | `root_cause` | `A5` | `diagnostic` | EP32 reverse-rank combine vs ascending-rank combine |
| `PA4` | `root_cause` | `A6` | `diagnostic` | Uncanonicalized CP4 zigzag partial reduction order |
| `PA5` | `root_cause` | `A2` | `diagnostic` | BF16 hop-by-hop ring accumulation vs FP32 fixed-tree reduction |
| `PA6` | `comparability_gate` | `A1` | `rejected` | Invalid varlen packing length exceeding `max_seq_len` (fail-closed) |

## CUDA Kernels

Implemented in `csrc/cuda/ablation/k31_parallel_batch_ablation.cu`:

1. `k31_det_fixed_order_reduce(partials, rank_order, schedule_mode)`:
   - Compile-time unrolled 128-bit vectorized (`uint4` BF16x8 / `float4` FP32x4) fixed-order
     reduction kernels for `R in {2, 4, 8, 16, 32}` plus scalar fallback up to `R <= 64`.
   - Supports `FIXED_TREE (0)`, `LINEAR_LEFT (1)`, `LINEAR_REVERSE (2)`, and `BF16_RING (3)`.
2. `k31_pack_unpack_reorder(src, row_map)`:
   - 128-bit streaming (`__ldg` + `__stcs`) gather/reorder/pack/unpack with negative-index
     zero padding.
3. `k31_parallel_schedule_diff(a, b)`:
   - 4x-unrolled XOR-fast-path bitwise, max-abs, max-ULP, and deterministic first-divergent
     `(row, col)` locator via packed 64-bit `atomicMin`.

## Validation Gates

- **Bit-exact parity**: All CUDA kernels match their PyTorch references with `0` bit diffs
  across aligned (`7168`, `1536`) and unaligned (`333`, `517`, `73`) widths in BF16 and FP32.
- **Invariant controls (`PC0-PC5`)**: Must report `0` bitwise mismatches against `P0`.
- **Fail-closed (`PA6`)**: Duplicate/invalid rank permutations, invalid sequence lengths, or
  indivisible CP zigzag lengths raise `ParallelBatchContractError`.
