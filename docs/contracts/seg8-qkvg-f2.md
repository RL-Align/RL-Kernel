# Fused q|k|v|gate projection + F2 epilogue on `seg8_fp32_sm90.v1` (SM90, opt-in)

`rl_engine.ops.gemm.seg8_qkvg_f2(h, w, positions, cos, sin, *, is_local, q_heads, kv_heads)`
returns `(query [M, Hq, 128], key [M, Hk, 128], value [M, Hk, 128], gate [M, Hq * 128])` for BF16
`h [M, K]` and the row-concatenated weight `w = q | k | v | gate` (`[2 (Hq + Hk) 128, K]`).
Muse Glimmer: Hq = 32, Hk = 2 at TP1; a column-parallel TP-r rank passes its shard rows
(Hq / r q heads, Hk / r kv heads, the matching gate rows) and gets exactly the TP1 slices.

## No new arithmetic

The fusion only moves where existing operations run. Every output byte equals the unfused
composition

1. `seg8_linear(h, w_x)` for x in q, k, v, gate ([contract `seg8_fp32_sm90.v1`](seg8-fp32-sm90.md):
   8 canonical K segments, FP32 canonical tree, one BF16 rounding), then
2. `qknorm_scaled_rope_forward(q, k, ...)` ([F2](qknorm-scaled-rope.md), CUDA): per head the FP32
   squares of the BF16 values summed by the fixed 64/32/16/8/4/2/1 pair tree, `rsqrt(sum / 128 +
   1e-5)`, BF16 after the norm, `q * 3.87` rounded to BF16, local layers neox rotate-half with the
   shared BF16 table (products rounded to BF16, FP32 add, BF16 out).

The fused kernels evaluate the same expressions in the same order (`__fmul_rn` / `__fadd_rn`, no
FMA contraction, `rsqrtf` in a translation unit with the same nvcc flags as F2, no fast math). The
tree pairs map onto register and lane positions; FP32 addition is commutative, so a butterfly that
gives every lane of a quad / warp the pair sum computes the same value as F2's one-sided tree.
Hardware scope: SM90 (H100), as the GEMM contract.

## Schedules (never change bytes)

* Subtree size 8 per CTA (prefill): the CTA holds the full FP32 root of its 128 x 128 tile. A tile
  is exactly one q head, k head, 128 v columns or 128 gate columns (tile width == head_dim), so the
  epilogue kind is CTA-uniform: v / gate round once to BF16, q / k run F2. Each consumer
  warpgroup hands its FP32 64 x 128 root to its 32 KB half of the segment spill buffer (row-major,
  XOR-swizzled 16-byte chunks; mbarrier `root_full`), and three epilogue warps of the producer
  warpgroup run F2 per (row, tile) with the combine kernel's warp mapping (one shared device
  function, lane `l` holds columns `4 l .. 4 l + 3`, the tree pairs are lane xors 16 / 8 / 4 / 2 / 1
  then in-thread) and store BF16 rows (rows >= M skipped). The next tile's segment-5 spill waits
  for the epilogue warps' reads (mbarrier `root_empty`). No q / k round trip through HBM.
* Persistent prefill grid (`persistent=True`, default): when a cluster-2 grid exceeds one wave,
  `sm_count / 2` clusters walk the work items with a static stride (main items, then tail items);
  `persistent=False` launches one cluster per item. Segments accumulate directly into the
  accumulator registers of their tree slot (`tree_slot`, the same 8-segment fold with no
  per-segment copy). Both are scheduling only: every element's FP32 operation sequence is
  unchanged.
* Subtree size < 8 (decode, chosen by `select_per_cta`): the GEMM stores FP32 subtree roots and
  `qkvg_f2_combine_kernel` (one warp per row and tile) folds them with the top of the canonical
  tree, rounds once and applies the same F2.
* Tail split (subtree size 8 only, decided from the tile grid): if the grid overflows its last full
  wave by a few tiles, the last cluster groups of the grouped order run as `tail_z` in {2, 4, 8}
  subtree items each (`8 / tail_z` segments), stored as FP32 roots and folded by the combine kernel
  in canonical order (`R0+R1`, `(R0+R1)+(R2+R3)`, or the full tree). The per-CTA fold evaluates the
  first cases of the same 8-segment fold, which leave exactly the subtree root.
* Cluster 1 x `cluster_n` (A multicast), grouped rasterization: data placement only.

## Graph capture and checks

No host synchronisation: local positions are bounds-checked on the device, and a failed check
aborts the launch. In the GEMM epilogue, `fail_launch_if` (a predicated store to address 0) is
used because a trap call there splits the k-loop codegen. Out-of-range rows are clamped to table
row 0, so no read goes out of bounds, and the faulting store fails the launch. The combine kernel
uses `CUDA_KERNEL_ASSERT(0 <= pos < table rows)`. Outputs and FP32 workspaces come from the
caching allocator. Gates: raw-bit equality with the unfused composition
(int16 views), determinism, batch invariance, TP2 shards == TP1 slices, CUDA-graph capture + replay
== eager (`tests/ops/gemm/test_seg8_qkvg_f2.py`).
