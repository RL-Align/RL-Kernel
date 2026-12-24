# GEMM contract `seg8_fp32_sm90.v1` (SM90, opt-in)

Status: revision 1 covers the forward projection (TP1 BF16 output and row-parallel FP32 rank
roots). Backward, the TP collective with FP32 payloads, and unmerged LoRA are specified below as
the plan for the next revisions and fail closed until they land.

Code: `csrc/cuda/gemm/seg8_gemm_sm90.cu` (kernel, probe), `csrc/cuda/gemm/seg8_gemm_sm90.cuh`
(bit-relevant device primitives), `rl_engine/backends/cuda/gemm/seg8_gemm.py` (launch / schedule),
`rl_engine/ops/gemm/seg8_linear.py` (operator), `rl_engine/contracts/operators/seg8_gemm.py`
(constants), `rl_engine/reference/gemm/seg8_fp32.py` (simulated reference).
Tests: `tests/ops/gemm/test_seg8_linear.py`.

The existing fixed-leaf contract (`fixed_leaf_linear`, the [G] tree) is unchanged. This is a new,
versioned arithmetic: a run that adopts it must use it on both the trainer and the rollout side.

## Hardware scope

SM90 (H100) only. The contract relies on `wgmma.mma_async` whose in-instruction summation order is
not documented but is fixed for a given architecture; results on other architectures (or a future
SM90 variant with a different tensor-core datapath) are not covered. The operator refuses to run on
any other compute capability.

## Arithmetic

`C = A @ W.T` with `A [M, K]`, `W [N, K]`, both BF16 and K-major.

1. **Segments.** K is cut into `S = 8` contiguous segments of `L = K / 8`. The segments are the
   canonical TP8 shards, so a physical TP rank owns a contiguous, aligned run of `8 / tp` segments.
   Revision 1 requires `L % 64 == 0` (whole TMA k-tiles).
2. **Segment partial.** `p_s[m, n]` is one FP32 accumulation of `L / 16` instructions
   `wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16` in ascending k. The first instruction of
   a segment starts the accumulator (`scale-d = 0`); the others accumulate (`scale-d = 1`).
3. **Canonical tree.** The partials fold in FP32 (round to nearest even), always in this order:

   ```
   root = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
   ```

   An aligned run of 4, 2 or 1 segments folds with the matching subtree
   (`(p0+p1)+(p2+p3)`, `p0+p1`, `p0`).
4. **Rounding.** The FP32 root rounds to BF16 once (RNE), or is handed to a fused epilogue in FP32.

A result element depends only on row `m` of A, row `n` of W, K and S. In particular it does not
depend on M, on the other rows of the batch or their order, on the output tile, on the CTA
rasterization, or on the schedule below.

### Canonical segments of the Muse Glimmer projections

| Projection (weight `[N, K]`) | Reduced dim | Segment `L` | `L % 16` | `L % 64` |
| --- | --- | --- | --- | --- |
| `q_proj`, `attn gate_proj` `[4096, 6656]` | 6,656 | 832 | 0 | 0 |
| `k_proj`, `v_proj` `[256, 6656]` | 6,656 | 832 | 0 | 0 |
| `o_proj` `[6656, 4096]` (row-parallel) | 4,096 | 512 | 0 | 0 |
| `mlp gate_proj`, `up_proj` `[19968, 6656]` | 6,656 | 832 | 0 | 0 |
| `down_proj` `[6656, 19968]` (row-parallel) | 19,968 | 2,496 | 0 | 0 |
| dX of `q` / `attn gate` (reduces over N = 4,096) | 4,096 | 512 | 0 | 0 |
| dX of `mlp gate` / `up` (reduces over N = 19,968) | 19,968 | 2,496 | 0 | 0 |
| dX of `o_proj` / `down_proj` (reduces over N = 6,656) | 6,656 | 832 | 0 | 0 |
| dX of `k` / `v` (reduces over N = 256) | 256 | 32 | 0 | **32** (needs a 2-step tail tile) |

## Kernel and schedule (do not change bytes)

* One tile configuration for every M: CTA tile 128 x 128 x 64, warpgroup 0 issues TMA
  (`SWIZZLE_128B`, out-of-bounds rows zero-filled), warpgroups 1 and 2 each run the WGMMA k-loop on
  64 rows. One WGMMA group in flight; each segment drains before it folds. M is padded to the tile
  height by TMA zero fill (M = 1 runs one 128-row tile). For M <= 64 without clusters and with the
  register epilogue (launches with several subtrees), rows 64..127 of that tile are all padding:
  warpgroup 2 exits before any WGMMA and the A stage holds rows [0, 64) only (64-row TMA box,
  24 KB stages); warpgroup 1 runs the identical instruction sequence on the same operand bytes.
  Single-subtree launches keep both warpgroups at every M.
* Epilogue: single-subtree launches round the root (BF16 RNE, or keep FP32), write it to a
  shared-memory staging tile in the TMA `SWIZZLE_128B` layout and store it with TMA (rows >= M and
  columns >= N clipped) while the next work item's mainloop runs; launches with several subtrees
  write the FP32 roots from registers (16 B stores) to a per-call workspace and fold them in the
  same kernel (ticket fold, below) or in the combine kernel, and so do single-subtree launches that
  the rounds cap below leaves non-persistent (the same rounded values, 16-byte stores after an
  in-quad shuffle). Pipeline depth 5 (8-segment subtrees, next to the 64 KB fold
  buffer, which also serves as the staging tile), 6 (BF16 staging, 32 KB), 5 (FP32 staging, 64 KB)
  or 7 stages (register epilogue; one-warpgroup instance: 6 or 9 stages of 24 KB); two CTAs of a
  cluster own N-adjacent tiles and each loads one 64-row half of their common A tile with TMA
  multicast; the grid can be capped (persistent CTAs walk work items in a fixed static order while
  the producer runs ahead into the next item). These only change where operands come from and
  when, never which instructions consume them. Defaults: clusters of two when there are several
  M-tiles and at least two N-tiles; a persistent grid of one CTA per SM for clustered launches of
  at most 104 k-tiles per work item with more CTAs than SMs and at most 40 work items per CTA
  (ceil(CTAs / SMs)), else no grid cap; subtree per CTA = the size minimising
  waves x (segments per CTA + 1), ties to the larger subtree, with an 8-segment subtree counted
  1.4x for one M-tile (decode streams W through 5 instead of 7 stages; 6 instead of 9 for
  M <= 64).
* The fold of a CTA keeps at most three 64-register FP32 sets live; for an 8-segment subtree
  `(p0+p1)+(p2+p3)` waits in shared memory while `p6` and `p7` accumulate.
* **Schedule** `per_cta` in {8, 4, 2, 1} (`select_per_cta`): a CTA folds an aligned subtree of
  `per_cta` segments; if `per_cta < S` (Z = S / `per_cta` subtrees), the subtree roots go to an
  FP32 workspace `[Z, M, N]` and are folded with the top of the same tree, `r0 + r1`,
  `(r0 + r1) + (r2 + r3)` or `((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))` in subtree order
  (one device function, `seg8::tree_top4`), then rounded once:
  * **ticket fold** (M <= 8, or Z = 2 with at most one CTA per SM): after storing its root, each
    CTA takes the 32-bit arrival ticket of its output tile (one elected thread, `atom.acq_rel.gpu`
    add between two barriers over the CTA's consumer threads: 256, or 128 in the one-warpgroup
    instance); the CTA that arrives last (Z-th) reads the other roots of the tile from L2, folds,
    rounds, writes the output and resets the ticket. Tickets live in a static device array per
    launching stream (8 stream slots per device, 32768 tiles each, zero at module load, back to
    zero after every launch), so the fold needs no allocation and no host sync and is CUDA-graph
    capturable;
  * **combine kernel** `seg8_tree_combine_kernel` (every other launch with several subtrees, where
    it measured faster: M = 64 with Z >= 4, more CTAs than SMs; and the fallback: more than 8
    streams on the device, more than 32768 output tiles, or `fused_fold=False`).
  Which of the two folds depends on M and the grid only as a schedule choice (like `per_cta`): both
  evaluate the same tree top on the same FP32 roots.
  The ticket only elects which CTA folds; arrival order never changes an operand or the order of
  the adds, so both paths give the same bytes. Two launches that share a ticket slot must not run
  concurrently: same-stream launches never do, but replaying CUDA graphs captured on one stream
  concurrently on several streams is not supported. All schedules evaluate the identical
  expression; the schedule is chosen from the grid size (decode, narrow N) purely for occupancy
  and is verified bitwise in the gates. There is no stream-K, no M-dependent split and no atomic
  arithmetic on data; one 32-bit arrival ticket per tile elects the folding CTA (schedule only).
* Grouped rasterization (16 M-tiles per N sweep) only changes L2 reuse.

## Tensor parallelism

* **Column-parallel** (q, attn gate, k, v, mlp gate, up): the forward reduces over the unsharded K;
  a rank's output columns are computed by the same per-element arithmetic, so shards are
  bit-identical to TP1 slices.
* **Row-parallel** (o_proj, down_proj): a TP-`r` rank holds `8 / r` canonical segments and returns
  its FP32 subtree root (`seg8_linear_partial`). Folding the rank roots with the top of the
  canonical tree in FP32 and rounding once reproduces TP1. The deterministic collective therefore
  needs an FP32 payload folded in the fixed balanced order (`cuda_ipc_fixed_tree` with FP32 is the
  next revision; the gates fold rank roots in-process with the reference tree).

## Backward (next revisions)

* `dX = dY @ W` reduces over N. For column-parallel layers N is the TP-sharded dimension, so dX uses
  the same 8-segment scheme over N with FP32 rank roots folded by the collective; the q/attn-gate
  and mlp gate/up lanes are then added in declared order in FP32 and rounded once (as today).
* `dW = dY.T @ X` reduces over tokens in a fixed ascending tile order with no atomics. dW is a sum
  over the batch, so batch invariance does not apply to it; determinism and TP-shard equality do.
* LoRA grads use the same kernels and therefore the same fixed orders.

## Unmerged LoRA (next revisions)

`y = W x + s * B (A x)`: `u = A x` is a seg8 GEMM over K (FP32 root, rounded to BF16), the LoRA
term `s * (u @ B.T)` is one FP32 accumulation over the LoRA rank, and it enters the base GEMM's FP32
canonical root with one FP32 add before the single BF16 rounding. Trainer and rollout use the same
kernel.

## Simulated reference

`rl_engine.reference.gemm.seg8_fp32.seg8_reference_linear`: the probe kernel
(`seg8_probe_sm90_kernel`) issues the same `wgmma.m64n128k16` sequence per segment (scale-d = 0 then
ascending k-steps) with one warpgroup per 64 x 128 tile, operands copied from global memory with
ordinary stores into an unswizzled core-matrix layout, no TMA, no pipelining, one k-step at a time.
It returns the FP32 partials `[S, M, N]`; PyTorch folds them with the canonical tree in FP32 and
rounds once. The production kernel must match it bit for bit at every shape and schedule.

## Accuracy

Against an FP64 GEMM of the same BF16 inputs the output must satisfy the existing operator
tolerance `accuracy.default.reduction.bfloat16` of the WS1 precision profile (atol 0.05,
rtol 0.02); the gates also report the cuBLAS (`F.linear`) error against FP64 for comparison.

## Gates (run against the kernel itself)

1. Determinism: >= 3 runs with fresh allocations are bit-identical.
2. Batch invariance: random sub-batches (size, composition, position, M = 1) reproduce the
   full-batch rows bitwise.
3. One arithmetic: prefill, random chunked-prefill splits, decode (one row) and every schedule are
   bitwise equal.
4. TP: column shards == TP1 slices; folded row-parallel rank roots (TP2/4/8) == TP1.
5. Backward: not in revision 1 (the operator fails closed under autograd).
6. Bitwise equality with the simulated reference, FP64 accuracy within tolerance, holdout shapes
   and adversarial value distributions (wide exponents, tiny values, signed zeros, cancellation).
