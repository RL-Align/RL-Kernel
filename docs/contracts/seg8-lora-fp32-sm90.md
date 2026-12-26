# Unmerged LoRA contract `seg8_lora_fp32_sm90.v1` (SM90, opt-in)

Status: forward (rollout prefill / chunked prefill / decode and trainer forward) and the trainer
backward (dX, dA, dB with W frozen, LoRA dropout 0). Builds on GEMM contract
[`seg8_fp32_sm90.v1`](seg8-fp32-sm90.md) and inherits its hardware scope: SM90 (H100) only.

Code: `csrc/cuda/gemm/seg8_gemm_sm90.cu` (`seg8_gemm_sm90_foldpoint`: the seg8 GEMM writing FP32
subtree planes, optionally carrying the small LoRA operand as one extra N-tile;
`FoldPointEpilogue` is a hook of the seg8 kernel next to `StoreEpilogue`),
`csrc/cuda/gemm/seg8_lora_fold_sm90.cu` (`seg8_lora_fold_kernel`: the fold point),
`rl_engine/backends/cuda/gemm/seg8_lora.py` (launches / schedule),
`rl_engine/ops/gemm/seg8_lora.py` (`STRICT`, `seg8_lora_linear`),
`rl_engine/contracts/operators/seg8_lora.py` (constants),
`rl_engine/reference/gemm/seg8_lora_fp32.py` (simulated reference).
Tests: `tests/ops/gemm/test_seg8_lora.py`.

## Notation

`x [M, K]` BF16; frozen `W [N, K]`; LoRA rank `r` (32; 64 allowed) per slice; `slices` = 1 (q, attn
gate, o, down) or 2 (fused kv = k|v, fused gate_up = gate|up), slice `i` owns output columns
`[i Ns, (i+1) Ns)`, `Ns = N / slices`; `A [slices r, K]`, `B [N, r]`; `s = fp32(alpha / r)`.
`R(P, Q, S)` is the FP32 canonical root of `P @ Q.T` under `seg8_fp32_sm90.v1` with the reduced
dimension cut into `S` segments (S = 8 at TP1; 8 / tp is a rank's aligned subtree).
`pad64(T)` zero-pads the last dim of `T` to 64 (one TMA k-tile).

## Arithmetic

Forward (one function for rollout and trainer):

```
u   = bf16( R(x, A, 8) )                                   [M, slices r]
l_i = R( pad64(u_i), pad64(B_i), 1 )                       one FP32 WGMMA k-loop: 4 k-steps, scale-d = 0 first
y_i = bf16( fl32( R(x, W, 8)_i + fl32(s * l_i) ) )
```

Backward (`g = dY`, `Bbd` block-diagonal `[N, slices r]`):

```
v  = bf16( fl32( s * R(g, Bbd^T, 8) ) )                    reduction over the canonical segments of N
dX = bf16( fl32( R(g, W^T, 8) + R(pad64(v), pad64(A^T), 1) ) )
dB = bf16( fl32( s * R(g^T, u^T, 8) ) )                    diagonal slice blocks
dA = bf16( R(v^T, x^T, 8) )
```

Token reductions (dA, dB) use 8 equal segments of `M / 8` (`M % 512 == 0`); they are sums over the
batch, so batch invariance does not apply to them (determinism and TP-shard equality do).

### Where the LoRA term enters the FP32 accumulation: the fold point

The LoRA term never enters the base GEMM's segment k-loops or its canonical tree. It enters at the
**fold point**: after the base root `R(x, W, 8)` is complete, as one FP32 multiply by `s` and one
FP32 add (no FMA contraction), followed by the single BF16 RNE rounding of `y`. For dX the small
operand already carries `s`, so the term is one FP32 add. Everything bit-relevant is therefore a
composition of `seg8_fp32_sm90.v1` roots plus two (forward) or one (dX) FP32 RNE operations per
output element, and the trainer and the rollout run the same kernels.

### Tensor parallelism

* Column-parallel (q, attn gate, kv, gate_up) forward: per-column arithmetic; shards are TP1 slices.
* Row-parallel (o, down) forward: a TP-`r` rank produces its FP32 payload
  `[M, N + slices r] = [R(x_r, W_r, 8/r) | R(x_r, A_r, 8/r)]` (base rank root and u rank root, one
  row-major buffer) for the fixed-tree FP32 collective, which folds the rank payloads with the top
  of the canonical tree. `u`, `l` and `y` follow on the folded roots, so TP2/4/8 == TP1. The fold
  kernel is that post-collective step.
* Column-parallel dX (seg_n = 8 / tp): the rank payload is `[M, K + slices r] = [dX rank root |
  v rank root]` (Bbd^T rides the dX launch the same way); the fold kernel follows the collective.
* The quick-bench stand-in on one GPU (no collective) folds the rank's own planes.

## Kernels and schedule (do not change bytes)

1. **Base launch** `seg8_gemm_sm90_foldpoint`: the seg8 kernel (one tile config, CM = 1 here)
   writes its Z = segments / per_cta FP32 subtree roots to planes `[Z, M, N + U]` (no combine).
   With `FoldPointEpilogue` the launch has one extra N-tile after the `ceil(N / 128)` base tiles
   whose W operand is a second tensor map (`A` for the forward, `Bbd^T` for dX; `U = slices r`
   rows, rows `U..127` TMA zero fill); it stores into columns `[N, N + U)`. A column of that tile
   depends only on its own W row, so it equals the tile of a separate seg8 launch of the same
   product. The small operand rides only if that adds no wave of CTAs (padding CTAs of an odd
   cluster count included); otherwise a separate seg8 launch writes its own planes. Weight maps
   are encoded once (`prep`) and checked against their tensors at every launch.
2. **Fold kernel** `seg8_lora_fold_kernel<Z, SCALE_L, WRITE_V>`, one warpgroup per 64 x 128 tile:
   (a) fold the Z base planes with the top of the canonical tree, (b) fold the small-operand planes
   of its rows and slice and round once (dX: after the multiply by `s`; written out for dA / dB when
   `WRITE_V`), (c) place it zero-padded to 64 in the probe's unswizzled core-matrix layout and
   TMA-load the 128 x 64 tile of `pad64(B)` (forward) or `pad64(A^T)` (dX), `SWIZZLE_128B`,
   (d) 4 x `wgmma.m64n128k16` with scale-d = 0 first = `R(pad64(u_i), pad64(B_i), 1)` (the probe's
   instruction sequence; shared-memory placement does not change WGMMA results), (e) the fold-point
   add and the single rounding. Every 128-wide output tile lies inside one slice (`Ns % 128 == 0`).
3. **dA, dB**: token reductions with `seg8_linear_forward` (8 segments of `M / 8`).

Launches: forward 2 (u rides) or 3; dX 2 or 3. No host synchronisation, no data-dependent host
control flow; every call returns fresh outputs and is CUDA-graph capturable.

## Simulated reference

`rl_engine.reference.gemm.seg8_lora_fp32`: every `R` from the seg8 probe partials folded in PyTorch
FP32 with the canonical tree, elementwise steps as separate torch ops (`l * s`, then `root + t`).
The strict path must match it bit for bit (raw int16 views).

## Gates

The quick gate of the kernel loop: bitwise equality with the simulated reference (forward M = 1 and
64; forward + backward M = 512), trainer forward == rollout forward == decode rows, determinism
(fresh inputs and outputs), batch invariance (single rows, windows, permutations, rows inside
M = 2048) and CUDA-graph capture + replay for M in {1, 8, 64}, for every projection at TP1 and TP2
shard shapes; plus "u rides" == "separate shrink launch" bytes.
