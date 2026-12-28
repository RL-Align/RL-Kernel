# Attention-residual (AttnRes) mix contract

This contract covers [RFC #924][rfc] work item 24 (`attnres_residual`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`: the block-of-12
attention-residual mix, its norm/add order, and a block-boundary fixture including the backward.
It qualifies a single-GPU CUDA kernel (H100, sm_90). It does not cover ROCm, the pipeline-stage
handoff of `block_residual` (item 33), or the full-model chain (items 27 and 28). A Triton strict
profile is not provided.

## What the model does

Every K3.1 decoder layer mixes its residual stream with the block-start residuals twice
(before attention and before the MLP), and the model mixes once more at the output. With
`B = attn_res_block_size = 12`, `H = hidden_size = 7168` and `eps = rms_norm_eps = 1e-5`, the
mix of `prefix_sum [T, H]` with `block_residual [T, k, H]` is (NeMo AutoModel `_attn_res_core`):

```text
values = cat(block_residual, prefix_sum)                  # [T, k+1, H], prefix LAST
keys   = values * rsqrt(mean_h(values^2) + eps)
logit  = sum_h keys * (norm_weight * proj_weight)
p      = softmax(logit over the k+1 entries)
out    = sum_i p_i * values_i                              # FP32, cast to the input dtype
```

`norm_weight` and `proj_weight` are `[H]` (NeMo squeezes the `[1, H]` projection). The norm weight
only enters through the score weight `sw = norm_weight * proj_weight`.

## Public boundary

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.attn_res.AttnResContract` | `hidden`, `eps`, `block_size=12`, `profile="attn-res-cuda-v1"`; `validate()` |
| `kimi_k31_attn_res_contract(text_config)` | Builds the contract from the pinned config (7168, 1e-5, 12) |
| `attn_res_layer_schedule(num_layers, block_size)` | Per-layer entry counts and push flags (below) |
| `attn_res_max_entries`, `partition_attn_residual_blocks` | Final block count; block-aligned pipeline split (NeMo semantics) |
| `rl_engine.ops.norm.attn_res.attn_res_mix` | Strict op with autograd; fails closed |
| `attn_res_mix_param_grad_rows` | Backward without autograd; returns the per-token FP32 parameter-gradient rows |
| `attn_res_mix_reference` | FP64 mirror of NeMo's `_attn_res_core` (the accuracy yardstick) |
| `rl_engine.ops.norm.attn_res_chain` | The reduced multi-layer boundary fixture |

Inputs are contiguous CUDA tensors: `prefix_sum [T, H]` and `block_residual [T, k, H]` (BF16, FP16
or FP32, same dtype), `norm_weight`/`proj_weight` `[H]` (FP32, BF16 or FP16). `1 <= k <= 16`
(Kimi-K3.1 needs at most 8). `k = 0` is rejected: NeMo skips the mix then, so does the caller.
The result has the input dtype; gradients have the dtype of their input. Invalid dtypes, shapes,
devices, strides, contracts or `impl` values raise `ValueError`; there is no silent fallback.

## Layer schedule

Per layer (`layer_idx % B == 0` is a *pushing* layer), as in NeMo `_forward_attn_residual`:

```text
prefix = h
if k > 0:                 h = mix(prefix, blocks, attn_norm, attn_proj)     # k entries + prefix
if layer_idx % B == 0:    blocks.append(prefix)  (the UNMIXED prefix);  prefix = None
a = attention(norm(h));   prefix = a if prefix is None else prefix + a
m = mix(prefix, blocks, mlp_norm, mlp_proj)
h = prefix + mlp(norm(m))
...
out = mix(h, blocks, output_norm, output_proj)                              # after the last layer
```

For 93 layers the pushing layers are 0, 12, 24, ..., 84 (8 pushes), so `k` runs 0 (layer 0
attention: no mix), 1 (layers 0 MLP to 11), 2 (layer 12 MLP to 23) ... up to 8 (layer 84 MLP to the
output mix). The boundary layer matters: layer 12's attention mix still sees `k = 1`, its MLP mix
sees `k = 2`. `attn_res_layer_schedule` returns `(entries_in, pushes_block)` per layer with
`entries_out`, `attn_mix` and `mlp_mix_entries` derived; the tests transcribe NeMo's control flow
and compare, and check `partition_attn_residual_blocks` against NeMo's function for 1 to 9 stages
(every stage starts at a pushing layer).

## Numerical profile `attn-res-cuda-v1` (`csrc/cuda/norm/attn_res.cu`)

FP32 throughout; every multiply, add, divide and square root uses an explicit round-to-nearest
intrinsic, so no FMA contraction can change a bit. `expf` is the accurate libm routine and the file
refuses to compile with `--use_fast_math`.

- **Scoring is factored.** `logit_e = r_e * dot(v_e, sw)` with `r_e = rsqrt(ss_e / H + eps)`,
  `ss_e = sum_h v_e^2`. NeMo/PyTorch computes `sum_h (v_e * r_e) * sw`. That is a different
  rounding order (and NeMo's own eager, compiled and Triton paths already differ from one
  another); it is frozen here and judged against FP64.
- **Row reductions** (`ss`, `dot`, `dp`) use one block of 512 threads per token. Thread `t` owns the
  16-byte column groups `v = t, t + 512, ...` (8 columns each; 1 column when `H % 8 != 0`), runs one
  `fadd(acc, fmul(x, y))` chain over its groups, then a warp xor-butterfly (16, 8, 4, 2, 1) and a
  fixed tree over the 16 warp sums. The order depends on `H` only, never on `T`, `k`, neighbouring
  tokens, pointer alignment or the kernel variant.
- **Softmax** over the `k+1` entries: `max`, `expf(s - max)`, sum in ascending entry order,
  `__fdiv_rn`. **Weighted sum** per column in ascending entry order (prefix last).
- **Two variants, one order.** A register/shared-memory staged persistent kernel (BF16/FP32,
  16-byte aligned, `H % 8 == 0`, `H <= 8192`, `k <= 8`) reads each entry from HBM once through a
  `cp.async` prefetch of the next token while the current one is reduced. A generic kernel covers
  everything else (any `H`, `k <= 16`, FP16, misaligned storage). Bitwise equality of both is a test.
- **Backward** saves only `p, r, dot` (`3 x (k+1)` FP32 per token). `dp_e = sum g*v_e`,
  `ds_e = p_e (dp_e - sum p dp)`, `dv_e = p_e g + (ds_e r_e) sw - (ds_e a_e r_e^3 / H) v_e` with the
  rounding order in the kernel header, and a per-token FP32 row `sum_e (ds_e r_e) v_e`.
- **Parameter gradients, no atomics.** The rows are summed over tokens by a left fold in row order
  (`attn_res_reduce_rows`, bit-identical to the repo's `reduce_rows_fp32`, which it replaces on the
  hot path because that kernel runs at about 70 GB/s). Then `d_norm = dsw * proj_weight`,
  `d_proj = dsw * norm_weight` (FP32 products, cast to the weight dtype). Because every row is a
  per-token function, re-aggregating rows by logical token order reproduces the same bits however
  the tokens were batched (`attn_res_mix_param_grad_rows`).

## Boundary fixture

`attn_res_chain(x, params, mix, block_size=12)` follows the schedule above with small deterministic
linear stand-ins for attention and MLP and the final output mix, for any number of layers. The tests
run 13, 14 and 25 layers (so the first and second boundary are crossed) through the strict op in
FP32 and in FP64 with the reference, forward and backward (`dx` and every weight gradient), and
assert the recorded entry counts per layer equal the schedule, including `1 -> 2` at layer 12 and
the output mix over `[b0, b1, final prefix]`. A BF16 run checks finiteness and run-to-run bitwise
equality of outputs and all gradients. Layer 0's attention-side mix never runs (`k = 0`), so its
weights receive no gradient; the fixture asserts that.

## Reuse

| Reused | Written |
| --- | --- |
| Loader/JIT-fallback pattern of `backends/cuda/linear_attn/kda.py` and `activation/situ_glu.py`; header/arith documentation style of `kda_recurrent.cu`; 16-byte aligned/scalar `load_vec` pattern of `situ_glu.cu`; `reduce_rows_fp32` semantics (left fold, tested bit-for-bit) | The fused mix kernels (no existing kernel does it), `attn_res_reduce_rows` (same fold as `reduce_rows_fp32`, with a deep `cp.async` ring), contract, schedule, op, reference, chain fixture |

`rl_engine/ops/norm/canonical_rmsnorm.py` was not reusable: the mix needs the RMS inverse of
`k+1` entries sharing one fused pass with the score dot product, and its weight does not scale the
values.

## Guarantees and tests

- **Bitwise:** batch invariance of `out`, `d_prefix`, `d_block` (a token alone vs in a batch, and
  with other tokens changed); run-to-run parameter gradients; train (fwd+bwd, full batch) equals
  rollout (no_grad, decode-sized slices); misaligned storage; fast and generic variants; the
  reduction kernel versus `reduce_rows_fp32`.
- **Accuracy vs FP64** (FP32 inputs: out about 1e-6; BF16: within BF16 rounding): `k` in
  1, 2, 4, 7, 8; `H` in 7168, 96, 37; forward and backward.
- **Fail-closed** validation, empty batch.

| File | Device |
| --- | --- |
| `tests/contracts/operators/test_attn_res_contract.py` | CPU |
| `tests/ops/norm/test_attn_res_strict.py` | GPU (`ws1`, `cuda_only`) |

## Performance

`benchmarks/benchmark_kimi_k31_attnres.py` writes `docs/assets/validation/kimi-k31-attnres/`
(`summary.md`, `perf.json`, `ablation.json`, `attnres-consistency.png`, `attnres-accuracy.png`,
`attnres-perf.png`, `attnres-roofline.png`, `attnres-roofline-fwdbwd.png`). The op is memory bound
(about 2 FLOP/byte); the roofline charts place the strict kernel, NeMo eager, `torch.compile` and
NeMo's own Triton kernel against the HBM roof. See `summary.md` for the numbers.

Kernel optimization history (H100, T = 32768, BF16; GB/s of compulsory traffic; first version =
256-thread blocks re-reading from L2 and the repo left-fold reduction):

| k | forward ms (GB/s) before -> after | backward kernel ms before -> after | token reduction ms before -> after |
|---|---|---|---|
| 1 | 1.224 (1151) -> 0.531 (2656) | 2.996 -> 1.19 | 26.0 -> 0.36 |
| 4 | 3.668 (769) -> 1.000 (2817) | 6.407 -> 2.15 | 26.2 -> 0.36 |
| 8 | 6.485 (724) -> 1.887 (2490) | 11.205 -> about 4.0 | 25.2 -> 0.36 |

What changed: 512 threads per token, persistent blocks that `cp.async`-prefetch the next token into
shared memory while the current one is reduced, 16-byte accesses, a warp-0 softmax, and a
`cp.async` ring for the token fold (the serial per-column fold needs memory-level parallelism, not a
different order). Forward and fwd+bwd reach 75 to 85% of the 3.35 TB/s datasheet roof at large T
(see the roofline tables); the remaining gap to a pure copy is the unhidden reduction tail of each
token. NeMo's Triton kernel is competitive (it writes only `T/8` parameter partial rows and its
order is shape-dependent, not logical-token-aggregable).

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
