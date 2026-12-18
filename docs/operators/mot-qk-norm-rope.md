# BAGEL Routed Q/K Norm + RoPE

`mot_qk_norm_rope` applies BAGEL-7B-MoT's per-head Q/K RMSNorm to packed rows,
using the und weights for text rows and the gen weights for latent rows, and
then applies GPT-NeoX RoPE. It replaces the `q_norm` / `q_norm_moe_gen`,
`k_norm` / `k_norm_moe_gen` and `apply_rotary_pos_emb` steps of
`PackedAttentionMoT.forward_train`.

## Entry Point

```python
from rl_engine.ops.rope import mot_qk_norm_rope

query, key = mot_qk_norm_rope(
    query, key,
    und_query_weight, gen_query_weight, und_key_weight, gen_key_weight,
    positions, und_indices, gen_indices,
    eps=1e-6, theta=1e6,
    cos=None, sin=None,  # optional precomputed [T, 64] BF16 tables
)
```

## Backends

| Backend | Class | Profile ID | Status |
| --- | --- | --- | --- |
| CUDA (architecture-neutral, validated on SM89) | `MotQkNormRopeCudaOp` | `rlkernel.bagel.mot_qk_norm_rope.bf16_rope.v1` | This page |
| ROCm | none | none | Open |
| FP64 reference | `MotQkNormRopeReferenceOp` | same profile (declared casts) | Gold |
| Eager BF16 | `NativeMotQkNormRopeOp` | BAGEL eager code | Benchmark baseline only |

The eager baseline is not registered as a WS1 candidate. Its forward is within
tolerance, but autograd reduces its weight gradients in BF16, which puts them
outside the WS1 gradient tolerance. Measured with
`run_operator_suite(..., check_grad=True)` against the FP64 reference on the
192-row operator case (`batch=2`, `seq=96`, input seed 0, random upstream
gradients with `grad_seed=123`), all four eager weight gradients fail, with
max abs error 0.25 to 1.0; the 1.0 is on a `gen_query_weight` element whose
FP64 value is 148. On the same case the CUDA candidate's weight-gradient
error is at most 0.125 and passes. Input seeds 1 to 3 also reach 1.0, and
seeds 0 to 3 fail the looser reduction tolerance (atol 0.05, rtol 0.02) too.
With input seed 123 the weight gradients reach 4,192 and the eager max abs
error is 32.

## Tensor Contract

| Argument | Shape and dtype |
| --- | --- |
| `query` | `[T, Hq, 128]`, BF16 (BAGEL: `Hq = 28`) |
| `key` | `[T, Hk, 128]`, BF16 (BAGEL: `Hk = 4`) |
| four norm weights | `[128]`, BF16 |
| `positions` | `[T]`, int32 or int64, non-negative |
| `und_indices`, `gen_indices` | 1-D int32 or int64 |
| `cos`, `sin` (optional) | `[T, 64]`, BF16, built via `bagel_rope_tables` |
| Output | `query` and `key` shapes, BF16, packed row order |

The two index tensors must partition `[0, T)` exactly once; either can be
empty. Pass an empty `gen_indices` for BAGEL's und mode. The caller gives every
latent row of one image the same position id, as BAGEL does. Callers invoking
the op across all 28 layers can pass precomputed `cos` / `sin` tables (built
once per forward via `bagel_rope_tables`) to avoid rebuilding them per layer;
when `cos` and `sin` are provided, RoPE reads those tables directly instead of
`positions`, so callers must keep them consistent with
`bagel_rope_tables(positions, theta)`. Callers can also store each `(und, gen)`
weight pair as adjacent rows of a contiguous `[2, 128]` tensor
(`q_weight[0], q_weight[1]`) to avoid per-call stacking; do not mutate a packed
weight buffer in-place between forward and backward.
Strided inputs are copied to contiguous rows first. Anything else (another head
dim, FP16 or FP32 activations or weights, a bad partition, negative positions,
only one of `cos`/`sin`, mismatched table shape/dtype, a missing extension
symbol, a non-CUDA or ROCm device) raises instead of falling back.

## Dispatch Behavior

`KernelRegistry.get_op("mot_qk_norm_rope")` returns the CUDA op on NVIDIA CUDA
and raises on every other platform. The kernel is built into `rl_engine._C`
only when `KERNEL_ALIGN_USE_FAST_MATH` is off.

## Strict Profile

`rlkernel.bagel.mot_qk_norm_rope.bf16_rope.v1` copies BAGEL's rounding points.
Changing any row is a new profile.

| Step | Rule |
| --- | --- |
| Sum of squares | FP32, fixed tree: per lane `((x[2l]² + x[2l+1]²) + x[64+2l]²) + x[65+2l]²`, then xor butterfly 16, 8, 4, 2, 1 |
| `rstd` | `rsqrt_rn(ss * (1/128) + eps)` in FP32 |
| Normalized value | `bf16(x * rstd)`; Qwen2RMSNorm casts before the weight |
| Weighted value | `bf16(w * n)`, `w` picked by the row's route |
| RoPE table | `inv_freq` in FP32 on the CPU, angle `pos * inv_freq` in FP32, `cos`/`sin` in FP32, cast to BF16 (Qwen2RotaryEmbedding) |
| Rotation | `bf16(bf16(y_lo * c) + bf16(-y_hi * s))` and `bf16(bf16(y_hi * c) + bf16(y_lo * s))` |
| FP32 arithmetic | Explicit `__fmul_rn` / `__fadd_rn` / `__frsqrt_rn`; no FMA contraction, no fast math, no atomics |

**Reference precision (RFC #435, open question 4).** This profile keeps BAGEL's
BF16 RoPE: the table, the products and the sum are BF16, exactly as in the
eager model. An FP32-RoPE profile is not defined here. It would change the
outputs relative to BAGEL, so it needs its own profile id and its own
reference.

The FP64 reference rounds to BF16 only at the cast points above and does every
other step in FP64 from its own FP64 table. Without those casts, FP64 math
differs from BAGEL's BF16 RoPE by up to about 0.06, more than the WS1 BF16
elementwise tolerance, so a reference without the casts would not be a valid
gold for this profile.

### Backward

The BF16 casts are treated as identity (as autograd does for `.to(bfloat16)`),
and the FP32 math is evaluated once per row:

- `gy[j] = g[j] c[j] + g[j+64] s[j]`, `gy[j+64] = g[j+64] c[j] - g[j] s[j]`
- `gn = gy * w`
- `dx = rstd * gn - x * (rstd³ * dot(gn, x) / 128)`, rounded to BF16
- `dw[route] += gy * n`, with `n` the BF16 normalized value

Weight gradients are summed in FP32 in a fixed order: within a token, warp `w`
takes heads `w, w + 4, ...` in ascending order and the four warp partials are
added in order 0 to 3. Tokens are then summed in ascending chunks of 64, and
the chunks in ascending order. The result is cast once to the weight dtype. An
expert with no rows receives a zero gradient.

## Accuracy

`tests/ops/rope/test_mot_qk_norm_rope.py`, RTX 4090 (SM89), CUDA 13.0,
torch 2.9.1. The candidate is compared with the FP64 reference using
`ws1-c1-v2` tolerances: forward and `dx` use BF16 elementwise
(atol 0.02, rtol 0.016) and weight gradients use BF16 reduction
(atol 0.05, rtol 0.02). Measured on 8,120 packed rows (40 copies of the four
test requests):

| Output | Max abs error vs FP64 | Max rel error (abs > 1e-2) |
| --- | --- | --- |
| query | 3.9e-3 (1 BF16 ulp) | 7.8e-3 |
| key | 0 | 0 |
| dquery, dkey | 1.5e-2 | 3.9e-3 |
| four weight gradients | 2.0 at magnitude 1,012 | 3.9e-3 |

Against BAGEL's eager BF16 path, `key` is bitwise identical and `query`
differs in 0.0007% of elements (200 of 29,102,080) by 1 BF16 ulp. Those come
from the reduction order and the correctly rounded `rsqrt`.

## Packing and Modality Controls

Every forward output and `dx` row depends only on its own row, route and
position, which the tests check bitwise:

| Test | Control |
| --- | --- |
| `test_batch_and_packing_invariance[prefix]` | One request alone vs the same request first in a batch of four |
| `test_batch_and_packing_invariance[interleaved]` | Four requests reordered, with three und padding rows before each |
| `test_batch_and_packing_invariance[suffix-reversed]` | Last request alone vs the reversed batch |
| `test_modality_mix_invariance` | Text and first-image rows unchanged when a second image adds 48 gen rows; latent rows unchanged with 0, 1 or 17 text rows in front |
| `test_both_weight_sets_are_used` | Scaling one of the four weights changes exactly that tensor's rows of that route |
| `test_raw_route_nonzero_selects_gen_weights` | A raw `_C` call with route byte 2 matches route 1 bitwise, forward and backward |
| `test_ws1_accuracy[gen]`, `[und]` | Both weight sets, and und mode with zero gen gradients |
| `test_run_to_run_bitwise` | Forward and all gradients repeat bitwise |

The weight gradient sums over rows, so its bytes follow the packed token order
and the chunk boundaries; it repeats bitwise for the same packing.

## Performance Notes

`benchmarks/operators/rope/benchmark_mot_qk_norm_rope.py`, RTX 4090, 20 warmup
and 100 timed iterations, median CUDA-event time in ms:

| Workload | Rows (und + gen) | Strict fwd | Native fwd | Strict fwd+bwd | Native fwd+bwd | Peak extra MiB (strict / native, fwd+bwd) |
| --- | --- | --- | --- | --- | --- | --- |
| 512px | 2 + 1024 | 0.55 | 1.24 | 2.44 | 12.39 | 18 / 102 |
| 1024px | 2 + 4096 | 0.62 | 1.48 | 2.45 | 11.94 | 69 / 400 |
| 1024px, 3 CFG | 6 + 12288 | 0.76 | 3.95 | 2.45 | 14.92 | 208 / 1200 |
| und 4k | 4096 + 0 | 0.61 | 1.29 | 2.48 | 10.77 | 69 / 400 |
| interleaved 8k | 4096 + 4096 | 0.70 | 2.31 | 2.51 | 12.33 | 138 / 548 |

These end-to-end times are dominated by host work on a shared machine (input
validation, table construction and launches). The kernels alone take 15 µs
forward and 43 µs backward at 1,026 rows, and 223 µs forward (about 905 GB/s)
and 390 µs backward at 12,294 rows.

## Tests

```bash
pytest tests/ops/rope/test_mot_qk_norm_rope.py -q
```

The contract, table and reference tests run on the CPU; the rest need an
NVIDIA GPU and the compiled extension.

## Known Limitations

- ROCm is not implemented.
- Only head_dim 128 and BF16 activations and weights.
- No FP32-RoPE profile; see open question 4 above.
- BAGEL's `freeze_und` detach is left to the caller.
- `bagel_arch_fingerprint` has not landed, so the profile is declared in
  `rl_engine/contracts/operators/mot_qk_norm_rope.py` for now.
