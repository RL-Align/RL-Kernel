# Hy4.1-flash Latent MoE and Fan-in

Latent projections with the shared-expert merge (RFC #1408 row 17a), Top-16 route plan (17b) and
slot-ordered combine with its backward (17c) for 512 routed experts at latent width 1536. The
`combine_output_norm` operator (07), the router (16), the expert GEMMs, the shared expert (08) and
the expert-parallel exchange (30a) are separate items.

| Part | Golden (`rl_engine/kernels/ops/pytorch/moe/hy41_route_plan.py`) | CUDA (`rl_engine/kernels/ops/cuda/moe/hy41_route_plan.py`) | Kernel |
|---|---|---|---|
| Plan | `build_plan` | `build_plan_cuda` | `moe_route_plan_top16` in `csrc/cuda/moe/moe_route_plan.cu` |
| Combine, `dx` fan-in | `combine`, `dispatch_backward` | `combine_cuda`, `dispatch_backward_cuda` | `csrc/cuda/moe/k31_moe_combine.cu` with 16 slots |
| Projections, shared merge | `hy41_latent_proj.py`: `down_proj`, `up_proj` | `hy41_latent_proj.py`: `down_proj_cuda`, `up_proj_cuda` | cuBLAS, `torch.mm` with FP32 output |
| Projection gradients | `up_backward`, `down_backward`, `weight_grad` | the same names with `_cuda` | same |
| Gathers | `dispatch`, `combine_backward`, `weights_backward` | same functions | exact copies |

## Order of the block

```
x_lat  = down_proj(x, W_down)                   pre_expert_proj, 3072 -> 1536
rows   = x_lat[token], p_s = weights[perm]      plan order: (expert, global token, slot)
y_rows = p_s * expert(rows)                     the expert applies its route weight once
routed = ((y[t,0] + y[t,1]) + ...) + y[t,15]    FP32, ascending slot, slot 0 copied
merged = up_proj(routed, W_up, shared)          BF16(FP32(post_expert_proj(routed)) + shared_experts(x))
out    = combine_output_norm(merged)            row 07
```

- The shared expert joins at width 3072, after the up-projection. The fan-in therefore has no
  shared or residual operand, unlike the DSv4 `moe_slot_sum`.
- `combine` rounds once to BF16 by default, as the input of a BF16 `post_expert_proj`. Pass
  `out_dtype=torch.float32` to keep the FP32 sum. The backward fan-in is always FP32.
- Transformers (PR 50903) adds the experts in ascending expert id with `index_add_`, in the
  activation dtype. RFC #1408 fixes the order to `(token, slot)` in FP32, so the two differ in
  low bits by design.

## Projections and the shared merge

- Both forwards and all gradients are one `torch.mm`. With an accumulate input the product has
  FP32 output, and one further pass adds the input in FP32 and rounds as it stores. That product
  is a temporary FP32 `[T, 3072]` tensor.
- The shared expert's output is the accumulate input of the up-projection. The FP32 sum takes it
  last and is rounded once, as in vLLM's `LatentUpProjection` (`residual.addmm_`). Transformers
  rounds the up-projection first and then adds, so the two differ in low bits.
- `shared` and `dx_shared` are required. A caller that forgets one gets an error, not the routed
  half.
- The CUDA result matches the golden within the FP32 summation error, not byte for byte: cuBLAS
  does not document its order.
- cuBLAS does not promise that a row's bytes are independent of the batch size. It is measured for
  these shapes: the tests compare every batch size from 1 to 1100, and some up to 4000, with the
  same rows of a 4096-row batch. Run them on each GPU architecture and torch version in use. If
  they fail there, that setup needs another kernel.
- The bytes belong to one GPU architecture and one cuBLAS version. The rollout and the trainer
  must share both, and `torch.backends.cuda.preferred_blas_library`. The BF16 reduction setting of
  PyTorch does not matter, because the operators switch it off for their own calls. SM90 and SM100
  are accepted; every other device raises, and there is no fallback.

### One rounding, and where LoRA joins

```
x_lat  = BF16( FP32 sum(x * W_down) + delta_down )
merged = BF16((FP32 sum(routed * W_up) + delta_up) + FP32(shared))
```

- Each line rounds to BF16 once, at the end. Rounding the up-projection before the shared add is a
  different contract with different bytes; Transformers (PR 50903) and SGLang do that.
- The strict path does not call `torch.addmm`. vLLM's `residual.addmm_` has the same formula, but
  on B200 its error against FP64 is larger (2.15e-3, here 1.66e-3), as if it rounds twice.
- `delta` is the scaled output of an unmerged LoRA adapter. It joins in FP32, after the base sum
  and before the shared expert, never after the BF16 cast. Row 19 owns how `delta` itself is
  computed. The operators here have no LoRA operand yet: take the base sum from `gemm_cuda` with
  FP32 output and no accumulate input, then add `delta` and `shared` in this order.
- The trainer and the strict vLLM path (row 25) must call these functions, not a second
  implementation, on the same GPU architecture and cuBLAS version.

## Backward

- The backward of `combine_output_norm` comes first and gives `dy` at width 3072. `dL/dshared` is
  `dy` itself, and `up_backward` gives `dL/drouted`.
- `down_backward` merges the shared expert's `dx` into the routed path's `dx` in the same way as
  the forward: FP32, last, one rounding.
- `weight_grad` sums over tokens in row order and returns FP32. For microbatches, pass it to
  `CanonicalBackwardSession.submit_linear`, which restores the global token order.
- `dL/dy_rows` is the token's `dy` for each of its rows (exact gather).
- `dL/dx_lat` is the same slot-ordered FP32 fan-in over the experts' `dx` rows. The shared
  expert's `dx` is full width and joins after the backward of `pre_expert_proj`.
- `dL/dweights` is `dp_s[inv]` (exact gather). The expert that applies `p_s` returns `dp_s`.

## Checks on the input

- `ids` must be int32 or int64 `[T, 16]`. Top-4 and Top-6 inputs are rejected, and
  `moe_route_plan` still accepts only `[T, 6]`.
- By default a plan rejects an expert id outside `[0, num_experts)` (missing slot) and an expert
  chosen twice by one token (duplicate slot). This costs one host sync. `validate=False` skips it
  for ids that a Top-16 router has just produced; the CUDA kernel does not check ids itself.
- The fan-in rejects a row count other than `T * 16`.

## Expert parallelism

`token_base` is the global id of a rank's first token. `plan.pair_keys` gives
`global token * 16 + slot` for each row. When rows come back in any order,
`inverse_from_keys(keys, T, token_base=...)` rebuilds `inv` and rejects duplicate, missing or
foreign rows. A token's bytes depend only on its own rows.

## Tests

```bash
python -m pytest tests/ops/moe/test_hy41_route_plan.py tests/ops/moe/test_hy41_latent_proj.py -q
python -m benchmarks.benchmark_hy41_moe_combine
python -m benchmarks.benchmark_hy41_latent_proj
```

Without a GPU build the golden half of the tests runs and the CUDA half is skipped.
