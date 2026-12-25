# Hy4.1-flash MoE Plan and Fan-in

Top-16 route plan (RFC #1408 row 17b) and slot-ordered combine with its backward (row 17c)
for 512 routed experts at latent width 1536. The latent projections (17a), the router (16),
the expert GEMMs and the expert-parallel exchange (30a) are separate items.

| Part | Golden (`rl_engine/kernels/ops/pytorch/moe/hy41_route_plan.py`) | CUDA (`rl_engine/kernels/ops/cuda/moe/hy41_route_plan.py`) | Kernel |
|---|---|---|---|
| Plan | `build_plan` | `build_plan_cuda` | `moe_route_plan_top16` in `csrc/cuda/moe/moe_route_plan.cu` |
| Combine, `dx` fan-in | `combine`, `dispatch_backward` | `combine_cuda`, `dispatch_backward_cuda` | `csrc/cuda/moe/k31_moe_combine.cu` with 16 slots |
| Gathers | `dispatch`, `combine_backward`, `weights_backward` | same functions | exact copies |

## Order of the block

```
x_lat  = pre_expert_proj(x)                     3072 -> 1536
rows   = x_lat[token], p_s = weights[perm]      plan order: (expert, global token, slot)
y_rows = p_s * expert(rows)                     the expert applies its route weight once
routed = ((y[t,0] + y[t,1]) + ...) + y[t,15]    FP32, ascending slot, slot 0 copied
out    = combine_output_norm(post_expert_proj(routed) + shared_experts(x))
```

- The shared expert joins at width 3072, after the up-projection. The fan-in therefore has no
  shared or residual operand, unlike the DSv4 `moe_slot_sum`.
- `combine` rounds once to BF16 by default, as the input of a BF16 `post_expert_proj`. Pass
  `out_dtype=torch.float32` to keep the FP32 sum. The backward fan-in is always FP32.
- Transformers (PR 50903) adds the experts in ascending expert id with `index_add_`, in the
  activation dtype. RFC #1408 fixes the order to `(token, slot)` in FP32, so the two differ in
  low bits by design.

## Backward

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
python -m pytest tests/ops/moe/test_hy41_route_plan.py -q
python -m benchmarks.benchmark_hy41_moe_combine
```

Without a GPU build the golden half of the tests runs and the CUDA half is skipped.
