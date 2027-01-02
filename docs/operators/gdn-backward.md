# GDN Backward (conv, gates, L2 norm, recurrence)

Deterministic backward of the Qwen3.8-27B Gated DeltaNet operators of RFC #954 rows 18-20, including the
state gradients (row 21). No atomics: every sum has one fixed order, so the gradients are bitwise
reproducible run to run. The gradient of every dtype rounding (token to the cache dtype, product to the
promoted dtype, per-token state rounding of a BF16 bank) is the identity.

| Operator | Forward | Backward |
|---|---|---|
| packed causal conv | `causal_conv1d_packed_cuda` | `gdn_conv_backward_cuda` -> `dx, dweight, dbias, dstate` |
| gates + Q/K L2 norm | `gdn_gates_l2norm_cuda` | `gdn_gates_l2norm_backward_cuda` -> `dqkv, da, db, dA_log, ddt_bias` |
| token-serial recurrence | `gdn_recurrence_with_checkpoints_cuda` | `gdn_recurrence_backward_cuda` -> `dq, dk, dv, dg, dbeta, dstate` |

All three take the gradient of the returned state bank (`dnew_state`, zero if omitted) and return the gradient of the
input bank; slots a call did not touch pass the new-state gradient through.

## Recurrence backward and the checkpoint interval

```python
out, new_state, ckpt = gdn_recurrence_with_checkpoints_cuda(q, k, v, g, beta, state, cu, slots, interval=16)
dq, dk, dv, dg, dbeta, dstate = gdn_recurrence_backward_cuda(q, k, v, g, beta, state, cu, slots, ckpt, dout)
```

`ckpt` is a `GdnCheckpoints(states, interval)`, so the backward cannot be given another interval than the
forward's. The call fails unless `states` is `[N, ceil(max_len / interval), HV, V, K]` in the dtype and on the
device of `state`.

The forward saves the state before every `interval`-th token of each sequence. The backward walks the chunks from
the last to the first: a replay kernel re-runs the forward arithmetic (same lane-strided fold, xor butterfly,
explicit IEEE operations and per-token state rounding) from the checkpoint, so the replayed states are bit-identical to
the forward states, and a reverse pass computes

```text
dU = dS + dO * q                ddelta = fold_k(dU * k)         dv = ddelta * beta
da = -dv                        dbeta = fold_r(ddelta * (v - a))
dD = dU + da * k                dS_prev = dD * decay            dg = decay * fold_r fold_k(dD * S)
dq = fold_r(dO * U)             dk = fold_r(dU * delta + da * D)
```

with every fold ascending (per thread over k, in shared memory over the value rows r). The result is bitwise
independent of `interval`; the interval only trades scratch memory against replay work.

## Reductions that follow the caller's token order

`dweight`, `dbias`, `dA_log` and `ddt_bias` are ascending-token FP32 left folds, so they are reproducible run to run
and follow the token order of the call (as every raw dW of this roadmap). `dx`, `dstate`, `da`, `db`, `dq`, `dk`, `dv`,
`dg` and `dbeta` of one sequence do not depend on the other sequences of the call or on the slot.

This does **not** yet meet RFC #954 §4 item 17 (bitwise dW under reordering the same contributions): that needs
the per-token rows and a keyed reduction, which this operator does not expose yet.

## Triton ports

`rl_engine/backends/shared/triton/linear_attn/backward.py` (`gdn_conv_backward_triton`, `gdn_gates_l2norm_backward_triton`,
`gdn_recurrence_backward_triton`) and `gdn_recurrence_with_checkpoints_triton` in `recurrence.py` follow the same
contracts and formulas (RFC #954 §4 item 13).

The L2 norm and recurrence backward reduce in the order of the CUDA kernels, with explicit round-to-nearest operations
and no FMA contraction:

| Sum | Order |
|---|---|
| L2 norm: `sum(x^2)`, `sum(dy * x)` | 32-lane left fold, then the 16 / 8 / 4 / 2 / 1 butterfly |
| replay: `R(D * k)` | the same, as in the row 20 forward |
| `ddelta`, `fold_k(dD * S)` | one left fold over the key columns k = 0, 1, ... per value row |
| `dq`, `dk`, `dg`, `dbeta` | one left fold over the value rows r = 0, 1, ... |

No reduction uses `tl.sum` over more than two elements except to select one index, so the bits do not depend on the
warp count. The L2 norm backward equals the CUDA bits. The recurrence backward equals them when `tl.exp(g)` equals
`expf(g)` (tested at `g = 0` and at random `g` with that property); at other `g` the decay differs in the last bits and
the gradients follow it. Triton flushes FP32 subnormals to zero and the CUDA kernels do not. The conv and gates backward
fold in ascending token order, but their FMA contraction is not pinned, so they are held to the FP64 autograd golden with
the CUDA bounds and the CUDA-vs-Triton distance is measured (`[triton-vs-cuda ...]`).

The recurrence port runs one program per sequence and value head, as the CUDA kernel does, because the row folds are one
chain over all value rows. The terms of a row fold go through a scratch buffer of `slots * HV * (2 * 128 * 128 + 2 * 128)` FP32
values (no atomics). Its replay scratch is `slots * HV * interval * 128 * 128` FP32 values (3 MiB per
sequence and interval step at 48 value heads, i.e. 192 MiB per sequence at `interval=64`), so lower `interval` for
large batches. It needs a power-of-two head dim of at least 16.

## State lifecycle (RFC #954 row 23)

`tests/ops/linear_attn/test_gdn_state_lifecycle.py` qualifies the conv and recurrent state around these operators at the
Qwen3.8-27B geometry, once for the CUDA and once for the Triton operators (operator isolation; the full-model run does not
inject rollout state): the state bytes after a prompt are the same whether it was prefilled in one pass or fed token by
token, at every boundary tested; replaying the rollout state at the prompt boundary into a training pass reproduces the
response outputs and the gradients (`dx`, `da`, `db`, `dv`) of the full pass bitwise (the chunk boundaries of the replay
coincide with the full pass because the checkpoint interval divides the prompt length); a reused slot only leaks without
a reset; padding sequences and unused slots keep their bytes; a state built with old weights differs from a fresh one
until the bank is reset.

## Validation

```bash
python -m pytest tests/ops/linear_attn/test_gdn_backward_conv_gates.py \
  tests/ops/linear_attn/test_gdn_backward_recurrence.py \
  tests/ops/linear_attn/test_gdn_backward_triton.py \
  tests/ops/linear_attn/test_gdn_backward_triton_declared_order.py -q -s
```
