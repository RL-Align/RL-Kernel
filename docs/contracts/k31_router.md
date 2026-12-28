# Kimi-K3.1 MoE router strict contract

This contract covers [RFC #924][rfc] work item 20 (`moe_router_top16`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. It qualifies
single-GPU CUDA kernels (sm_90). It does not cover ROCm, expert-parallel dispatch (item 32) or
router replay (item 48).

## Why a strict router

The native gate (NeMo AutoModel `KimiK3Gate`) computes

```text
logits  = F.linear(h.float(), W.float())          cuBLAS FP32
scores  = sigmoid(logits)
idx     = (scores + e_score_correction_bias).topk(16, sorted=False)
w       = scores.gather(idx);  w = w / (w.sum() + 1e-20);  out = w * routed_scaling_factor
```

Two things are not specified. cuBLAS picks a different kernel (and so a different summation
order) for different batch sizes, so the same token gets different logit bits in a training batch
and in a decode batch. `topk(sorted=False)` returns the 16 experts in an unspecified order.
A one-ulp logit change can move an expert across the 16/17 boundary or reorder the slots, and the
trainer then recomputes a different expert set than the rollout used. The strict path fixes every
step, so train and rollout agree bit for bit.

The pinned config makes grouped routing inactive (`num_expert_group == topk_group == 1`),
`routed_scaling_factor = 1.0`, `moe_renormalize = true`, `hidden_size = 7168`,
896 experts, top-16.

## Public boundary

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.k31_router.K31RouterContract` | Geometry, score function, renormalization, scale, profile; `validate_gate`, `provenance`, `trace` |
| `kimi_k31_router_contract(text_config)` | Builds the contract from the pinned text config; fails closed on anything else |
| `rl_engine.ops.router.k31_router_forward` | `(weights FP32 [T,16], ids int32 [T,16], logits FP32 [T,896])` |
| `rl_engine.ops.router.k31_router_backward_dx` | dX through the frozen gate |
| `rl_engine.ops.router.k31_router` | Autograd entry (gradient to the hidden states only) |
| `rl_engine.kernels.ops.pytorch.router.k31_route_*` | PyTorch golden of the arithmetic below |

Inputs: `hidden` `[T, 7168]` CUDA FP32 or BF16 (BF16 widens exactly, as `h.float()`), gate weight
`[896, 7168]` FP32 or BF16, selection bias `[896]` floating point. The gate weight and the bias
are frozen (LoRA RL): a tensor with `requires_grad` is rejected. `validate=False` on
`k31_router_forward` skips every host-side check and cast for CUDA-graph decode.

## Frozen arithmetic (profile `k31-router-sigmoid-top16-v1`)

Logits come from the gate GEMM below. Then, per token, from FP32 logits `x`:

```text
s_e   = 1 / (1 + expf(-x_e))   for x_e >= 0,   else  e / (1 + e), e = expf(x_e)
key_e = s_e + bias_e,    NaN -> -1e30,   -0.0 -> +0.0     (the bias only selects)
ids   = the 16 largest keys, in that order            (key descending, ties: smaller expert id)
w_k   = s_{ids_k},       NaN -> 0
S     = (((w_0 + w_1) + w_2) + ... ) + w_15           ascending slot, no FMA
f     = c / (S + 1e-20)                               c = routed_scaling_factor (FP32)
out_k = w_k * f
```

Every FP32 operation in the kernel is an explicit round-to-nearest intrinsic, so the compiler
cannot contract it into an FMA. `expf` is the accurate libdevice routine, like PyTorch's.

Choices that differ from the native gate:

- Slot order is the selection rank, not "unspecified".
- `+ 1e-20` follows NeMo (DSv4 uses an `S > 0` guard instead). If every selected score is NaN or
  zero the weights are 0, not NaN.
- A NaN logit is never selected while a non-NaN expert exists; an all-NaN row selects experts
  `0..15` with weight 0.

### Tie rule

Equal keys go to the smaller expert id. "Equal" is exact FP32 equality of `s + bias`; two
experts one ulp apart are ordered by value, not by id. The tie rule is part of the provenance
record.

### Backward (gate weight and bias frozen: only dX)

Given `d = dL/dout`:

```text
g      = (((d_0 * out_0) + d_1 * out_1) + ...)        ascending k, no FMA
dw_k   = (c * d_k - g) / (S + 1e-20)
e      = expf(-|x_k|);   dx_k = dw_k * (e / ((1 + e) * (1 + e)))     (0 if s_k is NaN)
dX[t]  = ((dx_0 * W[ids_0]) + dx_1 * W[ids_1]) + ...     FP32, ascending k, no FMA
```

Only 16 logits per token carry a gradient, so the gate GEMM's dgrad is a 16-row gather in a
fixed slot order. `e / (1 + e)^2` is the sigmoid derivative without the cancellation of
`s * (1 - s)` near saturation. The gate-weight gradient is not provided (frozen).

### Gate GEMM (profile `k31-gate-gemm-fp32-v1`)

`logits[t, e] = sum_k hidden[t, k] * W[e, k]` in FP32 with an arithmetic that depends on neither
T, nor the tile shape, nor the split: K is cut into 32 contiguous chunks (224 values for
K = 7168); inside a chunk every output accumulates `fmaf(a_k, w_k, acc)` sequentially in
ascending k from 0; the 32 chunk results are then added in ascending chunk order with
`__fadd_rn`. A token's logits therefore equal the bits it gets alone, in any batch and at any
position. Four tile configs (16x64 and 64x64 with one chunk per CTA plus a reduce kernel, 64x64
and 128x128 with all chunks in one CTA) are picked by T and return identical bits.

The existing row-wise det-GEMM (`lm_head_sm90_forward_fp32`, one CTA per logit) is the same
kind of contract but 10-100x slower at training sizes; it stays available as
`gemm="rowwise"`. cuBLAS is not used.

## What was reused

- **Selection, weights and backward kernels.** `csrc/cuda/router/dsv4_router.cu` is
  templated by a policy (K, score function, weight denominator, score derivative). The DSv4
  policy compiles to the code it had before; the K3.1 policy adds sigmoid, top-16, `+ 1e-20`.
  The warp-per-token arg-max, the slot-order sums and the gather-dgrad are shared. The
  gather-dgrad also reads FP32 gate rows (K3.1 keeps the gate in FP32).
- **Golden.** `k31_router.py` reuses the DSv4 golden's `_sum_slots`, `_sigmoid`, `NAN_KEY` and the
  new shared `gather_dgrad`.
- **Provenance.** `rl_engine.moe.contract.tensor_sha256` and `rl_engine.moe.trace.ExpertTrace`.
- **Written new:** the K3.1 policy, the packed-key selection (below) and the gate GEMM kernel.

### Selection implementation

For K3.1 the 28 keys a lane holds are packed into 64-bit integers: the high word is the
order-preserving bit pattern of the key, the low word is `1023 - id`. An integer maximum is then
exactly "key descending, id ascending". Each of the 16 rounds takes a lane-local maximum and two
`redux.sync` warp reductions (key, then id among lanes tied on the key). DSv4 keeps its
original float compare plus shuffle code (selected by the policy), so its bits and code path
are unchanged.

## Provenance

`K31RouterContract.provenance(weight, bias)` returns the profile name, the tie rule, the gate
GEMM and renormalization descriptions, and the SHA-256 of the router weight and bias bytes
(with dtype and shape). `trace(...)` returns an `ExpertTrace` carrying the same notes plus the
hashes of the int32 expert ids (slot order) and the weights.

## Guarantees

- Bitwise determinism run to run, forward and backward.
- Batch invariance: logits, ids, weights and dX of a token do not depend on T, on the other
  tokens in the batch or on their order.
- The CUDA kernels are byte-equal to the PyTorch golden (ids, weights, dX; FP32 and BF16 gate;
  FP32 and BF16 dX output).
- The DSv4 router is unchanged: the existing tests in `tests/ops/router/test_dsv4_router.py`
  pass untouched.
- Logit error against an FP64 matmul is below 2e-6 of the largest logit (FMA chains), several
  times below cuBLAS FP32.

## Tests

| File | Device | Content |
| --- | --- | --- |
| `tests/contracts/operators/test_k31_router_contract.py` | CPU | pinned config, fail-closed validation, provenance, trace |
| `tests/ops/router/test_k31_router.py` | GPU | golden vs FP64, CUDA == golden bytes, ties, near ties, NaN/inf, bias-driven selection, T in {0, 1, 7, 4096}, dX, gate GEMM configs and batch invariance, determinism, autograd entry, fail-closed inputs |
| `tests/ops/router/test_dsv4_router.py` | GPU | DSv4 regression, unchanged |

## Benchmark and scope

`benchmarks/benchmark_kimi_k31_router.py` writes `docs/assets/validation/kimi-k31-router/`:
the consistency ablation (native train batch vs native decode batches vs strict), performance
(eager and CUDA-graph, strict vs native) and a roofline chart. Item 46's analogue for the router
is the same ablation; EP dispatch (item 32) and R3 replay (item 48) are out of scope.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
