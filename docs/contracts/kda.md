# Kimi Delta Attention (KDA) strict recurrence contract

This contract covers [RFC #924][rfc] work items 11 (`kda_prefill_state`),
12 (`kda_prefill_decode_parity`) and 13 (`kda_backward`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. Item 46
(`ablation_kda_scan`) is reported by `benchmarks/benchmark_kimi_k31_kda.py`.
It qualifies single-GPU CUDA kernels (H100, sm_90). It does not cover ROCm,
TP/CP partitioning, or a vLLM/Megatron adapter.

## Why a strict recurrence

Native stacks run KDA with different arithmetic in training and rollout.
Training uses the chunked WY/UT form (`fla.ops.kda.chunk_kda`). Decode uses the
token-serial form (`fused_recurrent_kda`). Both are correct, but they round
differently, so the logprobs the trainer recomputes do not match the ones the
rollout sampled. The strict path uses **one** token-serial FP32 recurrence
everywhere:

- prefill
- cached-state continuation
- multi-token and single-token decode
- the training forward, whose backward replays exactly the same arithmetic

## Public boundary

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.kda.KDAContract` | Geometry (H, HV, K, V), gate mode, lower bound, scale, L2 norm, profile; `validate()` |
| `kimi_k31_kda_contract(text_config)` | Builds the contract from the pinned `linear_attn_config` (96 heads, head_dim 128, `gate_lower_bound=-5.0`) |
| `rl_engine.reference.linear_attn.kda_sequence_reference` | Differentiable FP64/FP32 PyTorch reference: the semantic baseline |
| `rl_engine.ops.linear_attn.kda_recurrent` | Packed varlen prefill / training forward with autograd |
| `rl_engine.ops.linear_attn.kda_decode_` | In-place state-pool decode (one or more tokens per sequence) |

Inputs are packed and varlen:

| Tensor | Shape and dtype |
| --- | --- |
| `q`, `k` | `[T, H, K]`; BF16, FP16 or FP32 |
| `v` | `[T, HV, V]`; same dtype as `q` |
| `g` | `[T, HV, K]`; raw gate (full-rank) |
| `beta` | `[T, HV]`; raw logit |
| `A_log` | `[HV]` |
| `dt_bias` | `[HV*K]` |
| `cu_seqlens` | `[N+1]` |
| state | `[N or slots, HV, V, K]`, FP32, V-major |

When HV > H, value head `hv` reads q/k head `hv // (HV/H)` (GVA). FP64 inputs
are reference-only; the ops layer rejects them. Invalid inputs fail closed with
`ValueError`. The invalid cases are:

- shapes, dtypes or devices
- offsets
- duplicate decode slots
- unknown gate mode, profile or impl

## Recurrence

Per token t and value head hv, with state `S[V, K]`:

```text
q  = q / sqrt(sum(q*q) + 1e-6);   k = k / sqrt(sum(k*k) + 1e-6)
qs = q * scale                                   (scale = K ** -0.5 by default)
x  = g + dt_bias
gk = lower_bound * sigmoid(exp(A_log) * x)       (lower_bound_sigmoid, K3.1)
gk = -exp(A_log) * softplus(x)                   (softplus, legacy KDA)
beta = sigmoid(beta_raw)
S  = S * exp(gk)                                  (per K channel)
u  = S @ k;  w = beta * (v - u)
S  = S + outer(w, k)
o  = S @ qs
```

Sequences in a packed batch never exchange state. The initial state of a
sequence is either zero or an explicit FP32 state. Output is cast to the
requested dtype after `o` is formed. The cast never feeds back into the state.

## Numerical profiles

The two kernel families are frozen separately. Each one is self-consistent
bit for bit. They are **not** claimed to be bitwise equal to each other, and
the reported profile names which one ran (`kda_profile(impl)`).

### `kda-recurrent-cuda-v1` (`csrc/cuda/linear_attn/kda_recurrent.cu`)

- **Ownership.** A warp owns whole V rows. Lane `l` holds the `K/32`
  contiguous channels.
- **Dot products.** A per-lane `fmaf` chain, then an xor butterfly with
  `__fadd_rn` (offsets 16, 8, 4, 2, 1). Every lane ends with identical bits.
- **Rounding.** Every multiply, divide and add uses an explicit round-to-nearest
  intrinsic (`__fmul_rn`, `__fdiv_rn`, `__fsqrt_rn`, `fmaf`), so compiler
  contraction cannot change results. `expf` and `log1pf` are the accurate libm
  routines. The file refuses to compile with `--use_fast_math`.
- **No cross-row reduction in the forward.** Results therefore do not depend on
  V tiling. The forward uses 16-row blocks and the backward uses 64-row blocks,
  and both produce identical state bits.
- **Prep kernel.** It evaluates the state-independent terms (normalized q·scale
  and k, decay, beta) once per (token, value head). The scan then only runs the
  state update and prefetches the next token.

### `kda-recurrent-triton-v1` (`rl_engine/backends/shared/triton/linear_attn/kda_recurrent.py`)

- **Launch is pinned.** `BV=32`, `num_warps=4`, `enable_fp_fusion=False`.
- **Explicit rounding.** `tl.fma`, `tl.div_rn` and `tl.sqrt_rn`.
- **State loads.** The initial state and `dht` are always loaded through a
  (possibly fully masked) `tl.load`, never through a `tl.zeros` initializer. A
  `tl.zeros` initializer lets the compiler pick a different register layout,
  and with it a different `tl.sum` tree. That made the "with initial state" and
  "without initial state" variants disagree in the last bit.

## Backward

The backward runs as `kda_recurrent(...).backward()`. It does not use the
chunked form.

- **Checkpoints.** The forward stores the FP32 state at the start of every
  `ckpt_interval` tokens (default 64).
- **Recompute.** For each chunk, last chunk first, the backward replays the
  forward from the chunk's checkpoint with the **same** device functions. It
  stashes the per-token pre-update state in per-(sequence, head) scratch.
- **Reverse scan.** It then runs the reverse scan for `dS`. There are no atomics.
- **Cross-row gradient sums** (`dqs`, `dk`, `dgk`, `dbeta`) are added in fixed
  ascending order:
  1. rows within a warp;
  2. warps through shared memory;
  3. V blocks on the host.
- **Results.** The gradients are deterministic run to run. They are bitwise
  independent of `ckpt_interval` (tested with 1, 16, 64 and 100). A sequence's
  gradients do not depend on the other sequences in the batch.
- **Chain rule.** The rules for the L2 norm, gate (`exp`, `sigmoid` or
  `softplus`) and beta sigmoid are applied in FP32 PyTorch autograd. GVA
  head-group sums are added in ascending order.
- **Memory.** Extra memory is `ceil(T/ckpt) * HV * V * K * 4` bytes of
  checkpoints, plus a `ckpt * V * K * 4`-byte scratch per (sequence, head) and
  `V/64` partial-sum slices.
- **`ckpt_interval` trade-off.** Speed barely depends on it: on H100 at 16K
  tokens, an interval of 8 is about 6% faster than 64. 64 keeps checkpoint
  memory small.

## Decode and the state pool

`kda_decode_(q, k, v, g, beta, A_log, dt_bias, state_pool, state_indices, ...)`
works in place:

- It advances `state_pool[state_indices[i]]` by the tokens of sequence `i`. Any
  number of tokens per sequence is allowed through `cu_seqlens`.
- A negative slot means "start from zero and do not store".
- Slots must be distinct. `check_indices=False` skips the host-side range and
  duplicate check, which needs a device sync, for a CUDA-graph-friendly hot
  path.

Decode runs the identical kernel as prefill. Running a prefill on a sequence
produces the same output and state bits as decoding the same tokens one at a
time, in any chunking, in a mixed batch.

## Tests

| File | Tests | Device |
| --- | --- | --- |
| `tests/reference/linear_attn/test_kda_reference.py` | 13 | CPU |
| `tests/ops/linear_attn/test_kda_strict.py` | 39 | GPU, both impls |

The reference tests check:

- the contract built from the pinned config
- input rejection
- the gate closed form
- the single-token closed form
- no state leak across packed sequences
- continuation

The strict tests check:

- **Forward accuracy.** Matches the FP64 reference to rel < 2e-6, over several
  geometries (including GVA and K != V) and both gate modes.
- **bf16 output.** The output dtype is respected.
- **Agreement with fla.** Matches `fla.fused_recurrent_kda` to rel < 1e-5.
- **Bitwise parity of prefill and decode.** Bitwise, the following agree:
  - prefill
  - token-by-token decode
  - chunked continuation over several split points
  - mixed-batch multi-token decode appends
- **Batch invariance.** Results do not change with other sequences added, or in
  reverse order.
- **Fail-closed inputs.**
- **Backward accuracy.** Matches FP64 autograd to rel < 2e-5, including the
  initial state, for both gate modes.
- **Backward determinism.** Bitwise determinism and invariance to
  `ckpt_interval`.
- **Batch-invariant per-token gradients.**

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
