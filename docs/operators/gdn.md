# Gated DeltaNet device operators

CUDA/Triton operators for the Gated DeltaNet (GDN) layers of hybrid models,
written for [RFC #642][rfc] Tasks 21-23 and 25 (Qwen3.6-35B-A3B). They execute the
contract and reference of Task 20 ([GDN contract](../contracts/gdn.md)) on the
GPU. Entry points live in `rl_engine.ops.linear_attn`; kernels live in
`rl_engine/backends/shared/triton/linear_attn/`.

| Entry point | Task | Purpose |
| --- | --- | --- |
| `GDNProjectionGeometry`, `reorder_qkv_channels`, `flat_qkv_tp_index`, `split_group_major_qkvz` | 21 | q/k/v projection and conv channel layouts |
| `causal_conv1d_sequence` | 21 | width-W depthwise causal conv with boundary state; forward and backward |
| `gdn_gates`, `gdn_qk_l2norm` | 22, 25 | decay/beta gates and Q/K L2 norm (`vllm_decode_v1` formulas); differentiable |
| `gated_delta_rule_recurrent` | 23, 25 | canonical fixed-order recurrence; same signature as `gated_delta_rule_sequence`; differentiable including state gradients |

`causal_conv1d_sequence` and `gated_delta_rule_recurrent` take packed
variable-length sequences: `cu_seqlens` is a CPU int vector, as in the Task 20
contract. Each sequence names its own state slot through `indices`:
zero-based, unique and nonnegative, with no null sentinel. The state bank is
returned as a new tensor in which only the indexed slots change. The gate,
norm and layout helpers take no packing metadata. No operator modifies its
inputs.

```python
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import causal_conv1d_sequence, gated_delta_rule_recurrent

contract = GDNContract(2, 4, 32, 32, scale=32**-0.5)  # key heads, value heads, K, V
channels, tokens = 2 * 2 * 32 + 4 * 32, 5
x = torch.randn(tokens, channels, device="cuda")
weight = torch.randn(channels, 4, device="cuda")
conv_state = torch.zeros(2, channels, 3, device="cuda")  # two slots
state = torch.zeros(2, 4, 32, 32, device="cuda")
a, b = torch.randn(2, tokens, 4, device="cuda")
A_log, dt_bias = torch.zeros(2, 4, device="cuda")
cu_seqlens = torch.tensor([0, 3, 5])  # on the CPU: sequences of 3 and 2 tokens
slots = torch.tensor([1, 0], device="cuda")

mixed_qkv, conv_state = causal_conv1d_sequence(x, weight, conv_state, slots, cu_seqlens)
out, state = gated_delta_rule_recurrent(
    mixed_qkv, a, b, A_log, dt_bias, state, slots, cu_seqlens, contract=contract
)  # out: [5, 4, 32]
```

There is no CPU fallback. The conv, recurrence, gates and norm raise
`ValueError` for tensors that are not on a CUDA device; on the CPU, call the
Task 20 references in `rl_engine.reference.linear_attn` directly. The layout
helpers work on any device.

## Projection layout (Task 21)

The shared operators read `mixed_qkv` as flat `[Q_all | K_all | V_all]`. In
the Qwen3.6 checkpoint (pinned in `configs/models/qwen3_6_35b_a3b.json` on
`test-qwen36-miles`) each GDN layer has:

| Tensor | Shape | Dtype | Layout |
| --- | --- | --- | --- |
| `in_proj_qkv.weight` | `[8192, 2048]` | BF16 | flat q\|k\|v (2048 + 2048 + 4096 rows) |
| `in_proj_z.weight` | `[4096, 2048]` | BF16 | value-head major |
| `in_proj_b.weight`, `in_proj_a.weight` | `[32, 2048]` | BF16 | one row per value head |
| `conv1d.weight` | `[8192, 1, 4]` | BF16 | flat q\|k\|v channels, no bias, SiLU |
| `A_log`, `dt_bias` | `[32]` | **BF16** | per value head |
| `norm.weight` | `[128]` | BF16 | gated RMSNorm, plain `w` (not `1 + w`) |

Qwen3.6 does not use Qwen3-Next's fused, group-major `in_proj_qkvz` and
`in_proj_ba`. Different engines store the same channels differently:

- HF and SGLang 0.5.21 use flat rows. SGLang merges them as `[q|k|v|z]`.
- miles/Megatron uses *group-major* rows `[q_g|k_g|v_g]`, one block per key
  head.

`reorder_qkv_channels` converts between the two with a single index vector.
Apply the same vector to projection rows, activations, conv weight and conv
state, and the conversion is exact. `flat_qkv_tp_index` gives each TP rank's
channels. Value head `j` reads Q/K head `j // (HV/H)` in every layout.

## Causal convolution (Task 21)

`causal_conv1d_sequence(x[T, C], weight[C, W], conv_state[blocks, C, W-1],
indices, cu_seqlens, *, bias=None, activation="silu")` computes each output in
FP32:

```text
acc = bias (or 0); for j in 0..W-1: acc += P(window[t + j] * w[j]);  y = acc / (1 + exp(-acc))
```

Here `window` is the slot's `W-1` boundary values followed by the tokens,
rounded to the state dtype. `P` rounds each product to
`promote(state, weight)`, so a BF16 cache with BF16 weights gives BF16
products. This is the decode-update arithmetic of the Task 20
`CausalConv1dUpdateOp`, extended to sequences. FP contraction is off, so the
pre-activation sum matches the CPU reference bit for bit.

The returned bank holds each sequence's last `W-1` window values. One call
therefore covers training, prompt prefill and single-token decode, and a
sequence split across calls reproduces the unsplit bits. Backward returns
gradients for `x`, `weight`, `bias` and the incoming bank, and accepts a
gradient for the returned bank. Weight and bias gradients are reduced in a
fixed tile order, so they are deterministic run to run.

## Gates and Q/K norm (Task 22)

```text
g    = -exp(f32(A_log)) * (x <= 20 ? log(1 + exp(x)) : x),  x = f32(a) + f32(dt_bias)
beta = sigmoid(f32(b))                      # FP32, not rounded to b's dtype
q    = q / sqrt(sum(q*q) + 1e-6) * K^-0.5;   k = k / sqrt(sum(k*k) + 1e-6)
```

These are the `vllm_decode_v1` formulas, using Triton's `tl.exp`, `tl.log`,
`tl.sigmoid` and `tl.sqrt`. The recurrent kernel inlines the same
`@triton.jit` helpers.

Parameter handling:

- Qwen3.6 stores `A_log`/`dt_bias` in BF16. Both entry points accept BF16 or
  FP32 and widen exactly, so BF16 and widened FP32 parameters give the same
  bits (tested).
- Training and rollout must hold the *same stored value*. An FP32 master
  `A_log` (miles marks it FP32) that is rounded to BF16 on transfer produces
  different gates.

Accuracy against FP64, measured on B200:

- beta is within 16 FP32 ULPs (measured at most 11).
- `log(1 + exp(x))` loses relative precision for `x << 0`. The absolute error
  of `g` stays below `8·ulp(g) + 2·exp(A_log)·2^-23`. The test asserts that
  bound.

## Canonical recurrence (Task 23)

`gated_delta_rule_recurrent(mixed_qkv, a, b, A_log, dt_bias, state, indices,
cu_seqlens, *, contract)` takes the arguments of the Task 20 reference
`gated_delta_rule_sequence`.

- **Program layout:** one Triton program per (sequence, value head, 32-wide V
  tile). It walks the tokens in order, keeping an FP32 `[32, K]` state tile in
  registers.
- **Per-token order:** decay `h *= exp(g)`, `v -= sum_K(h*k)`, `v *= beta`,
  `h += outer(v, k)`, then `o = sum_K(h*q)`. The output is read before the
  state store rounds. BF16 state rounds after every token.
- **Launch parameters:** tiles `BK = next_pow2(K)`, `BV = 32`, one warp,
  three stages, default FP contraction. These are the settings of vLLM
  0.30.0's packed decode kernel.

A token's result depends only on its own inputs and the state it receives. It
does not depend on batch composition, the other sequences' lengths, the state
slot, chunk boundaries, or whether the sequence arrives as prefill or one
token at a time. The tests assert each of these bitwise.

Triton specializes a kernel on pointer alignment and strides, which can move
the last bit. The operator therefore copies `mixed_qkv` and `state` into dense,
16-byte-aligned tensors when they are not already so (padded rows, offset
views), and the result does not depend on their memory layout either.

Backward (Task 25, below) is the vector-Jacobian product of this recurrence.
Chunked prefill (Task 24) must be qualified against it.

## Backward and state gradients (Task 25)

`gated_delta_rule_recurrent`, `gdn_gates` and `gdn_qk_l2norm` are
differentiable through ordinary autograd. The recurrence returns gradients for
`mixed_qkv`, `a`, `b`, `A_log`, `dt_bias` and the state bank. Convolution
backward (Task 21) is unchanged, so conv -> q|k|v -> gated recurrence trains as
one chain. Kernels: `backends/shared/triton/linear_attn/gated_delta_rule_backward.py`.

- **State gradients:** the gradient of the returned bank is the final-state
  gradient of every sequence in `indices` and passes through unchanged for the
  other slots. The gradient of the input bank holds each sequence's initial-state
  gradient at its slot and the pass-through elsewhere, so a zero-length sequence
  and an unused slot return the incoming gradient bit for bit. Chained calls
  (decode steps, temporal chunks, CP segments) therefore differentiate through
  the handoff like one long call.
- **Checkpoint replay:** nothing but the inputs is held between forward and
  backward. The backward first saves the state entering every
  `checkpoint_interval`-th token of each sequence (default 32). It then takes a
  group of these chunks, computes the state entering each of their tokens, and
  walks the group in reverse with the state gradient in registers. Checkpoint
  memory scales as `1/interval`.
- **Where the states come from:** the forward's own compiled kernel, launched on
  token ranges (`ForwardStates`). Its sequence lengths are run-time values, so a
  range of one token runs the same machine code as a whole prompt, and the
  states are the forward's bit for bit. The gradients therefore do not depend on
  the interval. The tests assert this for K = V = 128 and for K = 48, V = 40,
  with FP32 and BF16 state.
- **Why not a second kernel with the same statements:** an earlier version had
  one, and its bits depended on the compiler. Triton 3.8.0 sums a thread's
  products in pairs; it fused one multiply-add per pair in the forward but not in
  the replay, so the states differed in the last bit. Under Triton 3.7.1, at
  K = V = 128, the two agreed for FP32 state but not always for BF16 state.
- **Rounding:** a BF16 state bank rounds after every token in the forward; the
  backward treats that rounding (and the output cast) as the identity.
- **No atomics:** every output element has one writer. Sums over V tiles and
  over the `HV/H` value heads that share a key head (dQ, dK, dg, dbeta) are
  fixed-order loops in a second kernel; the L2-norm backward runs after that
  sum. `dA_log` and `dt_bias` are sums over all tokens of the call, taken by
  one program per head in token order.
- **What is independent of packing:** the input and state gradients of a sequence
  are bitwise the same alone and packed with others. With an FP32 state bank they
  are also the same across split calls with state handoff; with a BF16 bank the
  state gradient is rounded at each handoff. `dA_log`/`dt_bias` sum over the
  whole call, so splitting a call re-associates them (equal to FP32 round-off,
  not bit for bit).
- **Cost:** during the backward, about `2 * (V/32) * T * HV * K * 4` bytes of
  Q/K partials, one state per chunk, and up to 2 GiB of states inside the chunks
  (at least one chunk). Larger batches run in groups of chunks that reuse this
  buffer and give the same bits. It is a correctness baseline: the backward walks
  every token of a sequence serially, like the forward.

Reference: a per-token FP64 PyTorch recurrence differentiated by autograd
(`rl_engine/reference/linear_attn/fp64_autograd.py`, no shared code with the
kernels), and the Task 20 CPU reference's autograd.

Results (B200, development; the unit tests, plus
`benchmarks/operators/linear_attn/gdn_backward_check.py` for the real-weights and cost
rows; torch 2.13 with Triton 3.7.1, and torch 2.14 with Triton 3.8.0; Hopper
results reported separately):

- **Accuracy vs FP64 autograd** (Qwen3.6 geometry, 232 tokens in 4 sequences,
  FP32): relative error (max abs error / max abs value) of `dmixed_qkv`, `da`,
  `db`, `dA_log`, `ddt_bias` and `dstate` is at most 2.7e-7. BF16 inputs and
  parameters: at most 3e-3 (output rounding). The unit tests also cover K = 48,
  V = 40, Q/K norm on and off, saturated gates and BF16 state banks.
- **Real weights** (Qwen3.6-35B-A3B layers 0 and 1, FP32 chain in_proj -> conv
  -> gates -> recurrence, 128 tokens in 3 sequences, both state banks):
  gradients of the hidden states, `in_proj_{qkv,a,b}`, conv weight, `A_log`,
  `dt_bias` and both initial states agree with FP64 to at most 1.9e-6.
- **Bitwise** (K = V = 128 and K = 48, V = 40; FP32 and BF16 state): the
  checkpoint interval, and a sequence packed with others versus alone. With FP32
  state, a sequence split into several calls versus one gives the same input and
  state gradients; `dA_log` and `dt_bias` differ by at most 9e-8 relative because
  their token sum is re-associated.
- **Cost** (interval 32, Triton 3.7.1), forward / forward + backward / peak:

  | Sequences x tokens | Forward | Forward + backward | Peak |
  |---|---|---|---|
  | 1 x 2048 | 4.5 ms | 28.6 ms | 2.8 GiB |
  | 4 x 512 | 1.3 ms | 10.6 ms | 2.9 GiB |
  | 1 x 16384 | 35.3 ms | 222 ms | 7.4 GiB |
  | 4 x 4096 | 9.0 ms | 77.3 ms | 7.5 GiB |

  Compared with the earlier replay inside the backward kernel, taking the states
  from the forward's kernel needs up to 2 GiB more. Forward + backward takes 0 to
  7 % more time for one sequence, 18 % to 25 % for four, and 37 % to 42 % for 16
  to 128 short ones. An interval of 128 is slower than 32 for several sequences
  (4 x 4096: 105 ms).

Not covered by Task 25's operator row: the gated RMSNorm and projection GEMM
backward (Task 10 / the GEMM tasks), a chunked-scan backward matched to Task
24's forward, and context-parallel state transfer (Task 41).

## Results (B200, development; Hopper results reported separately)

The tests cover the following (`tests/ops/linear_attn`, plus the Task 20
reference tests: 250 passed):

- **Accuracy:** agreement with an FP64 oracle and the Task 20 CPU reference
  at the Qwen3.6 geometry and two small geometries, with Q/K norm on and off.
- **Bitwise reproducibility:**
  - chunk splits, including 16 one-token decode calls, against one prefill;
  - prefix outputs under a different suffix, batch and slot;
  - BF16 state banks.
- **State handling:** slot 0 used as a real slot, empty sequences, unused
  slots untouched, inputs not mutated.
- **Conv:** pre-activation bitwise against the CPU reference; backward
  against FP64 autograd, with and without a gradient on the returned bank;
  channel permutation commutes with the conv.
- **Provider agreement:** a decode step is bit-identical to vLLM 0.30.0's
  `fused_recurrent_gated_delta_rule_packed_decode`.

Prior-art survey at the Qwen3.6 geometry
(`benchmarks/operators/linear_attn/gdn_prior_art.py`; torch 2.13, Triton
3.7.1, vLLM 0.30.0, SGLang 0.5.21, fla 0.5.2). Columns: bits equal to
RL-Kernel / batch-invariant / chunk-invariant / prefill equals decode. The
packed-decode kernels have no prefill launch, so their prefill cells are n/a.

| Recurrence | = RLK | batch | chunk | prefill = decode | max err vs FP64 | 1x4096 prefill | 128x1 decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RL-Kernel canonical** | yes | yes | yes | yes | 2.2e-4 | 8.5 ms | 0.34 ms |
| vLLM packed decode, per token | yes | yes | yes | n/a | 2.2e-4 | n/a (4096 launches: 423 ms) | 0.32 ms |
| vLLM fused_recurrent + decode gates (#744) | yes | yes | yes | yes | 2.2e-4 | 9.6 ms | 0.34 ms |
| fla fused_recurrent, miles gates | no (30%) | yes | yes | yes | 3.4e-4 | 6.6 ms | 0.74 ms |
| fla chunk, miles gates (miles training) | no (63%) | yes | **no** | **no** | 4.6e-4 | 1.1 ms | 1.8 ms |
| SGLang packed decode, per token (rollout) | no (30%) | yes | yes | n/a | 3.4e-4 | n/a (4096 launches: 430 ms) | 0.34 ms |

| Conv | = RLK | batch | chunk | prefill = decode | max err vs FP64 | 1x4096 prefill | 128x1 decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **RL-Kernel** | yes | yes | yes | yes | 3.4e-2 | 0.43 ms | 0.74 ms |
| fla causal_conv1d (miles training) | no (35%) | yes | yes | n/a | 1.9e-2 | 0.41 ms | - |
| vLLM causal_conv1d_fn + update | **yes** | yes | yes | yes | 3.4e-2 | 0.30 ms | 0.18 ms |
| SGLang causal_conv1d_fn + update | **yes** | yes | yes | yes | 3.4e-2 | 0.12 ms | 0.15 ms |
| SGLang fn + fused proj/conv decode (default) | **yes** | yes | yes | yes | 3.4e-2 | 0.13 ms | 0.18 ms |

Reuse decision:

- **Conv.** SGLang's Triton conv (prefill and both decode paths) is
  batch-invariant and gives the same bits as this operator. The rollout can
  therefore keep SGLang's own conv.
  - The RL-Kernel kernel exists for training: it reproduces those bits and
    adds the backward pass SGLang lacks.
  - vLLM's conv also gives the same bits. It reserves slot 0 as a null block,
    so a caller must not put a real sequence there.
  - fla's conv, used by miles training, rounds differently.
- **Recurrence.** Every recurrent kernel surveyed is batch-invariant. fla's
  chunk kernel, the one miles trains with, is neither chunk- nor
  phase-invariant.
  - The canonical profile equals vLLM's decode kernel bit for bit. Owning the
    source pins it in an engine-independent package.
  - SGLang's native decode rounds beta to BF16 and differs from
    `vllm_decode_v1` in 30% of outputs. A survey-only build of this kernel
    with that rounding matches SGLang's decode bit for bit.
  - Profile decision: the canonical recurrence stays on `vllm_decode_v1`
    (FP32 beta). The SGLang adapter (Task 46) therefore routes both decode
    and extend through `gated_delta_rule_recurrent`, while keeping SGLang's
    own conv.

Charts: `gdn_recurrence_prior_art.png` and `gdn_conv_prior_art.png`, produced
by the benchmark's `--plot` option.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/642

## Validation

```bash
OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest tests/ops/linear_attn tests/reference/linear_attn -q -rs
python benchmarks/operators/linear_attn/gdn_prior_art.py --out gdn_prior_art.json
python benchmarks/operators/linear_attn/gdn_backward_check.py --out gdn_backward.json \
  [--weights <checkpoint dir> --layers 0 1] [--long]
```

CUDA tests skip without a GPU. The vLLM agreement test skips without vLLM
0.30.0; the survey reports missing packages per row.
