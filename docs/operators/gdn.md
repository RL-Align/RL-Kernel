# Gated DeltaNet device operators

CUDA/Triton operators for the Gated DeltaNet (GDN) layers of hybrid models,
written for [RFC #642][rfc] Tasks 21-23 (Qwen3.6-35B-A3B). They execute the
contract and reference of Task 20 ([GDN contract](../contracts/gdn.md)) on the
GPU. Entry points live in `rl_engine.ops.linear_attn`; kernels live in
`rl_engine/backends/shared/triton/linear_attn/`.

| Entry point | Task | Purpose |
| --- | --- | --- |
| `GDNProjectionGeometry`, `reorder_qkv_channels`, `flat_qkv_tp_index`, `split_group_major_qkvz` | 21 | q/k/v projection and conv channel layouts |
| `flat_qkvz_tp_index`, `ba_tp_index`, `split_flat_qkvz` | QW4-14 | per-rank fused `in_proj_qkvz` / `in_proj_ba` rows (vLLM, SGLang) |
| `causal_conv1d_sequence` | 21 | width-W depthwise causal conv with boundary state; forward and backward |
| `gdn_gates`, `gdn_qk_l2norm` | 22 | decay/beta gates and Q/K L2 norm (`vllm_decode_v1` formulas) |
| `gated_delta_rule_recurrent` | 23 | canonical fixed-order recurrence; same signature as `gated_delta_rule_sequence` |
| `gated_delta_rule_decode_` | QW4-17 | one decode token per sequence, state bank updated in place; bitwise equal to the recurrence |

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

The operator is forward only. Backward (Task 25) and chunked prefill (Task 24)
must be qualified against it.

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

## Qwen4-35B-A3B (RFC #923 QW4-14)

Qwen4-35B-A3B's 30 GDN layers (`layer_types`: three `linear_attention`, then
one `full_attention`, ten times) have the Qwen3.6 tensors above: the same
names, shapes and dtypes, 16 Q/K heads and 32 V heads of width 128, and a k=4
`conv1d` without bias. `GDNProjectionGeometry.from_hf_config` reads them from
the nested `text_config` of the `qwen4_moe` config. The checkpoint is pinned in
`configs/models/qwen4_35b_a3b.json`: revision, config, index, every shard's
SHA-256, and which shards hold each GDN layer.

vLLM (`qwen4_exp`, which [vLLM #71659][v71659] aliases as `qwen4_moe`) loads
the separate tensors through the Qwen3.5 weight mapper into two fused
projections per TP rank. With `gqa_interleaved_layout=False` these are
`in_proj_qkvz` = `[q_r | k_r | v_r | z_r]` and `in_proj_ba` = `[b_r | a_r]`, where
`_r` is the rank's block of key heads (q, k) or value heads (v, z, b, a).
`flat_qkvz_tp_index` and `ba_tp_index` return those rows as indices into
`cat([in_proj_qkv, in_proj_z])` and `cat([in_proj_b, in_proj_a])`. The conv
weight's rank rows are `flat_qkv_tp_index`.

`tools/validation/models/qwen4/qwen4_gdn_projection_conv_check.py` checks
this against vLLM itself. It builds vLLM's `QwenGatedDeltaNetAttention` for
every rank at TP 1/2/4/8 on the CPU and loads the real tensors through vLLM's
own mapper and weight loaders. Every rank's parameters must be byte-equal to
the RL-Kernel rows; `A_log`, which vLLM keeps in FP32, must equal the exact
widening. The tool then runs `causal_conv1d_sequence` on the real conv weight
and the real projection of seeded hidden states, at 8192 channels and at each
rank's width:

- pre-activation bitwise against the CPU golden, with zero and carried state;
- prefill then one-token decode, and chunked calls, equal to the unsplit call;
- invariance to packing and slot choice;
- every TP channel shard equal to the matching slice of the full conv, forward
  and backward;
- BF16 backward against FP64 autograd, deterministic run to run.

The tool also reports vLLM's `causal_conv1d_fn` and `causal_conv1d_update` on
the same inputs and times both implementations; neither is a gate.

Results on B200 (torch 2.14, Triton 3.8, vLLM 0.33), GDN layers 0, 1, 2, 4,
5, 6, 8, 9 and 10:

- vLLM's per-rank parameters are byte-equal to the RL-Kernel rows on all 15
  ranks of TP 1/2/4/8, for every layer.
- Every conv gate passes. Forward error against FP64 is 2.35-2.37e-3, against
  1.65e-3 for rounding the FP64 result to BF16. The BF16 gradient errors
  exceed their BF16 rounding error by at most 0.14% for `x`, 0.6% for
  `weight` and 2.7% for the conv state.
- vLLM 0.33's `causal_conv1d_fn` prefill, its `causal_conv1d_update` decode and
  its final conv state are bitwise equal to `causal_conv1d_sequence` on every
  layer.
- The forward kernel uses 32-channel tiles with 8 warps; tile shape does not
  change any bit. Kernel time at 4096 tokens: 0.149 ms at 8192 channels and
  0.036 ms at 2048. Each call also pays about 0.18 ms for validating
  `indices` on the device, so vLLM's call is faster end to end at 8192 channels
  (0.14-0.18 ms against 0.34 ms).

[v71659]: https://github.com/vllm-project/vllm/pull/71659

## Qwen4-35B-A3B recurrent decode (RFC #923 QW4-17)

`gated_delta_rule_decode_(mixed_qkv, a, b, A_log, dt_bias, state, indices, *,
contract, out=None, check_indices=False)` takes one token per sequence (`[B,
...]`) and updates the `[blocks, HV, V, K]` bank in place at the named slots.
Unlike `gated_delta_rule_recurrent`, it does not copy the bank. It does no
host sync, so it can be captured in a CUDA graph; run it once at that `B`
outside the capture first, which fills the per-device offset cache. It allocates
nothing after that if `out` is given, `A_log`/`dt_bias` are FP32 and the inputs
are dense and 16-byte aligned. `mixed_qkv` in another layout is copied, as in the
recurrence; such a `state` raises, because it is updated in place. BF16
`A_log`/`dt_bias` are widened on every call, so an in-place weight update is seen
on the next call or replay. Slot range and distinctness are the caller's
precondition, as in vLLM's decode; `check_indices=True` checks them at the cost
of a device sync.

Decode launches the canonical recurrence kernel itself, with `cu_seqlens =
arange(B + 1)` and FP32 `A_log`/`dt_bias`, so prefill and decode run one
binary and the result is bitwise equal to the recurrence. Variants were
measured on B200 (Triton 3.8) and rejected:

- A one-token specialization of the same kernel kept the outputs but changed
  about 1% of the FP32 state bits.
- A 4-wide V tile, any multi-warp launch, and for BF16 state also 16- and
  128-wide tiles, changed state or output bits.
- An explicit FMA in the state update did not make the 4-wide tile agree.

Both the state update and the K reductions depend on how the compiler
schedules the whole kernel, so tile shape, warps and specialization stay
pinned.

### Training-parity profile

`GDNContract(..., profile="train_fp32_v1")` makes the recurrence and the decode
bitwise equal to the forward of the QW4-18 training operator
(`qwen4_gdn_training`). It is opt-in: `vllm_decode_v1` stays the default, since
native vLLM uses it. Same kernel and tile shape, with four differences:

| | `vllm_decode_v1` | `train_fp32_v1` |
| --- | --- | --- |
| softplus | `log(1 + exp(x))` | `log1p(exp(x))` |
| sums over K | `tl.sum` | groups of 32, then the group sums |
| FP contraction | on | off |
| `scale` | runtime argument | compile-time constant |

All four are needed. A runtime `scale` moves the last bit of some FP32 outputs
with ptxas 13.0.88; a comparison after the BF16 cast can miss it. Compare both
sides with the same ptxas. The profile needs FP32 state. To match
`qwen4_gdn_conv_training` as a whole, also pass FP32 inputs, weight and history
to `causal_conv1d_sequence`.

Qwen4's config sets `mamba_ssm_dtype: float32`, and vLLM 0.33 takes the serving
state dtype from it; BF16 state is the `--mamba-ssm-cache-dtype bfloat16`
override. Both are supported, and they are a named profile difference: BF16
state rounds after every token.

`tools/validation/models/qwen4/qwen4_gdn_recurrent_decode_check.py` feeds real
inputs: seeded hidden states through the layer's real projections and conv,
with the real `A_log` and `dt_bias`. For FP32 and BF16 state it gates:

- prefill of four prompts, then 64 in-place decode steps, bitwise equal to one
  recurrent call (outputs and state);
- a sequence decoded alone equals the same sequence in a batch of 64;
- per-rank decode at TP 2/4/8 equals the slice of the full decode;
- CUDA-graph replay equals eager;
- FP32-state decode error within 4x the BF16 rounding of an FP64 recurrence.

It reports BF16-state error, vLLM 0.33's packed decode over the same steps and
timing.

Results on B200 (torch 2.14, Triton 3.8, vLLM 0.33), GDN layers 0, 1, 2, 4,
5, 6, 8, 9 and 10:

- Every gate passes on every layer.
- With FP32 state, decode output error against FP64 equals the BF16 rounding
  of the FP64 output (1.63-1.66e-3); final state error is 1.1-1.9e-6.
- With BF16 state, output error is 1.4-2.0e-2 and state error 1.5-1.9e-2,
  about 10x FP32 state. Only 29-53% of its outputs are bit-equal to the
  FP32-state outputs.
- vLLM 0.33's `fused_recurrent_gated_delta_rule_packed_decode`, run from the
  same prefill state, never matches the RL-Kernel state bit for bit. The
  difference is about 1e-7 relative for FP32 state and 1e-4 for BF16 state.
  Its outputs first differ at decode step 2 to 8. On Blackwell vLLM 0.33
  narrows the V tile to 4 or 8 for K = V = 128; its FP32 state equals
  RL-Kernel's kernel run with a 4-wide tile. A strict rollout must therefore
  bind `gated_delta_rule_decode_` rather than vLLM's decode.

Time for one decode step on a 513-slot bank, in ms:

| State | B | `gated_delta_rule_decode_` | `gated_delta_rule_recurrent` | vLLM packed decode |
| --- | --- | --- | --- | --- |
| FP32 | 1 | 0.042 | 0.472 | 0.032 |
| FP32 | 32 | 0.057 | 0.502 | 0.044 |
| FP32 | 256 | 0.243 | 0.688 | 0.207 |
| BF16 | 1 | 0.042 | 0.303 | 0.033 |
| BF16 | 32 | 0.053 | 0.316 | 0.042 |
| BF16 | 256 | 0.151 | 0.431 | 0.169 |

The functional recurrence is dominated by copying the bank. At small `B` both
decodes are launch-bound; the in-place op spends its extra ~0.01 ms on
host-side validation.

## Validation

```bash
OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest tests/ops/linear_attn tests/reference/linear_attn -q -rs
python benchmarks/operators/linear_attn/gdn_prior_art.py --out gdn_prior_art.json
python tools/validation/models/qwen4/qwen4_gdn_projection_conv_check.py \
    --weights <dir with config.json, index and the layer's shards> --layer 0 --out qwen4_gdn.json
python tools/validation/models/qwen4/qwen4_gdn_recurrent_decode_check.py \
    --weights <dir with config.json, index and the layer's shards> --layer 0 --out qwen4_gdn_decode.json
```

CUDA tests skip without a GPU. The vLLM agreement test skips without vLLM
0.30.0; the survey reports missing packages per row.
