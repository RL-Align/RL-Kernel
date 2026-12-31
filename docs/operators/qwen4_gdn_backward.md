# QW4-18 GDN backward and state gradients

## CUDA review follow-up based on f66d300

The forward contract is still open. The forward arithmetic is unchanged.
The following diagnostics test two rollout candidates separately. They cannot
establish end-to-end log probability parity.

| Stage | QW4-18 | #1022 / #1023 |
| --- | --- | --- |
| Convolution | Widen input, history and weights before SiLU, return FP32 intermediate | Product dtype follows promoted history and weight types. BF16 history and weights round products to BF16. Output follows input dtype. |
| Gates | log1p(exp(x)) through the cutoff | log(1 + exp(x)) at the same cutoff |
| Q/K and scan | Grouped R32 reductions, FP fusion disabled | Single tile tl.sum with default compiler fusion settings |
| State | FP32 bank and replay snapshots | Decode supports FP32 and BF16. Compare FP32 banks first. |
| Rollout adapter #1121 | Calls this training forward at C=64 | Separate from native #1023 decode. It gathers live slots and casts history on cache writeback. |

For example, x = -18 and A_log = 18 give CPU FP32 decay about 0.36787945
with log1p and 1.0 with log(1 + exp). This stress case isolates cancellation.
It is not evidence of the typical GPU error. The GPU probe sets Q/K/V to zero
and the initial bank to ones so the first update exposes the decay directly.

### Production replay qualification

| Input to recurrent kernel | Geometry | Hardware and software | Backward |
| --- | --- | --- | --- |
| BF16 or FP32 (including the composed path) | 16 Q/K heads, 32 value heads, K=V=128 | SM90, Triton 3.4.0 | Four ordered warps, midpoint reuse for intervals >= 4 |
| BF16 or FP32 | Any other supported geometry or hardware/software combination | Outside the row above | One warp |

The original ascending-slot fold changed shared A_log and dt_bias gradients
when equivalent requests acquired new physical slots. Sorting by packed
position instead would make the result depend on request order. The revised
backward sorts the finite FP32 partials in each head by value, adds opposite
ends in pairs, reduces the pairs and adds any odd middle term once. This
changes rounding. It adds sorting work and temporary storage proportional
to token count times value heads. The intended guarantee is for the same
multiset of partials on the same stack, within a single backward call.
The probe remaps banks and cotangents together and compares in logical order.

### Reproduction

Use the six shared linear_attn files under rl_engine from #1023 at
`ad404b17bf6ad560facd2f821073c828cf3c8d7b` in an isolated checkout.
The convolution and gate kernels match #1022 at
`d267b4db8c0c2f784cef87d326863932ade2710f` byte for byte.
The cache model follows #1121 at `382df4eba198669c344bbe8b64a6bb180baf0a8b`.

```bash
python -m scripts.compare_qwen4_gdn_rollout
python -m scripts.compare_qwen4_gdn_replay --fp32-trial
python -m scripts.benchmark_qwen4_gdn_backward --fla
python -m scripts.benchmark_qwen4_gdn_backward --chain --fla
```

The rollout diagnostic exits nonzero for any byte mismatch. Inspect the
native prefill/decode control first, then the fixed-input recurrence, actual
composition and cache model. The FP32 schedule trial widens the same seeded
core tensors on the qualified SM90 stack. It measures isolated backward only.
The FLA chain includes the same FP32 convolution, active slots and three
cotangents. It converts Q/K/V to BF16 and transposes the recurrent bank for
FLA. This is a performance comparison with different arithmetic. Check that
each shape has a timed FLA row. A missing or failed optional baseline is not
a valid speedup measurement.

This branch starts QW4-18 independently from QW4-11 PR #1014. Base:
`test-qwen4-35b-a3b` at `93384d0f5fc55a132607fee13b07d5c880edfb65`.
The opt-in recurrent core has A40 and H100 measurements below. The composed
convolution path passed H100 tests with both pinned providers. The training precision policy
and integration with the upstream forward remain proposals.

### H100 NVL review results

Driver 595.112.07, PyTorch 2.8.0+cu129, Triton 3.4.0, FLA and fla-core
0.6.1, transformers 5.4.0. The suite passed 312 tests with two opt-in
cases skipped. Both passed separately. All 24 schedule comparisons for each
of BF16 and FP32 matched the one-warp gradients byte for byte. Three slot
remapping fixtures matched across all 11 returned outputs and gradients.

Median synchronized forward plus backward wall time in ms, three warmups
and ten samples. Packed lengths are 128 + 384 + 512 + 1024.

| Path | Tokens | Eager | FLA | C=8 | C=32 |
| --- | --- | ---: | ---: | ---: | ---: |
| Core | 128 | 43.420 | 4.439 | 2.577 | 2.585 |
| Core | 512 | 158.238 | 2.439 | 7.086 | 8.078 |
| Core | 2048 | 646.698 | 3.107 | 27.309 | 31.473 |
| Core | 4096 | 1366.283 | 3.498 | 54.282 | 62.553 |
| Core | Packed | 651.916 | 3.600 | 22.225 | 25.791 |
| Chain | 128 | 45.479 | 2.451 | 2.985 | 2.934 |
| Chain | 512 | 161.927 | 3.217 | 8.077 | 9.457 |
| Chain | 2048 | 665.920 | 4.320 | 29.749 | 35.500 |
| Chain | 4096 | 1362.399 | 6.236 | 58.718 | 70.228 |
| Chain | Packed | 667.679 | 3.910 | 24.403 | 28.756 |

At 2048 tokens the chain peaked at 1198 MiB for C=8 and 814 MiB for C=32.
FLA used 494.48 MiB and eager used 8760.73 MiB. FLA remains faster for
every chain workload measured here.

**Strict parity remains open.** Native #1023 prefill and decode agreed.
For one token the training path differed from native rollout in 2102 token
bytes and 1032196 state bytes. Feeding the same BF16 convolution result
still left 2 token bytes and 102177 state bytes different. The GPU decay
stress case above yielded 0.36787942 in training and 1.0 in native rollout.
The shared forward arithmetic needs agreement before claiming parity.

## Composed training path

`qwen4_gdn_conv_training` accepts local pre-convolution q|k|v, width-four
depthwise weights, a three-token history, gates a and b, FP32 A_log and
dt_bias, recurrent state, unique slot IDs and CPU packed boundaries.
Split fused b|a in that order before passing a and b by name. Slot zero is
valid. The output tuple contains token rows, convolution history and recurrent
state. Pass both FP32 banks unchanged to the next call to preserve gradients.

The wrapper widens activations, weights and history before SiLU convolution.
It keeps the intermediate and recurrence in FP32 and casts only the token
result back to the activation dtype. Autograd returns leaf gradients in each
source dtype. A native BF16 convolution intermediate produced gate-gradient
violations in an exploratory same-source FP32 comparison. The FP32 bridge
changes rounding and increases traffic. It now takes the ordered schedule on the qualified stack above.

The CPU tests use a one-token reference and an independent windowed FIR
plus autograd oracle. They compare three outputs and eight gradients across
whole and split calls. Only the forward outputs and banks must match byte
for byte across splits. Parameter gradients may regroup across calls.
Separate CPU Triton interpreter checks of the pinned convolution functions
passed 12 cases (two providers, three fixtures and two activation dtypes)
with a CPU recurrence. These checks bypassed the CUDA-only public wrappers.

With either provider installed in the same source tree, run from the root

```bash
python -m scripts.validate_qwen4_gdn_backward_cuda --chain --memcheck --benchmark
```

The chain benchmark uses seed 418 for convolution data and 18 for the core.
It measures eager PyTorch and checkpoint intervals 8 and 32 with all three
cotangents. Run separately without `--chain` for core timings and optional FLA.

## Historical composed CUDA results before the FP32 schedule change

H100 NVL, driver 595.112.13, PyTorch 2.8.0+cu129 and Triton 3.4.0.
The tested working tree based on ecc647b used wrapper SHA256
`665a1142a1054430e79e16a4994b3cc6b1a4b2a68f6b140cbb60d2995092f1c0`.
Both pinned overlays passed 15 layout tests, 75 targeted tests and 38
memcheck selections with zero reported errors. The full linear-attention
suite passed 294 tests with #1022. These counts overlap.

Each provider passed 132 comparisons (six fixtures, two call patterns,
three outputs and eight gradients) with zero violations under the provisional
WS1 attention mapping. Whole and split outputs matched bytewise. The long
benchmarks measure performance and do not extend that accuracy guarantee.

Median synchronized training wall time in ms after three warmups and ten
samples, BF16 source rows and FP32 banks. Peak allocated memory is in MiB.

| Provider | Tokens | Eager | C=8 | C=32 | C=8 speedup vs eager | Peak eager / C=8 / C=32 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| #1022 | 128 | 51.34 | 12.83 | 20.30 | 4.00x | 614 / 143 / 119 |
| #1022 | 512 | 194.27 | 45.56 | 80.51 | 4.26x | 2243 / 354 / 258 |
| #1022 | 2048 | 776.99 | 194.41 | 311.95 | 4.00x | 8761 / 1197 / 813 |
| #1022 | 4096 | 1659.06 | 374.58 | 603.34 | 4.43x | 17451 / 2322 / 1554 |
| #1022 | 128+384+512+1024 | 790.05 | 146.74 | 209.31 | 5.38x | 8780 / 1222 / 838 |
| #919 | 2048 | 727.74 | 191.04 | 315.03 | 3.81x | 8761 / 1197 / 813 |
| #919 | 4096 | 1521.21 | 333.76 | 635.44 | 4.56x | 17451 / 2322 / 1554 |

At 2048 tokens with #1022 and C=8, median forward and backward events
were 6.69 and 187.63 ms. The standalone BF16 recurrent core took 27.42 ms
wall time. The combined measurement changes both precision and replay schedule
and includes convolution, so the gap cannot be attributed to convolution alone.

## Launch limits and synchronization

The recurrent kernels use int64 token, slot and checkpoint offsets. The
wrapper bounds grid.x by 2^31−1 tokens, grid.y by 65535 sequence/head
pairs, and both feature dimensions by 128. The pinned convolution providers
index width-four weight partials with signed int32. Count 64-token tiles
separately per request and reject oversized partial buffers before launch.
Revisit these limits if the shared provider changes its indexing or tile size.

Each reverse program owns one slot, value head and row tile. Unique slots
prevent cross-request writes. The midpoint store and block barrier execute
under a program-uniform condition before scratch reuse. Later kernels read
partials on the same CUDA stream. No inter-block barrier or floating-point
atomic is required. Racecheck targets shared memory and cannot establish
global-memory race freedom by itself.

The recurrent path disables FP fusion, uses fixed launch settings without
autotuning, and uses Triton sqrt, exp and sigmoid. Softplus uses libdevice
log1p through 20 and the identity above 20. Q/K normalization adds 1e-6
before sqrt. Reductions group the padded key dimension into 32-lane groups
before reducing group sums. Shared convolution arithmetic follows the pinned
provider. No bitwise guarantee extends across toolchains or GPU families.

Additional checks for the revised wrapper and the 2048-token FP32 oracle
require an overlay and sufficient host memory for the autograd graph.

```bash
python -m scripts.validate_qwen4_gdn_backward_cuda --chain --long --memcheck --racecheck --initcheck --synccheck
```

The H100 measurements above predate the launch guards, zero-Q/K and gate
boundary test, long oracle and additional sanitizer modes.

## Dependency audit

- [#919](https://github.com/RL-Align/RL-Kernel/pull/919), inspected at
  `715cb65e0853cc480216387828ed22dff94dbf97`, and
  [#1022](https://github.com/RL-Align/RL-Kernel/pull/1022) at
  `2b2def8757cd7ccdb57878e9113ffde3a3b0e62d` supply shared
  Triton causal-convolution forward/backward, gates/QK normalization, and
  **forward-only** recurrent GDN. Do not duplicate its convolution backward.
- QW4-14/17: fusheng-ji owns projection/conv and recurrent decode.
- QW4-15: hongleng owns gates/normalization. Coordinate derivative ownership.
- QW4-16: walker-ai owns chunked forward. Saved intermediates, checkpointing,
  and the backward interface must agree with this path.
- QW4-19 is separate runtime state-lifecycle work. QW4-18 needs derivatives with
  respect to initial/final states, not ownership of cache-slot allocation.

## Existing contract and first tests

Reuse `GDNContract` and the `gated_delta_rule_sequence` packing convention.
The experimental autograd entry point is separate and is not registered for dispatch.
The packed input is q|k|v. State is `[slots, value_heads, value_dim, key_dim]`,
with unique nonnegative slot indices; slot zero is valid in this public contract.
The lower-level decode reference uses a null slot internally; the sequence wrapper
adapts it. Qwen4 geometry is 16 QK heads, 32 value heads, K=V=128.

After Q/K normalization and query scaling, each token applies:

```text
decay = exp(-exp(A_log) * softplus(a + dt_bias))
beta = sigmoid(b)
decayed = previous_state * decay
delta = beta * (v - decayed @ k)
updated = decayed + outer(delta, k)
output = updated @ q
stored_state = cast(updated, state_dtype)
```

The output uses updated FP32 state before its storage cast. FP32 and BF16
state profiles must remain separate. The backward must accept cotangents for
both token outputs and the final state. Empty/unused slots pass final-state
cotangents through unchanged. Grouped Q/K heads need deterministic accumulation
of contributions from their associated value heads.

The initial tests cover a hand-derived scalar VJP, connected chunked backward
under FP32/BF16 state, packed-request gradient isolation, and empty/unused slots.
PyTorch autograd through the existing reference is an initial oracle, not an
approved production gradient profile. BF16 intermediate-gradient rounding and
FP32 accumulation policy must be explicitly agreed before kernel implementation.
Do not reuse QW4-11's proposed VJP policy without checking this different contract.

```bash
python -m pytest tests/reference/linear_attn/test_qwen4_gdn_backward_baseline.py -q
```

## Original implementation plan (historical)

1. Agree with the forward owners on saved state/checkpoint interfaces, output and
   final-state cotangents, and gradient dtype/cast policy. No GitHub message has
   been posted by this audit.
2. Qualify the explicit gate/norm VJPs and checkpoint policy with the forward owners,
   then select a GPU layout. The existing production forward reference widens to
   FP32 internally; independent FP64 oracles avoid that conversion for finite
   differences. CPU reference success does not settle the production VJP profile.
3. Implement reverse-time device kernels; reuse #919 convolution backward and
   coordinate gate/QK VJPs with QW4-15. Pin Q/K head and parameter reduction orders.
4. Validate on a rented NVIDIA GPU: recurrence and state gradients first, then
   full Qwen4 shapes, packing/chunk invariance, memory/recompute tradeoffs, and
   integration into QW4-16. No pod is needed for the CPU baseline.

QW4-11 remains open for review and integration independently. Starting QW4-18
does not imply that PR #1014 or either umbrella work item is complete.

## Explicit reverse recurrence milestone

`rl_engine/reference/linear_attn/gdn_backward.py` implements the recurrent core
VJP directly, with no autograd calls. Its inputs are normalized/scaled Q/K,
values, evaluated decay and beta, and the initial state bank. It supports only
CPU FP32/FP64 diagnostics; BF16 is rejected until the cast/gradient policy is
agreed. This adds no backend registration and changes no existing public API.

For a single token, let `P` be the previous state, `D = decay * P`,
`r = v - D @ k`, `u = beta * r`, and `S = D + outer(u,k)`.
Let `dy` be the output cotangent and `carry` the cotangent arriving from the
next token/final state. The reverse equations are:

```text
dq       = transpose(S) @ dy
dS       = carry + outer(dy, q)
du       = dS @ k
dk       = transpose(dS) @ u
dbeta    = dot(du, r)
dr       = beta * du
dv       = dr
dD       = dS - outer(dr, k)
dk      -= transpose(D) @ dr
ddecay   = sum(dD * P)
carry    = decay * dD
```

Process tokens in reverse order within each request. Merge contributions to
shared Q/K heads in ascending value-head order. Empty or untouched state slots
pass their final-state cotangents through without modification. All inputs are
read-only; the returned tensors do not retain an autograd graph.

Validation uses a separate FP64-preserving `einsum` forward and PyTorch autograd,
directional central finite differences for all six core inputs, a hand-derived
scalar case, FP32/FP64 runs, grouped Q/K heads, output-only/state-only/joint
cotangents, chunked backward, packed isolation, and invalid metadata checks.
An additional FP32 test composes the core VJP with the existing gate/norm
expressions and compares all raw-input gradients with `GDNContract`'s current
sequence reference, both with and without Q/K normalization. Autograd bridges
the gate/norm expressions in that test only. Manual versions are now tested
separately through the raw-input wrappers described below.

```bash
python -m pytest tests/reference/linear_attn/test_gdn_explicit_backward.py tests/reference/linear_attn/test_qwen4_gdn_backward_baseline.py -q
```

The full-history core mode saves O(T*HV*V*K) intermediates for clarity and is
unsuitable for full-size long-sequence training. The optional checkpoint mode
below reduces its state storage. No GPU timing, BF16 backward equivalence,
or CUDA numerical parity is claimed.
Within-axis reductions still use eager PyTorch sums; a production GPU kernel
needs an explicit reduction/FMA policy and separate qualification.

## Raw-input VJP and checkpoint recomputation

`gdn_raw_forward` and `gdn_raw_backward` accept packed q|k|v, `a`, `b`,
`A_log`, `dt_bias`, the initial state, slots/boundaries, and `GDNContract`.
They are diagnostic CPU wrappers; unlike the production contract validator they
also accept uniform FP64 inputs for mathematical tests. They reject BF16 rather
than silently omitting its state-storage rounding.

The backward returns gradients for all six differentiable inputs without using
autograd. For `x=a+dt_bias`, `p=softplus(x)`, `e=exp(A_log)`, `d=exp(-e*p)`:

```text
dz       = ddecay * d
da       = -dz * e * softplus_derivative(x)
dA_log   = sum_tokens(-dz * e * p)
ddt_bias = sum_tokens(da)
db       = dbeta * beta * (1-beta)
```

Softplus uses `log1p(exp(x))` for x <= 20 and the identity for x > 20.
Its derivative follows the same branch; unsafe unused exponential branches are
masked out. For normalized `y=x/sqrt(sum(x*x)+eps)`, with `r=sqrt(sum(x*x)+eps)`:

```text
dx = dy/r - x * sum(dy*x)/r^3
```

The query's scale multiplies its cotangent before this normalization VJP. The
normalization uses epsilon 1e-6 and a plain sum, not RMS normalization.
Parameter contributions are accumulated in ascending packed-token order. This
does not promise invariance when sample order or microbatch decomposition changes;
canonical parameter-gradient collection remains separate integration work.

Pass `checkpoint_interval=C` to retain one boundary state per C tokens, then
recompute a segment just before reversing it. The raw backward defaults to C=32;
the core's default `None` retains the full-history diagnostic baseline. Forward
does not retain a tape. With state size S=HV*V*K, per-request recurrent storage
is O((T/C + C)*S), plus input/gradient arrays, rather than O(T*S). Recomputation
uses the identical token arithmetic and preserves reverse-token ordering.

For Qwen4, one FP32 state is 32*128*128*4 bytes = 2 MiB. At T=4096,
retaining 128 boundary states with C=32 costs about 256 MiB, plus the segment's
intermediate tensors (roughly another 192 MiB for three state-sized tensors per
token). This is an algorithmic estimate, not a measured allocator peak or a
GPU memory guarantee. A production tiled/recompute strategy still needs profiling.

The added raw-VJP tests cover independent FP64 autograd and directional finite
differences for every input, FP32 comparison to the existing sequence contract,
Qwen4's 16/32-head and K=V=128 geometry on two tokens, zero/near-zero Q/K,
softplus values below/at/above 20, extreme gates, empty requests, and invalid
checkpoint intervals. C=1/2/3/7/16/32 give identical gradient bits to full-history
mode for the checked FP32/FP64 fixtures. This is CPU fixture evidence only.

```bash
python -m pytest tests/reference/linear_attn -q
```

The composed path reuses shared convolution backward. Projection backward,
gated output RMSNorm and full-model integration remain outside these wrappers.

## Experimental CUDA implementation and BF16 policy

For training, use `qwen4_gdn_training` from the same module with the same
arguments and explicit gradient policy. A BF16 seed is widened before the
first update. The returned bank and replay checkpoints are FP32. Pass the
returned bank straight into the next chunk without casting or detaching it.
The seed gradient returns in its original dtype. An FP32 seed needs no
conversion. FP32 bank and checkpoint storage costs twice as many bytes as BF16.
This path cannot recover precision lost before receiving the seed.
`qwen4_gdn` requires an FP32 bank and rejects BF16 storage before dispatch.
This restriction is specific to the experimental training operator. The
shared sequence/decode contract still allows per-token BF16 storage.
Maintainer agreement on this narrower training scope is pending.

The latest implementation uses explicit groups of 32 for key-axis contractions
and CUDA libdevice log1p for softplus. At x=-18, FP32 addition in log(1+exp(x))
can erase the entire gate contribution, especially when A_log is large.
The new regression case uses A_log=18. The H100 NVL measurements below
include these arithmetic changes and predate the FP32-only API restriction.

The CPU contract passed the four BF16-seed training fixtures (small and Qwen4
geometry, FP32 and BF16 activations) with unchanged thresholds. Splitting at
token 17 preserved output, state and non-parameter gradient bytes. Shared
parameter gradients across calls are checked for accuracy only. To isolate
the new cases on an NVIDIA host:

```bash
python -m pytest -q -s tests/reference/linear_attn/test_qwen4_gdn_cuda.py -k 'training_seed or small_softplus'
```

`rl_engine.ops.linear_attn.qwen4_gdn_backward.qwen4_gdn` is an opt-in custom
autograd operator, with no dispatch registration. It requires
`gradient_policy="experimental_fp32_vjp_ste_v1"`. This is a proposed policy,
not a maintainer-approved extension of the existing forward contract:

- FP32 and BF16 activations are supported. Arithmetic and recurrent storage
  use FP32. Only the training helper accepts a BF16 initial seed.
- Output reads the updated FP32 state and is cast to the activation dtype.
- Backward uses identity derivatives through casts (straight-through estimator).
  Recurrent cotangents and reduction partials remain FP32. Each returned gradient
  casts once to its input dtype, including state gradients.
- CUDA reduces A_log and dt_bias partials using the value ordering described
  above. Regrouping contributions across separate backward calls remains
  outside the guarantee.

This policy differs from native BF16 autograd, which may round intermediate
gradients. Tests use an independent FP32 autograd graph with explicit forward
rounding and identity VJPs. They do not use native BF16 backward as the oracle.

The Triton backend prepares gates and normalized Q/K, saves boundary states,
replays prefixes in reverse, and reduces head/tile contributions without atomics.
Its first implementation uses O(T*C) replay work and O(ceil(T/C)*HV*V*K)
checkpoint storage, plus token-sized preparation and gradient buffers. Many short
packed sequences increase the snapshot count. No performance claim is made.

Launches use three stages, V tiles of at most 32, and disable FP fusion.
The optimized reverse kernel uses four warps. Other launches use one.
This differs from #919's default fusion and does not establish bitwise parity
with that forward. The wrapper supports FP32/BF16, K,V <=128, C in [1,64], unique
state slots, and first derivatives only. Validation synchronizes; CUDA graph
capture is rejected. Large workloads still require memory/performance profiling.

CPU tests cover the policy oracle and checkpoint planning. CUDA tests cover
activation/state dtype combinations, padded dimensions, Qwen4 geometry, packed
empty/unused slots, input preservation, and exact equality across C=1/2/3/32.
Numerical comparisons use initial tolerance envelopes, not upstream bitwise
acceptance criteria.

### Current qualification checks

The provisional WS1 operator class is attention. Each tensor uses its own
returned dtype and the forward or gradient row from the shared resolver.
The CPU FP32 reference starts from the same quantized values and cotangents,
widens before creating autograd leaves, disables CPU autocast and retains FP32
state, outputs and gradients. There is no CUDA TF32 path in this reference.
A separate policy oracle models state rounding and straight-through gradients.
The CUDA test checks both references. Metrics include violation counts, maximum
absolute error and relative error with the denominator floored at FP32 tiny.

Run the CPU diagnostic with
`python -m pytest -q -s tests/reference/linear_attn/test_qwen4_gdn_cuda.py -k cpu_policy_drift`.
For the 35-token fixture (seed 1818, cotangent seed 19), FP32 state had no
violations across both geometries and activation dtypes. At 16/32 heads,
K=V=128, BF16 activations and BF16 state, the CPU policy exceeded the FP32
gradient thresholds for 30/32 A_log entries (max absolute error 0.012771)
and 30/32 dt_bias entries (0.010172). These are CPU policy diagnostics.
BF16 storage drift remains a CPU diagnostic. The four unsupported CUDA
configurations have explicit rejection tests for both geometries and both
activation dtypes. Their original failures are recorded below.

#### Isolating BF16 state rounding

Run `python -m pytest -q -s tests/reference/linear_attn/test_qwen4_gdn_cuda.py -k rounding_ablation`.
This CPU diagnostic holds the BF16 inputs, upstream gradients, output casts,
and FP32 backward arithmetic fixed. Its control keeps recurrent updates in
FP32 until the final state write. Both returned tensors and all six gradients
in the control matched the widened reference byte for byte after casting to
their respective API dtypes. With per-token BF16 state storage, the first
output of each request still matched before output casting. The second token
of the first request differed by up to 2.4963e-5.

For the same 35-token Qwen4 fixture, splitting the upstream gradients gave
the following CPU differences against the control. Counts use the provisional
attention FP32 gradient row (atol and rtol both 1e-4).

| Nonzero upstream gradient | A_log violations | Max absolute error | dt_bias violations | Max absolute error |
| --- | ---: | ---: | ---: | ---: |
| Output only | 12/32 | 0.000282 | 5/32 | 0.000206 |
| Final state only | 30/32 | 0.012823 | 30/32 | 0.010139 |
| Both | 30/32 | 0.012771 | 30/32 | 0.010172 |

The next step reads a rounded previous state, changing the values used in
the decay derivative even with an FP32 backward carry. In this fixture the
final-state loss dominates, but output-only gradients also exceed thresholds.
The control changes recurrence semantics and is diagnostic only. Use FP32
state for training. Per-token BF16 storage remains unsupported. This
experiment cannot exclude additional CUDA-specific errors.

Raw-byte checks cover signed zero, repeated backward, checkpoint intervals,
reordered requests, individual versus packed requests, empty slots and strided
inputs with poisoned padding. Only equivalent batches compare shared gradients.
The H100 run below covers the revised reduction with fixed slot identities.

### Historical A40 evidence (before the reduction change)

On 2026-12-08, the prototype at `ecc647b` compiled and passed 23 targeted tests on an NVIDIA
A40 (PyTorch 2.8.0+cu128, Triton 3.4.0, CUDA 12.8, driver 595.112.07).
The same 23 tests passed under Compute Sanitizer memcheck with zero errors.
The complete `tests/reference/linear_attn` suite passed all 242 tests on this host.
Replay fixtures contain a 33-token sequence crossing the C=32 boundary, plus
empty/unused slots. Additional tests cover completely empty requests, separate
output/state losses, unnormalized Q/K, and repeated backward on a retained graph.
This establishes fixture-level numerical and memory-access evidence on this
configuration; comparative performance, other architectures, upstream bitwise alignment, and
full-model integration remain unverified.

## Backward schedules

Run `python -m scripts.compare_qwen4_gdn_replay` on NVIDIA CUDA. The public
operator selects the ordered four-warp schedule for BF16 or FP32 activations and
16/32 heads with K=V=128 on SM90 and Triton 3.4.0. Midpoint caching is
enabled there for intervals >=4. Other configurations retain the one-warp
baseline. The comparison reuses the same
prepared inputs, checkpoints and cotangents across all four combinations of
the following backend-only switches:

- `ordered` keeps the 32-row logical V tile and uses four warps at K=V=128.
  It spells out the serial row sums for Q/K and decay, and the 16/8/4/2/1
  butterfly for beta, based on the aligned one-warp Triton 3.4 SM90 lowering.
  The compiler still chooses physical layouts. Other versions and alignments
  need separate checks. The number of global gradient partials stays fixed.
- `midpoint` retains the halfway state during the first reverse iteration
  of each chunk. The next iterations can reload that FP32 state until they
  reach the first half. Each program owns a disjoint region of the initial
  state gradient buffer, which is allocated independently of the upstream
  gradient and overwritten with its final result. No extra global tensor is
  required. A complete C=8 chunk replays 16 instead of 28 prefix steps. C=32
  replays 256 instead of 496. Both schedules still have O(T*C) worst-case work.

The comparison reports backward-only event timings after three warmups, ten
samples, incremental peak allocation and mismatching bytes for each of six
gradients. It returns failure if any candidate differs. It covers packed
empty/short/partial chunks, odd intervals and long sequences. Before extending
dispatch, run on the target GPU and repeat under Compute Sanitizer.

### H100 NVL schedule comparison

PyTorch 2.8.0+cu129, Triton 3.4.0, driver 595.112.07, BF16 activations
and FP32 state. All six gradients had zero differing bytes across the four
schedules on all six fixtures. The public path passed 273 linear-attention
tests, including a direct comparison with the one-warp backend on a packed
batch with an empty request and permuted slots at C=7, 8 and 32.

Median backward-only CUDA event time in ms (same saved tensors). The last
column measures incremental PyTorch allocation, identical for all schedules.
It excludes the pre-existing inputs and saved tensors.

| Tokens | C | Baseline | Midpoint only | Ordered only | Both | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 54 packed | 8 | 1.900 | 1.910 | 0.677 | 0.666 | 25.67 |
| 28 packed | 7 | 1.544 | 1.493 | 0.437 | 0.429 | 10.23 |
| 2048 | 8 | 111.037 | 103.907 | 22.570 | 22.247 | 292.75 |
| 2048 | 32 | 150.741 | 126.940 | 31.074 | 26.668 | 292.75 |
| 128+384+512+1024 | 8 | 88.889 | 89.390 | 19.935 | 19.480 | 298.75 |
| 4096 | 8 | 203.841 | 208.641 | 45.052 | 44.373 | 583.50 |

At 2048 tokens, C=8 improved by 4.99x and C=32 by 5.65x. The ordered
schedule accounts for most of the improvement. Midpoint caching alone
regressed on some inputs. These results do not establish cross-device
bitwise parity or compare with FLA.

Compute Sanitizer memcheck reported zero errors across all four schedules.
In a separate public operator run (three warmups, ten synchronized samples),
the median forward plus backward wall times at C=8 were 27.435 ms for 2048
tokens and 54.387 ms for 4096. At C=32 these were 31.463 and 62.848 ms.
Both outputs and all six gradients matched byte for byte across these two
intervals on all five benchmark shapes. These measurements include the
wrapper and use a pre-existing FP32 bank.

## Comparative GPU run

From the checkout root, run the following with NVIDIA CUDA, Triton, pytest
and Compute Sanitizer on PATH. Choose a fresh output directory per run.

```bash
python scripts/validate_qwen4_gdn_backward_cuda.py --benchmark --memcheck --output qw418-run
```

Use `--quick` for a short benchmark (validation still runs in full). Append
`--fla` if a compatible flash-linear-attention package is installed. The
runner saves environment details, file hashes, per-stage logs and exit codes.
Stages continue after a failed check and the overall command returns failure
if any stage fails. Inspect the sanitizer error summary separately from pytest.

The eager PyTorch and Triton paths share seed 18, BF16 activations, FP32 gate
parameters, random upstream gradients for both outputs and FP32 recurrent
state. The eager path uses FP32 bmm with TF32 disabled.
The optional FLA chunked comparison uses FP32 state,
with normalized Q/K recast to BF16 and state transposes included in timing.
Its chunk arithmetic can differ. Max absolute differences against eager are
diagnostics, separate from the WS1 FP32 checks. No equivalence is assumed.

Cases cover 128, 512, 2048 and 4096 tokens and a packed 128+384+512+1024 batch.
Three warmups precede ten measured iterations. Report median synchronized wall
time, CUDA-event forward and backward intervals, throughput, peak and incremental
PyTorch allocation, and baseline/candidate wall-time ratios. Raw samples are
included. Timing covers the operator and autograd, including setup inside the
wrapper. It excludes input generation and the separate numerical comparison.
An out-of-memory row is a failed measurement and has no speedup. An optional
FLA failure marks the comparison unavailable without failing candidate rows.

### Historical H100 NVL training validation, 2026-12-13 (before schedule selection)

The revised backend (SHA-256
`b7ff4e663a7c0e15ef030ad613357ff63585d6202cc4f6fe52efc7ca0b2b5651`)
ran with PyTorch 2.8.0+cu129, CUDA 12.9, driver 595.112.07 and Triton 3.4.0.
Of 51 targeted cases, 47 passed. All four CUDA training-seed cases passed
the FP32 comparison, split-sequence checks and gradient checks. The small
softplus regression and packed transformation tests passed. Compute Sanitizer
reported zero memory errors (25 tests passed, four numerical failures, 22
deselected). These results describe the earlier two-storage implementation.

All eight original CUDA cases met the provisional thresholds against their
storage-policy oracle. The four with per-token BF16 state still exceeded
thresholds against the unrounded FP32 reference. At Qwen4 geometry with BF16
activations and per-token BF16 state, 30/32 entries each of A_log and dt_bias
gradients exceeded the FP32 thresholds (max errors 0.0127711 and 0.0101851).
Use the explicit training entry point for a BF16 seed with FP32 continuation.

The long-input training control used the same BF16 seed, inputs and upstream
gradients widened to FP32 in eager CUDA autograd with TF32 disabled. All eight
tensors passed the provisional thresholds for 2048, 4096 and packed
128+384+512+1024 tokens. C=8 and C=32 produced identical bytes on each
fixture. This check is separate from the timed runs.

Median forward plus backward wall time in ms with an initialized FP32 bank,
BF16 activations and FLA 0.6.1 on the H100 NVL:

| Tokens | Eager | FLA | C=8 | C=32 |
| --- | ---: | ---: | ---: | ---: |
| 128 | 48.17 | 2.84 | 8.41 | 12.75 |
| 512 | 168.52 | 1.95 | 31.65 | 47.37 |
| 2048 | 699.06 | 3.62 | 122.62 | 168.70 |
| 4096 | 1465.83 | 3.38 | 224.50 | 323.86 |
| 128+384+512+1024 | 692.83 | 3.36 | 91.97 | 117.94 |

FLA used different arithmetic and recommended a newer Triton for Hopper.
A separate 2048-token C=8 experiment reduced the V tile from 32 to 4.
Wall time fell from 123.76 to 9.20 ms, but peak allocation rose from 940 to
2746 MiB and five gradient tensors changed bytes. The production candidate
retains the original tile size.

### Historical H100 PCIe results, 2026-12-13 (before R32 and log1p changes)

Local revision based on ecc647b, with the updated parameter reduction.
Triton backend SHA-256
`a6195ad7f5ca152186193435fed9a5a31428e042d6a9fe7eda6bf19184159ecc`.
PyTorch 2.8.0+cu129, CUDA 12.9, driver 595.112.07, Triton 3.4.0,
FLA 0.6.1. FLA recommended a newer Triton for Hopper. These measurements
include wrapper and layout costs and apply only to this installed stack.

The targeted suite passed 38 of 42 cases. All four FP32-state accuracy cases
passed both references. All four BF16-state cases failed the FP32 comparison.
At Qwen4 dimensions, BF16 inputs/state exceeded the provisional FP32 row for
30/32 A_log and 30/32 dt_bias gradients. FP32 inputs with BF16 state also
exceeded the policy oracle threshold for one element each of a, A_log and
dt_bias gradients. Checkpoint-interval byte comparisons ran before the failing
accuracy assertions. The separate packed transformation tests passed.

Compute Sanitizer memcheck reported zero memory errors. Its process returned
failure because the same four accuracy checks failed (16 passed, 22 deselected).
For FP32 activations and BF16 state at Qwen4 geometry, 14 of 524288 state
elements differed from the CPU policy after the first token. With C=1,
substituting the CPU policy's boundary states into the unchanged CUDA backward
eliminated all three policy violations. Maximum absolute A_log gradient error
fell from 7.60e-4 to 1.91e-6. This isolates the effect of forward-state
differences on this fixture. It does not identify the first differing arithmetic
instruction or qualify BF16 storage against the FP32 reference.

Median forward plus backward wall time in ms, BF16 activations and FP32 state:

| Tokens | Eager | FLA | C=8 | C=32 |
| --- | ---: | ---: | ---: | ---: |
| 128 | 124.25 | 11.82 | 4.17 | 5.19 |
| 512 | 426.57 | 11.76 | 8.58 | 16.88 |
| 2048 | 1689.86 | 12.58 | 32.93 | 65.86 |
| 4096 | 2768.27 | 11.41 | 65.59 | 130.53 |
| 128+384+512+1024 | 1848.44 | 12.47 | 21.72 | 39.09 |

At 2048 tokens peak allocated memory was 8582 MiB eager, 398 MiB FLA,
1004 MiB C=8 and 620 MiB C=32. C=8 wins on the two shorter cases in this
setup, while FLA is faster on both long sequences and the packed case.
For the 2048-token final state, maximum absolute differences versus eager
were 2.88e-4 for FLA and 9.31e-9 for C=8. These timing fixtures are separate
from the short accuracy suite and do not establish long-sequence WS1 parity.

## Initial A40 benchmark (before the reduction change, ecc647b)

Run `PYTHONPATH=. python scripts/benchmark_qwen4_gdn_backward.py`. One sequence,
16/32 heads, K=V=128, BF16 activations/state, FP32 gate parameters; both output
and final-state cotangents are supplied. Three warmups exclude compilation;
the table reports means over ten iterations. CUDA-event intervals include
launch/validation gaps, and wall time includes synchronization. Peak memory is
PyTorch allocated memory, not reserved memory or total device usage. These are
prototype measurements, not a comparison against an optimized training baseline.

| Tokens | C | Forward ms | Backward ms | Total wall ms | Peak allocated MiB |
| --- | --- | --- | --- | --- | --- |
| 128 | 8 | 1.24 | 3.12 | 4.42 | 46.25 |
| 128 | 32 | 1.44 | 7.09 | 8.58 | 34.25 |
| 512 | 8 | 2.74 | 11.44 | 14.25 | 173.00 |
| 512 | 32 | 1.58 | 24.52 | 26.12 | 125.00 |
| 2048 | 8 | 4.85 | 40.11 | 44.99 | 680.00 |
| 2048 | 32 | 4.68 | 97.34 | 102.05 | 488.00 |

C=8 exchanges more checkpoint memory for less replay work. The default remains
C=32 pending broader workload measurements and agreement on the saved-state
interface. Short-run forward timing variation should not be interpreted as a
reliable ordering between intervals.

From the repository root on a CUDA host with this checkout and Triton installed:

```bash
python scripts/validate_qwen4_gdn_backward_cuda.py
compute-sanitizer --tool memcheck --target-processes all --error-exitcode 99 \
  python scripts/validate_qwen4_gdn_backward_cuda.py
```

The runner fails on CPU-only hosts rather than reporting skipped tests as GPU
qualification. Start with a single NVIDIA Ampere-or-newer GPU and small fixtures;
no model checkpoint is required for these tests.
