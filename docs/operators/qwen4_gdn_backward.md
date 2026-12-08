# QW4-18: GDN backward starting point

This branch starts QW4-18 independently from QW4-11 PR #1014. Base:
`test-qwen4-35b-a3b` at `93384d0f5fc55a132607fee13b07d5c880edfb65`.
The current milestone includes explicit CPU derivatives and an experimental
CUDA autograd operator with checkpointed replay, validated on an A40. The BF16
gradient policy and integration with the upstream forward remain proposals.

## Dependency audit

- [#919](https://github.com/RL-Align/RL-Kernel/pull/919), inspected at
  `c7094a66187455b1e4bae61d20cdd701f31120d8`, is still open. It supplies shared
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

## Next implementation milestones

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

Still outside these wrappers: convolution backward (reuse #919), projection
backward, gated output RMSNorm, and full-model integration.

## Experimental CUDA implementation and BF16 policy

`rl_engine.ops.linear_attn.qwen4_gdn_backward.qwen4_gdn` is an opt-in custom
autograd operator, with no dispatch registration. It requires
`gradient_policy="experimental_fp32_vjp_ste_v1"`. This is a proposed policy,
not a maintainer-approved extension of the existing forward contract:

- BF16 activations and state widen to FP32 for arithmetic.
- Output reads the updated FP32 state before storage rounding; output is cast
  to the activation dtype. Stored state rounds to its dtype after every token.
- Backward uses identity derivatives through casts (straight-through estimator).
  Recurrent cotangents and reduction partials remain FP32. Each returned gradient
  casts once to its input dtype, including state gradients.
- FP32 A_log and dt_bias gradients accumulate in ascending packed-token order.

This policy differs from native BF16 autograd, which may round intermediate
gradients. Tests use an independent FP32 autograd graph with explicit forward
rounding and identity VJPs. They do not use native BF16 backward as the oracle.

The Triton backend prepares gates and normalized Q/K, saves boundary states,
replays prefixes in reverse, and reduces head/tile contributions without atomics.
Its first implementation uses O(T*C) replay work and O(ceil(T/C)*HV*V*K)
checkpoint storage, plus token-sized preparation and gradient buffers. Many short
packed sequences increase the snapshot count. No performance claim is made.

Launches use one warp, three stages, V tiles of at most 32, and disable FP fusion.
This differs from #919's default fusion and does not establish bitwise parity
with that forward. The wrapper supports FP32/BF16, K,V <=128, C in [1,64], unique
state slots, and first derivatives only. Validation synchronizes; CUDA graph
capture is rejected. Large workloads still require memory/performance profiling.

CPU tests cover the policy oracle and checkpoint planning. CUDA tests cover
activation/state dtype combinations, padded dimensions, Qwen4 geometry, packed
empty/unused slots, input preservation, and exact equality across C=1/2/3/32.
Numerical comparisons use initial tolerance envelopes, not upstream bitwise
acceptance criteria.

On 2026-12-08, the prototype compiled and passed 23 targeted tests on an NVIDIA
A40 (PyTorch 2.8.0+cu128, Triton 3.4.0, CUDA 12.8, driver 595.112.07).
The same 23 tests passed under Compute Sanitizer memcheck with zero errors.
The complete `tests/reference/linear_attn` suite passed all 242 tests on this host.
Replay fixtures contain a 33-token sequence crossing the C=32 boundary, plus
empty/unused slots. Additional tests cover completely empty requests, separate
output/state losses, unnormalized Q/K, and repeated backward on a retained graph.
This establishes fixture-level numerical and memory-access evidence on this
configuration; comparative performance, other architectures, upstream bitwise alignment, and
full-model integration remain unverified.

## Initial A40 benchmark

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
