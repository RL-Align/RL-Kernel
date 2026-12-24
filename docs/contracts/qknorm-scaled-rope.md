# Muse Glimmer F2 QK Norm Scale and RoPE Contract

## Sources and precedence

- [RFC #501](https://github.com/RL-Align/RL-Kernel/issues/501): F2 scope, strict numerical
  requirements, platforms and acceptance criteria.
- [Foundation PR #558](https://github.com/RL-Align/RL-Kernel/pull/558), inspected at
  `e1f86ecf340eeb58cb934f08468fc561590f84b0`:
  `OFFICIAL_FINGERPRINT` and `OFFICIAL_FROZEN_SEMANTICS` in
  `rl_engine/models/muse_glimmer/workload.py`, mirrored in the manifest.
- [Pinned Transformers implementation](https://github.com/huggingface/transformers/blob/856157a2f3e9594954310df18fdccc31ffddebe9/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py):
  `MuseGlimmerRMSNorm`, `MuseGlimmerTextRotaryEmbedding`, `apply_rotary_pos_emb`
  and the attention forward method. Source file SHA-256:
  `e69eb21d6efd815a48499d4d0e4180afda2f443beb441a734d50efc2cf83f975`.
- [RoPE PR #228](https://github.com/RL-Align/RL-Kernel/pull/228): implementation reuse,
  not authority for Muse Glimmer precision or cast points.

## Scope

F2 consumes projected Q and K and returns normalized, scaled and optionally rotated Q/K.
It covers operator-trace kinds `qk_norm` and `rope_local`, including Q scaling.
Projection GEMMs, attention, cache writes/eviction and distributed gradient reductions
belong to other work items. F2 must provide forward and backward.

## Foundation frozen semantics

| Property | Requirement |
| --- | --- |
| Model dtype | BF16 |
| Full-model heads | 32 Q heads, 2 K heads; head dimension 128 |
| Norm | Weightless RMSNorm independently over each head, for both Q and K |
| Norm computation | FP32; epsilon `1e-5`; source expression `pow_neg_half` |
| Q scale | Multiply Q only by `3.87`, after the norm output cast |
| Order | Projection, Q/K norm, Q scale, local RoPE, cache write |
| Layer schedule | Three local layers then one global, repeated 13 times |
| RoPE | Local layers only; default type; theta `500000`; all 128 channels |
| Rotation layout | Rotate-half: channel `i` paired with `i + 64` |
| Tables | Compute cos/sin in FP32, cast to BF16 |
| Global layers | No positional encoding; norm and Q scaling remain active |
| Attention scale | Separate `head_dim**-0.5`; do not move Q scaling into attention |

## Source-derived forward cast boundaries

The following describes the pinned model's ordinary BF16 eager path, without a
replacement hub kernel or compiler fusion. `B` means BF16 round-to-nearest-even;
`F` means conversion to FP32. Individual FP32 operations also round.

For each head vector `x`:

```text
x32 = F(x)
m32 = mean(x32 ** 2) + FP32(1e-5)
r32 = pow(m32, -0.5)
n = B(x32 * r32)
q_scaled = B(F(n_q) * FP32(3.87))
k_normalized = n_k
```

The Python scalar multiplication is modeled using FP32 opmath followed by a BF16
output cast; do not pre-round the scalar `3.87` to BF16.

For a local layer, let `z` be the scaled Q or normalized K. Select BF16 cos/sin by
the token's absolute position and repeat the half-width table across both halves:

```text
rotate_half(z) = concatenate(-z[64:128], z[0:64])
a = B(F(z) * F(cos))
b = B(F(rotate_half(z)) * F(sin))
output = B(F(a) + F(b))
```

Preserve both product casts inside a fused kernel. FP32 products followed by only
one final BF16 cast do not reproduce this eager behavior. Global layers return
`q_scaled` and `k_normalized` directly.

## Interface

F2 accepts contiguous BF16 Q `[T,Hq,128]` and K `[T,Hk,128]` on the same GPU. Outputs preserve shape and dtype. Empty inputs return empty outputs. For local layers, absolute int64 positions `[T]` index a registered pair of BF16 tables `[P,64]`. Positions must be within the table and pinned context limit.

## Supported numerical range

For each 128-element Q or K head, callers must supply finite BF16 values
whose FP32 squares and every partial sum in the reduction below remain finite.
This precondition applies to both CUDA and Triton. Neither backend checks it
at runtime. Results outside this range are unspecified.

For example, a head filled with `2**60` has a representable sum of squares
of `2**127`. With `2**61`, the sum reaches `2**129` and overflows FP32
before division by 128, even though the mean square fits in FP32. With finite
inputs, overflow makes the reciprocal RMS zero and silently produces an
all-zero output for that head. No exception is raised.

## Strict arithmetic

Use FP32 accumulation independent of batch size, row placement and chunk size.
For the 128-element norm sum, both kernels use this tree:

```text
a[i] = FP32(x32[i] * x32[i])
for stride in [64, 32, 16, 8, 4, 2, 1]:
    a[i] = FP32(a[i] + a[i + stride])  for i < stride
mean = FP32(a[0] * FP32(1/128))
```

CUDA and Triton must implement the same logical tree; do not assume an unconstrained
`tl.sum` reproduces it. Disable fast math and prevent contraction/reassociation across
declared operations and cast boundaries. Avoid cross-block atomics for F2 reductions.

The reference uses `fixed_sum_128` (FP32 half-split tree v1), used by
`qknorm_scaled_rope_fixed_tree_reference`. `fixed_dot_128` separately rounds FP32
products before applying this tree and is used in the declared backward reference.
The original model reference remains unchanged. The fixed-tree forward reference
still uses `torch.pow` and ordinary autograd; its automatically generated gradients
are distinct from the explicitly grouped VJP below.

For 128 channels, the tree has seven addition stages and 127 additions per row.
For finite nonnegative summands with no underflow/overflow, its summation error is
bounded by `gamma_7 * sum(values)`, where `gamma_7 = 7u/(1-7u)` and `u = 2^-24`.
This bound excludes square-product error and later operations. For signed backward
dot products use an absolute bound based on `sum(abs(products))`; cancellation can
make relative error large. A balanced tree improves the worst-case depth bound over
a sequential fold but is not guaranteed to be more accurate on every input.

CUDA uses `rsqrtf` and Triton uses `libdevice.rsqrt`. The model reference uses `torch.pow(m32, -0.5)`. See the [SM80 shuffle mapping](qknorm-reduction-shuffle-mapping.md) for the reduction proof.

## Backward boundary

Tables and positions are constants; only Q and K receive gradients. The mathematical
chain is local RoPE transpose, Q-only scale, then RMSNorm backward. For the gradient
`g` reaching the norm output, its real-arithmetic input derivative is:

```text
dx = r * g - x * r**3 * sum(g * x) / 128
```

This identity does not freeze its floating-point evaluation or make it bitwise equal
to eager autograd. BF16 table quantization also means transpose must not be justified
by assuming an exactly orthogonal stored rotation.

VJP v2 uses the following explicit grouping. `B` denotes
BF16 round-to-nearest-even and `F` conversion to FP32. The upstream gradient `dy`
is BF16; each displayed FP32 arithmetic operation rounds separately.

```text
local only:
    a[i] = B(F(dy[i]) * F(cos[i % 64]))
    b[i] = B(F(dy[(i + 64) % 128]) * F(sin[i % 64]))
    g[i] = F(B(F(a[i]) + (F(b[i]) if i < 64 else -F(b[i]))))
global:
    g = F(dy)
Q only:
    g = F(B(g * FP32(3.87)))

r = saved_forward_rstd              # FP32; never recomputed in backward
u = FP32(F(x) * r)                  # retain FP32; do not cast u to BF16
dot = fixed_sum_128(FP32(g * u))
mean_dot = FP32(dot * FP32(1/128))
correction = FP32(u * mean_dot)
dx = B(FP32(r * FP32(g - correction)))
```

Using the FP32 normalized input in the dot product avoids premature underflow of `r^3` for large finite inputs. The explicit VJP reference checks the declared grouping, and independent FP64 autograd checks its mathematical derivative.

## Forward entry point

`rl_engine.ops.rope.qknorm_scaled_rope.qknorm_scaled_rope_forward` requires an
explicit `backend="cuda"` or `backend="triton"`. It returns a named tuple with
BF16 `query`, `key` and FP32 `query_rstd`, `key_rstd` of shape `[T, H]`.
Both backends fuse normalization, Q scaling and optional rotation, consuming the
same externally supplied table. CUDA uses one block of 128 threads per head;
Triton uses one program per head with explicit gather stages for the same tree.

The raw forward entry point rejects gradient-enabled Q/K requiring gradients;
training uses the differentiable entry point below. Neither entry substitutes
the reference or another backend. The CUDA extension checks direct-call geometry and position bounds too.
Bounds validation synchronizes with the host, so this entry point does not yet
support CUDA graph capture. Public Python dispatch now requires a registered table pair; see the table identity contract below.

The CUDA source is part of normal NVIDIA extension builds, without an SM90 gate.
Builds using the project's fast-math option mark F2 unavailable rather than silently
changing its arithmetic. FP32 additions and multiplications use explicit rounding
intrinsics. Triton disables FP fusion and NVIDIA libdevice FTZ. ROCm selects the
shared Triton implementation, but requires separate numerical validation.

## Autograd entry point

`rl_engine.ops.rope.qknorm_scaled_rope.qknorm_scaled_rope` returns `(query, key)`
with a custom first-order autograd function. It saves Q/K, FP32 rstd and local
position/table tensors; autograd version counters detect mutation before backward.
Noncontiguous upstream gradients are made contiguous before kernel dispatch.
Unused output branches return no input gradient. Positions and tables are constants,
even if a table has `requires_grad=True`. Higher-order derivatives are explicitly
unsupported via `once_differentiable`.

```python
from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope

q_out, k_out = qknorm_scaled_rope(
    q, k, positions, cos, sin, is_local=True, backend="triton"
)
loss = downstream_loss(q_out, k_out)
loss.backward()
```

CUDA/Triton backward use the same per-head mapping as forward. The raw CUDA
backward binding validates gradient and saved-rstd geometry, device and dtype.
Forward and standalone CUDA backward check position bounds synchronously.
Autograd reuses forward-validated positions after PyTorch checks saved tensor
versions. CUDA backward guards table reads on device without a second host sync.
Graph capture and runtime registry binding remain unsupported.

## Table identity contract

`rl_engine.ops.rope.rope_table.build_shared_rope_table(P, device="cuda")`
returns registered `(cos, sin)` tensors for the existing public F2 signature.
The NVIDIA CUDA producer executes eager FP32 `arange(0,128,2)/128`,
`pow(500000, exponent)`, reciprocal, absolute position multiplication, cos/sin,
then BF16 casts. Autocast is disabled. Algorithm ID is
`f2-torch-fp32-pow-recip-mul-cos-sin-bf16-v1`.

`table_identity(cos, sin)` returns immutable identity metadata. SHA-256 covers
sorted compact ASCII JSON metadata plus newline, then all cosine and sine BF16
bits in little-endian row-major order. Metadata includes algorithm, theta,
dimension, position start, length and layout; the digest excludes itself.
`load_shared_rope_table(cos, sin, expected=identity, device=target)` validates
metadata and content against a **trusted producer identity**, then registers
isolated copies. The loader accepts source tensors created in inference mode.
It checks their structure first, then checks version tracking and the digest
on the owned copies before registration.
An identity supplied alongside an untrusted payload is not proof
of mathematical correctness. Runtime integrations must pin/distribute the trusted
identity separately. Independent builds across GPUs/PyTorch versions may differ;
share the same canonical artifact for cross-engine/cross-GPU consistency.

Public Python local forward/autograd accepts only the exact registered tensor
pair. Shape/device/layout and version counters are checked at dispatch; full
content hashing and CPU transfer occur only during construction/loading. Global
layers ignore tables. Tables remain constants for autograd even if requires_grad
is set. Ordinary in-place changes invalidate the pair; aliases/clones/transfers
must go through the loader. Concurrent mutation, `.data` writes and external
pointer writes bypassing PyTorch version counters are unsupported. Tables must
remain immutable. Weak registry references do not retain unused tensor storage.

Native extension and private Triton entry points retain their structural/bounds
checks and are internal interfaces, not standalone provenance enforcement.
CPU artifact loading supports tests; it does not introduce a CPU kernel fallback.

## Validation

On A100, build the standard extension and run the F2 suites from the repository root.
Use PyTorch headers compatible with the repository's C++17 host flags.
For headers requiring C++20, the isolated F2 tests support
`RL_KERNEL_F2_TEST_JIT=1` and use PyTorch's default compiler standard.
The WS1 CUDA subprocess still needs a compatible standard extension build.

```bash
export TORCH_CUDA_ARCH_LIST=8.0 RL_KERNEL_REQUIRE_EXT=1
unset RL_KERNEL_F2_TEST_JIT KERNEL_ALIGN_USE_FAST_MATH
python setup.py build_ext --inplace
python -m pytest -q tests/ops/rope/test_qknorm_scaled_rope{,_forward}.py tests/ops/rope/test_rope_table_identity.py
```

The suites check CUDA/Triton bit patterns, batch permutations and token partitions.
The GPU partition test compares Q and K elementwise against the independent
FP64 formula using the WS1 BF16 reduction forward tolerances. The formula
generates its own rotary angles. The CPU eager smoke test also evaluates a
separate FP64 calculation with the model's required BF16 casts for its
elementwise check. At long positions, cancellation can amplify these rounding
differences. Both tests retain the 0.02 relative L2 smoke bound against the
uncast formula. GPU gradient checks use a relative L2 bound of 0.03 per token
and head with reference norms clamped below at 1e-30.

[A100 validation evidence](https://github.com/cr-zhao/RL-Kernel/tree/8bf3e9ce3005b142c6ffe475d3823a0051a0cbf6) includes build logs, test results, device kernel traces and native eager benchmark samples. ROCm validation is pending.

## ROCm test fixtures

Export the full, empty and four-position tables once on NVIDIA CUDA.
Keep the identity manifest under separate trusted control.

```bash
python -m rl_engine.validation.operators.f2_tables ./f2-tables ./f2-trusted.json
```

Copy the payload directory to the HIP host and provision the pinned manifest
independently. Run from the repository root with paths to both.

```bash
export RL_KERNEL_F2_TABLE_DIR=/path/to/f2-tables
export RL_KERNEL_F2_TRUSTED_MANIFEST=/trusted/f2-trusted.json
python -m pytest -q -rs tests/ops/rope/test_qknorm_scaled_rope_forward.py
```

Global Triton cases require no artifact. HIP local cases skip when neither
variable is set. Incomplete configuration or mismatched artifacts fail validation.
The NVIDIA producer test runs only on CUDA.

## WS1 operator validation

Run the four NVIDIA SM80+ cases with the F2 extension built and Triton installed.

```bash
python -m pytest -v tests/validation/operators/test_ws1_gtest_gpu.py -k qknorm_scaled_rope
```

To reproduce one case, select `cuda` or `triton` and `local` or `global`.

```bash
python tools/validation/operators/check_operator.py --op qknorm_scaled_rope --candidate cuda --device cuda --dtype bf16 --batch 2 --seq 4 --f2-layer local --check-grad
```

The gate compares both outputs against the independent FP64 formula using the
WS1 reduction profile. Autograd differentiates that formula with respect to the
BF16 input leaves, so the reported Q and K gradients are rounded to BF16.
Local cases reuse the registered CUDA table across forward and backward checks.
Global cases omit positions and tables. For a CPU harness smoke test, use
`--candidate pytorch --device cpu`. This exercises eager autograd only.
