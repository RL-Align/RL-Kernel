# QW4-11: PLE CUDA operator with precomputed indices

This is the local CUDA operator candidate for [QW4-11](https://github.com/RL-Align/RL-Kernel/issues/923),
based on staging commit `93384d0f5fc55a132607fee13b07d5c880edfb65`.
It supplies lookup, gate, dilated convolution and a BF16 assembled path. Runtime
registration and full-model train/rollout parity are not established by these
operator fixtures. Hash generation remains QW4-10's responsibility.

## Pinned sources

Inspected on December 8, 2026:

- VeOmni `f01454c45b34aaa5bc34aa9fbb29a8644e4e984d`:
  [modeling_qwen4_exp.py](https://github.com/ByteDance-Seed/VeOmni/blob/f01454c45b34aaa5bc34aa9fbb29a8644e4e984d/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py),
  classes `Qwen4ExpTextNGramEmbedding`, `Qwen4ExpTextPLELayer`, and the decoder's outer residual addition.
- vLLM `b54c779b37790b38e34cbef70831eb5c1df1e553`:
  [ple_layer.py](https://github.com/vllm-project/vllm/blob/b54c779b37790b38e34cbef70831eb5c1df1e553/vllm/models/qwen4_exp/nvidia/ple_layer.py) and
  [ops/ple.py](https://github.com/vllm-project/vllm/blob/b54c779b37790b38e34cbef70831eb5c1df1e553/vllm/models/qwen4_exp/common/ops/ple.py).

These are the Qwen4Exp architecture-family implementations used by the issue.
Released Qwen4 checkpoint loading and exact runtime revision/profile qualification
remain separate follow-up work. No VeOmni/vLLM runtime was installed or executed here.

## Interface to QW4-10

[QW4-10 #1038](https://github.com/RL-Align/RL-Kernel/pull/1038) and
[the confirmed handoff](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7516528513)
specify contiguous int64 `[T,16]` global IDs in `[0,160003086)`. Use bigram heads
0-7 then trigram heads 0-7 directly, without adding offsets or reordering.
Each of 128 logical shard spans is 1250028 rows.

The producer keeps two raw prefix tokens per request, oldest first. Missing history
uses EOS 248044 and a historical EOS cuts off earlier tokens. Image/video placeholders
participate in history. Retained padding has valid IDs. Apply any activation mask
after lookup. The nine-row convolution history is separate from the hash prefix.

For the released shape in the RFC: `N=16` (two n-gram sizes times eight heads), table
head width 128, total lookup width 2048, four residual streams, and hidden width 2048.
The tests use reduced dimensions with the same operations.

Inputs:

| Argument | Meaning |
| --- | --- |
| `hidden[T,C,H]` | Residual streams; corresponds to upstream flattened `[T,C*H]` |
| `table` | Frozen contiguous `[R,D]` table or `PLECheckpointTable` of padded row shards |
| `indices[T,N]` | Global IDs, each in `[0,R)`; no negative mask sentinel |
| `key[C*H,N*D]`, `value[H,N*D]` | Separate projection weights; vLLM stores a merged KV projection |
| `norm_*[C,H]` | Zero-centred norm weights: effective multiplier is `1 + weight` |
| `conv[C,H,K]` | Depthwise convolution weights, oldest tap first |
| `lengths` | Packed request lengths, including optional empty requests |
| `state[S,(K-1)*dilation,C,H]` | Optional per-request history, oldest first |
| `mask[T]` | Optional boolean mask applied to gated values and normed conv inputs |

The table is detached during lookup. Projections, norms, convolution weights, hidden
activations, and supplied history remain differentiable. Masked rows still advance
history and can receive a contribution from older unmasked history. A packed boundary
resets history; a mask alone does not.

In a disposable checkout of this PR, overlay the pinned producer for joint tests.

```bash
git fetch https://github.com/RL-Align/RL-Kernel.git refs/pull/1038/head
git restore --source=27eb25c1f3268a93dcc04408565d773debd5ec4c --worktree rl_engine/models/qwen4/ple.py
python -m pytest tests/ops/engram/test_qwen4_ple_handoff.py -q -rs
QW4_10_HANDOFF=1 bash scripts/validate_qwen4_ple_cuda.sh
```

Tests skip when the producer is absent. GPU qualification requires zero skips.
The reduced table uses smaller primes. Released bounds are checked separately.

## Checkpoint-shard lookup adapter

`PLECheckpointTable(shards, rows_per_shard, logical_rows)` is accepted by the same
`PLEWeights.table` field. Shards must be in numeric checkpoint order (`shard_0`,
`shard_1`, ...), not lexicographic filename order. The caller supplies tensors;
this adapter does not load safetensors or parse checkpoint files.

The pinned VeOmni implementation distinguishes three sizes:

- `logical_rows`: sum of the per-head vocabulary sizes before global padding.
- `rows_per_shard`: globally padded vocabulary size divided by `split_ngram_parts`.
- Runtime padded shard height: `rows_per_shard` rounded up again to the storage divisor.
  Exported checkpoint tensors can be cropped back to `rows_per_shard`; do not assume
  that the runtime allocation height equals the checkpoint tensor height.

The mapping is `shard_id = global_id // rows_per_shard` and
`local_row = global_id % rows_per_shard`. Physical padding is never part of this
stride. IDs outside `[0, logical_rows)` are rejected, including global vocabulary
padding. This reference intentionally requires explicit layout metadata rather
than guessing it from tensor height.

For example, 19 logical rows split into four spans of 5 can be stored in four
physical tensors of height 8. Global ID 5 maps to shard 1, row 0, and ID 18 maps
to shard 3, row 3. ID 19 is invalid even though storage exists for it. Rows 5–7
of every physical tensor are storage padding, not additional logical IDs.

The adapter gathers only selected rows from each shard, copies those rows to the
requested output device, and restores original token/head order without arithmetic
on the values. Table gradients remain disabled. Routing currently uses CPU index
metadata and synchronous copies; it is a correctness reference, not a CUDA-graph-safe
or asynchronous prefetch implementation. CPU tests verify shard mapping and exact
bytes; host-to-GPU copies and multi-GPU ownership have not been validated.

### Released checkpoint metadata inspection

Use the metadata-only inspector with an immutable revision:

```bash
python scripts/inspect_qwen4_ple_checkpoint.py --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d
```

It reads config/index JSON, safetensors headers and the tiny vocabulary-size/offset
buffers. HTTP range responses must be honored; it refuses a full weight download.
It checks all shard IDs, table shapes/dtypes, head count and cumulative offsets,
and reports the projection/norm/convolution tensor metadata. It does not verify
weight payloads, runtime execution or checkpoint provenance beyond the pinned URL.

The complete inspection succeeded on December 8, 2026. All 128 table tensors are
BF16 `[1250028,128]`, without VeOmni's extra per-shard allocation padding. There
are 160,003,086 logical rows, globally padded to 160,003,584; runtime per-shard
allocation can be 1,250,304 rows. The adapter supports both cropped and padded
tensors; a regression test compares the two layouts exactly.

The checkpoint has key projection `[8192,2048]`, value projection `[2048,2048]`,
three norm weights `[8192]`, and convolution `[8192,1,4]`, all BF16. These match
the reference after reshaping norms to `[4,2048]` and convolution to `[4,2048,4]`.
The two small head-size/offset buffers are I64 `[16]`; the inspector verified their
cumulative relationship. No table-weight values were read.

## Arithmetic and state

1. Gather frozen rows and concatenate heads, cast to activation dtype.
2. Project keys for all streams and one shared value per token.
3. Normalize keys and hidden queries independently within each H-wide stream.
   RMS accumulation is FP32; apply `(1+w)` before casting back to activation dtype.
4. Form the key/query products, sum over H, and divide by `sqrt(H)`.
5. Apply `sigmoid(sign(dot) * sqrt(max(abs(dot), 1e-6)))` and multiply the shared value.
6. Group-normalize this gated value to obtain the convolution input.
7. Run causal depthwise convolution with **K=4, dilation=3**, followed by SiLU.
   The required history length is **9**, not 3. History stores the normalized inputs.
8. Materialize `gated + convolution`, then add the original residual.

The convolution iterates taps oldest-to-newest in FP32, then casts before SiLU.
The reference preserves the visible BF16 materialization boundaries of the gate.
FP64 is a diagnostic mode for finite-difference tests, not a supported deployment profile.

PyTorch owns GEMM and feature-reduction scheduling here. The tap loop is not a promise
to reproduce native convolution's FMA tree. Matching formulas/cast boundaries is not
proof of bitwise CUDA equality: deterministic projection/reduction choices, exp/rsqrt,
and convolution FMA policy must be pinned and measured in the subsequent CUDA work.

## Reuse boundaries

The reference lives beside the existing DSv4.1 Engram reference in
`rl_engine/kernels/ops/pytorch/engram/qwen4_ple.py`; no new runtime/registry path is added.
The existing `models/deepseek_v41/engram.py` demonstrates host/device lookup and CUDA
binding patterns. Its numerical gate cannot be reused unchanged:

- Its table is MXFP8 with scales; this first Qwen4 profile uses a frozen BF16 table.
- Its normalization/casting rules differ, and it has no Qwen4 dilated convolution.
- Its training wrapper freezes projection/norm weights as well as the table;
  Qwen4's frozen-table policy does not justify freezing those other parameters.

Use existing deterministic GEMM and appropriate shared convolution infrastructure
where compatible. In particular, a GDN k4 convolution must not be assumed to implement
PLE's dilation-three semantics. No changes to the DSv4.1 execution path are made here.

## CPU validation

From the checkout root, with PyTorch and pytest installed:

```bash
python -m pytest tests/ops/engram/test_qwen4_ple_reference.py -q
```

Coverage includes signed-zero/repeated-index lookup bytes, rejected invalid IDs,
hand-computed dilated taps, comparison to independent grouped `conv1d` outputs and
gradients, packed-request isolation, chunk continuation, masks, empty requests,
frozen-table versus trainable-weight gradients, and full-reference FP64 gradcheck.
Checkpoint-adapter tests cover all shard boundaries, repeated and strided indices,
empty requests, unused shards, invalid layout metadata, and both padding types.
Padding is poisoned with NaNs, while selected signed-zero and NaN values are compared
by their bytes. Full PLE outputs, history and trainable gradients are also checked
exactly against the contiguous-table reference on CPU.
Full-chain chunk comparisons use tolerance because eager GEMM dispatch is not a
batch-invariant kernel contract; the isolated temporal convolution is checked exactly.

## First CUDA component: device-resident lookup

`rl_engine.kernels.ops.cuda.engram.qwen4_ple.ple_lookup_cuda` accepts a contiguous
logical BF16 table (strided storage is also supported) and global integer IDs.
It launches a Triton gather that moves uint16 bit patterns rather than performing
floating-point arithmetic. Pointer offsets use int64 for large table address ranges.
The table is frozen; no backward kernel is needed for this lookup alone.

The public eager entry point checks index bounds with CPU synchronization and
rejects CUDA graph capture. It requires both inputs on the same NVIDIA GPU and
does not hide table transfers or PLE-parallel communication. This is a component
entry point, not a model registry integration. Gate/convolution CUDA dispatch,
sharded-device routing and host prefetch are not implemented by this kernel.

Prepared tests cover raw BF16 patterns (including NaNs and signed zero), repeated
indices, batch isolation, int32/int64 indices, non-contiguous strides, empty inputs,
non-power-of-two widths, tail blocks, invalid IDs and a nondefault CUDA stream.
The NVIDIA execution evidence below applies only to this lookup component.

From the repository root in a Linux NVIDIA environment with CUDA PyTorch, Triton,
and pytest installed:

```bash
python -m pytest tests/ops/engram/test_qwen4_ple_reference.py tests/ops/engram/test_qwen4_ple_lookup_cuda.py -q
compute-sanitizer --tool memcheck python -m pytest tests/ops/engram/test_qwen4_ple_lookup_cuda.py -q
python -m benchmarks.operators.embedding.benchmark_qwen4_ple_lookup --tokens 1024 --rows 65536
```

The benchmark first requires byte equality and then interleaves native PyTorch and
Triton checked calls. It emits hardware/software versions, raw samples and medians.
Both paths include matching bounds checks, allocation, host submission, and GPU
synchronization; these are not kernel-only timings. Compilation completes during
warmup. Save measured JSON with the checkout revision and environment information.

Local CPU-only validation after adding this component: **44 passed, 19 skipped**.
The skipped cases are the NVIDIA tests, not successful GPU validation. A short
single-GPU session is now useful to compile, test, sanitize and benchmark the
lookup; small fixtures do not require a full model download. Gate/convolution
and full QW4-11 validation will require later GPU iterations.

### A40 validation, December 8, 2026

RunPod NVIDIA A40 (46,068 MiB reported), driver 595.112.07, Python 3.12.3,
PyTorch 2.8.0+cu128, CUDA 12.8, Triton 3.4.0, pytest 9.2.0.
Compute Sanitizer version 2025.1.0.0.

- Reference plus CUDA tests: **63 passed**, no skips (4.79 s).
- CUDA suite under Compute Sanitizer memcheck: **19 passed**, **0 errors**.
- Byte equality was checked before each benchmark.

| Tokens | Checked PyTorch median (us) | Checked Triton median (us) |
| --- | ---: | ---: |
| 1 | 90.986 | 143.002 |
| 1024 | 83.836 | 128.711 |

Both workloads use 65,536 table rows, 16 heads, head dimension 128, BF16,
10 warmups and 50 interleaved samples. The checked Triton wrapper is slower
in these measurements; these results do not establish a speedup or diagnose
kernel-only performance. Synchronization, allocation and Python launch overhead
are included. Native lookup should remain a baseline for subsequent optimization.

The tested source archive includes staging base `93384d0` plus the local changes.
Its SHA256, verified on both machines, is
`cf79df51c1d626762fb46da10b7261bb41eb8597effbd2ea23c61a009c71a6d6`.
Local raw samples and logs are under
`artifacts/runpod-qw4-11/qw4-11-evidence/`; the archive is in its parent directory.
This does not validate CUDA gate/convolution, offloaded/sharded CUDA lookup,
full-checkpoint data, or the complete QW4-11 pipeline.

## Initial gate prototype (historical validation)

This section describes the first tested prototype. Its eager backward was replaced
by the saved-intermediate CUDA VJP described in the next section; the evidence below
belongs to the earlier source archive and must not be attributed to the new code.

`ple_gate_reference` exposes the previously inline semantic gate as a standalone
function. `ple_gate_cuda` consumes projected keys `[T,C,H]`, shared values `[T,H]`,
hidden streams `[T,C,H]`, and three zero-centred norm weights `[C,H]`. It returns
the gated values and normalized convolution inputs, both `[T,C,H]`. The caller
still owns projections, masks, convolution, and the two residual additions.

The Triton forward uses one program per token/stream, a fixed four-warp launch,
and a power-of-two padded feature reduction. FMA fusion is disabled for this
prototype. Norm products are computed in FP32, then normalized keys/queries,
their products, summed/scaled dots, clamped magnitude, square root, sigmoid and
gated values materialize in activation dtype. BF16 and FP32 diagnostics are
supported up to hidden width 4096, including the model's H2048. Strided inputs
are copied into contiguous buffers explicitly. No deployment profile or runtime
registration has been added.

**Backward in this archived prototype was an explicit eager-reference recomputation**, not a new
deterministic Triton VJP. It computes gradients for projected keys, shared values,
hidden streams, and all three norm weights. An unused normalized output leaves
the convolution-norm gradient unused (`None`), avoiding accidental optimizer
updates from a materialized zero gradient. First-order differentiation only is
supported. Native autograd controls feature/token reductions and BF16 gradient
rounding. The VJP differentiates the eager semantic reference, not the exact
rounded intermediates from Triton's forward. Do not claim strict training parity,
deterministic shared-parameter gradients, or optimized backward from this prototype.

The reference extraction preserves the existing full-chain CPU tests. Additional
tests check all six input gradients using FP64 finite differences, the zero-dot
half gate and zero key/query gradients, `(1+w)` normalization, invalid epsilon,
and unused-output/empty-batch autograd behavior. The CPU autograd-wrapper test
substitutes only the launch function and explicitly does not validate Triton.

Prepared GPU tests compare BF16/FP32 forward against the eager reference using
provisional tolerances (not strict bitwise acceptance), compare reference-backward
gradients under identical upstream gradients, and require forward batch invariance.
They exercise H2048, non-power-of-two feature widths, empty batches and strided
token views. Run them separately from the already validated lookup:

```bash
python -m pytest tests/ops/engram/test_qwen4_ple_gate.py -q
compute-sanitizer --tool memcheck python -m pytest tests/ops/engram/test_qwen4_ple_gate.py -q
```

Local CPU-only suite after this milestone: **58 passed, 28 skipped**.

### A40 gate validation, December 8, 2026

On NVIDIA A40 with PyTorch 2.8.0+cu128 and Triton 3.4.0, the combined reference,
lookup and gate suites completed with **86 passed, no skips** (5.87 s). The gate
suite under Compute Sanitizer memcheck completed with **23 passed, 0 errors**.
These include tolerance-based forward comparisons and bitwise batch-invariance
checks; they do not establish strict equality with the eager reference.

A separate seeded diagnostic (92311), shape `[17,4,2048]`, measured 139,264
elements per output:

| Dtype | Output | Bit mismatches vs eager | Maximum absolute difference |
| --- | --- | ---: | ---: |
| BF16 | gated | 0 | 0 |
| BF16 | normalized | 1 | 0.0078125 |
| FP32 | gated | 69,937 | 8.940696716308594e-08 |
| FP32 | normalized | 51,821 | 9.5367431640625e-07 |

This fixture demonstrates that strict forward parity remains unresolved; its
matching BF16 gated output is not a general equality guarantee. No gate speedup
is claimed. Backward remains the eager-reference recomputation described above,
and CUDA convolution is still outstanding.

Logs and the diagnostic are saved under
`artifacts/runpod-qw4-11/qw4-11-gate-evidence/`. The tested `gate-source.tar`
archive in the parent directory has SHA256 (verified locally and remotely)
`797f707d21ce64f1ee9717ea209e8597112dbfbc45654f1e7fb24012d971f07c`.

## CUDA local operator: saved-intermediate VJP and packed convolution

`ple_forward_cuda` assembles frozen lookup, existing `deterministic_gemm_triton`
projections, `ple_gate_cuda`, masking, `ple_conv_cuda`, and the two BF16 residual
additions. It accepts the same `PLEWeights`, global IDs, lengths, mask and history
as `ple_forward`. The assembled path is BF16-only; gate and convolution additionally
support FP32 diagnostics. A zero-token projection uses an empty `F.linear` to
preserve autograd edges without launching a zero-sized GEMM grid.

### Arithmetic and gradients

- Gate forward retains the fixed four-warp, padded-feature reduction profile.
  It saves normalized keys/queries, gated values, the three inverse RMS values,
  rounded scaled dot, rounded square root and rounded sigmoid. Training and
  rollout use this same forward; native PyTorch remains a semantic comparison,
  not the definition of the CUDA reduction tree.
- Gate backward uses those saved values, not an eager recomputation. Casts have
  identity derivatives. Local derivatives and sums stay FP32 until the final
  gradients are cast to each input's dtype. This differs intentionally from
  native BF16 autograd's intermediate gradient casts and is a separately declared
  VJP profile. RMS derivatives include the mean-square term; signed-square-root
  derivatives are zero below the clamp threshold and at zero.
- Shared-value gradients fold HC streams in ascending order. Norm-weight gradients
  fold tokens in supplied order. Each output has one writer; no floating-point
  atomics or shape-dependent autotuning are used. The norm fold is a conservative
  correctness implementation, not an optimized long-sequence reducer.
- Convolution accumulates taps oldest-to-newest in FP32 with FMA disabled, casts
  preactivation to the activation dtype, then evaluates SiLU. Its saved
  preactivation defines the FP32 VJP. Input/history gradients gather tap
  contributions; weight gradients fold request then token order with one writer
  per weight. Final input gradients round once to input dtype.
- Returned history is the last `(taps-1)*dilation` normalized input rows, oldest
  first. It never aliases or mutates supplied state. Empty requests carry history
  forward; packed requests cannot read each other's history. Masks zero new gated
  and convolution inputs but do not erase old history. The default k4/dilation3
  profile has nine history rows.
- An unused normalized gate output leaves `norm_conv.grad` unused; an unused
  convolution output leaves the convolution-weight gradient unused. These return
  `None`, preserving optimizer semantics. First-order autograd only is supported.

This guarantees a declared order for one invocation, not canonical accumulation
across separate microbatch backward calls or distributed ranks. Integration must
provide logical ordering/session handling for that stronger requirement. Existing
deterministic projection backward is reused, not reimplemented here.

### Placement and scope

Same-device BF16 tables use the byte-preserving gather. Host tables and ordered
checkpoint shards explicitly use the synchronous lookup adapter, transfer only
selected rows, and feed the same CUDA arithmetic. Placement tests include physical
shard padding and head-width128/embedding2048/HC4/H2048 fixtures. This validates
local resident shards, not multi-GPU PLE transport, full 20B-table loading, pinned
host asynchronous prefetch, or distributed weight provenance. Checked APIs reject
CUDA graph capture where they synchronize or build host metadata.

The independent test oracle uses PyTorch autograd with explicit activation rounding
and FP32 gradient flow; FP64 finite-difference checks validate its calculus. CUDA
tests compare numerical gradients against that oracle and separately require exact
repeatability, placement equality, and prefill/decode equality. Tolerance-based
comparisons are not counted as strict equality gates.

### Reproduction

In a Linux NVIDIA environment with CUDA PyTorch, Triton, pytest and Compute
Sanitizer available, run from the checkout root:

```bash
PYTHON=python EVIDENCE=artifacts/qw4-11-cuda bash scripts/validate_qwen4_ple_cuda.sh
```

This writes test and memcheck logs, environment information, and native-vs-CUDA
checked end-to-end latency/drift at T1 and T16. Timings include Python dispatch,
validation, allocation, transfers where applicable and synchronization. They are
not kernel-only timings or a performance acceptance claim.

### Assembled A40 validation, December 8, 2026

NVIDIA A40, PyTorch 2.8.0+cu128, Triton 3.4.0. The final combined suite passed
**119 tests with no skips** (5.29 s). Lookup, gate, convolution and pipeline tests
under Compute Sanitizer memcheck passed **75 tests, 0 errors** (9.71 s). The
CPU-only run before the final extra GPU case passed 60 tests and skipped 58;
those skips were subsequently exercised on the A40.

Covered gates include exact output/history equality across contiguous CUDA,
host, padded host-shard and padded CUDA-shard placement; model-size H2048 and
embedding2048; full-path prefill/decode; nonzero gate activation-gradient batch
invariance; repeated backward; unused output gradients; empty requests; strided
inputs; and BF16 history payload preservation. FP32 finite differences check all
six gate inputs away from the signed-sqrt cusp, while a separate independent VJP
comparison checks a near-zero-dot fixture. An initial finite-difference step
crossed that sharp region; its diagnostic is retained with the evidence.

Checked forward latency, microseconds (3 warmups, 10 samples, BF16, C4/H2048):

| Component | T1 eager | T1 CUDA | T16 eager | T16 CUDA |
| --- | ---: | ---: | ---: | ---: |
| Gate | 463.596 | 132.177 | 352.040 | 109.532 |
| Convolution | 337.442 | 142.959 | 264.775 | 117.988 |
| Full pipeline | 1036.179 | 1140.223 | 830.872 | 954.304 |

The component timings improved in these short runs; the full checked pipeline
was approximately 10–15% slower. These sequential, non-interleaved smoke timings
do not establish production throughput or backward performance. The full path
uses a small synthetic 256-row table, not a checkpoint-sized host table.

Gate and convolution happened to match eager output bytes for these two benchmark
fixtures. This does not supersede the earlier seeded gate mismatch. Full-pipeline
native drift remains: T1 output 4,464/8,192 mismatches, maximum absolute difference
0.046875; T16 output 80,450/131,072 mismatches, maximum 0.0625. The reused BF16 tree
GEMM defines a different projection arithmetic from native `F.linear`; these are
native-vs-candidate comparisons, distinct from the zero-mismatch placement and
prefill/decode tests within the candidate. No full-model logprob parity is claimed.

Raw logs, environment and benchmarks are in
`artifacts/runpod-qw4-11/qw4-11-full-evidence/`. The tested source archive is
`artifacts/runpod-qw4-11/full-source.tar`, SHA256 verified on both machines:
`b6e81ae84c09f5fa73dc3d3e5cf7f924d625232066fe6529c47a249158134057`.
This results appendix was added after the archive was made; executable sources
and tests are unchanged. Earlier gate-only and lookup-only archives are retained.

### Remaining integration gates

The named VJP profile needs maintainer review. VeOmni/vLLM registration,
distributed transport and provenance, real checkpoint payloads, Blackwell
qualification and production performance remain open.

### Submission review

The convolution launcher uses CUDA grid.y/grid.z, each limited to 65,535.
The checked API now rejects more than 65,535 requests or a request whose token
count plus history exceeds 65,535; longer sequences must use the tested chunked
state handoff. Six CPU boundary tests cover this guard. The latest local suite
passed **66 tests, 59 GPU skips**; the earlier A40 results above apply to the
unchanged arithmetic kernels before this host-side guard was added.

Reviewable copies of the A40 logs and raw benchmark samples are committed under
[`evidence/qwen4_ple/`](evidence/qwen4_ple/). They contain the earlier 119-test GPU
run and do not claim a new GPU run after the host-side validation change.

### H100 NVL joint qualification, December 12, 2026

Consumer `b6c5bdc7` with the QW4-10 producer and hash tests from `27eb25c1`.
NVIDIA H100 NVL (SM90), driver 595.112.07, PyTorch 2.8.0+cu128, Triton 3.4.0.
The handoff-enabled runner passed 129 tests with zero skips. Compute Sanitizer
memcheck passed 85 tests with zero errors. A separate run of the producer tests
and four overlapping handoff cases passed 24 tests. To reproduce that extra run,
also restore `tests/models/qwen4/test_ple_ngram_hash.py` from the producer revision
and run pytest on that file and `tests/ops/engram/test_qwen4_ple_handoff.py`.

The CUDA handoff checked released row bounds and exact dense vs padded-shard
output and history on a reduced synthetic table. The H2048 benchmarks use
synthetic indices and exclude hashing. Checked forward medians in microseconds
with three warmups and ten samples are below.

| Component | T1 eager | T1 CUDA | T16 eager | T16 CUDA |
| --- | ---: | ---: | ---: | ---: |
| Gate | 249.64 | 80.50 | 253.84 | 82.92 |
| Convolution | 167.71 | 80.34 | 173.50 | 82.07 |
| Full pipeline | 590.99 | 696.95 | 607.75 | 713.96 |

The full pipeline was 17-18% slower than eager. Output mismatches against
native arithmetic were 4659/8192 at T1 and 79576/131072 at T16, with maximum
absolute differences of 0.046875 and 0.0625. See the [logs and raw samples](evidence/qwen4_ple/).
