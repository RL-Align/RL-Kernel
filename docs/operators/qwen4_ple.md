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
cumulative relationship. The metadata-only command reads no table weights.

### Sampled checkpoint placement

With the QW4-10 producer overlay above, run from the checkout root:

```bash
python -m benchmarks.operators.embedding.check_qwen4_ple_checkpoint --revision e45bb9529f2e6c3f4c2c91984926a3e1619f296d --device cpu
```

The CPU check used 57 real rows from 46 shards and all six trainable BF16
tensors. The producer's vocabulary sizes, offsets and layer multipliers matched
the checkpoint buffers. Samples include all head starts, both sides of the
boundaries before shards 1, 63, 64 and 127, the last logical row and the
32 IDs produced for tokens 5 and 7 with EOS history. The first global padding
row was rejected. The reference residual and cache bytes matched for a
compact table and both exported and runtime-height shard views. Views share
backing memory with distinct slots for sampled addresses. Only sampled rows
are populated. The hidden input is synthetic.

Use `--device cuda` for the corresponding CUDA placement check. On H100 NVL
with PyTorch 2.8.0+cu128, offline replay of the same sample produced identical
residual and history bytes across the three local placements. Repeating under
Compute Sanitizer produced the same report with zero memory errors. CPU and
CUDA agreed on input IDs, sampled row bytes and all six weight digests. The
CPU eager and CUDA output and history digests differed. This check measures
placement invariance within each backend and does not quantify cross-backend
numerical error. It does not establish multi-rank PLE placement equality (QW4-11),
VeOmni/vLLM loader equivalence (QW4-04) or full-chain parity (QW4-29).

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


## Review follow-up and qualification protocol

The measurements above predate the indexing, state-only backward and inference
storage changes. They apply to the recorded snapshots. The new tests exercise
the 2^31 state-element boundary, training vs single-token inference, unrelated
packed requests and activation/history gradients with matched upstream gradients.
Shared parameter gradients repeat on identical inputs. Removing a request changes
their mathematical sum. Canonical reduction over independently split backward
calls remains open.

[WS1 sections 3-5](../contracts/ws1-numerical-precision-standard.md) require
same-source BF16 inputs and upstream gradients upcast for FP32 reference evaluation,
with TF32 and autocast off. The reference result stays FP32. The accuracy runner
uses the repository resolver for embedding (elementwise) and projections
(reduction). Frozen gather additionally requires exact copies. Gate, convolution
and full PLE have no explicit class in the standard. The runner flags their
reduction rows as proposed because they include feature, tap or GEMM reductions.
The reduction thresholds are 0.05 + 0.02 times absolute reference for forward
and 0.1 + 0.02 times absolute reference for gradients. No private relaxation
is applied. The runner exits nonzero on any failed CUDA row, even proposed ones.
CPU smoke mode is diagnostic. It runs eager BF16 in place of CUDA.

For each tensor the report separates FP32 bit differences after promotion,
nonfinite values and failures of the elementwise inequality. Relative error uses
a denominator floor of 1e-12. Native BF16 traces compare gather, both projections,
gated and normalized values, convolution and residual stages. Repeating the trace
with the same tree projections controls for projection differences. Native BF16
agreement does not replace the FP32 check or the raw-bit invariance tests.
The existing rounded VJP oracle is a separate diagnostic. WS1 does not prescribe
a second implementation of the entire Triton reduction tree for this operator.

With the pinned producer overlay described above, run from the checkout root.

```bash
QW4_10_HANDOFF=1 PLE_PROFILE=1 EVIDENCE=artifacts/ple-review bash scripts/validate_qwen4_ple_cuda.sh
python -m benchmarks.operators.embedding.qualify_qwen4_ple --cpu-smoke --output cpu.json
```

The profile rotates case order and records synchronized wall, submission and
CUDA event intervals, peak incremental allocated bytes and a T16 profiler trace.
Submission includes any blocking validation. Event intervals can include device
idle time. Neither is a pure kernel timer. Compare the native, tree-GEMM with
eager gate/conv, and candidate paths separately for forward and retained-graph
backward. Stage probes include preallocated gather, bounds synchronization,
allocation, offset transfer, projection, gate and convolution. They are not
additive. The workload uses a synthetic resident table and excludes hashing.
For before/after comparison run the identical measurement modules on both source
trees with the same device and software, then pass the old JSON via `--compare`.
Keep the previous report in a separate file. The runner rejects output paths
that refer to the baseline, including hard links and symbolic links.
The comparison checks recorded tensor digests before evaluating accuracy status.

### CPU gradient diagnostics

The CPU smoke fixture uses seed 92311, eight tokens and width 16. On arm64
with PyTorch 2.16.0, the eager BF16 gate exceeded the gradient threshold at
six key, seven hidden, one norm-key and one norm-query elements. At token 1,
stream 1 (zero-based), the scaled dot was -0.0170303 in FP32, -0.0185993
after rounding the normalized inputs, and -0.0214844 after BF16 products
and reduction. This changes the signed square root's local slope from 3.83
to 3.41. The norm parameters accumulate the same row's error over tokens.
Keeping backward math in FP32 alone still left all four rows outside tolerance.
Replacing only that one scaled dot with the BF16-rounded FP32 value removed
all 15 violations. The eager gate retains its documented BF16 boundaries.

The eager convolution now widens history once before slicing taps. This lets
autograd sum overlapping tap gradients in FP32. Casting each slice separately
could lose the unit term in `256 + 1 - 256`. On this fixture the two failing
value projection weight gradients at [8, 543] and [13, 1268] moved from
-0.597656 and -1.179688 to -0.636719 and -1.304688. The FP32 references were
-0.718195 and -1.312885. Forward values and returned history were unchanged.
Across 128 seeds (92311 through 92438), the number of out-of-tolerance
value weight elements fell from 300 to 202. Of the 128 fixtures, 49 still
had violations, including 11 that previously passed. Improved tap accumulation
cannot eliminate rounding elsewhere in the eager pipeline. All recorded
forward digests matched. CPU gradient digests can change across this revision.

Run `test_wide_gradient_boundaries_on_cpu` in `test_qwen4_ple_accuracy.py` to
exercise the wide branch with eager CPU operations and the same upstream
gradients. It checks all 14 gate and pipeline gradient tensors against the
existing contract. CUDA kernel reductions and graph replay require GPU tests.

### Default CUDA arithmetic

Training via `ple_forward_cuda` and rollout via `PLEDecodePlan` use the same
FP32 arithmetic. Only private diagnostics can select the legacy BF16 tree.
The shared fixed-tile FP32 GEMM runs with TF32 disabled, including
the weight gradient. Its standard autograd wrapper rounds upstream gradients to
BF16, so this frozen-table path calls the FP32 primitive directly in both directions.
The gate, convolution and residual arithmetic stay FP32. The normalized convolution
input rounds to BF16 even within prefill so crossing a cache boundary preserves
the same input. External hidden, table, weights, output and history remain BF16.
This is an arithmetic change and does not promise the old tree's output bytes.

The standard CUDA runner checks the exact lookup and 27 wide component and
pipeline rows. Standalone component outputs round at their test boundaries.
The pipeline check uses the public default with actual internal precision.
Use `--compare-tree` (formerly `--wide`) to require both profiles to pass with
identical upstream gradients. The native and shared-projection traces always
describe the legacy tree. Compare digests only between matching profiles.

On CUDA, `default_vs_eager` compares the public FP32 pipeline's BF16 residual
and history with native BF16 PyTorch, even when both profiles run. CPU smoke
mode uses the eager pipeline on both sides. To isolate the effect of rounding
the branch sum, `residual_rounding` holds the eager hidden, masked gate and
convolution values fixed and repeats both additions in FP32 before one BF16
cast. Both diagnostics report the number of differing BF16 elements in `bits`
and the maximum absolute error. Neither changes the accuracy thresholds.

The profiler also tests a fixed-weight inference snapshot with concatenated
key/value projection columns. It reuses the BF16 tree, checks both projection
and pipeline bytes before timing, and measures packing cost separately. Rebuild
the snapshot on every weight update. The production path has no persistent cache.

### H100 NVL qualification scope

With PyTorch 2.8.0+cu128 and Triton 3.4.0, all 27 wide checks passed on
(T, H) = (8, 16), (1, 2048) and (16, 2048) with seed 92311. The last shape
also passed seeds 92312 through 92315. For the key projection weight gradient
at (16, 2048), seed 92311, the legacy tree exceeded the proposed gradient
tolerance on 1,575,149 elements. Wide exceeded it on zero. The fused operator
classification remains provisional. The paired run failed on the
legacy path. After the default switch, the standard command with the
QW4-10 overlay passed 151 tests, with zero memcheck errors across 107 tests.
All 28 accuracy rows passed on each of the seven distinct fixtures above.
The recorded digests matched the corresponding entries from the earlier
paired run, including the repeated T16 seed 92311. The tests cover synthetic
operator inputs only. Per-request activation and cache gradients under batch
changes do not establish invariance of parameter reductions across microbatches
or tensor-parallel partitions.

### Integrated projection backward

The local CUDA weight gradient uses 32 by 64 output tiles, promotes inputs
to FP32 and retains the shared kernel's 32-element K steps. It reads the
transpose through strides and rounds to BF16 on store. Unusual gradient
views are compacted before transposing. Forward and cache arithmetic are
unchanged. The original 64 by 64 FP32 projection remains the benchmark
reference. In the paired trial dictionaries, `wide` denotes that reference
and `integrated` denotes the actual operator.

For same-device regression checks set `PLE_COMPARE` to a previous default
accuracy JSON from the same PyTorch build. Set `PLE_SWEEP=1` to run masked
two-request cases with random output and history gradients across three
seeds and seven token counts. Each trial compares gradient and output bytes
before timing. The sweep measures retained-graph backward on synthetic inputs.

On H100 NVL the integrated run passed 159 tests, including 115 under
Compute Sanitizer with zero errors. All 111 P0 digests matched. For two
masked requests at H2048, median backward wall time across seeds 92314
through 92316 (24 samples per seed, four warmups) fell from 8.945 to
7.636 ms at 2,048 tokens. At one token it moved from 1.387 to 1.391 ms,
with no consistent speedup. A separate single-request, unit-gradient
profile at 2,048 tokens measured 7.506 ms integrated and 3.985 ms native.
These are retained-graph microbenchmarks, not end-to-end training rates.

### Short forward projection

For one through 16 tokens, contiguous [T,2048] rows and contiguous
[8192,2048] or [2048,2048] weights, the shared FP32 kernel reads the
transposed weight through strides. The fixed tile is 16 by 64 with K step
32, four warps and four stages. Longer or unsupported layouts keep the
original FP32 path. A BF16 dot candidate changed FP32 bytes and was excluded.

On H100 NVL the checked forward took 523.2 versus 599.5 microseconds at
one token and 519.6 versus 601.8 at 16. These are medians of three seed
medians (92314 through 92316, six warmups, 40 samples), excluding hashing.
The final suite passed 165 tests with 121 under memcheck and zero errors.
The sampled CUDA output and history hashes matched the earlier CUDA replay.
CPU eager versus CUDA maximum absolute differences were 0.015625 for the
residual and 0.03125 for history. This is a cross-backend diagnostic.

The [H100 measurements](evidence/qwen4_ple/h100-wide/timings.csv) separate
the original projection profile, paired forward runs and masked two-request
backward runs. In the initial profile, candidate means the BF16 tree and
wide means the FP32 path. In the forward comparison, old uses the original
FP32 GEMM and new includes short-token dispatch. For backward, wide is the
original FP32 gradient and integrated is the 32 by 64 kernel. The medians
are per seed. Use the median across seeds for each implementation.

Run the comparison in a separate process from the repository root because
it temporarily replaces the projection function. The script writes forward.json
in the current directory. The backward sweep runs with PLE_SWEEP=1.

```bash
PYTHONPATH=. python docs/operators/evidence/qwen4_ple/h100-wide/compare_forward.py
```

### Fixed-layout CUDA graph replay

Construct and warm up `PLEDecodePlan(weights, lengths, heads)` outside capture
on the capture stream. Keep the plan, weights, frozen table and static input
storage alive through the last replay. Use one in-flight call per plan. Rebuild
and recapture when the layout changes. The plan prepares offsets, scratch space
and the address directory up front. Pinned host shards must be CUDA-mappable.
A GPU gather reads them on a side stream and rejoins before projection.

Inspect the per-ID CUDA flags (`invalid_ids`) before accepting output or updating
cache history. Invalid IDs produce zero embeddings and set the corresponding
flags. The checked eager API still raises synchronously. This inference plan
covers local placement only. Distributed routing and runtime registration remain
outside the operator.

The graph regression `test_graph_replay_matches_full_prefill_across_tiles`
compares a full training forward with repeated graph replays at chunk sizes
1, 15, 16 and 17. Each replay updates hidden rows, IDs and mask in place and
feeds the previous history back into the graph. It checks every output and
the final nine history rows byte for byte. This test postdates the PCIe run below.

### Review validation on H100 PCIe

With PyTorch 2.8.0+cu129, Triton 3.4.0 and the pinned QW4-10 overlay,
`QW4_10_HANDOFF=1 bash scripts/validate_qwen4_ple_cuda.sh` passed 172 tests.
Compute Sanitizer reported zero errors across a 128-test subset. All three
accuracy fixtures passed unchanged thresholds. Separate byte comparisons cover
prefill versus cached chunks across the 16-token dispatch boundary and graph
replay across three local placements. Runtime fold lengths and request counts
avoid compiling a new reduction for each packed shape. Repeat the byte checks
on each target architecture before deployment.

The subsequent cache reuse regression also tracks `_silu_backward`. Its
element count is a runtime argument. The test changes packed token counts
across a 256-element block boundary and checks the cache size of each of
the four backward kernels. The PCIe results above predate this addition.

The early A40 and NVL BF16 tree timings describe the historical implementation.
Compare optimized FP32 against baseline FP32 within the same GPU and workload.
The SXM timings are historical measurements, not PCIe replay benchmarks.

### SiLU cache reuse validation on H100 80GB HBM3

On top of `9f669957`, the revised cache test reproduced the original failure
on the unchanged kernel. Moving from two to three tokens grew the SiLU cache
from one to two entries. With runtime `SIZE` and specialization disabled for
that argument, all four caches stayed at their warmed sizes across token counts
2, 3, 5, 7, 16 and 1.

Using PyTorch 2.8.0+cu129 and Triton 3.4.0, the standard runner with
`QW4_10_HANDOFF=1` passed 182 tests, including the graph replay checks.
Compute Sanitizer 2026.1.1 reported zero errors over a 137-test subset.
All 111 digests from the three accuracy fixtures matched both the original
kernel revision on the same GPU and a repeat of the patched run.

For seeds 92311 through 92438, calling `qualify("cuda", 8, 16, seed)` under
`controlled("cuda")` passed all 28 checks per seed at the existing thresholds,
including all five gradients discussed in the CPU diagnostics. This sweep
covers the default CUDA profile. The eager BF16 gate still shows the CPU
rounding differences documented above.
