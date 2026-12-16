# Token Embedding

The embedding operator maps integer token ids to their hidden-state rows, the first
layer of the Qwen3/Llama stack. It is a **WS1 ground-truth reference** (issue #108):
a pure-PyTorch definition of the "correct answer" that downstream fused CUDA/Triton
kernels are validated against.

- **Embedding** (`NativeEmbeddingOp`): `out = weight[token_ids]`, a plain row gather.

For Qwen3-8B the table is the input embedding `[vocab=151936, hidden=4096]` and is
**independent** from the lm_head weight (`tie_word_embeddings=false`); the two weights
are not shared.

## Entry Point
```python
from rl_engine.runtime.registry import kernel_registry

embedding = kernel_registry.get_op("embedding")

h = embedding(token_ids, weight)   # [B, S], [vocab, hidden]  ->  [B, S, hidden]
```

The op exposes the WS1 dual-path contract:

- `forward(...)` gathers in the weight's native dtype, casts the gathered rows back to
  the weight dtype (Axis-B accuracy candidate / dtype-behavior path).
- `forward_fp32(...)` uses native-dtype gather, then upcasts the result to fp32 (the
  ground-truth golden path).

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| PyTorch fallback | `NativeEmbeddingOp` | None | fp32 ground-truth reference; CPU and any GPU. |
| CUDA SM90 (H200/Hopper) | `SM90EmbeddingOp` | `_C.embedding_sm90_forward` | Single-card batch-invariant forward backend; deterministic duplicate-id backward in the wrapper. |
| Ascend NPU | `AscendEmbeddingOp` | `_C_npu.embedding_ascend` | Batch-invariant Ascend C forward (pure row copy); reuses the SM90 op's deterministic sorted-segment backward. |
| Triton | `TritonEmbeddingOp` | `_embedding_fwd`, `_embedding_bwd` | CUDA gather with deterministic, atomic-free sorted-segment backward. |
| ROCm | N/A | N/A | Falls back to the PyTorch native reference. |

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `token_ids` | `[B, S]` (any shape) | integer | Index dtype; cast to int64 internally. Values in `[0, vocab)`. |
| `weight` | `[vocab, hidden]` | float (fp16/bf16/fp32) | Embedding table (Qwen3-8B `[151936, 4096]`). |
| output | `token_ids.shape + (hidden,)` | `forward`: weight dtype; `forward_fp32`: float32 | Gathered rows. |

Output dtype follows `weight` (the float operand); `token_ids` stay integer. Pure
function: no randomness, no in-place mutation, device/dtype follow the inputs.

## Dispatch Behavior

`kernel_registry.get_op("embedding")` resolves through the `OpBackend` priority map. On
CPU, ROCm, and CUDA devices without the SM90 extension, dispatch uses the PyTorch native op
(`PYTORCH_NATIVE_EMBEDDING`). On H200/Hopper-class builds that expose `_C.embedding_sm90_forward`,
the CUDA SM90 single-card batch-invariant backend is prepended and the native op remains
the fallback.

On `npu` the priority is:

1. `ASCEND_EMBEDDING` — `AscendEmbeddingOp` (batch-invariant Ascend C forward, bf16/fp16/fp32).
2. `PYTORCH_NATIVE_EMBEDDING` — `NativeEmbeddingOp` (fallback).

The Ascend kernel implements the same semantics as the SM90 CUDA kernel: a pure row
gather (`out[t, :] = weight[token_ids[t], :]`). Every token row is copied end-to-end by
exactly one AI-core block with a fixed tile size, so the copy sequence for a row depends
only on `hidden`, never on the token count or block assignment. Because the copy performs
no arithmetic, the Ascend output is **bitwise identical** to the CUDA kernel (and to the
PyTorch reference) for identical inputs at every supported dtype; the fp32-output path
upcasts the gathered rows afterwards, which is exact for bf16/fp16. The backward reuses the
SM90 op's deterministic sorted-segment dweight (stable-sorted ids, fixed addition order),
so duplicate-id gradients match the CUDA op bit for bit.

## Accuracy

Reference semantics (`forward_fp32`):

```python
out = F.embedding(token_ids.long(), weight).to(torch.float32)
```

- **Ground truth**: `forward_fp32` gathers in the native dtype, then upcasts to fp32.
  Because a gather is a lossless row copy, this is bitwise-identical to upcasting the
  whole table first, but it never allocates a multi-GB fp32 copy of the full vocab
  table for a tiny lookup; only the gathered rows are upcast.
- **Dtype path**: `forward` runs the same gather, then casts back to the weight dtype;
  it is bitwise-equal to `forward_fp32(...).to(dtype)`.
- **Lossless gather, no accuracy drift**: a row gather performs no reduction and no
  floating-point accumulation, so the result is **bit-exact** at every dtype. There is no
  Axis-B tolerance to calibrate; the gathered rows equal direct indexing exactly.
- **Axis A batch invariance**: each token's row is independent, so the output is
  bitwise-identical regardless of batch size or padding (`torch.equal`, `atol=0`).

## Performance Notes

The SM90 backend is a simple single-card forward gather for H200/Hopper builds. It is
not a TP/vocab-parallel integration path; downstream fused kernels carry their own
benchmarks and are measured against the PyTorch reference for correctness. Its backward
path is intentionally conservative: token ids are sorted, duplicate ids are reduced in
a fixed order, and only unique rows are written back. That avoids CUDA atomic-add
nondeterminism for repeated token ids at the cost of throughput.

## Tests

```bash
python -m pytest \
  tests/ops/embedding/test_embedding.py \
  tests/ops/embedding/test_triton_embedding.py \
  tests/ops/embedding/test_canonical_embedding.py \
  tests/backends/ascend/test_embedding_ascend.py -v
```

Covers: correctness vs direct indexing (bitwise), dtype paths, non-int64 id tolerance,
Axis-A batch invariance (slice + padding), input purity, gradient flow to `weight`
(including sparse-grad: unused rows stay zero), registry dispatch, and a GPU-only smoke
test at the real Qwen3-8B dims (`vocab=151936, hidden=4096`, boundary ids `0` and
`vocab-1`) that skips when CUDA or GPU memory is unavailable. Additional tests cover the
Triton sorted-segment backward and canonical logical-row ordering.

## Implementation Files

- `rl_engine/reference/embedding/embedding.py`
- `rl_engine/backends/shared/triton/embedding/embedding.py`
- `rl_engine/backends/cuda/embedding/embedding.py`
- `rl_engine/ops/embedding/canonical_embedding.py`
- `csrc/cuda/embedding/embedding_lm_head_sm90.cu`
- `rl_engine/backends/ascend/embedding/embedding.py` — Ascend deterministic op
- `csrc/ascend/embedding_ascend.asc` — Ascend C forward kernel
- `csrc/ascend/npu_module.cpp` — shared pybind entry for `rl_engine._C_npu`
- `rl_engine/runtime/registry.py`
- `tests/ops/embedding/test_embedding.py`
- `tests/ops/embedding/test_triton_embedding.py`
- `tests/ops/embedding/test_canonical_embedding.py`
- `tests/backends/ascend/test_embedding_ascend.py`

## Vocabulary-parallel embedding

Qwen3.6-35B-A3B has an input embedding table of `[248320, 2048]` and no configured
pad token. On TP=2 each rank can store 124160 rows. Both ranks provide the same
global token ids and receive the same activations. Every rank uses the same
`EmbeddingShardingSpec` to describe the partition. Pass `vocab_shard_bounds`
as a tuple of `VocabShardBounds` in TP rank order. The nonempty ranges must
cover `[0, padded_vocab_size)` without gaps or overlaps and may differ in size.

```python
from rl_engine.contracts.operators.embedding import EmbeddingShardingSpec, VocabShardBounds
from rl_engine.runtime.registry import kernel_registry

spec = EmbeddingShardingSpec(
    vocab_shard_bounds=(
        VocabShardBounds(start=0, end=124160),
        VocabShardBounds(start=124160, end=248320),
    ),
    real_vocab_size=248320,
    padded_vocab_size=248320,
)
op = kernel_registry.get_op("vocab_parallel_embedding", device=local_weight.device)
out = op(token_ids, local_weight, sharding=spec, tp_group=tp_group, token_mask=active)
```

The operator reads the rank and size from `tp_group` and checks that the group
has one member per shard. It selects `spec.shard_for_rank(tp_rank)` using the
rank **within that group**. For example, if the group contains global ranks
2 and 3, they own `[0, 124160)` and `[124160, 248320)` respectively.
The caller supplies the corresponding `local_weight` with `shard.size` rows.

Omitting `tp_group` selects TP=1 and requires a single shard even if a default
process group exists. All TP ranks must agree on the partition, ids and optional
boolean mask. An active id must be inside the real vocabulary. A masked position
emits zero and contributes no weight gradient, even when its id is negative or
points into the padded tail. An active id of zero gathers row zero normally.

Each rank keeps one slot per input position. For example, with two shards
`[0, 4)` and `[4, 8)`, global ids `[6, 2, 6]` map to `[-1, 2, -1]` on rank 0
and `[2, -1, 2]` on rank 1. A local id of `-1` produces an all-zero byte pattern.
For each active position exactly one rank supplies the row, so summing the bytes
copies that row to every rank and preserves signed zeros and NaN payloads.

Backward expects replicated upstream gradients. In the example, rank 1 adds
the gradients at positions 0 and 2 to its local row 2. Each owner accumulates
in flattened token order from positive zero in FP32 and casts once to the weight
dtype. The weight gradient stays on the owning rank.

The registry selects a concrete operator. Each constructor supplies its family
and local kernels to the shared `VocabParallelEmbeddingOp`.

| Registered operator | Local kernels | Implementation |
|---|---|---|
| `PyTorchVocabParallelEmbeddingOp` | `PyTorchKernels` | `rl_engine/reference/embedding/vocab_parallel_embedding.py` |
| `TritonVocabParallelEmbeddingOp` | `TritonKernels` | `rl_engine/backends/shared/triton/embedding/vocab_parallel_embedding.py` |

Both operators use the same `forward`. `_resolve_local_shard` selects the range
for this process. `_validate_and_flatten` checks the local weight and returns
`_FlattenedTokens` with `global_ids` and an optional `active_mask`.
`_to_local_ids` uses the range to map global IDs to local rows. The autograd function
calls `lookup_local` and combines the rows across TP ranks. The outer
`forward` restores the output shape.

For backward, the autograd function saves the local IDs, the matching
`reduce_local_grad_weight` implementation and a `LocalWeightSpec`. Its
`local_vocab_size`, `hidden_size` and `dtype` let the backend allocate the
weight gradient without saving the table itself.

The Triton forward reads the local shard using its strides. Backward stably
sorts local ids and uses the original token positions to read gradients directly.
Only the first position of each owned id in the sorted list writes its gradient
tile.

Run the partition checks and TP=1 and TP=2 parity tests from the repository root.

```bash
python -m pytest -q tests/contracts/operators/test_embedding_contract.py \
  tests/distributed/tp/test_vocab_parallel_embedding.py
```

The two-device tests select NCCL/RCCL on CUDA/ROCm and MCCL on MUSA. To benchmark
the full Qwen shape on two Hopper devices, run:

```bash
torchrun --standalone --nproc-per-node=2 -m benchmarks.distributed.benchmark_vocab_parallel_embedding \
  --device cuda --dtype bfloat16 float32 --vocab-size 248320 --hidden-size 2048 \
  --tokens 1 32 256 2048 8192 --modes forward backward forward_backward \
  --warmup 30 --iterations 100 --output artifacts/vocab-embedding-tp2.json
```

ROCm and MUSA default to PyTorch. To compare the shared Triton candidate with
PyTorch, use `--device cuda --backend triton` on ROCm or
`--device musa --backend triton` on MUSA. The benchmark
checks output and local weight gradient parity before timing. Providers alternate
order, and each latency sample includes the slowest rank. Backward-only timing
reuses a prepared graph. The JSON includes raw millisecond samples, their median
and standard deviation, and the maximum extra allocated bytes across ranks.
The ratio is PyTorch reference latency divided by selected-backend latency for
the same shards and inputs. When dispatch selects that reference, the benchmark
reports its timing once and a ratio of 1.

## Dense embedding limitations

- The `embedding` entry point gathers from a single local table. The
  `vocab_parallel_embedding` entry point handles global ids and TP communication.
- Token ids must be in `[0, vocab)`. The Triton fast path reports invalid ids
  asynchronously; use its explicit validator when the error must be raised at the call
  boundary.
- The deterministic SM90 backward is a reference path, not a tuned training kernel.
- The standalone operator has no logical-row metadata, so its deterministic guarantee is
  limited to a fixed flattened order. Cross-layout and cross-chunk invariance requires the
  canonical Qwen training wrapper and its logical keys.
