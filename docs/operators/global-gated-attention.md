# Global Gated Attention (Muse Glimmer)

Strict attention for the 13 global layers (3, 7, ..., 51) of `meta-models/Muse-Glimmer-30B`,
RFC #501 row **F4** (`global_gated_attention`): full causal grouped-query attention without
positional encoding, fused with the elementwise sigmoid output gate. The same arithmetic runs
in training, prefill (including chunked prefill) and decode, and the CUDA and Triton kernels
produce identical bytes. The normative definition is
[`docs/contracts/global-gated-attention.md`](../contracts/global-gated-attention.md).

```text
q [T,32,128] --\
k [T, 2,128] ---- causal softmax(q kᵀ / √128) v --> O_b --(× sigmoid(gate))--> y [T,4096]
v [T, 2,128] --/                                        gate [T,4096] --^
```

Inputs come from the F2 operator (`qknorm_scaled_rope`, global mode: Q/K normalized, Q times
3.87, no RoPE); `y` feeds `o_proj`. Node kinds covered from the #558 operator trace:
`attention_global`, `output_gate_global`.

## Entry points

```python
from rl_engine.ops.attention.gated_attention import (
    global_gated_attention,          # training, autograd
    global_gated_attention_forward,  # training layout, no autograd; save_aux returns O_b, lse2
    global_gated_attention_paged,    # prefill / chunked prefill / decode over a paged cache
    write_kv_cache,                  # copy new K/V rows into the cache by slot
)

y = global_gated_attention(q, k, v, gate, cu_seqlens, max_seqlen, backend="cuda")
write_kv_cache(k_new, v_new, k_cache, v_cache, slot_mapping, backend="cuda")
y = global_gated_attention_paged(
    q_new, gate_new, k_cache, v_cache,
    cu_seqlens_q=cu_q, block_table=block_table, seq_lens=seq_lens, max_seqlen_q=max_q,
    backend="cuda",
)
```

`backend` is required and is either `"cuda"` or `"triton"`; there is no automatic selection
inside the operator and no fallback. Through the registry,
`kernel_registry.get_op("global_gated_attention")` returns the CUDA backend on NVIDIA, the
Triton backend on ROCm and the PyTorch reference on CPU.

Split decode groups consecutive sequences into launches of at most 16384
query/chunk pairs. This caps FP32 partial buffers at 260 MiB per launch.
The limit excludes outputs, page metadata and allocator rounding. Rows with
no query do not contribute to the group maximum. Each live row keeps its
512-key chunks and ascending merge order.

### Sharing page metadata across layers

The raw call validates on every read. If several layers use the same page
mapping, prepare it once after the scheduler has finalized this step.

```python
from rl_engine.ops.attention.gated_attention import paged_attention_step

with paged_attention_step(
    cu_seqlens_q=cu_q, block_table=block_table, seq_lens=seq_lens,
    max_seqlen_q=max_q, num_pages=k_cache.shape[0], backend="cuda",
) as step:
    for q, gate, keys, values in layers:
        y = global_gated_attention_paged(q, gate, keys, values, metadata=step, backend="cuda")
```

Preparation copies the index tensors and validates the snapshot with one host
read. Later edits to the source tensors do not update it. Each layer checks
the query count, cache capacity, device, backend and tensor layouts. The caller
must keep the same logical mapping and physical pages live in each layer.
Do not mix raw metadata with the handle. It expires on scope exit. Start a
new scope for a new step or layout, including in-place changes to lengths.

Only the prepared reads for a fixed snapshot can be captured. Keep the scope
and buffers alive through the last replay. Preparation and separate KV writes
still synchronize. A captured graph cannot pick up a new snapshot.

## Backends

| Backend | Wrapper | Kernels | Notes |
| --- | --- | --- | --- |
| CUDA | `CudaGlobalGatedAttentionOp` | `_C.gated_attention_forward/backward/check_pages/write_kv_cache` (`csrc/cuda/attention/gated_attention.cu`) | `mma.sync.m16n8k16`, SM80+; NVIDIA only |
| Triton | `TritonGlobalGatedAttentionOp` | `rl_engine/backends/shared/triton/attention/gated_attention.py` | same arithmetic; NVIDIA and ROCm |
| PyTorch candidate | `NativeGlobalGatedAttentionOp` | `rl_engine/ops/attention/eager_gated_attention.py` | Pinned eager BF16 model |
| FP32 gold | `GlobalGatedAttentionGold` | `rl_engine/reference/attention/gated_attention.py` | Recomputes scores and softmax independently in FP32 |

## Tensor contract

| Argument | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `q` | `[T, 32, 128]` | BF16 | contiguous, packed sequences |
| `k`, `v` | `[T, 2, 128]` | BF16 | training layout; Q head `h` reads KV head `h // 16` |
| `gate` | `[T, 4096]` | BF16 | `gate_proj(input_layernorm(x))` |
| `cu_seqlens` | `[B + 1]` | int32 | starts at 0, non-decreasing, ends at `T` |
| `k_cache`, `v_cache` | `[pages, 16, 2, 128]` | BF16 | page size 16 only |
| `block_table` | `[B, max_pages]` | int32 | |
| `seq_lens` | `[B]` | int32 | KV length after this step; query `i` sits at `seq_len - q_len + i` |
| `slot_mapping` | `[T]` | int64 | `page * 16 + row`; unique live slots, negative slots skipped |
| `y` | `[T, 4096]` | BF16 | |

Everything else fails closed: other dtypes, head counts or head dimension; a window, softcap,
RoPE request, non-default scale or `sliding_attention` layer kind; malformed index tensors;
another page size; a missing CUDA extension symbol; Triton unavailable.

For paged attention and cache writes, use inference mode or tensors without gradients.
Write buffers must be disjoint from each other and the inputs. The batch limit is 65,535.
CUDA requires 16-byte alignment for K/V, caches and training Q. Forward-only Q without
saved state and the gate require 4-byte alignment. A contiguous view can violate these rules.

## Numerics

- Scores `S = q·kᵀ` on tensor cores (BF16 in, FP32 accumulate), scaled once by
  `fp32(128**-0.5 · log2 e)`; online softmax in base 2 over 64-key blocks inside 512-key
  chunks, both aligned to absolute key 0; block row sums are a fixed adjacent-pair fold; `P`
  is rounded to BF16 and `P·V` accumulates onto `acc · alpha`.
- Rows that see no key of a block or chunk keep their state by selection; chunks merge in
  ascending order. `o = div_rn(acc, l) + 0` (canonical zero sign), `O_b = B(o)`,
  `y = B(F(O_b) · sigmoid(F(g)))` with the sigmoid in FP32.
- Backward computes `dP` from the high and low BF16 terms of the gate gradient with
  respect to the attention output. The centered softmax derivative `ds` is also split
  into two BF16 terms. dQ visits key blocks in ascending order. dV uses the high term
  of `dO` alone. For each KV head, dK and dV combine FP32 partials in a balanced tree
  over eight query chunks, then over four groups of four Q heads. Only the roots are
  rounded to BF16.
- FP contraction is disabled in Triton; the CUDA kernels use `__f*_rn` intrinsics and the
  `ex2.approx.ftz`, `lg2.approx.ftz` and `div.rn.ftz` instructions Triton emits.

Deviations from the pinned eager model: the eager path normalizes `P` before `P·V`, rounds
`sigmoid(g)` to BF16 before the product and runs its backward matmuls in BF16; the strict path
keeps the sigmoid, `dP` and the centered residual in FP32.

## Verified properties (H20, SM90)

| Property | Test |
| --- | --- |
| CUDA == Triton for `y`, `O_b`, `lse2`, `dq`, `dk`, `dv`, `dgate` | `test_cuda_equals_triton` |
| Training == chunked prefill == decode over a shuffled paged cache, both decode schedules | `test_training_prefill_decode_agree` |
| Chunk and head-group order, FP32 intermediate sums | `test_kv_gradient_reduction_order`, `test_canonical_query_chunk_boundaries` |
| Batch invariance of outputs and gradients | `test_batch_invariance` |
| Zero sign independent of the role | `test_zero_sign_does_not_depend_on_the_role` |
| Accuracy against FP64 (contract section 9) | `test_accuracy_against_fp64`, see below |
| Repeatability, empty inputs, extreme gates, fail-closed | remaining tests |

The FP64 validation matrix is documented in contract section 9.2.
`test_dominant_key_gradient` covers loss of precision near a one-hot softmax.
`test_nearly_equal_key_gradients` covers cancellation between key gradients.
The profiler command checks the names of all ten F4 kernels for each backend, including
page validation, the backward passes and cache writes, and verifies that split decode matches training.

```bash
python -m pytest tests/ops/attention/test_global_gated_attention.py          # CPU
python -m pytest tests/ops/attention/test_global_gated_attention_gpu.py      # GPU
python tools/validation/operators/check_operator.py --op global_gated_attention \
    --candidate cuda --device cuda --dtype bf16 --batch 1 --seq 2 --check-grad
python -m tools.validation.operators.trace_global_gated_attention --out traces
python -m benchmarks.operators.attention.benchmark_global_gated_attention --out bench.json
```

## Implementation files

| File | Role |
| --- | --- |
| `rl_engine/contracts/operators/gated_attention.py` | contract constants, schedules, thresholds |
| `rl_engine/ops/attention/gated_attention.py` | public entry points, validation, autograd |
| `rl_engine/backends/shared/triton/attention/gated_attention.py` | Triton kernels |
| `csrc/cuda/attention/gated_attention.cu` | CUDA kernels |
| `rl_engine/backends/cuda/attention/gated_attention.py` | CUDA harness wrapper |
| `rl_engine/reference/attention/gated_attention.py` | FP64 / FP32 / eager references, judgment |
| `tests/ops/attention/test_global_gated_attention*.py` | CPU and GPU tests |
| `benchmarks/operators/attention/benchmark_global_gated_attention.py` | benchmark |
