# Muse KV head ownership and gradients

The WS2 boundary covers local Q/K/V/gate `det_gemm` projections and the
`attention_global`, `attention_local`, `output_gate_global` and
`output_gate_local` nodes in [#501](https://github.com/RL-Align/RL-Kernel/issues/501).
The projection uses the existing `fixed_leaf_linear` primitive and deterministic
TP collectives. It does not import the separate TP tree proposal. In the
full model F2 supplies `qk_norm` and local `rope_local`. See the
[global](global-gated-attention.md) and [local](local-gated-attention.md)
contracts for the single-device arithmetic.

| Physical TP | Local Q | Local KV | Ranks per KV head | Unique K or V channels per rank |
| --- | --- | --- | --- | --- |
| 1 | 32 | 2 | 1 | 256 |
| 2 | 16 | 1 | 1 | 128 |
| 4 | 8 | 1 | 2 | 64 |
| 8 | 4 | 1 | 4 | 32 |

Logical Q head h uses KV head floor(h / 16). The TP group's rank order
defines contiguous Q ranges. The optional deterministic replica group
must contain exactly the contiguous TP ranks for one KV head in order.
Omitting it gathers across TP and selects the owning ranks before
addition. TP1 also accepts `KVHeadLayout()`. Use the default 64 MiB
collective capacity or larger. Canonical TP is always 8, including when
physical TP is 1. An explicit conflicting setting is rejected.

The following model example assumes that F2 is also installed.

```python
from rl_engine.distributed.algorithms.kv_head_layout import KVHeadLayout
from rl_engine.models.muse_glimmer.kv_head_replication import project_qkvg
from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope
from rl_engine.ops.attention.gated_attention import global_gated_attention

layout = KVHeadLayout(tp_collective)
q, k, v, gate = project_qkvg(hidden, (wq, wk, wv, wg), layout=layout,
                             kv_storage="column", backend="cuda")
q, k = qknorm_scaled_rope(q, k, is_local=False, backend="cuda")
y = global_gated_attention(q, k, v, gate, cu, max_length,
                           layout=layout, backend="cuda")
```

Use packed BF16 hidden [T, 6656] and output-major BF16 weights.
Q and gate each have 4096 / TP rows. Use `column` for 256 / TP K/V
rows and `kv_replicated` for 128 rows per local KV head. Replicated
rows must already agree. No-grad rollout can use complete replicas
directly. Training computes disjoint channels and gathers complete
heads **before** normalization. For local layers supply absolute token
positions and the shared RoPE table to F2 and call
`local_gated_attention`. Pass the same layout to cache writes, paged
attention and `LocalKVCache`. Cache pages are [16, local KV, 128].
The packed differentiable API must be entered by all ranks with matching
batch boundaries, backend, gradient requirements and storage convention.
On the packed TP path, each rank validates the layer kind, global
options, lengths and backend locally. CUDA also requires 16-byte aligned
Q/K/V and a 4-byte aligned gate. A rank that fails these checks still
sends a fixed 40-word header with an invalid flag. Every rank rejects
the call before any shape-dependent attention work.
Up to 32 offsets travel with a fixed-size training header. A single
sequence copies both offsets directly from the device and validates
the exact pair [0, T] after the exchange, even when all ranks agree.
Larger batches compare the full offset tensor after agreeing on its
length. Only immutable pinned host templates are cached. Every single-layer call
checks the actual inputs and participates in the exchange. Paged rollout
is local. Checkpoint conversion, replica weight validation,
O projection, CP and framework-specific bindings are separate operations.

The local inference ring appends consecutive tokens to its private
storage. It checks capacity and overlap, then copies one or two contiguous
runs at the wrap point. The ring needs no slot sort or device-to-host
validation. Arbitrary external slot mappings still use the checked
write API. The attention dispatch, page origin and 512-token chunk
boundaries are unchanged.

## Sharing packed boundaries across layers

For a sequence of local attention operations with identical packed
boundaries, all ranks can enter one explicit scope.

```python
from rl_engine.ops.attention.gated_attention import packed_attention_stack

with packed_attention_stack(cu, limit, layout=layout, backend="cuda") as attend:
    a = attend(q0, k0, v0, gate0, local=True)
    b = attend(a.view_as(q0), k1, v1, gate1, local=False)
loss = b.float().sum()
loss.backward()
```

Entry clones and validates the offsets once and checks the maximum
length, backend and topology. Updating the caller's offsets does not
change this batch. Start a new scope for each new microbatch. Each call
validates its actual Q, K, V and gate locally. At exit all ranks compare
the layer count and an exact six-bit record per call (four gradient
flags, local/global, grad mode). The limit is 320 calls per TP scope.
There are two fixed header exchanges for the scope, plus one offset
exchange for more than 32 boundaries. No pointer or digest is used to
decide whether a rank may skip a collective.

All ranks must reach exit before backward. Failed scopes cannot backpropagate.
Restrict the scope to local work. In particular, do not interleave TP
projections or other collectives inside it, since a local validation
failure has to rendezvous at exit. Use the single-layer API when a
decoder interleaves such operations. Both paths use the same FP32
replica reduction in backward.

## Backward order

Each group of four Q heads folds eight canonical query chunks. For a
logical KV head combine the four resulting FP32 roots as
`(r0 + r1) + (r2 + r3)`. TP1/2 finish this in the kernel. TP4 emits
pairs and TP8 emits individual roots. Replica reductions use FP32 before
the final dK scale and BF16 dK/dV stores. This completes the head
gradient before F2 backward. The subgroup sum may overwrite the packed
FP32 staging buffer. Caller-owned gradients are never overwritten. If
both K and V are frozen on all ranks the replica fold is skipped. The gather VJP then takes the corresponding
channel slice. This VJP requires the matching attention backward and
must not be used as a general differentiable gather.

Each rank contributes only its unique channels to dX. The 32-term leaves
accumulate in FP32 and round to BF16. Each internal merge, including
the balanced rank merges, rounds to BF16. The canonical
fixed-leaf BF16 tree runs separately for Q, K, V and gate. Add the four
results in that order in FP32, then cast once to BF16. Split only dX
rows to fit transport capacity. Replicated dW concatenates disjoint
rows in rank order. No additional replica sum or TP multiplier applies.

## Reproduce on SM90

Build the CUDA extension with the F3 and F4 kernels and without fast
math. Run from the repository root. On a shared filesystem use separate
Triton caches for concurrent compiler processes.

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
python -m pytest -q tests/models/muse_glimmer/test_kv_head_replication.py tests/distributed/tp/test_kv_head_layout_tp.py tests/ops/attention/test_*gated_attention*.py
runner=tools/validation/models/museglimmer_kv_tp.py
for n in 1 2 4 8
do
  torchrun --standalone --nproc-per-node="$n" "$runner" --full
done
torchrun --standalone --nproc-per-node=4 "$runner" --full --subgroup
torchrun --standalone --nproc-per-node=8 "$runner" --full --long --bench --trace --trace-dir traces
torchrun --standalone --nproc-per-node=8 "$runner" --full --long --bench --trace --trace-dir traces --subgroup
```

The standalone projection test feeds the same raw projected Q/K tensors
to the sharded and unsharded operators. Pass `--with-f2` with `--full`
to include the F2 normalization and local RoPE from #589. Only this
optional test imports those modules. The F2 Triton path requires
`enable_reflect_ftz` support, tested with Triton 3.7.1.

`--trace` runs a separate forward and backward profile on all ranks.
`--trace-dir` also exports a compressed rank 0 Chrome timeline and
per-rank kernel counts for each attention kind, backend and transport.
The runner compares all four gradients and the output of each profiled
call with the warm run. Timings exclude the profiler.

The runner compares bytes with the unsharded path, checks packed
attention and its four gradients against FP64 using the WS1 thresholds,
and compares both projection layouts against four independent single-device
projections with explicit dX addition. The ring crosses 2048 and wraps
by 4098. The long case crosses the 64 MiB four-lane dX boundary at
1261 tokens. Timings cover packed forward including input checks.
At 2048 tokens both masks are causal, so native SDPA with GQA and
sigmoid gate is the baseline for both. Report the median of ten
slowest-rank samples after three warmups. Profiling is a separate pass.
With a replica subgroup the job also times dK/dV packing, FP32 fold,
dK scaling and the final BF16 stores against the same steps with NCCL.
