# Qwen4 frozen PLE parallel lookup

[QW4-35](https://github.com/RL-Align/RL-Kernel/issues/923) checks the embedding
bytes between n-gram hashing (QW4-10) and the PLE projections (QW4-11). The
training side uses VeOmni's row or row-and-column placement. The rollout
reference is one full BF16 vLLM host table (embedding TP size 1).

## Mapping IDs to local storage

Use globally offset token-major IDs, with the eight bigram heads before the
eight trigram heads. Never add offsets a second time. For Qwen4-35B-A3B the
valid interval is `[0, 160003086)`. Each lookup returns 128 BF16 values per head.

1. Round the vocabulary up to a multiple of 512, then divide by 128 checkpoint
   shards. Each span contains 1,250,028 rows. Use this stride for
   `shard, row = divmod(global_id, 1250028)`.
2. VeOmni pads **each shard** to 1,250,304 rows. Divide this height by
   `ple_parallel_size` to find the rows per owner. At PLE8, local row 156,287
   is followed by row 0 on the next owner. The next checkpoint shard starts
   on row owner 0 again.
3. In a persistent 2D mesh, each request needs every column slice. The rank
   table is indexed by **column, row** and contains process-group ranks.
   A stable destination sort groups requests for variable-size all-to-all.
   Reversing the splits and undoing the sort restores token, head and column
   order, including duplicates. Responses move as bytes without a reduction.

## Using the checks

The following example uses a loaded VeOmni n-gram module, its parallel state
and an independent vLLM readback. Each process must set the correct CUDA
device before using NCCL. All members construct the table and call the
checks in the same order. A rank with no requests supplies `[0, 16]` IDs.

```python
from rl_engine.distributed.algorithms.qwen4_ple import PLELayout, PLEParallelTable
from rl_engine.validation.distributed.qwen4_ple import verify_ple_lookup, verify_ple_placement

# VeOmni persistent 2D placement. Pass the live, frozen BF16 local weights.
mesh = state.extra_parallel_fsdp_device_mesh["ple"]
layout = PLELayout(
    ple_parallel_size=state.extra_parallel_sizes["ple"],
    ple_fsdp_size=mesh.size(0),
    rank_table=state.extra_parallel_2d_rank_table("ple"),
)
shards = tuple(
    module.ngram_embedding[f"shard_{i}"].weight.to_local()
    for i in range(layout.split_ngram_parts)
)
table = PLEParallelTable(layout, shards, group=state.extra_parallel_flat_group("ple"))

# Run at load or refit. Only group rank zero needs the full CPU weight.
report = verify_ple_placement(
    table,
    rollout_weight if table.rank == 0 else None,
    checkpoint_revision=checkpoint["checkpoint_revision"],
    expected_ple_sha256=checkpoint["ple_sha256"],
)

# Use the same global IDs on each side, before projection or sequence splitting.
# rollout_rows can also be captured separately in the vLLM worker and replayed.
rollout_rows = pinned_embedding.sync_lookup(ids).flatten(-2)
checked_ids = verify_ple_lookup(table, ids, rollout_rows)
```

For row-only placement use `PLELayout(ple_parallel_size=P)`, local shard
tensors and `state.extra_parallel_group("ple")`. For a single device use
`PLELayout(1)` and omit the group. The actual forward call is
`table.lookup(ids)`, returning `[T, 2048]`. This eager implementation reads
split counts on the host. It has no CUDA graph or trainable-table backward path.

The placement check reads the complete host table in numeric shard order
and compares each rank's owned rectangles by SHA-256. It includes the 498
global checkpoint padding rows and excludes the 276 extra runtime rows per
shard. The manifest follows QW4-04's `ple_sha256` format, a sorted JSON
mapping of HF tensor names to dtype, shape and SHA-256. Supply the digest
from the same independently verified checkpoint revision. Omitting the
digest only verifies agreement between placements. Allow time for two
reads of the approximately 41 GB host weight and a read of each local slice.
Rebuild the wrapper if a refit replaces the weight objects.

## Reproducing the tests

```bash
python -m pytest -q -rs tests/distributed/test_qwen4_ple_layout.py tests/distributed/test_qwen4_ple_parallel.py
```

The CPU tests use small full tables with poisoned runtime padding, signed
zero and NaN payloads. Two Gloo ranks exercise row sharding and four exercise
a permuted 2×2 mesh. The same suite runs NCCL on 2, 4 and 8 CUDA devices when
available. Check the skip summary for hardware coverage. The tests compare
with independent host indexing. A live vLLM check additionally requires
captured or synchronous lookup results for identical IDs. The comparison
rejects an all-empty run and reports the first differing group rank, token,
head and channel.

## Upstream interfaces

- [VeOmni n-gram layout and routing](https://github.com/ByteDance-Seed/VeOmni/blob/3336c403bc86e68927bbc1259571402333e0facb/veomni/models/transformers/qwen4_exp/modeling_qwen4_exp.py#L1577-L1742)
- [vLLM pinned CPU table and synchronous lookup](https://github.com/vllm-project/vllm/blob/b54c779b37790b38e34cbef70831eb5c1df1e553/vllm/models/qwen4_exp/common/ngram_embedding.py#L664-L887)
- [verl frozen PLE export and rollout streaming](https://github.com/verl-project/verl/pull/8825)
