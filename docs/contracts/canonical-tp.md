# Canonical tensor-parallel reductions

[Task 38 of RFC #642](https://github.com/RL-Align/RL-Kernel/issues/642)
assigns a fixed logical axis to a TP group. Each group member constructs
the same plan. The shard tuple is indexed by group rank. Here rank one
owns the beginning of the vocabulary.

```python
from rl_engine.distributed.algorithms.canonical_tp import CanonicalTP, TPShard

plan = CanonicalTP(
    shards=(TPShard(8, 20), TPShard(0, 8)),
    real_size=19,
    tile_size=4,
    group=tp_group,
)
stats = plan.vocab_stats(local_logits)
log_partition = stats.maximum + stats.sum_exp.log()
```

For this example both TP1 and TP2 use the five logical tiles starting at
0, 4, 8, 12 and 16. The last has three real values. Storage above the real
width is ignored, including entire extra padding tiles. The final merge
pads five partial sums to eight with positive zeros.

- `sum` takes FP16, BF16 or FP32 local values on the last axis and returns a
  replicated FP32 result. Both levels use the shared `ordered.sum` inner tree.
- `sum_tiles` takes FP32 partials, one per physical local tile. The caller
  controls each tile's arithmetic and masks unused lanes inside its last tile.
- `vocab_stats` first gathers tile maxima. Every rank uses the global maximum
  for exponentiation, then gathers and merges FP32 tile sums. Real logits
  must be finite. Transport never combines floating-point values.

These are explicit forward primitives for custom autograd implementations.
Pass the TP group only, with matching layout, row shapes and call order on
every member. A missing group gives single-process behavior. Internal
boundaries must fall on tile boundaries. The final storage extent can be
partial. Pin the tile width and arithmetic profile across comparisons.
This baseline exchanges padded tile buffers and has no hardware-specific
overlap or cross-device bitwise qualification.

```bash
python -m pytest -q tests/distributed/tp/test_canonical_tp.py
```
