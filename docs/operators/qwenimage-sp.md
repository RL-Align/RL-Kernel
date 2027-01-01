# Qwen-Image sequence sharding and arbitrary lengths

Implements the `sp_shard_gather` and `sp_arbitrary_length` work items in
[#386](https://github.com/RL-Align/RL-Kernel/issues/386). Image tokens and their
three-axis RoPE positions are partitioned together across sequence-parallel (SP)
ranks; gather restores the original token order. Text tokens and prompt metadata
remain replicated.

## Usage

```python
from rl_engine.distributed.algorithms.sequence_parallel import (
    gather_sequence,
    shard_image_sequence,
)

local_image, local_positions, layout = shard_image_sequence(
    image, image_positions, group=sp_group
)
restored_image = gather_sequence(local_image, layout, group=sp_group)
restored_positions = gather_sequence(
    local_positions, layout, dim=0, group=sp_group
)
```

For batched positions (`[B, S, 3]`), use `dim=1` when gathering positions.
The full image sequence is needed before CFG combine, scheduler updates, and
`logp` computation.

## Input and partitioning

| Tensor | Shape | Requirements |
| --- | --- | --- |
| Image | `[B, S, C]` | FP32 or BF16, nonempty; replicated across SP ranks |
| Positions | `[S, 3]` or `[B, S, 3]` | Same device as image; no gradients |
| Gather input | Local sequence dimension | Same dtype and non-sequence dimensions across ranks |

Input tensors may be noncontiguous. Returned shards and gathered outputs are
contiguous. Original position values and dtypes are preserved. Integer position
tensors are supported; differentiable gather supports FP32 and BF16.

Each rank `r` owns a contiguous interval of width `ceil(S / SP)`, clipped to
`[0, S)`. For `S=6889`, `SP=4`, local compute lengths are
`[1723, 1723, 1723, 1720]`. Empty shards are supported when `S < SP`.

Only communication buffers are padded to equal lengths. Gather concatenates
ranks in order and removes the padded tail. Computation sees the original
image rows and their global RoPE positions.

The implementation uses `TorchDistributedDeterministicCollective` over
CUDA/NCCL or CPU/Gloo. SP sizes 1, 2, 4, and 8 are supported. Distributed tests
cover SP=1/2/4; SP=8 has layout-level test coverage.

## Autograd and correctness

Both operations support first-order autograd:

- **Shard backward:** all-gather the disjoint local gradients to each input replica.
- **Gather backward:** sum output gradients across SP ranks using the balanced
  rank tree, then reduce-scatter to the owning shards. BF16 contributions are
  accumulated in FP32 and cast back at the output.

For SP=4, the gradient reduction order is `(g0 + g1) + (g2 + g3)`.
All ranks participate in backward. A full loss computed independently on every
rank contributes once per rank; the caller controls loss normalization.

Forward sharding and gathering preserve tensor bytes, including BF16/FP32 values
and position metadata. Tests compare against independent CPU indexing and known
gradient values.

## Row-wise operators on image shards

Implements `sp_rowwise_ops` in [#386](https://github.com/RL-Align/RL-Kernel/issues/386).
Every operator except attention works on single tokens, so its forward runs on
a shard without changes. The parameter gradients sum over tokens. They must be
folded in the single-GPU order: adding per-rank sums rounds differently.

```python
from rl_engine.distributed.algorithms.sequence_parallel import SequenceShard, sequence_sharded

shard = SequenceShard(layout, sp_group)
keys = shard.logical_keys(batch, device)  # global token positions
with canonical_backward_session() as session:
    table = replicated_silu_projection(temb, ...)  # one row per request: outside
    with session.sequence_shard(shard):
        y, gate = sequence_sharded(adaln_modulation, (x,), (table,), shard=shard)
        qkv = qkv_op(y.flatten(0, 1), weight, bias, logical_keys=keys, parameter_id=name)
    loss.backward()
```

| Gradient | Operators | Mechanism |
| --- | --- | --- |
| Weight, bias, gain | `img_in`, `proj_out`, QKV, Q/K RMSNorm, attention output, MLP | `session.sequence_shard`: the session gathers rows, upstream gradients and logical keys over the SP group, then runs the operator's reducer |
| Per-sample condition | AdaLN modulation, final modulation | `sequence_sharded`: backward gathers the rows and runs the operator's backward on the whole sequence |
| Input rows | All, and RoPE | Local; no communication |

Rules for callers:

- Every rank gets the complete gradient. Do not sum parameter gradients over SP.
- Keep operators on replicated rows (text, timestep, modulation projection)
  outside `session.sequence_shard`. Each rank has all of those rows already.
- Logical keys and RoPE positions are global. Values that restart at zero on
  each rank give other bytes.
- `sequence_sharded` takes row inputs `[B, S_local, ...]` and replicated inputs.
  Its first output holds rows. Other outputs (the AdaLN gate) are replicated,
  and the gradient that reaches them must be complete on every rank.
- Every rank needs at least one token.

Cost of the parameter gradients of one block:

| | SP 1 | SP 2 | SP 4 |
| --- | ---: | ---: | ---: |
| Backward of the test block (ms) | 263 | 216 | 191 |
| Speed-up over one GPU | 1.00x | 1.22x | 1.38x |
| Gathered per block, whole sequence (MiB) | 0 | 796 | 796 |
| Received per rank and block (MiB) | 0 | 398 | 597 |
| Gather time per block (ms) | 0 | 3.3 | 3.9 |

B200, NCCL, 4096 tokens, BF16, batch 1, mean of 10 runs, slowest rank. The test block
also holds the image input, final modulation and output projection, an elementwise
stand-in for attention and a plain gate residual; the per-block gather rows leave those out.

The gather takes about 2% of backward. The limit is compute: every rank folds the
complete weight gradients, so most of backward does not get faster with SP.

```bash
torchrun --standalone --nproc-per-node=4 \
  -m benchmarks.distributed.benchmark_qwenimage_sp_rowwise --tokens 4096
```

## Validation

Run from the repository root using pytest (without `torchrun`):

```bash
OMP_NUM_THREADS=1 NCCL_DEBUG=WARN python -m pytest \
  tests/distributed/sp/test_sequence_parallel.py \
  tests/distributed/collectives/test_transport_deterministic_collective.py -q
```

Coverage includes Gloo/NCCL on SP=1/2/4, FP32/BF16, `B=1/2`, noncontiguous
inputs, subgroup ranks, empty shards, padded-buffer poisoning, byte-exact
round trips, and forward/backward gradients. CUDA cases cover `C=3072` and
sequence lengths 4096, 6032, and 6889.

Recorded validation (2026-11-15): **65 passed** (26 SP tests, 39 collective
regression tests) on **4× A100-SXM4-80GB**, Python 3.11.10,
PyTorch 2.9.0+cu130, CUDA 13.0, NCCL 2.27.7.

Row-wise operators:

```bash
OMP_NUM_THREADS=1 python -m pytest tests/distributed/sp/test_sequence_shard.py \
  tests/distributed/sp/test_qwenimage_sp_rowwise.py -q
```

The first file needs no GPU. The second compares every node output, input gradient and
parameter gradient with one GPU at 4096, 6032 and 6889 tokens (BF16, SP=2/4, NCCL).
On one GPU, its Gloo cases run 4096 tokens with all ranks on that GPU.

## Benchmark

```bash
OMP_NUM_THREADS=1 NCCL_DEBUG=WARN torchrun --standalone --nproc-per-node=4 \
  -m benchmarks.distributed.benchmark_sequence_parallel \
  --dtype bf16 --batch 1 --output artifacts/qwenimage-sp/sp4-bf16.json
```

For a CPU smoke test:

```bash
OMP_NUM_THREADS=1 python -m benchmarks.distributed.benchmark_sequence_parallel \
  --device cpu --hidden 8 --seq-lengths 7 --warmup 1 --iterations 2
```

Mean wall time (ms) on the A100 setup above, `B=1`, `S=6889`, `C=3072`,
BF16; 5 warmup and 20 measurement iterations. Times include collective setup.

| SP | Gather | Gather forward + backward |
| --- | ---: | ---: |
| 1 | 0.057 | 0.121 |
| 2 | 1.283 | 3.268 |
| 4 | 1.663 | 4.849 |

The benchmark also measures sharding and writes per-shape timings, hardware,
runtime, backend, and source metadata to JSON.
