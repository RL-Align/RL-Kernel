# Qwen-Image Ulysses joint attention

Implements the `sp_attention_ulysses` work item in
[#386](https://github.com/RL-Align/RL-Kernel/issues/386). The image is split over the
sequence-parallel (SP) ranks by rows. For the joint attention, the ranks exchange
rows for heads: each rank then holds the whole sequence for `H / SP` heads. After the
attention, the rows go back. No step adds or rounds, so the result has the bytes of
one GPU as long as the attention treats every head independently.

## Usage

```python
from rl_engine.distributed.algorithms.ulysses import ulysses_joint_attention

image_out, text_out = ulysses_joint_attention(
    (image_q, image_k, image_v),  # [B, S_local, H, D], this rank's rows
    (text_q, text_k, text_v),     # [B, T, H, D], replicated on every rank
    key_mask,                     # [B, T + S] or None
    attention,                    # attention(q, k, v, key_mask) -> [B, T + S, H / SP, D]
    layout,                       # SequenceParallelLayout of the image rows
    group=sp_group,
)
```

| Step | Image | Text |
| --- | --- | --- |
| In | all-to-all, rows to heads | each rank selects its heads, no communication |
| Attention | `[text, image]`, all rows, `H / SP` heads | same call |
| Out | all-to-all, heads to rows | all-gather over the heads |

- `layout` comes from `shard_image_sequence` (see
  [sequence sharding](qwenimage-sp.md)). Shards may have unequal lengths or be empty.
- The all-to-all sends exact row counts. There is no padding, neither in the buffers
  nor in the attention. Text padding stays in place and is described by `key_mask`,
  which goes to the attention unchanged.
- `H` is the number of heads on this rank. It must divide by SP. Qwen-Image has 24
  heads, so SP 1, 2, 4 and 8 work. With tensor parallelism, `24 / TP` must divide by SP.

## Backward

Backward is the same exchange in reverse: output gradients go to the heads, and the
gradients of Q, K and V go back to the rows.

**Rule for the replicated text.** The gradient of a text tensor is complete: every
rank holds the same bytes, the gradient of the sum of the losses of all ranks.

- Head selection: backward all-gathers the heads.
- Text output: backward selects the heads of this rank. It does not add.
- The sum over ranks happens once, in the backward of `gather_sequence` at the image
  loss. A full loss computed on every rank therefore counts once per rank, for image
  and text, at any depth. This is the convention of `gather_sequence`.

If the text output also added over ranks, each block would multiply the text gradient
by SP. Consequences for callers:

- Gradients of text-stream parameters are complete on every SP rank. Do not reduce
  them over SP. Image-stream parameters see only local rows and do need a reduction.
- A loss that reads a text output directly must pass in the gradient summed over the
  ranks. Qwen-Image has no such loss: the text output of the last block is discarded.

## Validation

Run from the repository root using pytest (without `torchrun`):

```bash
OMP_NUM_THREADS=1 python -m pytest tests/distributed/sp/test_ulysses.py -q
```

The reference is one rank with all rows and heads. Its attention is the merged
`joint_attn_softmax` between two matrix products that add in a fixed order. Output
and dQ, dK, dV of both streams are compared by bytes.

Coverage: Gloo at SP 1/2/4/8 and NCCL at SP 1/2/4, FP32 and BF16, padded text, poisoned
text padding, empty shards, subgroups, message sizes, and two stacked attentions with
the loss on every rank or on one. NCCL also covers 4096, 6032 and 6889 image tokens.

Final qualification with the fused `joint_attention_fused` kernel is open: that kernel
is not merged yet.

Recorded validation (2027-01-01): all 9 tests passed, the NCCL ones on 4x B200.

## Benchmark

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=4 \
  -m benchmarks.distributed.benchmark_ulysses
```

| SP | Image tokens | Ulysses, MB | All-gather, MB | Ulysses, ms | `gather_sequence`, ms | Plain all-gather, ms | Ulysses fwd + bwd, ms | `gather_sequence` fwd + bwd, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4096 | 26.0 | 37.7 | 0.28 | 0.92 | 0.22 | 1.30 | 2.70 |
| 2 | 6032 | 37.8 | 55.6 | 0.44 | 1.03 | 0.31 | 1.34 | 3.07 |
| 2 | 6889 | 43.1 | 63.5 | 0.43 | 1.15 | 0.54 | 1.30 | 3.18 |
| 4 | 4096 | 20.1 | 56.6 | 0.28 | 1.35 | 0.22 | 1.28 | 3.77 |
| 4 | 6032 | 29.0 | 83.4 | 0.32 | 1.42 | 0.37 | 1.36 | 4.25 |
| 4 | 6889 | 32.9 | 95.3 | 0.32 | 1.50 | 0.51 | 1.38 | 4.49 |

MB (10^6 bytes) is what rank 0 receives in forward. Times are the mean of 50 iterations on
the slowest rank, for data movement only: the attention is replaced by `q + k + v`.
4x B200 in one node, `B=1`, 256 text tokens, BF16, PyTorch 2.13.0, NCCL 2.29.7. Ulysses
includes the way back and the text output. The all-gather columns cover image Q, K and V
only. Backward goes to image Q, K and V only.

Ulysses receives 31-32 % fewer bytes at SP 2 and 65 % fewer at SP 4. In forward, a plain
all-gather is faster in three of the six cases. `gather_sequence` is slower than both; it
also validates sizes across ranks on every call.
