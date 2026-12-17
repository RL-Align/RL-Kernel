# Muse vocabulary-parallel selected log probability

This WS2 operator distributes the `lm_head`, `logit_softcap` and `logprob`
nodes in [#501](https://github.com/RL-Align/RL-Kernel/issues/501).
[WS1](lm-head-softcap-logprob-local-proposal.md) defines their rounding points.

```python
from rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp import vocab_parallel_softcap_logp

logp = vocab_parallel_softcap_logp(hidden, weight_shard, global_ids,
                                   collective=tp_collective, backend="cuda")
```

Use a deterministic TP group of size 1, 2, 4 or 8 in logical vocabulary
order. TP1 also accepts `None`. Use BF16 hidden activations [..., 6656],
BF16 contiguous-row shards [202752 / TP, 6656], and int32 or int64 global
ids [...] on the same device. Multiples of 32 are supported for smaller
test widths. The result is replicated FP32 [...]. The untied head has no
bias. Supply the same rows, ids, grad mode, gradient requirements and
upstream gradient on every rank. All ranks must participate in backward.
The fixed-size header checks row counts and gradient flags. At TP8
with CUDA IPC and an NCCL process group, gather this header via NCCL
with up to 320 exact int64 ids. Other transports retain the 256-id
header. All peers exchange the same size even on invalid inputs.
Larger batches compare ids in bounded chunks after all ranks agree
on the row count. The operator
does not compare every activation or copy of the upstream gradient.
A group size of 8 is the canonical layout even at smaller physical TP.

## Forward

Only rows 0 through 202047 contribute. The last 704 padded weights may
contain NaNs and receive zero gradient. The owning rank selects the
target. Other ranks use a local sentinel after global range validation.
The projection, multiplier, division by 20, tanh and multiplication by 20
each end with a BF16 store. One 128-column tile emits its FP32 maximum,
target-excluded exponential sum and selected score. Gather these triples
in rank order, drop fully padded tiles and apply the WS1 global maximum
and ascending tile fold. A single IPC gather preserves interleaved
[tiles, 3, rows] storage. Both merge kernels read these planes directly
without a transpose. No rank gathers dense logits or other weights.
At TP8 the CUDA IPC transport uses one CTA for gathers up to 256 KiB.
For 1 to 13 token rows, when staging capacity permits, extend only the
statistics packet to 16 rows to trigger the parallel copy. Discard the
extra lanes after the independent row merges. Neither GEMM, target IDs,
projection caching nor the order of tile contributions changes.
For TP8 with CUDA IPC, NCCL, D=6656 and 257 to 320 rows, emit all
rows in one launch and exchange one packet if staging capacity permits.
The packet occupies 198 × 3 × rows × 4 bytes per rank. Otherwise use
the original 256-row schedule. No forward reduction spans token rows.
On SM90, interleaved batches with 1024 to 2048 tiles and up to 320
rows stage one row per CTA. The exponentials and products run in
parallel. One thread still computes the maximum and then folds the
scaled sums and target scores in ascending order. Planar WS1 inputs
keep their original schedule. Triton uses a warp per 32 interleaved
rows with the same ascending tile order.

SM90 CUDA loads each hidden tile once for 128 vocabulary columns.
Both 64-column halves retain their own statistical trees. On the SM90
Triton shard path with D=6656, a K step loads 64 elements. It continues
the same FP32 accumulator through all MMA operations in increasing K
order. Neither path uses split-K.

## Backward

For differentiable SM90 TP2/4/8 calls, retain the first BF16 projection
store before multiplying by the output scale. Each tensor covers one
forward launch and only real local columns. The bound is 16 MiB per rank per
live invocation, decided on the full padded width. At TP8, 257 rows
can retain at most 12.43 MiB. Across outstanding microbatches these
allocations add up. Set `cache_projection=False` for recomputation.
Larger inputs, TP1 and other architectures use the original deterministic
Triton projection. No cache is created for rollout without gradients.
The cache stays local and never enters a communication buffer.

Both paths replay the WS1 softcap transform in backward, including
the BF16 rounding of each operation. Use `-expm1(logp)` at the target to
retain the gradient near probability one. The BF16 chain rule and the
256-row accumulation order for local dW follow WS1. Cached shards with up to
two row blocks evaluate the elementwise softcap VJP once across all
real local columns. The one-block path writes dW directly. For two
blocks, one CTA computes each output tile from two independent FP32
products, adds them in row order with add.rn.f32 and stores BF16 once.
Longer uncached inputs retain the original FP32 dW staging buffer. The first
product overwrites its destination. Each later product is completed
before a distinct FP32 addition. CUDA uses an explicit round-to-nearest
add to prevent contraction into the final dot. HIP uses a separate add.
The empty batch zeros all dW rows, including padding.

A physical boundary can bisect a 16384-column WS1 dHidden product.
Every shard is wider than one block and every cut aligns with a 32-wide
GEMM step. On cached SM90 inputs with D=6656 and a multiple of 64 inner elements,
a dHidden tile produces 32 output columns. It walks 64 consecutive K
elements at a time in the same k16 order, without splitting the sum.
The next rank starts its GEMM with the exact unfinished FP32
accumulator. Summing two independent products at a cut would change
the result. Fold finished roots in global block order in FP32 and round
once to BF16. Unused slots never enter the sum.

For TP4/8 on the CUDA IPC backend with an NCCL process group and at
least 512 KiB per FP32 root, rotate the unfinished accumulators one rank
forward (rank zero ignores the wraparound buffer). Redistribute equal
contiguous slices of every completed root with all-to-all. Each rank
folds its slice locally in WS1 order and gathers the final BF16 pieces
with the deterministic collective. NCCL only copies data. No native
reduction is used. For just one row at TP8 and D=6656 on the same
transport, rotate only the unfinished FP32 prefix. This avoids a
208 KiB single-CTA gather while keeping the ordinary root gather.
Other shapes and transports use direct prefix and root gathers.

For 257 to 320 rows on TP8 with CUDA IPC and NCCL, the fixed header
also carries each rank's projection-cache preference. If any rank
opts out, all recompute. A single cached projection lets dHidden
process the tail in the same exchange as the first 256 rows. The
cache-free path still uses 256-row blocks for backward. In both
cases dW starts the second product at zero and adds the two completed
products before its only BF16 store.
The 64 MiB default collective capacity covers the Muse shape. This path
uses first-order autograd and does not implement CP or loss scaling.

## Reproduce

Build the CUDA extension for SM90 without fast math and run from the
repository root with the package on PYTHONPATH. The validation job also
constructs unpadded TP1 reference weights on each GPU.

```bash
python -m pytest -q tests/models/muse_glimmer/test_vocab_parallel_softcap_logp.py tests/ops/logprob/test_softcap*.py
for n in 1 2 4 8
do
  torchrun --master-addr=127.0.0.1 --master-port=29802 --nproc-per-node="$n" tools/validation/models/museglimmer_vocab_tp.py --full
done
torchrun --master-addr=127.0.0.1 --master-port=29802 --nproc-per-node=8 tools/validation/models/museglimmer_vocab_tp.py --full --long --bench --trace
```

The job compares raw bytes with unpadded TP1, checks concentrated
probabilities, split rollout, frozen inputs, poisoned padding, id errors
and row tails at 257 and 513. Use `--long` for 257 rows at hidden width
6656. At TP8 this also checks mixed cache preferences and the
1, 320 and 321 row cases. It compares three full-width rows with the independent
WS1 FP64 projection and normalization retaining the prescribed BF16
stores. The limits are 0.002 maximum absolute logp error and 0.02
relative L2 error for dHidden and each real dW shard. The optional
benchmark compares forward with local PyTorch matmul, softcap and
distributed log-sum-exp. It reports the median of ten per-sample
slowest-rank times after three warmups and peak allocated bytes above
inputs in MiB. The profiler reports actual forward kernels separately.
