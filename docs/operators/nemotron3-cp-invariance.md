# Nemotron-3 context parallelism

Use `Nemotron3CP` to partition a causal sequence into contiguous
shards for the [Nemotron-3-Nano BF16 geometry](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/tree/bf77c31).
Each rank owns its local tokens through Mamba, MoE and NoPE layers. The
arithmetic reference is a complete sequence on one rank. The backward
path spends additional memory and computation to retain its rounding order.

## Prerequisites

Install the Nemotron-3 NoPE GQA and Mamba-2 SSD operator changes together
with this module. Their public functions live in
`rl_engine.ops.attention.nope_gqa` and `rl_engine.ops.ssm.mamba2_ssd`.
The contracts and CPU layout checks can be used before the operators land.
The GPU paths import those operators at use and fail if they are missing.
No engine defaults or existing zigzag CP layouts change.

Select one NVIDIA SM90 device per process and initialize NCCL before
constructing a multi-rank plan. Create one process group per tensor lane.
Group rank is sequence order, from the first shard to the final tail.
With rank order `[replica, context, tensor]`, TP2×CP2 uses CP groups
`[0, 2]` and `[1, 3]` and TP groups `[0, 1]` and `[2, 3]`.
All processes create groups in the same order. The caller owns the
groups, projections and tensor-parallel layout.

## Example

Launch this example with `torchrun --standalone --nproc-per-node=2`
or four processes. Each device receives a distinct contiguous shard.
The example uses TP1 and the default NCCL group.

```python
import os
import torch
import torch.distributed as dist
from rl_engine.contracts.operators.mamba2_cp import HybridCPTopologySpec, Mamba2CPContract
from rl_engine.distributed.algorithms.nemotron3_cp import Nemotron3CP

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
try:
    spec = HybridCPTopologySpec(cp_size=dist.get_world_size())
    plan = Mamba2CPContract.from_length(550, spec)
    cp = Nemotron3CP(plan, device="cuda")
    start, end = plan.bounds(dist.get_rank())

    def local(heads):
        return torch.randn(
            1, heads, end - start, 128, device="cuda",
            dtype=torch.bfloat16, requires_grad=True,
        )

    q, k, v = local(32), local(2), local(2)
    y, lse = cp.attention(q, k, v)
    y.float().sum().backward()
    assert q.grad.shape == q.shape
    assert lse.shape == q.shape[:-1]
finally:
    dist.destroy_process_group()
```

Use `Mamba2CPContract(spec, offsets)` for explicit boundaries. A request
has one nonempty shard per rank, starts at zero and ends at its exact
length. Every interior cut must be divisible by 128. At CP2 the default
plan splits 550 tokens into 256 and 294. At CP4 it splits 1,000 into
256, 256, 256 and 232. A temporary transport buffer may be padded for
NCCL. The arithmetic sees only real tokens.

## State and gradients

- `cp.mixer(z, xbc, dt, conv_weight, conv_bias, dt_bias, a_log, d, gamma)`
  takes BF16 projected inputs of widths `64H`, `96H` and `H` with
  shape `[batch, local_tokens, width]`. Here `H = 64 // tp_size`.
  Slice x, B and C separately before concatenating local xBC. Each rank
  holds its own complete groups of eight heads. The result has z's shape.
- Rank zero starts a fresh sequence. Each rank passes one FP32
  `[batch, H, 64, 128]` SSM state and the last three raw BF16 xBC tokens
  to its successor. The reverse chain passes FP32 state and history
  gradients to the predecessor. The owner starts the convolution fold
  with the incoming partial, consumes the remaining taps in order and
  rounds once. A weight collective starts only after the reverse send.
- Each rank gathers the unrounded FP32 parameter contributions in
  sequence order. It reduces one row per logical chunk, sorted by
  `(request_id, chunk_start)`, then casts the final gradient. These
  gradients already cover the whole context group. A second CP reduction
  would multiply them by the group size.
- `cp.attention(q, k, v)` takes local BF16 `[B, heads, T, 128]` tensors.
  The query head count is `32 // tp_size` and each rank holds
  `max(1, 2 // tp_size)` KV heads. It gathers K and V in order and runs
  each local query block against its causal prefix. It returns BF16 output
  and a detached FP32 natural-log LSE. Backward gathers Q and dO, replays
  the full deterministic VJP in the same TP lane and returns only the local
  dQ, dK and dV. Combining independently rounded BF16 dK and dV would
  change the result. TP4/8 callers own any reduction for replicated KV.
- `cp.token_local(fn, x, *weights)` accepts a deterministic, stateless row
  function preserving the batch and time dimensions. Pass all differentiable
  parameters explicitly. Backward gathers inputs and output gradients, then
  replays the function on the complete logical token order. Use this for
  qualification when memory allows. The global replay can dominate runtime
  and memory at long lengths.

Call the same operators in the same order on every peer, with matching
batch layout, gradient requirements and process groups. Backward is
first-order only. The implicit request order is the common batch order.
For reordering or a canonical backward session pass one CUDA int64
`logical_keys` row per request with its nonnegative ID and origin.
IDs must be unique. Plan setup and explicit key validation synchronize
with the host. All peers must opt into the same validation path.

For different lengths use `packed_mixer(plans, z, xbc, dt, *weights,
logical_keys=keys)`. Each plan describes one complete request. Concatenate
its local shards along the token axis with no padding. Every request starts
from zero state on its first rank. Inside a shared canonical session use
globally distinct request and chunk keys. For attention call one plan per
request so no prefix can include another request.

## Reproduction

Rebuild `rl_engine._C` for SM90a after integrating the three changes.
Enable `KERNEL_ALIGN_FORCE_SM90=1` and `KERNEL_ALIGN_DET_GEMM_SM90=1`
for the build. Use deterministic FA4, the Triton SSD and router kernels,
CUDA RMSNorm and SM90 selected-token logprob. Run from the integrated
repository root with one GPU per process.

In the output head, the input gradient contracts over the full vocabulary
(`K=131072`). This exceeds the tiled GEMM tree's capacity. The CUDA scalar
kernel now walks the midpoint tree iteratively, preserving FP32 leaves of
up to 32 terms and BF16 rounding at every addition between children.
An older binary can overflow the device call stack here. The error may
surface in a later kernel or at synchronization. Check the installed
extension in a fresh process before launching NCCL.

```bash
export RL_KERNEL_DET_GEMM_BACKEND=sm90
python -m pytest -q tests/ops/gemm/test_det_gemm.py::test_scalar_tree_handles_vocabulary_width_and_uneven_splits
python -m pytest -q tests/distributed/test_nemotron3_cp_invariance.py
torchrun --standalone --nproc-per-node=4 -m pytest -q -s \
  tests/distributed/test_nemotron3_cp_invariance.py::test_multi_rank_nemotron
torchrun --standalone --nproc-per-node=4 \
  -m benchmarks.distributed.benchmark_nemotron3_cp \
  --tied-schedule --out artifacts/nemotron3/cp-hopper.json
```

Two processes exercise CP2. Four exercise CP2 with two independent
replicas, CP4 and TP2×CP2. The runner compares finite BF16 and FP32
integer views at 512, 550, 1,000, 1,024, 2,048 and 4,096 tokens. It
checks isolated forward and backward paths, packed SSD requests and a
full-width Mamba, MoE and attention sequence including the final norm,
131,072-way head, selected-token logprobs and parameter gradients. Inference
recomputes the scores without autograd. `--tied-schedule` also runs all
52 layer positions at the first length, sharing parameters by layer type.

The fixture uses synthetic inputs and weights, EP1, the SM90 top-six router,
128 local experts and a shared expert. It reads routing counts on the host
to launch the separate expert GEMMs. TP2 slices SSD groups, SSD parameters
and attention heads. Projections and other token-local functions are
replicated. This leaves independent checkpoint weights, fully sharded
projections, live training and serving engines and ROCm for separate tests.

Timing covers the isolated forward-plus-backward operators. Each sample
uses the slowest rank. The reference runs the direct TP1/CP1 operators
on every device. The reported rate counts one sequence per replica.
Memory is the maximum increase over live inputs across ranks. Named
CUDA stream intervals include waiting for peers and can overlap across
ranks. Their maximum medians cannot be summed into a communication total.
The hybrid correctness fixture is outside the timed region.

## Recorded runs

Look under `reports/experiments/nemotron3/` for the raw measurements.
The grid shows hosts × devices per host. Each GPU runs one process.
The long schedule uses tied weights at the first reported length.

| File | Grid | Device types | TP×CP | Cases | First length | Integration |
| --- | --- | --- | --- | ---: | ---: | --- |
| `nemotron3-cp-invariance-cp2-rebuilt.json` | 1×2 | H200 | 1×2 | 6 | 512 | `4990b9e4` |
| `nemotron3-cp-invariance-cp4-local.json` | 1×4 | H200 | 1×2, 1×4, 2×2 | 18 | 512 | `4990b9e4` |
| `nemotron3-cp-invariance-cross-node.json` | 2×1 | H100 NVL + H200 | 1×2 | 13 | 4,096 | `d35880d5` |
| `nemotron3-cp-invariance-local-cp2.json` | 1×2 | H100 NVL | 1×2 | 6 | 512 | `d35880d5` |

The JSON records a temporary integration commit. To reproduce its tree,
start with the listed attention revision, merge Mamba, then merge CP.
The final Git tree ID and the individual file hashes in the report
identify the inputs even when a new merge has a different timestamp.

| Integration | Attention | Mamba | CP | Git tree |
| --- | --- | --- | --- | --- |
| `4990b9e4` | `25c4eab3` | `eb9a3cc5` | `105a9f4b` | `42033445175ab2d9678ceadb1f27379f0ac191dd` |
| `d35880d5` | `85f1c6ec` | `d747c43b` | `e2011a4e` | `0d5f220a40bc250f010b010edbe68bfbdaac8531` |

The `d35880d5` results use the original extension. The `4990b9e4`
measurements use the iterative scalar GEMM and record the CUDA
extension digest and kernel source hash. Timings across different
runs include network and host load variation.
