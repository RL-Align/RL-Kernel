# Nemotron-3 Mamba-2 SSD mixer

This operator implements the part between the input and output projections
of the 23 Mamba layers in [Nemotron-3-Nano at bf77c31](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/tree/bf77c31).
It binds `mamba2_ssd_mixer` to `nemotron3.triton.ssd128.v1` on NVIDIA
SM90. Both directions use the in-tree Triton kernels. Missing dependencies
or unsupported geometry raise an error. Vendor packages are benchmark
dependencies only.

| Backend | Implementation | Scope |
| --- | --- | --- |
| CUDA | `rl_engine.backends.shared.triton.ssm` | BF16 training and rollout on SM90 |
| PyTorch | `reference_mamba2_ssd` | Independent accuracy checks only |
| ROCm | None | Unsupported by this binding |

The registry binds the CUDA mixer at engine construction for CP1 and
local TP1/2/4/8 layouts. The caller handles any cross-rank state exchange.
The registry never substitutes the reference or vendor implementation.

## Calling the operator

```python
import torch
from rl_engine.contracts.operators.mamba2 import Mamba2SSDContract, Mamba2StateCacheSpec
from rl_engine.ops.ssm.mamba2_ssd import Mamba2StateCache, mamba2_ssd_mixer

profile = Mamba2SSDContract()
def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.1

z, xbc, dt = (rand(1, 129, n) for n in profile.split)
weights = (
    rand(6144, 4), rand(6144), rand(64).float() - 3,
    rand(64).float(), rand(64).float() + 1, rand(4096) + 1,
)
y, state, history = mamba2_ssd_mixer(
    z.requires_grad_(), xbc, dt, *weights, contract=profile, return_final_states=True
)
y.sum().backward()

with torch.inference_mode():
    cache = Mamba2StateCache(Mamba2StateCacheSpec(1, profile), device=z.device)
    cache.append(z[:, :128], xbc[:, :128], dt[:, :128], *weights, slots=[0])
    last = cache.append(z[:, 128:], xbc[:, 128:], dt[:, 128:], *weights, slots=[0])
    assert torch.equal(y[:, -1:], last)
    assert torch.equal(state, cache.ssm_state)
```

For TP1, the local head count H is 64. TP2/4/8 take contiguous groups
of eight heads with H equal to 32/16/8. Pass the matching
`Mamba2SSDContract(tp_size=...)`. Each rank holds all channels of its own
groups. Slice the separate x, B and C parts before concatenating them.

| Argument | Local shape | Storage |
| --- | --- | --- |
| z, xBC, dt | `[B,T,64H]`, `[B,T,96H]`, `[B,T,H]` | BF16 |
| conv_weight, conv_bias | `[96H,4]` or `[96H,1,4]`, `[96H]` | BF16 |
| dt_bias, a_log, d | `[H]` each | BF16 or FP32 |
| norm_weight | `[64H]` | BF16 |
| initial_ssm_state | `[B,H,64,128]` | FP32 |
| initial_conv_state | `[B,96H,3]` | BF16 history or decoded BF16 values in an FP32 gradient edge |

At the pinned checkpoint, all 23 mixers store `dt_bias` in BF16
and both `A_log` and `D` in FP32. Their depthwise filters have shape
`[6144,1,4]`. Preserve these parameter dtypes when loading weights.

Inputs share one device. Strided inputs are made contiguous. The default
return value is a BF16 tensor shaped like z. `return_final_states=True`
also returns the FP32 SSM state and three unfiltered xBC samples. The latter
are BF16 values in an FP32 tensor so that reverse-mode handoff can preserve
unrounded partials. Use FP32 for a differentiable initial history. Missing
initial states at offset zero are initialized to zero.

## Arithmetic and boundaries

The depthwise convolution starts with bias and consumes taps 0 through 3.
The default contract uses FP32 for the taps and SiLU. Round the quotient
`u / (1 + exp(-u))` to nearest before storing BF16. Multiplying by a
separately rounded reciprocal can cross a BF16 midpoint.

For comparison with the full FP64 reference, set
`profile = Mamba2SSDContract(conv_compute_dtype=torch.float64)` in the
example above. This evaluates the taps, SiLU and its local derivative in
FP64. The activation is converted through FP32 to BF16 as in PyTorch CUDA.
The scan, state and gradient reductions remain FP32. Use the same contract
for training, prefill, decode and resumed sequences. Allocate a fresh cache
when changing precision. The choice is recorded in `profile.provenance()`.

The timestep is
`softplus(dt + dt_bias)` with a linear branch above 20. The checkpoint's
runtime limit is `(0, inf)`. Its timestep initialization range does not
clip the runtime value. The decay rate is `-exp(a_log)`.

Time is partitioned from each sequence's origin into 128-token chunks.
Let `a` be the local prefix sum of rate times timestep and `U` be
the timestep times x. A fixed 128-element scan uses TwoSum to retain
a high component and a rounding residual, both FP32. Subtract the two
high components and the two residuals separately before adding the
differences. A single rounded prefix can erase a short interval following
a large decay. The same interval computation drives the diagonal, the
outgoing state and their adjoints. The causal diagonal multiplies `C Bᵀ` by the
lower-triangular decay `exp(a_i - a_j)` and contracts with U. The
incoming-state term is `exp(a_i) C_i S_startᵀ`. Add the skip `d * x`
in FP32. The chunk summary updates the FP32 state in ascending chunk order.
All FP32 dot products use IEEE input precision. Fixed tiles, explicit masks
and a single owner per output avoid cross-program floating-point atomics.
Multiply the FP32 scan output by `SiLU(z)` before RMS normalization
in groups of 512 with epsilon `1e-5`. Apply gamma before the BF16 store.

A bare state pair can resume at a multiple of 128 only. Pass that logical
position as `sequence_offset`. For arbitrary inference splits keep the
same `Mamba2StateCache`. Each slot retains its chunk-start state, three
raw convolution samples, transformed inputs and timestep data. Decode
scores the trailing query tile with the same contraction order. The current
FP32 SSM snapshot is materialized on access to `cache.ssm_state`. At a
chunk boundary each tile advances only its assigned slot in place. Snapshot
reads contract the open chunks into an independent buffer. Reading a
snapshot leaves the boundary cache unchanged.

At TP1 the per-slot tensors use 3.64 MiB before slot IDs or temporary
storage. This includes 2 MiB for the FP32 boundary, 36 KiB for raw BF16
history, 1.5 MiB for transformed xBC, 16 KiB for BF16 dt and 96 KiB for
FP32 delta and the two prefix components. Benchmark peak increments exclude the live
cache.

Use one cache per layer and weight version. Pass distinct, in-range host slot
IDs at the same phase modulo 128. Reset each slot before reuse. The cache
is inference-only. `mamba2_ssd_mixer_decode` requires exactly one token.
For independent packed training requests pass `[total_tokens,width]` input
tensors and strictly increasing host `cu_seqlens` from zero through the
token count. Each request restarts its chunk origin and state.

## Backward and distributed callers

The adjoint visits chunks in reverse. The next shard's three FP32 history
gradients initialize the convolution fold. Local products enter in tap order
and only the token owner stores the BF16 input gradient. A chunk contributes
one FP32 row for the six parameters. Supply int64 device `logical_keys`
of shape `[requests,2]` containing request ID and absolute sequence origin
for permutation-independent sorting. Without keys an ordinary batch uses
input order. Use a single `canonical_backward_session()` for microbatches
sharing the same parameter objects and form one backward graph before
calling `session.validate_complete()`. Duplicate or negative keys trigger
an asynchronous assertion and may surface at the next CUDA synchronization.

CP can capture unrounded rows via `parameter_reducer(rows, keys)`. Return
a flat FP32 total or take ownership of the reduction by returning `None`.
This hook and the local canonical session are mutually exclusive.

## Reproduction and limits

```bash
python -m pytest -q tests/reference/test_nemotron3_mamba2_ssd.py
python -m pytest -q tests/ops/ssm/test_mamba2_ssd_nemotron3.py
python -m benchmarks.operators.ssm.benchmark_nemotron3_mamba2_ssd \
    --out artifacts/nemotron3/mamba2-ssd.json
python -m benchmarks.operators.ssm.benchmark_nemotron3_mamba2_ssd \
    --conv-compute-dtype float64 --out artifacts/nemotron3/mamba2-ssd-fp64-conv.json
```

The test suite checks the checkpoint parameter layout and a large
initial decay followed by two small steps. The independent chunked
PyTorch reference sums each interval directly from its start. This
avoids cancellation without sharing the GPU prefix implementation.
The suite compares first derivatives, outputs and states against
a TF32-disabled FP32 recurrence and an independent FP64 implementation.
Long-sequence tests at 4,097 and 8,193 tokens compare the default kernel
with FP32 and with a separate FP64 scan using `fp32_conv_store=True`.
That flag calls PyTorch FP32 convolution and SiLU before the BF16 store.
The FP64 convolution variant is tested against the unmodified full FP64
reference. The two references can select adjacent BF16 activations. For
one skip gradient at 4,097 tokens their tolerance intervals are disjoint,
so the two precision choices are checked separately.

The suite uses the repository's `ws1-c1-v2` reduction tolerances and exact
integer views for invariance. The benchmark requires upstream
`causal-conv1d` and `mamba-ssm`. It times projection outputs through
the mixer, excluding cache allocation, reset and snapshot inspection.
A decode sample spans an entire 128-step cycle at batch 1, 8, 32, 64
or 128. Single-request prefill covers 128, 512, 2,048 and 4,096 tokens.
Training includes backward at 2,048, 4,096 and 8,192 tokens. The H100 NVL
and H200 reports under `reports/experiments/nemotron3/` use two warmups,
seven repetitions, `causal-conv1d` 1.7.0 and `mamba-ssm` 2.3.2.post1.

The benchmark uses synthetic inputs and FP32 `dt_bias` on both paths.
Checkpoint loading, FP8, prefix sharing, higher-order derivatives,
non-Hopper devices and engine integration are outside its scope.
