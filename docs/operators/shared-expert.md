# Qwen3.6 shared expert and learned gate

[RFC #642, task 33](https://github.com/RL-Align/RL-Kernel/issues/642) computes the
shared contribution for the original token rows of Qwen3.6-35B-A3B. Every token
gets one shared row even when it selects eight routed experts.

## Entry point

```python
from rl_engine.ops.moe.shared_expert import shared_expert

# x contains normalized MoE inputs flattened in logical token order.
branch = block.shared_expert
shared = shared_expert(
    x,
    branch.gate_proj.weight,
    branch.up_proj.weight,
    branch.down_proj.weight,
    block.shared_expert_gate.weight,
)
moe_output = routed + shared
```

Here `routed` is the BF16 result after weighted combination and restoration to
the original row order. The caller adds the two BF16 tensors once. In an
overlapped dispatcher that already performs the addition, omit it in MoE
postprocessing. The decoder owns the residual. Keep the learned scalar gate
independent of top-k routing, including during route replay.

## Tensor contract

| Argument | Shape | Meaning |
| --- | --- | --- |
| `x` | `[T, 2048]` | Original MoE rows before routing |
| `gate_weight` | `[512, 2048]` | Gate projection of the inner SwiGLU |
| `up_weight` | `[512, 2048]` | Up projection |
| `down_weight` | `[2048, 512]` | Down projection |
| `shared_gate_weight` | `[1, 2048]` | One learned logit per original token |
| Return value | `[T, 2048]` | Shared contribution with its sigmoid gate already applied |

All inputs and outputs use BF16 on one NVIDIA Hopper GPU. Projections have no
bias. The operator accepts strided views and makes contiguous copies as needed.
The fixed GEMM uses signed 32-bit element offsets, so `T * 2048 < 2**31`.
For `T=0` it skips all projections, preserves the gradient connection and
returns an empty input gradient and zeros for every requested weight gradient.

## Dispatch and arithmetic

The public entry point selects `rlkernel.moe.shared_expert.cuda.bf16_gate_up.v1`
for both training and rollout on a single SM90 device with tensor parallel size
one. The semantic registry also accepts an explicit request for the original
`rlkernel.moe.shared_expert.cuda.fp32.v1` profile. Use the **same backend ID**
in both phases. The two profiles can produce different BF16 outputs even on
identical rows. Neither falls back to the other. Both require Triton and the
packed SwiGLU forward and backward symbols in `rl_engine._C`.

```text
G = X @ Wg.T              U = X @ Wu.T
A = SiLU(G) * U           B = A @ Wd.T
z = X @ Wq.T              p = sigmoid(z)
S = BF16(B * p)
```

A single kernel transposes the three live MLP weights and packs gate and up
side by side on every forward, including CUDA Graph replay. Above 256 rows it
promotes the transposed down weight to FP32 during packing.

| Projection | Default `bf16_gate_up.v1` | Explicit `fp32.v1` |
| --- | --- | --- |
| Packed gate and up | BF16 Tensor Core operands, FP32 accumulation, K step 64 | FP32 operands and accumulation, K step 32 |
| Down and backward GEMMs | FP32 operands and accumulation, K step 32 | FP32 operands and accumulation, K step 32 |

Both profiles disable TF32 and split-K. Each output tile traverses the
full reduction dimension in order. Only the output tile dimensions change
with batch size. The default uses BF16 operands where the inputs and weights
already have that dtype. It stores the gate and up projections in FP32 for
packed SwiGLU and keeps the activation, down projection, logit, probability
and intermediate gradients in FP32.
A Triton program owns a complete 2048-channel row, reduces the scalar
projection in 11 adjacent-pair levels and applies the sigmoid and product.
The BF16 output rounds to nearest with ties to even.

For the first-order backward, let `D` be the gradient of the shared result.
The scalar and MLP paths both contribute to the input gradient.

```text
dB = D * p                da = pairwise_sum(D * B, channels)
dz = (da * p) * (1 - p)   dWq = dz.T @ X
dWd = dB.T @ A            dA = dB @ Wd
dG = dA * U * SiLU'(G)    dU = dA * SiLU(G)
dWg = dG.T @ X            dWu = dU.T @ X
dX = (dG @ Wg + dU @ Wu) + dz * Wq
```

The sigmoid derivative uses the same FP32 probability as the forward. At
`z=6.25`, storing it in BF16 first would round it to one and erase the
gate gradient. Weight projections read transposed gradient views directly
and round to BF16 at the final store. The input-gradient kernel adds the
gate and up projections in FP32 first, then adds the scalar branch in FP32
and stores BF16. The scalar multiply and final add round separately even
inside this kernel. For example, the three contributions
`(-2**25, 2**25, 1)` sum to one in this order. Adding the scalar contribution
first loses it. Keep token order fixed for weight gradients. To compare
chunked or permuted results, restore the complete ordered valid input rows and
cotangents before computing those gradients. Adding rounded partial gradients
can change the bits.

## Accuracy and tests

The independent PyTorch oracle
`rl_engine.reference.moe.shared_expert.shared_expert_reference` accepts FP32
or FP64 leaves. Promote the same BF16 inputs and upstream gradients, disable
TF32 and autocast, and differentiate the formula. The tests resolve the
WS1 CUDA BF16 SM90 reduction thresholds from the numerical contract for
each element. The forward uses `atol=0.05, rtol=0.02`, and the gradients
use `atol=0.10, rtol=0.02`.

The tests compare raw bits across repeats, grad-enabled and no-grad forwards,
neighboring tokens, padding, permutations and chunking. For each backend the
tests also compare full training forwards with chunked inference and single-row
CUDA Graph replay. The mixed profile checks a fixed BF16 dot tile across the
512- and 1024-row boundaries. The original profile checks the exact reduction
order of `TritonDetGemmOp.forward_fp32`. Other cases cover
gate saturation, projection cancellation, parameter views, partial gradients,
CUDA Graph replay, and one addition of the shared contribution. With
Transformers installed, a locally constructed `Qwen3_5MoeSparseMoeBlock`
checks the addition site and the four shared weight gradients without
downloading model weights. The CUDA case also compares the registered
operator plus a fixed routed result against that block in FP32.

```bash
python -m pytest -q -rs tests/ops/moe/test_shared_expert.py
python -m benchmarks.operators.moe.benchmark_shared_expert --output artifacts/shared-expert.json
```

The benchmark alternates the native BF16 and registered calls on identical
data. It records CUDA-event samples, median, p95 and peak memory increments
for forward and forward plus backward. The complete call includes weight
packing and casts. Separate forward timings isolate the MLP and the combined
scalar projection, sigmoid and multiplication. Routing and the final addition
are outside the measured operator.

Native BF16 implementations may round intermediate activations or the
sigmoid earlier. Check provider parity separately before enabling this
profile in a training and rollout pair. The operator does not handle
distributed dispatch, overlap scheduling, higher-order gradients or MUSA.
