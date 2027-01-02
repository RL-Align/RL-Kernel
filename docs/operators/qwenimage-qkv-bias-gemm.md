# Qwen-Image WS1 packed QKV with bias

Call `qwenimage_qkv_bias_gemm` separately for each stream. Flatten batch and tokens
in row order. Pack the three checkpoint weights along output dimension zero
in Q, K, V order, and do the same for bias. Use distinct parameters for text
and image. Each output third reshapes to [M,24,128]. Q/K RMSNorm, RoPE,
attention, sharding and collectives are outside this operator.

```python
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

op = KernelRegistry().get_op("qwenimage_qkv_bias_gemm", device=x.device)
with canonical_backward_session() as session:
    y = op(x, weight, bias, logical_keys=keys, parameter_id="block0.image.qkv")
    y.backward(upstream)
session.validate_complete()
```

The example uses CUDA. Supply dense tensors on one NVIDIA SM80+ device in a
common BF16 or FP32 dtype. X is [M,3072] with M positive, W is [9216,3072],
and b is required [9216]. The result is [M,9216]. Inference can omit keys
and IDs. Trainable parameters require unique active int64 logical row keys
[M,2] or [M,3], e.g. sample, CFG branch and token. Use one stable ID per
parameter pair across microbatches. Register all forwards before backward.
The session excludes negative first keys from dW and db, then sorts active
rows lexicographically. Supply at least one active row across uses. Padding
still receives row-local Y and dX. Only first derivatives are supported.

## Arithmetic

Y = X Wᵀ + b. For upstream G, dX = G W, dW = Gᵀ X and db = sum_rows(G).
Use the existing strict det_linear.cu path with activation disabled.
FP32 uses ordered lane FMAs and a warp XOR tree. BF16 uses fixed MMA groups
of 16 with ordered FP32 accumulation. Add bias once before the final cast.
dX folds 64-channel compensated partials in order with Kahan summation.
Processing up to 128 independent rows bounds partial storage to 216 MiB.
dW and db use compensated FP32 reductions over canonical rows. Each gradient
casts once at its output. Require strict extension build, no fast math,
TF32, split-K, atomic accumulation or fallback.

On CPU call the reference with (x, weight, bias) only. Its forward_fp32
uses three separate FP32 linears and blocked pairwise dX. Promote leaves
to FP32 before backward for the accuracy oracle. Compare with the repository
reduction tolerances. Strict replay and TP1 compatibility require byte
equality for Y, dX, dW and db within a pinned CUDA profile.

## Validation

On a strict CUDA build with the native extension installed, run from the repository root.

```bash
python -m pytest -q -rs tests/models/qwenimage/test_qkv_bias_gemm.py
for dtype in bfloat16 float32; do
  python -m benchmarks.models.qwenimage.benchmark_qkv_bias_gemm --dtype "$dtype" --rows 128 4096 6032 6889
done
```

Use an NVIDIA device and check that no native tests skip. The dispatch test checks the
registry and the executed CUDA kernel names. For review, save the device, runtime,
compiler flags, commit, raw benchmark samples and the test log. The reference shapes
correspond to 1024×1024, 1664×928 and 1328×1328 with 16-pixel spacing.

## SM90 gradient tiles

For the full 9216×3072 matrix, each complete 128-row input-gradient call uses
32×128 output tiles on SM90. The weight gradient uses 32×64 output tiles from
128 active rows upward, loading 32 reduction rows at a time and guarding the tail.
Four consecutive terms are unrolled in their original order. This also affects
TP1 when it uses the same geometry. Head shards, smaller row counts and other
architectures retain the general kernels. The final dX fold consumes the same ordered partials.
