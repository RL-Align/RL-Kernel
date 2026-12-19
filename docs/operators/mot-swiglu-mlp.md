# BAGEL MoT SwiGLU MLP

`mot_swiglu_mlp` runs BAGEL's bias-free understanding (`und`) and generation
(`gen`) experts on a packed token batch. It gathers each expert's rows,
projects gate and up channels together, applies SwiGLU, and projects down before
scattering to the original row order. BAGEL uses hidden size `H=3584` and
intermediate size `I=18944`. The operator also accepts other positive sizes.

## Python API

```python
import torch
from rl_engine.ops.ffn import mot_swiglu_mlp

# Expert gate and up projections are packed in that order.
und_gate_up = torch.cat((und_gate, und_up), dim=0)
gen_gate_up = torch.cat((gen_gate, gen_up), dim=0)
y = mot_swiglu_mlp(
    x, und_gate_up, und_down, gen_gate_up, gen_down, und_indices, gen_indices,
)
```

| Argument | Shape | Dtype |
| --- | --- | --- |
| `x` | `[T, H]` | `torch.bfloat16` |
| `und_gate_up_weight`, `gen_gate_up_weight` | `[2I, H]` | `torch.bfloat16` |
| `und_down_weight`, `gen_down_weight` | `[H, I]` | `torch.bfloat16` |
| `und_indices`, `gen_indices` | `[T_und]`, `[T_gen]` | `torch.int32` or `torch.int64` |
| Return `y` | `[T, H]` | `torch.bfloat16` |

All operands must be on the same NVIDIA CUDA SM80+ device (Ampere/Ada/Hopper+). Strided operands are
accepted. The two index tensors can be unsorted and must enumerate every row
exactly once between them. The operator normalizes indices to `int64` for
both gather and scatter. Either expert may have zero rows. First-order
autograd returns zero gradients for trainable weights of an empty expert.
Freezing an expert's weights still allows gradients to flow to its input rows.

## Strict CUDA profiles

Set the same backend in rollout and training before starting either process:
use `RL_KERNEL_DET_GEMM_BACKEND` (`sm90` or `cublaslt_nosplitk`) on Hopper, or
`RL_KERNEL_BAGEL_GEMM_BACKEND=triton` for the SM80+ Triton profile without
conflicting with the shared `det_gemm` resolver.

| Profile | GEMM arithmetic | Supported GPUs | Startup settings |
| --- | --- | --- | --- |
| `sm90` | Fixed-order SM90 GEMMs with BF16 merges of FP32 K-tile accumulations at BAGEL dimensions | Hopper (SM90) | SM90-enabled RL-Kernel extension |
| `cublaslt_nosplitk` | Full-K FP32 accumulation with BF16 output | Hopper (SM90) | `CUBLAS_WORKSPACE_CONFIG=:16:8` and `CUBLASLT_WORKSPACE_SIZE=1` |
| `triton` (`rlkernel.det_gemm.triton_nosplitk_cuda.v1`) | Pinned 64x64x32 no-split-K FP32 accumulation with BF16 output | CUDA SM80+ (A100, Hopper+) | `RL_KERNEL_BAGEL_GEMM_BACKEND=triton` (or `auto` on non-SM90 SM80+ GPUs; no `_C` extension required) |

In `auto` mode (both variables unset), Hopper selects `cublaslt_nosplitk` when
its startup environment variables are present and `sm90` otherwise; non-SM90
SM80+ CUDA GPUs (such as A100) select `triton`. Explicitly requesting `sm90` or
`cublaslt_nosplitk` on non-SM90 GPUs, or setting
`RL_KERNEL_DET_GEMM_BACKEND=triton`, fails closed without falling back.

The shared BAGEL resolver rejects conflicting explicit pins. For Triton, leave
`RL_KERNEL_DET_GEMM_BACKEND` unset or set it to `auto`. A BAGEL setting of
`auto` honors an explicit shared pin. The cuBLASLt profile requires PyTorch
tuple reduction controls and a readable BF16 Split-K flag.

The cuBLASLt profile disables BF16 and FP16 reduced-precision reduction and
Split-K before the first GEMM. Route selection fails closed if the required
kernels or device are unavailable. Both the compiled packed SwiGLU kernel (SM90)
and the CUDA `libdevice.exp`-backed Triton SwiGLU kernel (`triton`) apply this
operation order:

```python
act = ((gate.float() * (1.0 / (1.0 + (-gate.float()).exp()))) * up.float()).to(torch.bfloat16)
```

Output and input-gradient bitwise invariance apply within each pinned profile
for the same input rows and upstream gradient bits. Mixing profiles or
changing the loss denominator can change those bits. Eager partition
validation synchronizes with the device. ROCm support remains open.

## Accuracy and benchmark

The acceptance suite uses the `ws1-c1-v2` BF16 `reduction` tolerances against
an independent FP64 model. Forward uses `atol=0.05, rtol=0.02` and backward
uses `atol=0.1, rtol=0.02`. It draws unit-normal activations, scales gate/up
and down weights by `1/sqrt(H)` and `1/sqrt(I)`, and supplies BF16 upstream
gradients from a token-mean loss. The operator checker also requires relative
L2 error at most `0.02` for each nonzero reference gradient. Packing, modality mix, frozen-`und` and
index dtype parity use integer bit-pattern checks.

- Acceptance suite `tests/ops/ffn/test_mot_swiglu_mlp.py`
- Benchmark `benchmarks/operators/ffn/benchmark_mot_swiglu_mlp.py`

Run the benchmark on SM80+ GPUs (auto-selecting `triton` on A100, or `sm90` /
`cublaslt_nosplitk` on Hopper). It reports synchronized eager latency and
incremental peak PyTorch allocator memory for 512px, 1024px and packed
three-branch 1024px CFG workloads. It compares the strict implementation
against native PyTorch BF16 linear, SiLU and multiplication.
