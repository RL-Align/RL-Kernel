# BAGEL Routed GEMM

`mot_routed_gemm` applies BAGEL-7B-MoT's understanding and generation projections
to packed token rows. Use it for QKV with bias, output projection without bias,
or the generation expert with a separate LoRA branch.

## Inputs and output

Import `mot_routed_gemm` from `rl_engine.ops.gemm`. All tensors must be on the
same NVIDIA CUDA SM80+ device (Ampere/Ada/Hopper+).

| Argument | Shape and dtype |
| --- | --- |
| `x` | `[T, K]`, BF16 |
| `und_weight`, `gen_weight` | `[N, K]`, BF16 in `nn.Linear` weight layout |
| `und_indices`, `gen_indices` | `[T_und]`, `[T_gen]`, int32 or int64 |
| `und_bias`, `gen_bias` | Both `[N]` BF16 or both omitted |
| `gen_lora_a`, `gen_lora_b` | `[R, K]` and `[N, R]`, BF16, or both omitted |
| `gen_lora_scale` | Finite Python scalar, default `1.0` |
| Output | `[T, N]`, BF16 in original packed row order |

Indices must partition `[0, T)` exactly once. Either expert can be empty.
Unsorted indices are accepted and preserve their supplied order within each
expert. The operator normalizes the routes to int64 before gathering and
scattering. Callers may pass strided tensors.

## Backend and rounding

Pin the backend to the same value in rollout and training: use
`RL_KERNEL_DET_GEMM_BACKEND` (`sm90` or `cublaslt_nosplitk`) for Hopper
profiles via [deterministic GEMM](det-gemm.md), or
`RL_KERNEL_BAGEL_GEMM_BACKEND=triton` for the self-contained Triton BF16
profile on SM80+ CUDA GPUs (including A100) without conflicting with the shared
`det_gemm` resolver:

| Environment setting | Profile ID | Supported GPUs | Reduction |
| --- | --- | --- | --- |
| `RL_KERNEL_DET_GEMM_BACKEND=sm90` | `rlkernel.det_gemm.sm90.v1` | Hopper (SM90) | FP32 inside K tiles with BF16 rounding across tile merges for tiled GEMMs |
| `RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk` | `rlkernel.det_gemm.cublaslt_nosplitk.v1` | Hopper (SM90) | FP32 full-K accumulation and BF16 output |
| `RL_KERNEL_BAGEL_GEMM_BACKEND=triton` | `rlkernel.det_gemm.triton_nosplitk_cuda.v1` | CUDA SM80+ (A100, Hopper+) | Pinned 64x64x32 no-split-K FP32 accumulation and BF16 output (no `_C` extension required) |

The shared BAGEL resolver rejects conflicting explicit pins. For example,
`RL_KERNEL_DET_GEMM_BACKEND=sm90` and `RL_KERNEL_BAGEL_GEMM_BACKEND=triton`
cannot be used together. A BAGEL setting of `auto` honors the shared pin.

In `auto` mode (both variables unset), Hopper selects `cublaslt_nosplitk` when
its startup environment variables are set and `sm90` otherwise; non-SM90 SM80+
CUDA GPUs (such as A100) select `triton`. Explicitly requesting `sm90` or
`cublaslt_nosplitk` on a non-SM90 GPU, or setting
`RL_KERNEL_DET_GEMM_BACKEND=triton`, fails closed instead of falling back.

For cuBLASLt, set `CUBLAS_WORKSPACE_CONFIG=:16:8` and
`CUBLASLT_WORKSPACE_SIZE=1` before starting the process. The operator sets the
PyTorch reduced-precision reduction controls to `(False, False)` after GEMM
initialization and verifies that BF16 Split-K is disabled. If PyTorch lacks
the tuple setters or the readable BF16 Split-K flag, this profile raises
`RuntimeError` before GEMM. This includes PyTorch 2.9.1. The Hopper profiles
require the compiled CUDA extension; `triton` runs without `_C`. ROCm remains open.

Each expert's GEMM first returns a rounded BF16 matrix. Bias addition then
promotes that matrix and the bias to FP32 and rounds the sum back to BF16,
`(mm.float() + bias.float()).to(torch.bfloat16)`. A fused FP32 bias epilogue
can produce different bits. The optional generation
LoRA branch uses two BF16 GEMMs and adds the scaled result to the generation
projection in FP32 before casting back to BF16.

Backward propagates input gradients for both experts, including frozen
understanding weights. Bias gradients use a fixed FP32 left fold in the
supplied expert row order through Triton or the Hopper extension. The LoRA VJP computes
`(grad_y_gen.float() * gen_lora_scale).to(torch.bfloat16)` before its
backward GEMMs. Trainable parameters of an empty expert receive zero gradients.

## Accuracy and verification

Within any pinned backend, WS1 tests check bitwise invariance of forward
output and input gradients across packing and modality mix. The cancellation
probe puts `256` and `1` in the first 32-wide K tile and `-256` in the second.
SM90 rounds the first partial sum from `257` to `256` in BF16. The two tiles
then cancel, so a unit bias changes `0` to `1`. Full-K FP32 accumulation on
cuBLASLt and Triton gives `1` before bias and `2` after bias.

The independent FP64 comparison uses the BF16 `reduction` tolerances from
`ws1-c1-v2` in `rl_engine/contracts/profiles/precision/ws1.json`.
Forward uses `atol=0.05, rtol=0.02`. Backward uses `atol=0.10, rtol=0.02`.
Tests use fan-in scaled weights and token-mean loss gradients. For each nonzero
reference gradient, the tests and operator checker additionally require
`||candidate - reference||₂ / ||reference||₂ <= 0.02`. This catches missing
gradients even when all entries are smaller than the absolute tolerance.
Custom `token_mean` gradient tolerances require a finite positive `rtol`
unless both `atol` and `rtol` are zero for exact comparison.
An exact BF16 case checks both experts at 2048 tokens.

The eager API validates the full partition on each call. The resulting device
synchronization prevents CUDA Graph capture. The benchmark's `--implementation all`
mode writes a single CSV table to stdout and diagnostics to stderr. The native
subprocess starts with default BLAS settings before the strict profile runs.

## Example

With `RL_KERNEL_DET_GEMM_BACKEND=sm90` configured for the process, this
example routes the second packed row to the understanding expert.

```python
import torch

from rl_engine.ops.gemm import mot_routed_gemm

device, dtype = "cuda", torch.bfloat16
x = torch.randn(3, 3584, device=device, dtype=dtype, requires_grad=True)
und_weight = torch.randn(3584, 3584, device=device, dtype=dtype)
gen_weight = torch.randn(3584, 3584, device=device, dtype=dtype, requires_grad=True)
und = torch.tensor([1], device=device, dtype=torch.int32)
gen = torch.tensor([2, 0], device=device, dtype=torch.int32)

y = mot_routed_gemm(x, und_weight, gen_weight, und, gen)
y.float().mean().backward()
```

Run the operator acceptance in `tests/ops/gemm/test_mot_routed_gemm.py`.
The benchmark script at `benchmarks/operators/gemm/benchmark_mot_routed_gemm.py`
compares strict and native routed `torch.nn.functional.linear` forward and
forward-plus-backward on 512px, 1024px, and three-branch CFG workloads.
