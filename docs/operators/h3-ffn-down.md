# H3 deterministic FFN down projection

CUDA WS1 candidate for `zzf2024`'s `h3_ffn_down_gemm` work item in
[issue #420](https://github.com/RL-Align/RL-Kernel/issues/420).
Measured base: `test-h3@32b765ec992cd1206517104ec66506881203c91c`.
Updated for the directory refactor in `test-h3@16b8117`.
Checkpoint: `MiniMaxAI/MiniMax-H3@42ed227ee7df40d41602854ae760620d6eb651fe`.

## Contract and scope

Backend `rlkernel.h3_ffn_down.triton.fp32_tiles.v1` reuses the existing
`rl_engine.backends.shared.triton.gemm.det_gemm._det_gemm_fp32_kernel`.
The historical backend, class and logical kernel identifiers remain stable;
`fp32_tiles` denotes accumulation precision, not FP32 multiplication. With
`PROMOTE_INPUTS=False`, BF16 operands feed 32-wide BF16 tensor-core MMA
tiles with FP32 accumulation and ascending FP32 tile additions, followed
by one BF16 cast. The schedule is fixed at 64x64x32, four warps and two stages, with
`enable_fp_fusion=False`, TF32 disabled, no tuning, no split-K and no fallback.
No new CUDA or Triton device kernel is added.

The eager operator accepts BF16 `[M,14336]` or `[B,S,14336]`, flattened row count
1..32768, native `[5376,14336]` weights and no bias on one SM90 CUDA device.
It computes `Y=X@W.T`, `dX=dY@W`, and canonical `dW=dY.T@X`. Strided tensors
are normalized by copies. The adapter passes transposed weight/gradient views
using explicit operand strides; storage layout does not change logical K order.
The historical forward/dX/dW matrix includes this path. Weight-gradient rows
are sorted by logical identity and padded to the next multiple of 32 rows before
a single reduction. At 32767 active BF16 rows, padding allocates 1232 MiB
for the two temporary buffers in addition to the input rows and gradients.
The current revision has no measured peak memory for this path.
The 32768-row limit also applies to the cumulative active rows for one parameter
across a backward session.

The operator rejects invalid shapes, types, devices, TF32, duplicate active
keys, inconsistent weight identity and nonzero padding gradients. Unsupported
hardware or backend fails closed. Graph compilation, double backward and
retained-graph replay are unsupported. The registry descriptor remains
**test-only**; strict production resolution requires further qualification.
TP, whole-model integration, ROCm and cross-platform equality are outside this PR.

Inference requires no backward session:

```python
import torch
from rl_engine.ops.gemm.h3_ffn_down import H3FFNDownGemmOp

torch.backends.cuda.matmul.allow_tf32 = False
op = H3FFNDownGemmOp()
with torch.no_grad():
    y = op(swiglu_output, down_weight)
print(op.last_execution)
```

Training requires one session spanning **all forward uses and one backward call**:

```python
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

with canonical_backward_session() as session:
    outputs = [op(x, down_weight, logical_keys=keys,
                  parameter_id="transformer.blocks.0.ffn.down.weight")
               for x, keys in zip(parts, key_parts, strict=True)]
    torch.cat(outputs).backward(upstream_gradient)
    session.validate_complete()
```

Keys are same-device int64 `[rows,2]` or `[rows,3]`, such as
`[sample_id,token_id]`, with stable unique identities across packing, permutation
and microbatching. A negative first component marks inactive padding. The same
weight Tensor must retain one parameter ID. Do not sum independently rounded
microbatch weight gradients; call `validate_complete()` to detect missing branches.
Execution traces record requested/actual backend, kernel, arithmetic, schedule,
topology, checkpoint, separate `input_gradient_kernel` / `weight_gradient_kernel`
fields and actual JIT/cubin hashes. A deferred canonical weight reduction keeps
its kernel field unset until that use executes the reduction. This candidate
requires the loaded Triton kernel to expose its hash and cubin for provenance;
a build without those fields cannot run this profile.

Each forward validates and constructs its backend once and retains it for
backward. Padding row indices are snapshotted during forward registration;
unpadded uses skip the padding-related backward readback. Padded uses still
synchronously reject nonzero upstream padding gradients. Forward registration
and canonical row preparation can still synchronize; this is not an
asynchronous execution guarantee or a measured speedup.

## H100 results

Two runs on one non-MIG H100 80GB HBM3 (SM90), Python 3.10.12, torch 2.6.0+cu124, CUDA 12.4,
Triton 3.2.0:

| Date | Source | GPU tests | Matrix | Candidate time / torch BF16, forward and forward+backward |
|---|---|---|---|---|
| 2026-10-10 | first version | 64 passed | 49/49 cases, 1,141/1,141 comparisons | see the table below |
| 2026-10-31 | `92c98f0` | 32 passed | 49/49 cases, 1,141/1,141 comparisons | 4.897x and 5.108x (median of 49 cases) |

- The matrix has random, synthetic SwiGLU-like and cancellation inputs at M=1,31,32,33,127,128,
  129,256,513,1024,2048,4096,8192,16385,24577,32768 and a real-weight fixture at M=129. Forward,
  dX and dW match an independent FP32 PyTorch autograd reference with the shared `ws1-c1-v2`
  tolerances; the maximum error/tolerance is **0.18233**.
- Raw-byte checks cover repeats, logical-row permutation, 31-row chunking with one backward,
  padding, non-contiguous layouts, batch reshaping, singleton rows and mutation of unrelated rows.
  NaN/Inf and signed-zero differences fail.
- A separate process with a fresh Triton cache gave 30 matching y/dX/dW hashes over 10 cases, and
  Triton 3.4.0 gave 15 over five cases.
- The fixture uses `transformer_blocks.0.ff.net.2.weight` (BF16 `[5376,14336]`, SHA256
  `e19d4e1649e4b55b1931842e5cc4bb46892c2e635b9315b2996630a86284e88f`). Activations and upstream
  gradients are **synthetic**. The validation CLI records `activation_provenance_verified=false`
  even for a fixture labeled `captured`; a checksum does not establish provenance.
- The legacy backend `rlkernel.h3_ffn_down.sm90.midtree.v1` failed real-weight forward accuracy at
  M=129 (23,353 failing elements, maximum error/tolerance 5.00441). It is never selected as an
  automatic fallback.

Median synchronized wall time in ms on random inputs (2026-10-10, five samples). It includes
wrapper checks, copies, allocations and canonical preparation. The candidate is slower than
ordinary torch BF16, which has not been qualified for byte invariance:

| M | Candidate forward | torch BF16 forward | Candidate forward+backward | torch BF16 forward+backward |
|---:|---:|---:|---:|---:|
| 1 | 0.4641 | 0.0822 | 5.8811 | 1.2091 |
| 129 | 0.5118 | 0.1100 | 4.3671 | 1.2572 |
| 8192 | 7.1128 | 1.7194 | 18.4472 | 5.2220 |
| 32768 | 41.6259 | 7.1671 | 107.5935 | 21.5373 |

Vendored vLLM commit `7797b6022c129b862e45ae6aed08822e65d1bccb` needs Triton 3.4.0
(`tl.range(..., flatten=True)`). Its partial probe passed y/dX/dW accuracy and y/dX
chunk/singleton invariance. At random M=32768 its forward took 9.6604 ms versus 41.5963 ms here,
and its dW primitive 40.0210 ms versus 20.9800 ms for fixed FP32. It excludes this adapter's
checks and copies and has no canonical autograd session or full dW invariance matrix, so it
remains prior art.

Not measured on an H100: the current kernel build (64-bit offsets, `HAS_BIAS=False` with a null bias
pointer), the direct copy of ordered multi-use rows in the canonical session, and the padding and
gradient-tracing changes of the wrapper. CPU tests cover their contracts, not GPU arithmetic.

## Evidence and implementation inventory

The reports of both runs are public with paths and device identifiers replaced; all measurements,
failures and artifact hashes are unchanged. Each README explains the replacements and each
checksum manifest pins the other files:

| Run | Files | SHA256 of the manifest |
|---|---|---|
| 2026-10-10 | [README](https://gist.githubusercontent.com/zzf2024/2225006b9a7c25a05e7df4be423d1331/raw/87293a25635b4d92965cb2c8f1dd1d571c55ad29/README.md), [SHA256SUMS](https://gist.githubusercontent.com/zzf2024/2225006b9a7c25a05e7df4be423d1331/raw/87293a25635b4d92965cb2c8f1dd1d571c55ad29/SHA256SUMS) | `d1a268a31cb19458c30ef38f9bf2dc4e340bda2f35ab2525c93cb47d41a3f029` |
| 2026-10-31 | [README](https://gist.githubusercontent.com/zzf2024/a348109cb5f6510159cda306b8358d06/raw/157c0a10410b4e24b3fc51421d3fd988a04eacb0/README.md), [SHA256SUMS](https://gist.githubusercontent.com/zzf2024/a348109cb5f6510159cda306b8358d06/raw/157c0a10410b4e24b3fc51421d3fd988a04eacb0/SHA256SUMS) | `ce6b473fdf3e16439c74a1b8ab4d365f8e66f7f02037790954d561d725526f3d` |

The 2026-10-10 JSON calls the dot product FP32; the device computation was the BF16 MMA with FP32
accumulation described above.

- Operator: `rl_engine/ops/gemm/h3_ffn_down.py`.
- Triton adapter: `rl_engine/backends/shared/triton/gemm/h3_down_fp32_backend.py`;
  actual device computation reuses `_det_gemm_fp32_kernel` in `det_gemm.py`.
- Canonical gradients: `rl_engine/ops/autograd/canonical_backward.py`.
- Tests: `tests/ops/gemm/test_h3_projections.py` (kind `h3_ffn_down_gemm`),
  `tests/backends/shared/triton/gemm/test_h3_down_backend.py`,
  `tests/benchmarks/test_h3_down_report.py` and
  `tests/validation/operators/test_h3_{projection_fixture,down_tooling}.py`.

## Reproduction and remaining qualification

The runbook requires a new or empty evidence directory. Set `H3_RESULT_DIR`
to choose one. It records the checked-out commit and working-tree patch before
the GPU preflight and preserves GPU-test, validation and plotting logs. It
plots only when the current run produces a report. After validation, the runbook
prints the evidence directory and returns the first failure in GPU-test,
validation and plotting order. The source patch captures tracked edits only.
Retain any executed untracked sources separately. Native comparisons also require matching build records;
runtime provenance records the loaded binary hash but does not verify build flags.

Use a dedicated non-MIG H100 80GB and a CUDA 12.4 development environment.
Install matching Python 3.10 virtual-environment and development-header packages
(for example, `python3.10-venv` and `python3.10-dev` on Ubuntu). Triton JIT
compiles a CUDA helper even when the optional native extension is disabled:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements/h3-down.txt
python tools/weights/prepare_h3_projection_fixture.py --operator h3_ffn_down_gemm --rows 129 \
  --output ${FIXTURE_ROOT}/h3-down-fixture.pt
H3_FIXTURE=${FIXTURE_ROOT}/h3-down-fixture.pt bash ci/scripts/run_h3_down_h100.sh smoke
python tools/validation/operators/validate_h3_ffn_down.py --seed 420 --repeats 5 \
  --rows 1,31,32,33,127,128,129,256,513,1024,2048,4096,8192,16385,24577,32768 \
  --families random,swiglu_like,cancellation \
  --fixture ${FIXTURE_ROOT}/h3-down-fixture.pt --output /tmp/h3-down-full.json
```

The `candidate_dw_reducer_only` timing includes the isolated weight-gradient
reducer and its padding and copies. It omits canonical row preparation and
session overhead, which are included in `candidate_forward_backward`.
Historical reports retain the earlier `candidate_dw_canonical_order` key for
the same isolated measurement.

The default needs Triton, not the native extension. `H3_BUILD_NATIVE=1` optionally
builds the legacy comparison with fast math disabled; the runbook requires nvcc 12.4
and exits 2 if nvcc is missing from `PATH` and `${CUDA_HOME:-/usr/local/cuda}/bin`.
`--compare-vllm` is an explicit partial probe; use a separate Triton 3.4.0
environment without replacing the primary profile. When requested, a failed or
errored probe sets the overall report to `failed` and the CLI exits nonzero;
`candidate_checks_passed` and `vllm_probe_status` distinguish the two outcomes.

This change is ready for **operator review**, with `acceptance_complete=false`.
Captured H3 activations, review of arithmetic/covered layouts, formal runtime
integration and a performance decision remain before production promotion.
It does not close the full H3 roadmap or assert portable equality across devices.
