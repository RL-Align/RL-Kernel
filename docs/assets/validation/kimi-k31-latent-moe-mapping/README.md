# Kimi-K3.1 latent MoE mapping validation

RFC #924 WS1 item 21, based on `upstream/test-kimi-k31` at `8990c226`. The correctness rerun used one **NVIDIA H100 NVL (SM90)** on `cn270.fast` (Slurm allocation `19854379`). The archived benchmark below comes from allocation `19837928` on the same node. Both used Python `3.12.16`, PyTorch `2.14.0+cu130`, CUDA `13.0`, and Triton `3.8.0`. Python loaded `rl_engine` and the prebuilt `rl_engine/_C.cpython-312-x86_64-linux-gnu.so` from the main checkout. The runs used the standalone non-FTZ non-FMA Triton SiTU-GLU, the existing CUDA RMSNorm extension, and fixed `64 × 128 × 64` GEMM tiles with up to eight row tiles grouped for weight reuse.

## Correctness

| Run | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| CPU-only scoped pytest | 33 | 57 | 0 |
| Hopper SM90 scoped pytest (`cn270.fast`, H100 NVL) | 90 | 0 | 0 |

- The dense and shared MLPs, routed down-projection, and post-combine RMSNorm/up-projection pass the `ws1-c1-v2` BF16 tolerances against TF32-disabled FP32 and independent FP64 forward and backward references at full K3.1 widths. The routed/shared add matches PyTorch BF16 add bit for bit.
- RMSNorm matches the extension and the staged FP32-scale-then-BF16-cast formula bit for bit. The cast-before-scale HF reference passes the same tolerance profile. The fixtures distinguish the normal rounding case (`0.640625` strict, `0.64453125` HF) and subnormal case (`0x0004` strict, `0x0000` HF).
- The earlier standalone Triton SiTU-GLU comparison against PR #931's native CUDA kernel found zero bit differences in 12 exhaustive finite-BF16 input sweeps (3 variables × 4 constants `[1.0, -4.0, 90.0, 2^-126]`, 783,360 forward and 1,566,720 backward values). The current suite retains the subnormal cases `gate=2^-7, up=2^-126 -> 0x0001` and `gate=0x0002, up=dy=1 -> d_up=0x0001`.
- Every tested row-local forward and input-gradient tensor matches bit for bit after row permutation and when comparing a singleton with packed `T=17, 64, 512, 2048`. Every BF16 parameter gradient matches bit for bit across permutations, microbatch partitions (including five singleton microbatches and mixed empty/non-empty all-padding microbatches), and repeated `retain_graph=True` calls without an explicit session. Session cross-chunk key deduplication runs in O(N) host reads (65 `tolist()` calls across 64 microbatches + 1 rejected duplicate).
- The dispatch map matches an independent Python tuple-sort oracle for all supported EP sizes, empty owners, empty experts, and explicit non-monotonic global IDs. `gather_latent` backward uses deterministic FP32 ascending-slot (`0..15`) reduction for `ep_size=1` and fails closed on `ep_size > 1` autograd backward; `scatter_to_slots` writes in place into a fresh buffer (`448.50 MiB` incremental peak at `T=4096, EP=1`). The owner rejects duplicate keys even across different local experts. The EP-group range validator rejects overlapping source intervals even when sources route to different owners. IDs `0` and `2^59 - 1` round-trip bit for bit through owner regrouping, including `INT64_MAX` at slot 15.
- CUDA Graph replay matches eager execution for EP=1 and fixed-count EP=2 dispatch, including regroup, gather, scatter, and changed replay inputs. All four projections also match eager forward and first-order backward with and without a session. Keyed replays vary the active count across 67, 3, 0 and 64 rows at a fixed physical size of 67.
- Recreating transposed slices of a packed parameter in separate microbatches preserves the BF16 gradient `258` for contributions `[256, 1, 1]`. A second slice has its own gradient `2`. The tests also compare lazy negative views with materialized inputs and verify that FP32 references keep the value `1.00390625` under BF16 autocast.
- With `T=599188` and `H=3584`, the first two and last eight RMSNorm rows matched short launches bit for bit for both output and input gradient. This separate boundary check used about 20 GiB. The regular suite forces a small launch limit to check every row and the full scale gradient without requiring a large allocation.
- Black, isort, flake8, Ruff, mypy, and Git whitespace checks pass for the change.

The EP tests model multiple source ranks and owners with tensors on a single device. EP collectives and ROCm execution are outside this validation. The packed SiTU-GLU test exercises the PR #931 signature through both import paths and checks the standalone formula. [SiTU-GLU PR](https://github.com/RL-Align/RL-Kernel/pull/931)

## Forward latency and memory (H100 NVL, `cn270.fast`)

The table shows the original measurements from allocation `19837928`. The post-review rerun on allocation `19854379` completed all 30 cases. Incremental peak allocations matched the table for every strict and native case.

The benchmark used five warmups and 20 synchronized samples per backend and case at `T=1, 8, 64, 512, 2048, 4096`. It records median CUDA-event and synchronized wall times, along with peak allocated PyTorch memory above resident inputs. The native baseline uses PyTorch BF16 linears, eager SiTU-GLU, HF-order RMSNorm, and stable PyTorch sort with a histogram for dispatch. The native dispatch uses valid precomputed routes. The strict dispatch includes contract validation.

| Operator | T | Strict ms | Native ms | Strict peak MiB | Native peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Latent down | 1 | 0.314 | 0.045 | 0.007 | 0.007 |
| Latent down | 8 | 0.310 | 0.046 | 0.055 | 0.055 |
| Latent down | 64 | 0.311 | 0.047 | 0.438 | 0.438 |
| Latent down | 512 | 0.378 | 0.067 | 3.500 | 3.500 |
| Latent down | 2048 | 1.383 | 0.215 | 14.000 | 14.000 |
| Latent down | 4096 | 2.248 | 0.410 | 28.000 | 28.000 |
| Latent RMSNorm + up | 1 | 0.217 | 0.135 | 0.021 | 0.041 |
| Latent RMSNorm + up | 8 | 0.218 | 0.134 | 0.164 | 0.328 |
| Latent RMSNorm + up | 64 | 0.217 | 0.136 | 1.312 | 2.625 |
| Latent RMSNorm + up | 512 | 0.452 | 0.156 | 10.500 | 21.000 |
| Latent RMSNorm + up | 2048 | 1.199 | 0.321 | 42.000 | 84.000 |
| Latent RMSNorm + up | 4096 | 2.246 | 0.622 | 84.000 | 168.000 |
| Shared MLP | 1 | 0.753 | 0.213 | 0.049 | 0.141 |
| Shared MLP | 8 | 0.751 | 0.214 | 0.391 | 1.125 |
| Shared MLP | 64 | 0.756 | 0.216 | 3.125 | 9.000 |
| Shared MLP | 512 | 1.622 | 0.404 | 25.000 | 73.000 |
| Shared MLP | 2048 | 5.456 | 1.519 | 100.000 | 288.000 |
| Shared MLP | 4096 | 10.752 | 3.036 | 200.000 | 576.000 |
| Dispatch | 1 | 0.488 | 0.263 | 0.013 | 0.017 |
| Dispatch | 8 | 0.497 | 0.259 | 0.014 | 0.018 |
| Dispatch | 64 | 0.489 | 0.254 | 0.069 | 0.054 |
| Dispatch | 512 | 0.529 | 0.296 | 0.510 | 0.354 |
| Dispatch | 2048 | 0.531 | 0.301 | 2.021 | 1.386 |
| Dispatch | 4096 | 0.536 | 0.313 | 4.037 | 2.761 |
| Dense MLP | 1 | 1.815 | 0.477 | 0.258 | 0.773 |
| Dense MLP | 8 | 1.841 | 0.492 | 2.062 | 6.188 |
| Dense MLP | 64 | 1.932 | 0.568 | 16.500 | 49.500 |
| Dense MLP | 512 | 8.685 | 2.141 | 132.000 | 396.000 |
| Dense MLP | 2048 | 29.094 | 8.323 | 528.000 | 1584.000 |
| Dense MLP | 4096 | 57.403 | 16.824 | 1056.000 | 3168.000 |

## Reproduce

Run the following from the main checkout inside the Hopper Slurm step. Use `CUDA_VISIBLE_DEVICES=""` with pytest for the CPU run. The benchmark writes per-sample results to the local, Git-ignored `artifacts/` directory.

```bash
source /scratch/jw10301/rl-kernel-setup/activate.sh
export PYTHONPATH="/scratch/jw10301/RL-Kernel"
export TMPDIR="/tmp/jw10301-kimi-k31-21"
export TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
python -c 'import rl_engine, rl_engine._C as ext; print(rl_engine.__file__, ext.__file__)'
python -m pytest -q -ra tests/ops/moe/test_latent_expert_mapping_k31.py
mkdir -p artifacts/kimi-k31-latent-moe-mapping
python benchmarks/benchmark_kimi_k31_latent_moe_mapping.py \
  --json artifacts/kimi-k31-latent-moe-mapping/benchmark.json
```

When PR #931's native CUDA `situ_glu` is installed (or built alongside this checkout), reproduce the 12 exhaustive finite-BF16 forward/backward parity sweeps (783,360 forward values, 1,566,720 backward values) via:

```bash
python - <<'PY'
import torch
from rl_engine.backends.cuda.moe import latent_expert_mapping as cuda
from rl_engine.ops.activation.situ_glu import situ_glu as pr931_situ_glu

all_bf = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
finite = all_bf[torch.isfinite(all_bf)].contiguous()
fwd_diffs = bwd_diffs = 0
for varying in ("gate", "up", "dy"):
    for const_val in (1.0, -4.0, 90.0, 2.0**-126):
        c = torch.full_like(finite, const_val)
        g = finite if varying == "gate" else c
        u = finite if varying == "up" else c
        dy = (finite if varying == "dy" else torch.ones_like(finite)).unsqueeze(-1).contiguous()
        packed = torch.stack((g, u), dim=-1).contiguous()
        x_fb = packed.detach().requires_grad_()
        out_fb = cuda.standalone_situ_glu(x_fb)
        (dx_fb,) = torch.autograd.grad(out_fb, x_fb, dy)
        x_nat = packed.detach().requires_grad_()
        out_nat = pr931_situ_glu(x_nat, beta=4.0, linear_beta=25.0, impl="cuda")
        (dx_nat,) = torch.autograd.grad(out_nat, x_nat, dy)
        fwd_diffs += int((out_fb.view(torch.int16) != out_nat.view(torch.int16)).sum())
        bwd_diffs += int((dx_fb.view(torch.int16) != dx_nat.view(torch.int16)).sum())
assert fwd_diffs == 0 and bwd_diffs == 0, (fwd_diffs, bwd_diffs)
PY
```
