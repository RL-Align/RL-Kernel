# SM120 / SM103 Kernel Portability

Which backend the `KernelRegistry` selects on the SM103 and SM120 Blackwell
targets, and why, for the operators on the Qwen4-35B-A3B path.

| Target | Compute capability | Family (`cuda_arch`) | Smem opt-in per block | Tensor-core ISA available |
| --- | --- | --- | --- | --- |
| H100 / H200 / GH200 | 9.0 | `hopper` | 232448 B | mma.sync, wgmma (sm_90a), TMA + multicast |
| B200 | 10.0 | `blackwell_dc` | 232448 B | mma.sync, tcgen05 (sm_100a), TMA + multicast |
| B300 | 10.3 | `blackwell_dc` | 232448 B | mma.sync, tcgen05 (sm_103a), TMA + multicast |
| RTX PRO 6000D | 12.0 | `blackwell_consumer` | 101376 B | mma.sync (incl. FP4/FP8 block-scaled), TMA; no wgmma, no tcgen05, no TMA multicast |

Selection behaviour is tested by CPU tests that mock the device
(`tests/runtime/test_registry_sm120.py`); Triton shared-memory numbers come
from ahead-of-time compiles for each target with Triton's bundled ptxas
(`tools/env/sm120_triton_smem_probe.py`).
`tools/env/sm120_portability_check.py` (below) was run on one B300 and one
RTX PRO 6000D; run it on any other real device.

## How gating works

* `rl_engine/platforms/cuda_arch.py` resolves the device to a `CudaArch`
  (family, compute capability, smem opt-in budget). `RL_KERNEL_FORCE_CC=12.0`
  overrides the device for testing and simulation; a value that cannot be parsed
  (including the ambiguous `12`) raises when the registry is built on a CUDA host.
* `rl_engine/runtime/registry.py::CUDA_BACKEND_ARCH_RULES` maps each
  arch-specific CUDA `OpBackend` to an `ArchRequirement`.
  `build_cuda_priority()` inserts the SM90 kernels that `_C` exports only where their rule allows the
  arch, then drops every cuda candidate whose rule rejects the device. Backends
  without a rule (all Triton and PyTorch backends) are never dropped, so every
  op type keeps its portable tail. Dropped entries are logged at INFO and are
  available as `kernel_registry.arch_filtered_backends`.
* Gating follows the device a backend is selected for, not the one that was
  current when the registry was built. `get_op`, `get_logprob_op` and
  `get_attention_op` take an optional `device` (default: the current device),
  read its compute capability and use the lists for that architecture, so an
  SM90 and an SM120 GPU in one process each get their own backends. The lists
  are built once per architecture. An operator that was already handed out is not
  re-selected: ask again for each device. `kernel_registry.cuda_arch` and
  `arch_filtered_backends` describe the device that was current at construction.
* When a dropped backend would otherwise have been selected (it ranked first and
  it instantiates, i.e. its entry point is compiled into `_C`), the replacement
  can use different arithmetic. `get_op` then logs a WARNING once per op type
  and architecture and records the change in `kernel_registry.arch_fallbacks`; with
  `RL_KERNEL_MODE=strict` it raises instead (unset only warns). No gated backend
  can serve a WS2 contract today, so `get_logprob_op` and `get_attention_op`
  only add `cuda_arch` to their provenance. This covers one process: a rollout
  whose `_C` never had the SM90 kernels drops nothing, so comparing a trainer
  with a rollout still means comparing what each selected.
* `rl_engine._C` is compiled for exactly one architecture, the build host's
  (`-gencode=arch=compute_XY,code=sm_XY`, no PTX; `build_tools/extensions.py:306`;
  the SM90 sources use `compute_XYa`, `:398`). Every `_C`-backed rule therefore
  also names `binary_modules=("rl_engine._C",)`: the registry reads the
  `.nv_fatbin` section of the extension and drops `_C` backends when none of
  its entries can load on the device: plain SASS and `sm_XYf` SASS/PTX need the
  same major with minor <= the device's minor, plain PTX needs a cc <= the
  device's, and `sm_XYa` SASS/PTX needs exactly the device cc. An `_C` built on
  an H100 and copied to an RTX PRO 6000D therefore
  falls back to Triton/PyTorch instead of failing at the first launch with
  "no kernel image is available". When the file or section cannot be read the
  probe gives no verdict and construction-time checks decide, as before.
  `FLASH_ATTN` is probed the same way against `flash_attn_2_cuda`.
* SM90 behaviour is unchanged with an `_C` built for the device: on cc 9.0 every
  arch rule allows and the lists equal the previous ones
  (`test_sm90_priorities_are_unchanged`).

## Findings

"Before" is the code on `main` at 93384d0f, which the file and line references
in the table point into; "after" adds the gating above. Two build
situations matter: **(D)** `_C` built on the device itself with the default
`pip install -e .`, and **(F)** `_C` built on the device with
`KERNEL_ALIGN_FORCE_SM90=1` / `KERNEL_ALIGN_DET_GEMM_SM90=1` (so it exports the
`*_sm90` entry points) or an SM90-built `_C` loaded on another arch **(X)**.

| op_type | Backend | Arch requirement | SM90 before → after | SM103 before → after | SM120 before → after | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `logp` | `CUDA_FUSED_LOGP_SM90` | Hopper; sm_90a TMA build | 1st (F + `RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP=1`) → unchanged | 1st in (F)+opt-in → **not inserted** | 1st in (F)+opt-in → **not inserted** | old `registry.py:1012` inserted for `cc_major in (9, 10, 12)`; sources compiled only as `sm_XYa` (`build_tools/extensions.py:387-401`), the wrapper does not check the arch, and this change did not validate the kernel off Hopper |
| `logp`, `logp_indexed`, `logp_online*` | `CUDA_FUSED_LOGP_GENERIC` | any arch `_C` has code for | 1st → 1st | 1st → 1st (D); dropped in (X) | 1st → 1st (D); dropped in (X) | static `__shared__` only (`csrc/cuda/logprob/fused_logp_kernel.cu:24-304`) |
| `logp_deterministic*` | `CUDA_DETERMINISTIC_LOGP` | any arch `_C` has code for | 1st → 1st | 1st → 1st (D); `PYTORCH_NATIVE` in (X) | 1st → 1st (D); `PYTORCH_NATIVE` in (X) | static `__shared__` only (`deterministic_logp_kernel.cu`) |
| `batch_invariant_logp` | `CUDA_BATCH_INVARIANT_LOGP_SM90` | Hopper | 1st in (F) → unchanged | not inserted (cc 9 check) → not inserted | not inserted → not inserted | `rl_engine/backends/cuda/logprob/batch_invariant_logp.py:23` rejects cc != 9 |
| `batch_invariant_logp` | `TRITON_BATCH_INVARIANT_LOGP` | none | 1st (D), 2nd in (F) → unchanged | 1st → 1st | 1st → 1st | 16 B shared on sm_90/100/103/120 (table below) |
| `linear_logp` | `CUDA_FUSED_LINEAR_LOGP_SM90` | Hopper | 1st in (F) → unchanged | not inserted → not inserted | not inserted → not inserted | old gate `cc_major == 9`; now the rule |
| `rope` | `CUDA_ROPE_SM90` | Hopper | 1st → 1st | 1st; in (F) instantiates and **raises on the first call** → **dropped**, `TRITON_ROPE` 1st | same → **dropped**, `TRITON_ROPE` 1st | listed first unconditionally (old `registry.py:618`); `RoPESM90Op.forward` raises off Hopper (`rl_engine/backends/cuda/rope/rope.py:141`) |
| `embedding` / `lm_head` | `CUDA_SM90_EMBEDDING` / `CUDA_SM90_LM_HEAD` | Hopper | 1st in (F) → unchanged | not inserted → not inserted | not inserted → not inserted | wrappers require cc 9 (`backends/cuda/embedding/embedding.py:17`, `lm_head.py:19`) |
| `det_gemm` | `CUDA_DET_GEMM` | sm_90+ (TMA) | 1st → 1st | 1st; (D) fails closed at construction → Triton; unchanged | same; unchanged | auto mode needs the cuBLASLt contract (cc 9 only, `backends/cuda/gemm/det_gemm.py:63`) or the SM90-kernel marker (`:128`); the kernel itself is mma.sync + non-multicast TMA, 24.6 KB smem (`csrc/cuda/gemm/det_gemm_kernel.cu:258,468,518`), nothing Hopper-exclusive. Kept off Hopper only when built with `KERNEL_ALIGN_DET_GEMM_SM90=1` on that arch; **unverified on SM103/SM120 hardware** |
| `silu` / `swiglu` | `CUDA_SILU` / `CUDA_SWIGLU` | any arch `_C` has code for | 1st → 1st | 1st → 1st (D); Triton in (X) | 1st → 1st (D); Triton in (X) | elementwise CUDA (`csrc/cuda/activation/activation.cu`) |
| `attention`, `ws2_attention` | `CUDA_DETERMINISTIC_ATTENTION` | any arch `_C` has code for | 1st → 1st | 1st → 1st (D) | 1st → 1st (D) | plain CUDA, static smem; **head dim must be 128** (`csrc/cuda/attention/deterministic_attention.cu:20,223`), so Qwen4-35B-A3B (head dim 256) cannot use it on any arch |
| `attn` | `FLASH_ATTN` | sm_80+, `flash_attn_2_cuda` must carry code for the device | 1st → 1st | 1st → 1st if the installed wheel has sm_100/sm_103 code, else dropped → `PYTORCH_ATTN` | same with sm_120 | `FlashAttentionOp.__init__` only imports (`backends/cuda/attention/flash_attn.py:619-637`); a wheel without the arch fails at first launch |
| `logp` | `FLASHINFER` | — | module does not exist (`rl_engine.kernels.ops.cuda.flashinfer`), always skipped at load | same | same | `registry.py:71` |
| semantic `attention` (`rlkernel.attention.deterministic.v1`) | FA4 CuTe strict runtime | sm_90 / sm_100-family | not in any priority list; bound explicitly through `AttentionAblationOp` | FA4 `sm100` schedule (descriptor `registry.py:294`) | **not supported**: the strict schedule is the sm_100 FA4 kernel; it fails closed when the CuTe API or kernel is missing | `backends/cuda/attention/flash_attn.py:41-63` |
| DSv4 router / top-k / indexer / mHC / FlashMLA / DeepGEMM | `rl_engine.kernels.ops.cuda.*` called directly by `rl_engine/models/deepseek_v4*` | SM90 only | not registry-dispatched | fail closed with an explicit error | fail closed with an explicit error | `kernels/ops/cuda/matmul/deepgemm.py:97`, `attention/flashmla.py:68`, `attention/dsa_backward.py:35`; DSv4-specific (top-6 sqrt-softplus) and not used by Qwen4 |

## Triton shared memory

AOT compile of the registry-reachable Triton kernels with Triton 3.9 at the
wrapper's launch config (`num_warps=4`, default `num_stages=3`, pointers
16-byte aligned). Values are the compiled `shared` bytes; all are far below
the SM120 budget, so no Triton launch config was changed.

| Kernel (wrapper config, Qwen4 sizes) | sm_90 | sm_100 | sm_103 | sm_120 (budget 101376) |
| --- | --- | --- | --- | --- |
| `batch_invariant_logp` fwd, `BLOCK_V=1024` (vocab 248320 is tiled) | 16 | 16 | 16 | 16 |
| `batch_invariant_logp` bwd | 0 | 0 | 0 | 0 |
| `linear_logp` fwd, 32x64x64 | 12288 | 12288 | 12288 | 12288 |
| `linear_logp` deterministic partial, 32x64x64 | 12288 | 12288 | 12288 | 12288 |
| `vocab_parallel` tile stats, `BLOCK_V=1024` | 16 | 16 | 16 | 16 |
| `ratio_kl` fwd, `BLOCK_V=2048` | 16 | 16 | 16 | 16 |
| `rmsnorm` fwd, hidden 2048 | 16 | 16 | 16 | 16 |
| `rope`, rotary dim 64 / head dim 256 | 0 | 0 | 0 | 0 |
| `swiglu` fwd, `BLOCK=1024` | 0 | 0 | 0 | 0 |
| `det_gemm` tree leaf, 64x64x32 | 0 | 0 | 0 | 0 |
| `det_gemm` fp32, 64x64x32 | 32768 | 32768 | 32768 | 32768 |

Reproduce with `python tools/env/sm120_triton_smem_probe.py`. The
tutorial-style kernel `rl_engine/backends/shared/triton/attention/triton_attn.py`
is not reachable from the registry and does not compile with Triton 3.9
(`tl.make_block_ptr` was removed), so it was left alone.

### Sizing new Triton kernels

Use `rl_engine.platforms.cuda_arch`:

```python
from rl_engine.platforms.cuda_arch import fit_triton_config

cfg = fit_triton_config(
    block_m=64, block_n=64, block_k=256, num_stages=3, dtype_bytes=2,
    shrink=(),                      # only num_stages may change
    families=("blackwell_consumer",),  # no change on Hopper / datacenter Blackwell
)
kernel[grid](..., BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_K=cfg.block_k,
             num_stages=cfg.num_stages)
```

The estimate `max(num_stages, 1) * (BM*BK + BK*BN) * bytes + extra_bytes` upper
bounds what Triton 3.9 allocated in measured compiles (`num_stages * per_stage`
on sm_90, `max(num_stages - 1, 1) * per_stage` on sm_120). Pass operands that
stay resident in shared memory for the whole loop (e.g. a `[BLOCK_M, 256]` Q
tile for head dim 256, or a 128x128 FP32 state matrix = 64 KiB) as `extra_bytes`.
Keep `shrink=()` for any block that is part of a batch-invariance or
fixed-reduction-order contract: changing `BLOCK_K` / a chunk size changes the
bits. The default `shrink=("n", "m")` never touches `BLOCK_K`, which is the reduction axis of a
plain `tl.dot` loop, so it leaves that kernel's accumulation order alone. In an attention-style
kernel `BLOCK_N` is the KV reduction axis: pass `shrink=("m",)` or `shrink=()` there. Pass `"k"`
explicitly only for a kernel whose results are not bound to such a contract.
Then confirm with the probe script, which compiles for sm_120 without a GPU.

## Checking a real device

```bash
python tools/env/sm120_portability_check.py            # JSON on stdout, exit 1 if a smoke call fails
RL_KERNEL_FORCE_CC=12.0 python tools/env/sm120_portability_check.py --assume-sm90-build  # CPU simulation
```

GPU mode reports the arch, the table smem limit next to
`shared_memory_per_block_optin` from the driver, the filtered backends, and for
each op type on the Qwen4-35B-A3B path the selected backend plus a tiny smoke
call (shape and finiteness only).

## Known gaps (need hardware)

* On SM103 and SM120, hardware checks covered the registry gating, the `_C`
  fatbin probe (on an `_C` built on the device) and the smoke calls of
  `sm120_portability_check.py` (shape and finiteness). No kernel on this page
  was checked numerically or bitwise there.
* `CUDA_DET_GEMM` with `KERNEL_ALIGN_DET_GEMM_SM90=1` on SM100/SM103/SM120 is
  allowed by the rule (no Hopper-exclusive instruction) but untested; whether
  the `sm_90`-named sources even build as `sm_103a` / `sm_120a` is untested.
* The fatbin probe reads `a` / `f` targets from the entry-header flags
  (`0x100000` / `0x200000`), as written by the CUDA 13.5 `fatbinary` for the
  `sm=XYa` / `sm=XYf` arguments `nvcc` passes it. CUDA 12.x `fatbinary` was not
  checked; if it did not set them, an `a` entry would read as plain (optimistic).
  `extension_fatbin` in the `sm120_portability_check.py` report shows what was
  read from the real `_C`. The verdict is per module, not per translation unit.
* The online path of `FusedLogpGenericOp` picks its launch variant from
  `multiProcessorCount` (`fused_logp_kernel.cu:514-520`); bitwise equality
  across GPUs with different SM counts is not claimed.
