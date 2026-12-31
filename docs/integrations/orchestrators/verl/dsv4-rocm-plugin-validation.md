# DSV4 ROCm Plugin local validation

> Historical #1037 scaffolding snapshot at `0ab84e1`. For the M2F-1 follow-up,
> see [the current integration guide](dsv4-rocm-plugin.md); GPU regression remains NOT_RUN.

## M2F-1 follow-up validation (2026-12-11)

- Focused Plugin/shard/placement/residency suite: **114 passed, 2 skipped**.
  Skips require unavailable Megatron-Core; registry/Hydra use the real pinned
  official verl source. Native GPU engine services are explicit CPU doubles.
- Existing portable ROCm CPU workflow subset: **218 passed, 27 skipped,
  4 deselected**. Full Linux workflow is not runnable on this macOS host:
  Triton and Linux KFD headers are unavailable. Existing exclusions are unchanged.
- Actual CPU/Gloo and upstream ZMQ/SHM tests pass with local sockets permitted.
  The sandbox denies socket binds; the successful run used normal host socket
  access. The documented macOS SHM naming adapter remains in the CPU test only.
- Wheel/sdist builds include the shared and M2F-1 Hydra configurations and new
  reader/report modules. Black/isort/Ruff and shell syntax checks pass.
- AMD GPU/native 43-layer import, HIP IPC, hybrid capacity, three effective GRPO
  updates and measured performance: **NOT_RUN**. Historical AMD run artifacts
  are unavailable; their reported success is not Plugin evidence.

## Original scaffolding snapshot

Date: 2026-12-09 (Asia/Shanghai). Base: `7c307333`.
Environment: macOS arm64, CPython 3.13.12, CPU torch 2.15.0,
tensordict 0.10.0, Hydra 1.3.8. This is not the AMD runtime image.

| Check | Actual result | Limits |
| --- | --- | --- |
| New Plugin contract tests | **49 passed** | Explicit GPU dependency doubles for engine/worker import; no actual MCore/vLLM model execution |
| Official EngineRegistry | **PASS** | Executes the real pinned registry module; GPU engine parent is a CPU contract double |
| Hydra | **PASS** | Real official config tree, primary config and all ten profile override commands |
| CPU module imports | **PASS** | Ownership, weight protocol, launch planner and lazy Actor binding module |
| Full native GPU Engine / vLLM Worker imports | **NOT RUN** | No ROCm/MCore/vLLM GPU dependency stack on this host |
| Distributed ownership transfer | **PASS** | Actual four-process CPU/Gloo transfer, disjoint PP/EP state, original BF16/FP32 bytes, dense-replica divergence rejection |
| Standard bucket lifecycle | **PASS on CPU ZMQ/SHM** | Actual pinned sender/receiver, two processes, two reused buckets, loader readback and cleanup. CPU device services are doubles; macOS SHM names are shortened in the OS service adapter |
| HIP IPC | **NOT RUN** | CPU SHM results are not HIP handle/remapping/lifetime evidence |
| Ruff | **PASS** | All ten new implementation/test Python files |
| Black 24.4.2 / isort 5.13.2 | **PASS** | Repository line length/profile; plugin import adapter order is intentionally preserved |
| Flake8 7.0.0 | **PASS** | Same changed Python scope and repository flags |
| Shell syntax | **PASS** | `bash -n examples/dsv4_rocm/run_grpo_plugin.sh` |
| YAML / JSON / Python syntax | **PASS** | All six packaged YAMLs, new workflow, profiles and changed Python modules |
| Wheel and sdist | **PASS** | Both include all six YAMLs and ten profile JSONs |
| Installed wheel | **PASS** | Installed under an independent temporary target; imports/resources and real Hydra composition work outside the checkout |
| Launcher dry-run / blocked execution | **PASS** | Dry-run exits 0 and prints blockers; normal invocation exits 2 without allocating workers |
| GPU numerical / E2E / performance | **NOT RUN** | No AMD GPU available |

The new tests cover Plugin registration and import boundaries, raw-score autograd,
temperature/transformed-score rejection, logical BOS/padding, trainable export and
optimizer coverage, native optimizer version commit/failure, IPC metadata/schema,
SHA256, tensor shape/dtype, missing/duplicate/unknown names, wrong checkpoint or
version, initial readback without repair, corrupted loader output, subsequent
live readback, PP/EP/dense-DP/expert-DP ownership, geometry and exact rank-map
comparison. A planner test for an EP layout is not runtime training admission.

## Existing CPU CI

The exact test list from `.github/workflows/dsv4-rocm-cpu.yml` was attempted.
It did **not** fully pass on this host:

- Two unchanged modules cannot collect without Triton:
  `tests/integrations/engines/rollout/vllm/test_dsv4_output_head_cache.py` and
  `tests/contracts/operators/test_mhc_contract.py`. The Linux/ROCm Triton
  dependency is not installed on this macOS interpreter.
- Four unchanged parameterizations of
  `tests/examples/test_dsv4_continuous.py::test_kfd_query_filter_preserves_real_allowed_aperture_fields_and_zeros_excluded`
  fail because macOS has no `linux/kfd_ioctl.h`.
- The portable remainder returns **218 passed, 27 skipped, 4 deselected** after
  excluding those two collection-blocked modules and deselecting the four Linux
  KFD cases. Skips identify absent Triton, MCore, verl/vLLM or ROCm GPUs. This
  result does not relabel the full CI attempt as PASS.

No existing test or GPU diagnostic path was edited to hide these limits. The new
Linux CPU workflow uses the immutable official verl checkout for its optional
API tests; the original ROCm CPU workflow remains unchanged. Hosted Linux CI has
not been executed from this local-only development session.

## Reproduction

In a CPU test environment with a pristine official verl checkout at the locked
revision and its CPU import dependencies available:

```bash
export PYTHONPATH="$VERL_CHECKOUT:$PWD"
export RLK_VERL_CHECKOUT="$VERL_CHECKOUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q tests/integrations/common/test_verl_plugin_*.py
```

On macOS the actual Gloo runs used `GLOO_SOCKET_IFNAME=lo0` and permission for
local sockets. Linux uses its allocated network interface. The SHM test changes
only CPU device services and, on macOS, the POSIX memory-name service; the
upstream transport source file is unchanged.

## GPU work still required

All M2F-1–5 and M4-1–5 are **BLOCKED**, not GPU passes. Resolve the sharded
original-weight loaders, EP8 and expert-DP2/PP4 admission, packed-buffer residency
and exact physical-rank/communicator mapping before running them. Then AMD must
complete the independent 20-step raw FP32 parity/effective-update/IPC/readback
regression and matched performance comparison described in
[the integration guide](dsv4-rocm-plugin.md). No model-depth, precision, parallel
layout or numeric fallback is accepted as a substitute.
