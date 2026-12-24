# Runtime Dispatch

RL-Kernel routes operators through `KernelRegistry`. Callers request an operator by
logical type, and the registry selects the first available backend for the current device.

## Dispatch Flow

1. Detect platform from `device_ctx`.
2. Load the priority list for the requested operator type.
3. Try each backend in priority order.
4. Cache successfully constructed operator instances.
5. Skip backends that already failed in the current process.

WS2 Attention uses the stricter `KernelRegistry.get_attention_op(contract)` path. In addition to
platform priority, this path requires a backend capability descriptor and checks the requested
role, mode, dtype, TP/CP layout, LSE export, deterministic merge, packed varlen, and KV-cache
semantics. Incompatible candidates produce explicit rejection reasons and are never used as an
undeclared fallback. See [WS2 CP-aware Attention contract](../contracts/ws2-cp-attention-contract.md).
WS2 TP-aware logprob uses the stricter `KernelRegistry.get_logprob_op(contract)` path. In
addition to platform priority, this path requires a backend capability descriptor and checks
the requested role, dtype, TP/CP layout, padded-vs-real vocab masking, inactive-token
support, vocab-domain LSE export, and deterministic TP merge semantics. Incompatible
candidates produce explicit rejection reasons and are never used as an undeclared fallback.
The contract objects and their normative reduction semantics are documented in
`rl_engine.contracts.operators.logprob`.

## Workload checks for semantic operators

Set `OperatorRequirements.workload` to check the input before instantiating a backend.
Omit it to keep the existing lookup and request serialization.

```python
from rl_engine.runtime.registry import kernel_registry
from rl_engine.runtime.semantic_registry import OperatorRequirements, WorkloadRequirements

resolution = kernel_registry.semantic.session().resolve(
    semantic_op="selected_logprob",
    requested_backend="rlkernel.reference_logp",
    target="rollout",
    requirements=OperatorRequirements(
        device="cpu",
        dtype="float32",
        topology={"world_size": 1, "tensor_parallel_size": 1, "context_parallel_size": 1},
        alignment_properties={"numerical_contract_id": "contract.selected_logprob.strict.v1"},
        workload=WorkloadRequirements(
            shape=(1, 4, 151936), layout="contiguous", max_workspace_bytes=256 * 1024**2
        ),
    ),
)
```

Declare each device once under `validated_workloads`. The registry treats `gpu` and
`cuda` as the same device, and normalizes `ascend`, `ascend:<id>`, `npu:<id>`, and
`npu` to `npu` (rejecting duplicate device aliases such as `{"npu": ..., "ascend": ...}`).
Shapes and expert counts match as whole, ordered tuples.
Optional `phase` (`train`, `prefill`, `decode`, `verify`) and `direction`
(`forward`, `forward_backward`, `backward`) / `requires_grad` filters on
`WorkloadRequirements` are omitted from `to_dict()` when unset; when set, they are
checked against `validated_workloads[device]["phases"]` and `["directions"]` and fail
closed if undeclared or unsupported.
An undeclared optional dimension accepts only `None`. A concrete value such as
`speculative_draft_len=0` requires an explicit match or a wildcard (`*` or `any`).
If a backend constrains an optional dimension, its domain must allow `None` for a
request that omits it. A budget requires a known workspace bound at or below the
limit. Rejections appear in `OperatorResolutionError.trace.capability_decisions`.
`OperatorSelector` shares the same `evaluate_workload_decisions` helper and validates
consistency between `OperatorRequirements.workload` and `OperatorWorkloadKey`.

With workload checks enabled, reference LogP accepts only contiguous CPU and CUDA
inputs with one of seven `[batch, tokens, vocab]` shapes. These are `(1, 2, 17)`,
`(2, 16, 257)`, `(3, 7, 1025)`, `(4, 128, 4096)`, `(1, 1, 151936)`, `(1, 4, 151936)`
and `(4, 27, 151936)`. The `train`, `prefill` and
`decode` tags record validation coverage for phase-aware selection; direct lookup
enforces them when `WorkloadRequirements.phase` is supplied.
The static bound covers four FP32 buffers at the largest declared shape, including
backward. It overestimates smaller inputs and excludes caller-owned inputs and
allocator overhead. ROCm, sharded vocabularies and speculative decoding
remain outside `rlkernel.reference_logp`'s validation scope.

## Ascend NPU capability registration and strict filtering

Ascend NPU Dense operators (`selected_logprob`, `linear_logprob`, `det_gemm`,
`sampling`, `chunked_grpo`, `embedding`, `lm_head`, `rmsnorm`, `rope`, `swiglu`,
`silu`, and `attention`) are registered in `kernel_registry.semantic` with explicit
`numerical_contract_id`, `implementation_kind`, `validated_workloads["npu"]`
(including `phases`, `directions`, `layouts`, and `shapes`), conservative static
`workspace_bytes`, and `platform_capabilities` (`PlatformCapabilities` checks from
`rl_engine.platforms.capabilities`).

- Use `session.filter_candidates(...)` to inspect every candidate's inclusion/exclusion
  reasons, or `session.resolve_best(...)` to select a strictly qualified candidate
  and fail closed with complete per-candidate reasons if none qualifies.
- Use `session.execute_verified(resolution, instance, ...)` (or `OperatorBridge.execute_verified`)
  to audit actual runtime execution:
  - Enforces an explicit descriptor `allowed_methods` allowlist (defaulting to `("__call__",)`)
    and verifies class-owned bound-method ownership before invoking the callable.
  - Validates runtime input tensor device, floating dtypes, declared `workload.shape`, and
    contiguity against `resolution.requirements` before invocation.
  - Serializes per-instance telemetry reset, invocation, and inspection under a per-instance
    `RLock`, requiring a fresh per-invocation `last_run` record unless the descriptor explicitly
    declares `execution_audit="fail_closed_native"`.
  - Validates returned output provenance (tensor structure/device/dtype/shape/contiguity)
    against the descriptor's `output_contract` (defaulting to `"same_as_input"`).
  - Fails closed with `OperatorExecutionError` (with attached `OperatorExecutionInspection`)
    on any input, method, telemetry, output, or exceptional-exit deviation (chaining the
    original exception as `__cause__`).
- Single-card Ascend 910B live verification (skipped cleanly on CPU-only hosts):

```bash
pytest -q tests/runtime/test_ascend_task30_capabilities.py -k TestAscendTask30LiveNPU
```

## LogP Priority

| Platform | Priority |
| --- | --- |
| CUDA | CUDA generic LogP by default; experimental SM90 fused LogP only when explicitly enabled, FlashInfer, Triton generic, PyTorch native |
| ROCm | AITER, Triton generic, PyTorch native |
| CPU | PyTorch native |

For CUDA devices with compute capability 9.0 or newer, the registry only inserts
the legacy SM90 LogP backend when `RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP=1` is
set. The fused linear logp SM90 backend is gated separately and remains the
default linear logp backend when the extension is built on Hopper.

## Relevant Files

- `rl_engine/runtime/registry.py`
- `rl_engine/platforms/device.py`
- `rl_engine/kernels/ops/`
