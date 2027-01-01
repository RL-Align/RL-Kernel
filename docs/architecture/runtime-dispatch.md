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
`cuda` as the same device. Shapes and expert counts match as whole, ordered tuples.
An undeclared optional dimension accepts only `None`. A concrete value such as
`speculative_draft_len=0` requires an explicit match or a wildcard (`*` or `any`).
If a backend constrains an optional dimension, its domain must allow `None` for a
request that omits it. A budget requires a known workspace bound at or below the
limit. Rejections appear in `OperatorResolutionError.trace.capability_decisions`.

With workload checks enabled, reference LogP accepts only contiguous CPU and CUDA
inputs with one of seven `[batch, tokens, vocab]` shapes. These are `(1, 2, 17)`,
`(2, 16, 257)`, `(3, 7, 1025)`, `(4, 128, 4096)`, `(1, 1, 151936)`, `(1, 4, 151936)`
and `(4, 27, 151936)`. The `train`, `prefill` and
`decode` tags record validation coverage for phase-aware selection. Direct lookup
checks the execution target and does not enforce phase tags.
The static bound covers four FP32 buffers at the largest declared shape, including
backward. It overestimates smaller inputs and excludes caller-owned inputs and
allocator overhead. ROCm, Ascend, sharded vocabularies and speculative decoding
remain outside this validation scope.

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

## H3 Sigma Schedule

`sigma_schedule_h3` has one implementation, the PyTorch reference, on every
platform, CUDA included: CPU construction plus transfer is faster than building
the grid on the device at typical H3 sizes. See
[H3 Sigma Schedule](../operators/h3-sigma-schedule.md).

## Relevant Files

- `rl_engine/runtime/registry.py`
- `rl_engine/platforms/device.py`
- `rl_engine/kernels/ops/`
