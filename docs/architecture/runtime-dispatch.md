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

## Platform Identity

A device name is a request, not a fact. ROCm, MUSA and Ascend NPU (through `transfer_to_npu`)
can expose their devices under the CUDA-shaped `torch.cuda` API, so the registry asks
`resolve_device_type` in `rl_engine/platforms/device.py` before choosing a priority list: on
those runtimes a request for `cuda` resolves to `rocm`, `musa` or `npu` and can never select an
NVIDIA backend.
`resolve_device_type` answers what the request means, so a ROCm wheel resolves to `rocm` even
when no device is visible; `runtime_device_type` and `device_ctx` report the executable
hardware, so such a headless ROCm build still reports `cpu`. On a machine without such a
runtime the requested name is not rewritten to `cpu` (aliases still normalize: `gpu` to
`cuda`, `hip` to `rocm`), so the CPU-only case keeps `cuda` as the caller's intent. A device
type that has no registered platform at all is rejected instead of borrowing the CPU priority
list, because running the CPU backend would hide an unsupported request. MUSA is
decided by the process-wide `device_ctx`, so resolution costs nothing per request, and a
`musa` request on a runtime that is not MUSA fails instead of falling back to another
platform. Requirements handed to the semantic catalog are declarative: engine adapters derive
them from the tensor's own device (`torch.version.hip` names ROCm), and directly constructed
requirements are not rewritten.

## Declared Capabilities

`rl_engine/runtime/semantic_registry.py` compares a request against what each backend
descriptor declared, one decision per capability dimension: `phase` (prefill, decode,
training, verify), `state_dtype`, `gradient` and `numerical_profile`. An omitted request
constrains nothing and adds no decision, so previously valid requests are unchanged. An empty
set or `None` on the descriptor means *not declared*, never *supported*: a constrained
dimension the backend never declared fails under its own name, and the trace names the
capability instead of reporting a generic mismatch. A non-strict policy does not waive these
failures, because a phase or gradient the backend never qualified cannot be recovered by
falling back.

For these four dimensions a request must name a concrete value; only a descriptor may declare
the `*`/`any` wildcard. In `OperatorRequirements` the new dimensions are keyword-only, so
`schema_version` stays the fifth positional argument; `OperatorBackendDescriptor` keeps
`schema_version` in its thirteenth position. Both records keep schema `v1`: the added
dimensions are optional keyword-only fields whose defaults mean "not constrained" on a request
and "not declared" on a descriptor. Unset dimensions are omitted from serialized records, so
records and undeclared descriptors keep their previous payload and descriptor fingerprint;
descriptors that declare a capability necessarily change fingerprint because their declared
identity changed. The shipped deterministic selected-logprob descriptors and the CPU smoke
fixtures declare the `decode` and `training` phases, the `float32`/`bfloat16`/`float16` state
dtypes, gradient support, and their algorithm profile. The unresolved runtime-native
descriptors and the attention/ffn descriptors carry no declaration yet, so a request that
constrains one of these dimensions for them fails loudly rather than assuming support.

## Relevant Files

- `rl_engine/runtime/registry.py`
- `rl_engine/runtime/semantic_registry.py`
- `rl_engine/platforms/device.py`
- `rl_engine/kernels/ops/`
