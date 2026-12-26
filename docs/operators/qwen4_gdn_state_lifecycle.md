# QW4-19 GDN state lifecycle

Status, December 18, 2026: the eager copy/session layer has H100 evidence and
the pinned #1121 hook has CPU control-flow coverage. The owners have confirmed
the integration boundary. Live scheduler and strict GPU handoff qualification
remain unfinished; PR #1188 stays Draft.

## Confirmed ownership and interface

- [fusheng-ji's reply](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7777698333)
  confirms the QW4-14/17 interface below.
- [WEIXILIN0307's reply](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7806899916)
  asks that QW4-19 fixtures/helpers stay in #1188 and test the updated #1121 hook.
- vLLM owns slots and prefix allocation. #1119 owns refits, scheduler cache reset
  and worker version acknowledgements. The standalone session must not become a
  second engine allocator or reset owner.
- Current fixture pin: #1121 `382df4eba198669c344bbe8b64a6bb180baf0a8b`.
  The updated hook supports eager mixed prefill/decode and concurrent decode.
  CPU fixtures verify this control flow; real GPU arithmetic is still separate.
- Intended vLLM pin: `5a7d93702`. This differs from our initial source-only audit
  of v0.33.0 at `3a4d82f569a9f57054ba81633e9b6c73b34b51fe`.

| Boundary | Confirmed semantics |
| --- | --- |
| Recurrent bank | Contiguous `[slots, HV, V, K]`, Qwen4 `[slots, 32/tp, 128, 128]`. Initial engine profile is FP32; BF16 is separate. |
| Convolution bank | Oldest-first logical `[slots, C, 3]`, `C=8192/tp`; physical SD `[slots,3,C]` or DS `[slots,C,3]`. |
| Channels | Flat rank-local q, k, v: q `[0,2048/tp)`, k `[2048/tp,4096/tp)`, v `[4096/tp,8192/tp)`. |
| Slot zero | vLLM reserves zero and pads decode indices with it. RL-Kernel numerical operators have no null sentinel. Drop dummy/padded rows before operator calls. |
| Fresh request | Both states must be initialized. The current hook zeros gathered local state for fresh prefills, preserving engine ownership of physical pages. |
| Checkpoint | Offset t is relative to the current request step. Recurrent state is after t tokens; history is raw pre-convolution input rows t-3 through t-1. Exporter expects t=0 or t>=3. |

The hook snapshot preserves its provider and dtype conversions: history is promoted
to FP32 and cast to physical convolution dtype on write. QW4-19 does not substitute
its no-cast snapshot contract for these arithmetic boundaries. The provider comes
from the QW4-18 combined training-forward path; #1022/#1023 remain relevant numerical
dependencies, not implicit additions to this draft.

## Components in this PR

- `contracts/operators/gdn_state.py`: shared identity, snapshot and lease metadata.
- `reference/linear_attn/state_lifecycle.py`: independent CPU request lifecycle
  oracle. Caller-selected slots, both-state reset/commit/restore, independent
  snapshots, stale/foreign handles and incompatible metadata rejection.
- `reference/linear_attn/cache_boundary.py`: CPU physical/logical SD/DS comparator.
- `integrations/engines/rollout/vllm/gdn_cache.py`: experimental eager CPU/CUDA
  bank reads/writes, alias-safe physical prefix copies and selected-slot reset.
  CPU indices only; contiguous banks; slot zero excluded; graphs rejected.
- `gdn_session.py`: optional host ownership checks around the eager adapter.
  Identity changes require quiescence and clear non-null banks. This standalone
  API does not replace #1119's scheduler reset or same-version wake protocol.
- Pinned hook fixtures extract the unmodified `_core` AST and inject CPU metadata
  and arithmetic doubles. See [fixture methodology](qwen4_gdn_pinned_hook_tests.md).

Snapshots own copied storage, but their tensors remain caller-mutable. Metadata
validation does not authenticate state bytes. Caller context must distinguish all
state-affecting positions, masks, adapters, multimodal input, topology and numerical
backend. Weight versions must not be reused for different weights. On CUDA, calls
enqueue copies; callers serialize mutations and order streams. Paired writes are
not atomic transactions. Direct bank mutations bypass session checks.

## Evidence and limits

| Evidence | Result | Scope |
| --- | --- | --- |
| December 14 H100 selection | 158 passed, no skips | Earlier CPU references plus eager adapter/session GPU tests, including Qwen4 TP1 storage shapes and explicit stream handoff. |
| Same selection under memcheck | 158 passed, zero errors | Not racecheck, live scheduler, full-model or graph support. |
| December 16 original hook fixtures | 12 passed | Historical CPU tests of #1121 `412286ee`; superseded by current fixture below. |
| December 18 updated hook fixtures | 24 passed | Both layouts; prefix restore, slot reuse, mixed/concurrent requests, request-relative checkpoints, dummy-only/padded rows, deferred writes on failure. Synthetic arithmetic/metadata. |

The H100 implementation source hashes remain the reference for those historical
runs. Updating offline fixtures does not extend the GPU evidence. The graph-rejection
test's empty-graph warning is expected. See [H100 raw results](../../reports/qw4-19/h100-2026-12-14/README.md).

24 measured overhead comparisons covered fork/reset, SD/DS, FP32/BF16, batches
1/16/128. Removing redundant index uploads, conversion and clones reduced prefix-copy
median wall latency 28.4%–46.4% versus the initial adapter. The adapter remains
slower than direct physical PyTorch copies with precomputed indices. There is no
native-vLLM or full-model speedup claim.

## Reproduction

```bash
python -m pytest tests/integrations/engines/test_gdn_pinned_hook.py -q
python scripts/validate_qw4_19_cache.py --cpu-only --output artifacts/qw4-19/cpu
# Separate NVIDIA CUDA run; new output directories required:
python scripts/validate_qw4_19_cache.py --output artifacts/qw4-19/gpu
python scripts/validate_qw4_19_cache.py --memcheck --output artifacts/qw4-19/memcheck
python scripts/benchmark_qw4_19_cache.py --output artifacts/qw4-19/cache-timings.json
```

The validator's existing 158-case selection is unchanged; hook fixtures are run
separately. GPU mode rejects unavailable NVIDIA CUDA and any skipped case. Inputs
are synthetic; these tests need no checkpoint. Scripts record raw logs, commands,
environment and source hashes. Benchmark samples include synchronized wall time,
CUDA event time and peak PyTorch allocation.

## Remaining acceptance work

1. Run the updated hook with the real combined CUDA provider and compare prefix-hit
   continuation with the agreed RL-Kernel recurrent/decode oracle. Do not use native
   vLLM decode as a portable numerical oracle: #1023 reports an H100/B200 difference.
2. Exercise actual scheduler prefix reads, block reuse, post-reset initialization
   and refit/version transitions. Keep this separate from #1119 replay capture,
   whose generation path bypasses prefix reads.
3. Qualify mixed/concurrent GPU request behavior, real allocator strides and model
   data. CPU control-flow coverage alone does not establish arithmetic invariance.
4. Preserve the agreed owner split and document unsupported graphs/speculation.

Automated review at run `50250604261` reported status `partial`, 24/26 selected
items failed, and `budget_exceeded: true`, despite a successful workflow conclusion.
It produced no findings, which does not establish a clean code review. Workflow
budget/configuration has not been changed as part of this task.
