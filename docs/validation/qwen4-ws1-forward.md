# QW4-29 forward-chain diagnostics

[Issue #923](https://github.com/RL-Align/RL-Kernel/issues/923) asks where two
teacher-forced Qwen4 text passes first diverge. A changed activation can round
away at the next residual addition. Final logits alone cannot locate that change.

## Collect one pass

Use the same checkpoint, tokens, positions, masks, precision profile and replay
decisions for both runs. Save provider revisions and the input manifest alongside
each trace. A QW4-02 header alone cannot verify token identity.

The model adapter calls `record_activation` at the producing operator, before
scratch buffers are reused. Pass the [QW4-02 module](https://github.com/RL-Align/RL-Kernel/pull/1002)
as `api`. It owns tensor hashing, schema checks and serialization. This also lets
the validator run against a pinned version while the trace PR is in review.

```python
from rl_engine.validation.models.qwen4_ws1_forward_chain import record_activation

# provider_metadata comes from the execution being observed. It includes
# the actual kernel ID, backend, weight digest and scheduling information.
records.append(
    record_activation(
        api,
        ple_residual,
        layer_index=1,
        layer_type="ple",
        sublayer="ple_conv",
        hc_stream=None,
        tensor_role="output",
        ple_conv_state_hash=api.hash_tensor(outgoing_history),
        **provider_metadata,
    )
)
```

Use physical, zero-based backbone indices. In both tested QW4-02 revisions,
the PLE record alone uses configuration ID 2 for `layers.1.ple`. Its visit
still occurs before the second layer's first HC. Keep this convention in
`_trace_id` if the upstream schema changes. Never sort traces by layer ID.

For each run, use `forward_boundaries(depth)` to inspect the required order.
These combined observations have `hc_stream=None`. Use the `output` role
except for the pre-MoE HC visit described below.

1. Capture the token embedding.
2. At the configured PLE layer, capture the residual and outgoing convolution
   history before attention.
3. For every layer, capture HC before attention, the GDN or QSA output
   projection, HC before MoE, and the combined MoE output. Both HC visits
   use `hc_combine`. At [QW4-02 revision b10f3afe](https://github.com/RL-Align/RL-Kernel/commit/b10f3afed1ef3d79183798750978f5f7a092e05f),
   use `output` for the first and `hc_hidden` for the hidden input to MoE.
   This keeps the sites unique without changing token positions or HC streams.
   With the older `a82b5b21` API, the adapter retains two `output` visits.
4. Capture the LM head at the final backbone index.

This gives 19 required records for the four-layer fixture and 163 for the
40-layer chain. Include finer observations in execution order on both sides
to localize changes within an operator. Preserve available GDN state, selected
QSA blocks, KV scales and route replay digests. Missing state cannot be
reconstructed from an activation hash.

## Compare revisions

```python
from rl_engine.validation.models.qwen4_ws1_forward_chain import compare_forward_chains

reference = api.OperatorTrace.from_json(saved_trace)
candidate = api.OperatorTrace(header, tuple(records))
difference = compare_forward_chains(reference, candidate, depth=4, api=api)
```

Keep the original reference while testing a changed provider. First reproduce
the four-layer case, then repeat with `depth=40`. Report the visit index, key,
expected value and actual value. Pass the same QW4-02 module used for capture.
When installed at `rl_engine.runtime.provenance.qwen4_trace`, it is the default.

Following the [QW4-02 review](https://github.com/RL-Align/RL-Kernel/pull/1002#issuecomment-7830473608),
comparison separates policy checks from numerical differences.

1. QW4-02's `assert_strict_provenance` checks each trace before comparing
   values. A fallback or backend substitution raises `ValueError` even on
   identical traces. QW4-02 defines which requests permit automatic backend
   selection and which state hashes each layer must supply.
2. The header schemas must agree. If present, `num_layers` must match the
   requested depth and a weight version or policy step must match across runs.
   The older schema at `a82b5b21` lacks these fields. Keep the weight version
   with the input manifest and check it before comparing older traces.
3. Deployment topology, PLE placement, kernel, schedule, split policy and
   valid backend choices remain available on the original traces. QW4-02
   at `b10f3afe` also treats accumulator dtypes as annotations. A difference
   in annotations alone returns `None`. Compare the same logical tensors
   and observation order even if the two deployments differ.

| Result | Investigate |
| --- | --- |
| `input` | The captured prompt IDs differ. Replay the same sequence before comparing operators. |
| `interface` | Missing, reordered or renamed observations, or a missing state field. Verify the adapter against the provider. |
| `provenance` | Checkpoint, weights, version or numerical profile mismatch. Resolve it before interpreting tensor differences. |
| `state` | The first differing cache, routing, selection or scale digest. Inspect that state before investigating later outputs. |
| `tensor` | QW4-02 hashes cover dtype, shape and bits. Check the first two before attributing the change to arithmetic. |
| `None` | All required boundaries, supplied tensor and state digests, and required provenance agree for these inputs. |

### Alignment limits

This locator compares whole observations in visit order. Each trace must
use one request ID and one logical position for the whole pass when the
schema provides them. Capture rejects mixed coordinates. Comparison reports
an interface difference if the two passes use different coordinates.

The result identifies an operator and a visit index. A visit index does
not identify a token. For chunked prefill or decode, capture canonical
token rows on both sides and use QW4-02's `compare_traces` to align them.
Whole-tensor hashes cannot be split into token hashes after capture.

An observation identifies the first visible difference. To find its cause,
replay that operator on identical inputs and capture intermediate tensors.
A matching pair of reduced traces is insufficient evidence for real-checkpoint
parity, CUDA qualification or QW4-53 selected-token logprob acceptance.

## Capture a VeOmni text pass

For a single unpadded, unsharded sequence, use the loaded Qwen4-Exp text
decoder and its untied LM head in eager eval mode. The adapter calls the
decoder with caching disabled and lets the model construct its positions.
It leaves model weights and arithmetic alone. Hooks are scoped to the call
and removed on both success and failure. Hashing synchronizes device work,
so keep it out of throughput measurements.

```python
from rl_engine.validation.models.qwen4_veomni_trace import trace_veomni_forward

trace, logp = trace_veomni_forward(
    api, text_model, lm_head, tokens, header=run_header, metadata=read_provider
)
```

- `tokens` is a one-dimensional int64 sequence with at least two tokens.
  `run_header` is the QW4-02 runtime provenance for this checkpoint and run.
  At `b10f3afe`, explicitly set `num_layers=4` for the reduced fixture
  (the default is 40) and set `weight_version` to the actual policy step.
  The prompt uses the `input` role at `token_embedding` (`input_ids` on the
  older API).
- `read_provider(module, index, sublayer)` returns keyword arguments for the
  QW4-02 record. Include requested and actual backends, fallback flag,
  kernel ID, accumulator dtype, schedule ID, split policy and weight hash.
  At `b10f3afe`, supply `gdn_state_hash` at each `gdn_out_proj` and both
  `qsa_selected_block_hash` and `kv_fp4_scale_hash` at each `qsa_out_proj`.
  The adapter supplies the site, tensor hash and PLE history itself.
  Strict capture fails if the provider cannot expose the required state.
  An uncached decoder may need additional instrumentation for this step.
  Never substitute placeholder digests for live state.
- VeOmni returns a PLE update. The adapter observes the sum at the next HC
  input and the final nine inputs of the padded dilated convolution. It
  checks that PLE is attached to the second decoder layer. The uncached
  forward does not establish recurrent-cache parity.
- In addition to the required outputs, the adapter records the input IDs
  and FP32 selected-token logprobs. This gives 21 or 165 observations.
  Use the same observation set on both sides. The diagnostic uses
  `NativeLogpOp.forward_fp32` with logits at positions 0 through T-2 and
  target IDs at positions 1 through T-1. The returned CPU scores are
  independent of the production sampler.

Run the CPU contract tests from the repository root.

```sh
python -m pytest -q tests/validation/models/test_qwen4_ws1_forward_chain.py \
    tests/validation/models/test_qwen4_veomni_trace.py
```

The CPU fixture uses synthetic BF16 weights. It captures the FP32 state
returned by the GDN sequence reference and the scale bytes used to
dequantize NVFP4 K/V. At 11 tokens, the last query selects one of two
complete four-token blocks plus the three-token tail. The QSA selector
uses mean keys in place of a learned indexer. The selected tokens form
the attention mask.

With QW4-02 available, the tests round-trip 4- and 40-layer traces and
locate a bit flip at the second HC visit. Three more tests change only
the reported GDN state, selected block ID or KV scale after computation.
All activation hashes must still match, and the comparator must identify
the affected field and layer. Unique-site and mandatory-state checks
require the newer trace API. This fixture does not exercise a live cache.

## Capture QSA state from VeOmni and QW4-07

For an eager, unpadded pass with [QW4-07](https://github.com/RL-Align/RL-Kernel/pull/1246)
already attached, set `qsa_kv_backend` to the backend the run must use.
Keep supplying execution metadata and GDN state. Omit both QSA state
fields from `read_provider` because the adapter now reads them at the source.

```python
trace, logp = trace_veomni_forward(
    api, text_model, lm_head, tokens,
    header=run_header, metadata=read_provider, qsa_kv_backend="qw4_21_pytorch",
)
```

The example requires QW4-21's CPU reference. For CUDA, configure the
QW4-07 hook to require CUDA and request `qw4_21_cuda` here. Set
`run_header.quant_scale_rounding_id` to the agreed K/V recipe ID
(`e4m3-per16/vllm-90d317c0` at QW4-07 revision `b9f5c51e`).
The adapter checks the observed backend, recipe, post-RoPE stage and
sequence shape. Each layer must run its indexer and then call its K/V
hook once during this pass. An earlier call's provenance cannot satisfy
a later pass.

For comparable traces, both providers must use the same state encoding.

- **Selection.** Hash ordered int32 block IDs of shape `[T, block_topk]`
  with QW4-02. Pad unused slots with `-1`. Keep the indexer's order,
  including ties. VeOmni returns token positions with a different layout.
  For 11 tokens, ratio 4 and budget 512 blocks, it reserves eight token
  columns for two complete blocks on every row. The partial block begins
  at column eight even on the first row. The adapter verifies complete
  blocks, causality, uniqueness, tail and padding before hashing block IDs.
- **K/V scales.** Use the current QW4-07 `kv_fp4_scale_hash`. A direct
  reference must call `hash_e4m3_scales` separately on K and V in
  `[1, kv_heads, T, head_dim // 16]` layout and then call
  `combine_kv_scale_hashes(k_hash, v_hash)`. QW4-02's hash of a stacked
  tensor encodes different metadata and will disagree even for identical
  scale bytes. Investigate encoding before interpreting a scale difference
  as numerical drift.

Omitting `qsa_kv_backend` keeps the original provider-supplied interface.
The adapter installs no quantizer and never changes the attention inputs.

## Capture the eager GDN state

Set `capture_eager_gdn=True` and omit `gdn_state_hash` from the provider
when using VeOmni's standard eager chunk operator with FP32 state.
The [pinned operator](https://github.com/ByteDance-Seed/VeOmni/blob/3336c403bc86e68927bbc1259571402333e0facb/veomni/ops/kernels/gated_delta_rule/chunk_gated_delta_rule/standard/eager.py)
computes the final state even when an uncached forward discards it. The
adapter requests that state from the same invocation, hashes it, and
returns the original output and `None` to the decoder. It never runs a
second scan. For comparison with the sequence reference, hash the
request's contiguous FP32 state in `[value_heads, V, K]` order. VeOmni
returns `[1, value_heads, K, V]`.

Use an exclusive, uncompiled model instance for this option. The adapter
temporarily replaces each layer's reference to the operator and restores
it on exit, including exceptions. It leaves the shared handle intact.
For a fused backend, supply the observed state through `read_provider`.
Chunked and recurrent updates can round differently even when the BF16
outputs agree. Record which algorithm produced the state.

## Trace expert dispatch after replay

Use `route_digest` on both runs to observe what the routed experts consume.
VeOmni can replace the gate's choices and recompute weights before calling
`mlp.experts`. For a single unpadded request starting at position zero,
the following example uses QW4-27's route record format at `c0434fd6`.
Use the same logical sequence ID on both sides.

```python
import torch

from rl_engine.contracts.operators.moe_routing import MoERoutingContract
from rl_engine.ops.moe.route_replay import record_routes, route_hash

contract = MoERoutingContract(text_model.config.num_experts, text_model.config.num_experts_per_tok)


def digest(layer_index, ids):
    length = ids.size(0)
    record = record_routes(
        ids[None],
        torch.ones((1, length), dtype=torch.bool, device=ids.device),
        torch.tensor([sequence_id], dtype=torch.int64, device=ids.device),
        layer_index,
        contract,
        token_positions=torch.arange(length, device=ids.device)[None],
    )
    return route_hash(record, contract)


trace, logp = trace_veomni_forward(
    api, text_model, lm_head, tokens, header=run_header, metadata=read_provider,
    capture_eager_gdn=True, qsa_kv_backend="qw4_21_pytorch", route_digest=digest,
)
```

The callback receives a private int32 copy of the ordered `[T, top_k]` IDs.
It records no replay policy itself. Install any replay controller separately.
Supply execution metadata for the three additional visits per layer, omitting
`route_replay_hash` at those sites. The adapter supplies that field from
the callback. The trace now has 33 records at four layers or 285 at forty.

| Site | Tensor role | What the first difference means |
| --- | --- | --- |
| `moe_router` | `routed` | The route digest covers expert sets and logical coordinates. The tensor hash also preserves slot order. |
| `moe_router` | `weights` | The actual dispatch weights differ despite matching IDs. Preserve their original dtype. |
| `moe_routed_experts` | `output` | The routed output differs before adding the shared expert. |

For tied logits, compare free selection first, then replay the same IDs to
isolate weight and expert arithmetic. Check weights separately because
VeOmni recomputes them from logits when a replay controller supplies IDs.
Matching replayed decisions alone cannot establish independent router parity.
