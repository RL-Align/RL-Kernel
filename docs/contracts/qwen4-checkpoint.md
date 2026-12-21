# QW4-04 checkpoint weight comparison

Run once at initial load, before the first optimizer step. The BF16 text profile
covers `lm_head.weight` and `model.language_model.*` in the
[pinned HF index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/model.safetensors.index.json).
Vision and MTP have separate profiles. QW4-37 owns subsequent refits and versioning.

## Prepare the checkpoint on CPU

Use a local copy of Hugging Face revision `849378c8db0d4537b7c6731738147378729d8920`.
The 33 safetensors files use 113,646,722,552 bytes. Keep the verified snapshot
unchanged through the audit.

```bash
python -m rl_engine.models.qwen4.checkpoint "$SNAPSHOT" --headers-only
python -m rl_engine.models.qwen4.checkpoint "$SNAPSHOT" --verify-files > files.json
python -m rl_engine.models.qwen4.checkpoint "$SNAPSHOT" --ple-only > ple.json
```

The quick header check verifies file structure. The second command reads every
file and compares the sorted mapping of filenames to SHA-256 against the
[published LFS hashes](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/revision/849378c8db0d4537b7c6731738147378729d8920?blobs=true).
The third command reads only table payloads after checking metadata. Pass
`checkpoint_revision` and `ple_sha256` from this JSON to
[QW4-35](https://github.com/RL-Align/RL-Kernel/pull/1250) as
`checkpoint_revision` and `expected_ple_sha256`. This works before either
engine loads. Checking two copies against each other would miss an identical
error in both.

## Evidence to collect

Use four independent `WeightCapture` instances. Record tensors before their storage
is reused. Supply each process's actual checkpoint revision and save its
`to_dict()` result as JSON under the role name. Use the same initial model load
for all four observations.

| File | Capture point | Expected coverage |
| --- | --- | --- |
| `actor.json` | VeOmni parameters and persistent buffers after `ep_sharded_stream_load` | All text tensors, including live frozen PLE parameters |
| `sync.json` | Initial BF16 `export_weights(model, skip_frozen_ple=True)` iterator | All text tensors except the 128 frozen embedding shards |
| `ple_stream.json` | Each actual verl safetensors batch during the initial dummy-load reload | 128 embedding shards and three int64 hash buffers |
| `rollout.json` | Loaded vLLM tensors and buffers after both transfers finish | All text tensors, including the host embedding table |

### VeOmni actor

For the optional [QW4-07 adapter](https://github.com/RL-Align/RL-Kernel/pull/1246)
at `37bb2ca8`, call `checkpoint_streams.register_veomni_actor(engine_config)`
in each actor process before constructing the HF config. Use the actual verl
`VeOmniEngineConfig`. Enable `ep_sharded_stream_load` and `freeze_ple_embeddings`,
set `frozen_ple_dtype="bfloat16"` and disable `broadcast_model_weights_from_rank0`,
`enable_fsdp_offload` and `mixed_precision`. At the
[pinned verl revision](https://github.com/verl-project/verl/blob/73b8661a77711ab3b125dd40c0fb9dd413dcac18/verl/workers/engine/veomni/transformer_impl.py#L421-L465)
mixed precision would initialize FP32 masters. Use a dedicated initial-load
run. Record the actor EP, PLE and FSDP groups, and verify stream loading in
the loader log. These settings do not select a particular training topology.

Run this audit **separately from weight sync**, on all ranks of the same
quiescent snapshot, before the first optimizer step. Supply the unwrapped model
with HF parameter names. Every participant must traverse the same parameter
order. The audit checks each live PLE parameter's freeze status before calling
`full_tensor()` on a sharded matrix. It materializes one DTensor at a time and
retains only its digest record. Provision scratch space for the largest gathered
tensor and use a device compatible with its mesh. Partial reductions are rejected.
The audit's collectives are separate from the exporter skip check.

```python
import json
from pathlib import Path

from rl_engine.models.qwen4.checkpoint import WeightCapture
from rl_engine.models.qwen4.readback import (
    capture_actor_rank, capture_rollout_tp1, merge_actor_ranks,
)

report = capture_actor_rank(
    model, revision=loaded_revision, ep_rank=ep_rank, ep_size=ep_size
)
Path(f"actor-rank-{ep_rank}.json").write_text(json.dumps(report))
```

Use one output directory per replica group. Once every EP rank has written
its file, combine the records on CPU. Each EP rank owns a contiguous block
of experts after FSDP unsharding. The comparison splits gate then up along
dimension 1 and keeps down projections in their original orientation.

```python
reports = [
    json.loads(Path(f"actor-rank-{rank}.json").read_bytes()) for rank in range(ep_size)
]
actor = merge_actor_ranks(reports, revision=loaded_revision, ep_size=ep_size)
Path("actor.json").write_text(json.dumps(actor))
```

The merge rejects missing or duplicate ranks, misplaced expert IDs, and
missing or divergent replicated records. The final checkpoint comparison
verifies complete key coverage, including every expert. Use rank 0 and
size 1 for a single unsharded actor.

### TP2 FlashInfer CUTLASS with a separate PLE reload

Use vLLM `5a7d93702` with TP=ETP=2, DP=PP=EP=1, no EPLB, LoRA, quantization,
MTP, sequence-parallel MoE or fused shared expert. Use BF16 host PLE,
`load_format="dummy"` and `disk_offload=False`. The
[disk-backed path](https://github.com/vllm-project/vllm/blob/5a7d9370292783505a50a55129d5b96f6ff933fc/vllm/models/qwen4_exp/nvidia/ngram_embedding.py#L73-L122)
binds checkpoint files at initialization and cannot exercise this reload.

With [QW4-54](https://github.com/RL-Align/RL-Kernel/pull/1119) at `f983bd2a`,
put this subclass in an importable module on every worker. In the audit server's
`_get_worker_extension_cls`, keep the base server's checks and return the fully
qualified path to this subclass. No changes are installed by importing the checker.

```python
from rl_engine.integrations.qwen4.verl_rollout import Qwen4WorkerExtension
from rl_engine.models.qwen4.checkpoint_streams import (
    CheckpointReloadMixin, merge_rollout_workers, observe_veomni_export,
)

class AuditWorker(CheckpointReloadMixin, Qwen4WorkerExtension):
    pass
```

Run these steps in the indicated processes. Keep requests paused for the whole
audit. Use collective RPC on both rollout workers and wait for each RPC.

1. Before the first sync call `start_checkpoint_audit(loaded_revision)` on both workers.
2. In the actor's existing sender replace the initial `engine.get_per_tensor_param()`
   call with `sync = WeightCapture("sync", revision=loaded_revision)` followed by
   `weights, peft = observe_veomni_export(engine, sync)`. Send this iterator once.
   After exhausting it, save `sync.to_dict()` as `sync.json`. Compare replicas.
3. Wait for normal IPC, the [separate reload](https://github.com/verl-project/verl/blob/73b8661a77711ab3b125dd40c0fb9dd413dcac18/verl/workers/rollout/vllm/utils/vllm_utils.py#L620-L658)
   and `finish_reload` to complete. Before any other update, call
   `finish_checkpoint_audit()` on both workers for strict BF16. For the pinned
   vLLM build, call `finish_checkpoint_audit(fp32_a_log=True)` on both workers
   to capture its FP32 GDN vectors. Allow time for hashing and Gloo communication.
4. On the coordinator, call `merge_rollout_workers(reports, sync=sync_json)`
   with the two RPC responses in TP rank order and the parsed sender capture.
   Save each returned value to `<key>.json`. The merge checks both IPC inputs
   against the actor export and requires identical PLE streams.

During the audit, the receiver's `_update_weights` requires a list or tuple.
It forwards the original batch unchanged. A single-use iterator or any further
update between IPC completion and readback invalidates the audit.

The readback hashes 64 complete PLE shards per worker and checks the actual
vocabulary ranges. It transfers other parameters to TP rank 0 via the TP CPU
group one at a time. Allow host space for both local pieces and the reconstructed
tensor. It compares replicated bytes, restores Q/K/V per projection, checks
both copies of the QSA indexer, and reverses the
[FlashInfer CUTLASS swap](https://github.com/vllm-project/vllm/blob/5a7d9370292783505a50a55129d5b96f6ff933fc/vllm/model_executor/layers/fused_moe/oracle/unquantized.py#L484-L489).
Only the post-processed, unquantized gated expert layout is supported here.

### Manual TP1 Triton observations

Wrap the actual transfer iterators in place. The following illustrates the
two integration points in their respective processes.

```python
sync = WeightCapture("sync", revision=loaded_revision)
weights = sync.observe(export_weights(model, skip_frozen_ple=True))
# Pass weights to the existing transfer consumer and exhaust it before saving sync.

ple_stream = WeightCapture("ple_stream", revision=loaded_revision)
for batch in iter_engram_safetensors_batches(snapshot_dir):
    load_batch(list(ple_stream.observe(batch)))
```

Once both transfers finish, read the live destination with an independently
verified unquantized TP1/EP1 Triton backend. Reading the loader input again
would miss destination corruption.

```python
rollout = capture_rollout_tp1(
    rollout_model, revision=loaded_revision, moe_backend=actual_moe_backend
)
Path("rollout.json").write_text(json.dumps(rollout))
```

The capture reverses the
`language_model.model.` and `language_model.lm_head.` prefixes, splits vLLM's
replicated PLE `kv_proj.weight` into key and value, and views the complete
TP1 `ngram_embedding.weight` as 128 consecutive shards. Each has 1,250,028
rows of width 128. Retain all 498 global padding rows. VeOmni's 276 additional
rows per shard are outside the checkpoint.

For the unquantized CUDA TP1 layout without LoRA, the capture also splits
GDN QKV/Z and B/A, QSA Q/K/V/indexer, shared expert gate/up, and HC down/inject.
It discards only HC's 12 alignment rows. For routed experts, verify the actual
Triton backend with TP1/EP1, no shared-expert fusion or expert permutation,
then let the helper apply `triton_expert_view` to
`routed_experts.w13_weight` and `w2_weight`. Do not infer packing from shape.
Other MoE backends can exchange or interleave rows while preserving shape.
Provide other TP slices and packed weights as logical HF or per-expert views.
Partial DTensors cannot establish parity. Use `fp32_a_log=True` on the TP1
helper only for the exact-widening profile below.
The three PLE hash buffers stay int64. This check observes the exported keys
and bytes. Verifying that the exporter skipped a collective requires separate
runtime instrumentation.

## Run the comparison

```bash
python -m rl_engine.models.qwen4.checkpoint "$SNAPSHOT" "$CAPTURES" --fp32-a-log
python -m pytest -q -rs tests/models/qwen4/test_{checkpoint,checkpoint_streams,readback,tp_readback}.py
```

The TP1 and TP2 readers and the CLI default to strict BF16. For exact widening,
pass `fp32_a_log=True` at capture time (including on both ranks if calling
`capture_rollout_tp2` directly) and `--fp32-a-log` at comparison time.
The explicit option requires FP32
storage for exactly 30 post-load GDN vectors. The expected 32-bit word is the
source BF16 word shifted left by 16. The checker hashes the actual FP32 bytes.
Actor and sync stay BF16. It reports the canonical `weight_sha256` and separate
`rollout_sha256` over the restored logical records with their observed dtypes.
The [integration owner](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7806899916)
recommended this exception and the [maintainer accepted it for these 30 vectors](https://github.com/RL-Align/RL-Kernel/pull/1278#pullrequestreview-6431543232).
Report the chosen profile and count of widened vectors alongside the result.

The checker verifies QW4-01 metadata, the exact index and the 1,102 text
tensor headers. It reads about 111 GB of local text payloads with one
safetensors file open at a time. For each logical tensor it hashes contiguous
row-major bytes in chunks, preserving signed zeros and NaN payloads. A
missing, unexpected, duplicate or mismatched record fails the comparison.
The local HF files provide the reference bytes. The index and layout hashes
alone cannot authenticate weight payloads.

A passing result supplies `weight_sha256` for the initial QW4-05 endpoints and
`ple_sha256` for the frozen tables. Each digest is SHA-256 of Python's
`json.dumps(records, sort_keys=True).encode()`, where records map logical
names to dtype, shape and raw-byte SHA-256. Record the runtime revisions,
topology and hardware with the result. The reduced tests exercise the contract
without loading either engine.

## Upstream boundaries

Check the model type and effective dtypes before an accelerator run.
[VeOmni's freeze helper](https://github.com/ByteDance-Seed/VeOmni/blob/3336c403bc86e68927bbc1259571402333e0facb/veomni/models/frozen_ple.py#L33-L82)
requires the Qwen4-Exp adapter and rejects frozen PLE with FSDP CPU offload.
The [vLLM GDN layer](https://github.com/vllm-project/vllm/blob/5a7d9370292783505a50a55129d5b96f6ff933fc/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1004-L1015)
allocates `A_log` in FP32 by default. Its
[fused decoder](https://github.com/vllm-project/vllm/blob/5a7d9370292783505a50a55129d5b96f6ff933fc/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1294-L1317)
checks for FP32. A post-load readback from this path will fail the strict
BF16 contract. Casting it back to BF16 would hide low-bit errors. Report the
exact-widening result separately from the strict result.

- [VeOmni checkpoint conversion](https://github.com/ByteDance-Seed/VeOmni/blob/3336c403bc86e68927bbc1259571402333e0facb/veomni/models/transformers/qwen4_exp/checkpoint_tensor_converter.py#L75-L129)
  and [expert export and frozen skip](https://github.com/ByteDance-Seed/VeOmni/blob/3336c403bc86e68927bbc1259571402333e0facb/veomni/models/checkpoint/convert.py#L410-L501)
- [verl indexed PLE batches](https://github.com/verl-project/verl/blob/73b8661a77711ab3b125dd40c0fb9dd413dcac18/verl/workers/rollout/vllm/utils/engram.py#L152-L212).
  The cited release uses Qwen4-Exp. A live run requires Qwen4-MoE registration.
- [vLLM PLE shard loading](https://github.com/vllm-project/vllm/blob/5a7d9370292783505a50a55129d5b96f6ff933fc/vllm/models/qwen4_exp/nvidia/ngram_embedding.py#L671-L750)
  and [merged PLE projection](https://github.com/vllm-project/vllm/blob/5a7d9370292783505a50a55129d5b96f6ff933fc/vllm/models/qwen4_exp/nvidia/ple_layer.py#L115-L124)
