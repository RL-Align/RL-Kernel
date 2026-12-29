# QW4-19 GDN state lifecycle reference

A prefix at token offset t includes the recurrent state after t tokens and
the last three projected q|k|v rows for a width-four convolution. Restoring
only the recurrent state changes the next output. The CPU tests include a
negative control that drops the history at the split.

## Request lifetime

The caller selects a free slot. Acquisition clears both banks and returns
a lease. Each nonempty advance starts at the current prefix length and
updates both states. Reads return independent snapshots. Restore requires a
fresh lease, the exact token prefix, the same numerical contract and the
same layer, weight version and execution context. Release clears both banks
and invalidates the lease, even if the same request ID later reuses the slot.

The caller must distinguish masks, positions, adapters, topology and other
state-affecting inputs in the context. Snapshot tensors are mutable. The
reference checks metadata and shapes but cannot authenticate their contents.
Use a new weight version whenever weights change.

## Storage

The logical CPU pool permits slot zero. The physical CPU boundary models
vLLM's null block by filtering zero before a copy and returning the original
active batch rows. Active slots must be distinct. Negative indices fail.

| Bank | Physical shape | Storage |
| --- | --- | --- |
| Recurrent | [slots, HV, V, K] | FP32 for train_fp32_v1, FP32 or BF16 for vllm_decode_v1 |
| Convolution DS | [slots, channels, history] | FP32, FP16 or BF16 |
| Convolution SD | [slots, history, channels] | FP32, FP16 or BF16 |

Channels are rank-local and history is oldest first. Banks use separate
contiguous storage. The caller serializes copies and owns scheduling.

## CPU validation

Run from the repository root.

```sh
python -m pytest -q tests/reference/linear_attn/test_gdn_{cache_boundary,state_lifecycle}.py
```

The tests use CPU arithmetic to check continuation, interleaving, isolation
and prefix identity. They do not qualify GPU arithmetic or a live scheduler.
