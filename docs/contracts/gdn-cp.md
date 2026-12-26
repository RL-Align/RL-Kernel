# GDN context-parallel state transfer

[Task 41](https://github.com/RL-Align/RL-Kernel/issues/642) extends the
[GDN state contract](https://github.com/RL-Align/RL-Kernel/pull/660) across sequence partitions. The algorithm in
[run_gdn_cp](https://github.com/Jungle430/RL-Kernel/blob/96553d56e9da28618bb5c79dbcbbc5874af45314/rl_engine/distributed/algorithms/gdn_cp.py) schedules local
work. The [transport](https://github.com/Jungle430/RL-Kernel/blob/96553d56e9da28618bb5c79dbcbbc5874af45314/rl_engine/distributed/transports/gdn_state.py)
moves one sequence's history and recurrent memory between adjacent owners.
It performs no floating-point arithmetic.

## Calling the algorithm

```python
from rl_engine.distributed.algorithms.gdn_cp import GDNState, run_gdn_cp

result = run_gdn_cp(
    local_mixed_qkv,
    GDNState(conv_history, recurrent_memory),
    sequence_lengths=(8, 0, 3),
    run_chunk=local_gdn,
    cp_group=cp_group,
    layout="zigzag",
)
```

- Pass the same global sequence lengths, layout, state formats and gradient
  mode on every member of the CP group. Use an explicit process group for
  distributed execution. With `cp_group=None` all tokens are local.
- Initial banks are indexed by packed sequence, including empty sequences.
  `conv` has shape `[B, C, W-1]` in FP32, FP16 or BF16. For width four it
  holds the previous three pre-convolution inputs, oldest first.
  `recurrent` has shape `[B, HV, V, K]` in FP32 or BF16. CP rank zero owns
  the initial values. Other ranks need matching shape and dtype only.
- The caller supplies `local_gdn(chunk, qkv, state)`. It receives unpadded
  local rows and a one-slot state. Use `chunk.rows` to slice local gates.
  Return a `GDNChunkResult` with values `[rows, HV, V]` in the QKV dtype and
  both updated slots. Preserve the incoming state and its storage precision.
  The [CPU test](https://github.com/Jungle430/RL-Kernel/blob/96553d56e9da28618bb5c79dbcbbc5874af45314/tests/distributed/cp/test_gdn_cp.py) shows the adapter
  for the legacy convolution's reserved slot zero.
- Output follows the padded local layout, with zero padding. Only the owner
  of the last valid token receives `final_states[sequence]`. An empty
  sequence stays on CP rank zero and preserves its initial state.

## Token ownership

Each sequence is padded separately. Contiguous placement splits it into
`P` equal blocks for `P` ranks. Zigzag placement uses `2P` equal blocks
and assigns blocks `r` and `2P-1-r` to rank `r`, matching
`packed_gather_indices`. A single rank uses the unpadded sequence.
For eight tokens and two ranks the zigzag schedule is

```text
time       A B  |  C D E F  |  G H
CP owner    0   |     1     |   0
forward        0 -> 1      1 -> 0
backward       0 <- 1      1 <- 0
```

Consecutive blocks on the same owner form one local call. A rank with no
valid tokens in a sequence sends and receives nothing for that sequence.
Each change of owner transmits the convolution slot followed by the recurrent
slot. Gradients travel back in reverse boundary order with the same wire
format. Only process-group-relative ownership enters the schedule.

## Training and execution limits

Call `backward()` once per invocation on each participating rank, even with
zero local loss. Include any final-state gradients in the same backward call.
An empty local autograd dependency orders sends and receives even when the
same rank owns both ends of a sequence. Restricting backward to selected
inputs with `autograd.grad` can prune a required peer operation. For inference
use `torch.no_grad()` throughout the group.

This is a blocking first-order implementation. Use matching calls on each
peer and keep independent traffic off this process group. Local validation
cannot detect disagreement across ranks. A mismatched schedule or a missing
backward can leave a peer waiting until the group timeout. Kernel arithmetic,
replicated weight gradients, communication overlap and full attention are
outside this handoff.

## Checks

Run the CPU reference comparisons and the optional two-GPU transport test
from the repository root.

```bash
python -m pytest tests/distributed/cp/test_gdn_cp.py -q -rs
torchrun --standalone --nproc-per-node=2 -m tests.distributed.cp.test_gdn_cp gloo
```

For two hosts, launch one process on each with the same reachable address
and port and a distinct `NODE_RANK` of 0 or 1. Select `gloo` for the CPU
reference comparisons or `nccl` for the GPU transport smoke test.

```bash
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m tests.distributed.cp.test_gdn_cp nccl
```

The Gloo test compares unsplit and partitioned outputs, final state, QKV and
gate input gradients, and initial-state gradients by raw bytes. The GPU test
uses a small state update to isolate transport. It does not qualify GDN
device kernels, a model integration or a particular hardware topology.

## Full attention on the same packed batch

The separate [attention entry point](https://github.com/Jungle430/RL-Kernel/blob/96553d56e9da28618bb5c79dbcbbc5874af45314/rl_engine/distributed/algorithms/packed_cp_attention.py)
accepts Q, K and V with shape `[local_rows, heads, dim]`. Use
`run_packed_cp_attention(q, k, v, sequence_lengths=lengths, cp_group=group)`
with zigzag placement. Each rank gathers QKV, reconstructs the unpadded
logical rows, and runs the strict attention reference once per nonempty
document. It scatters the result back to the local positions with zero
padding. In backward every rank gathers the local output gradients before
reconstructing the full dQ, dK and dV. This includes the effect of a later
remote query on an earlier local key.

This baseline replicates QKV and recomputes attention during backward.
Use it for small comparisons. It has no long-context memory or throughput
qualification. All ranks must participate with the same packed layout and
tensor formats. Run the single-rank and two-rank Gloo checks with
`python -m pytest -q tests/distributed/cp/test_packed_cp_attention.py`.
