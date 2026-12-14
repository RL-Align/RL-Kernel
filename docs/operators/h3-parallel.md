# MiniMax-H3 Tensor / Sequence / Context Parallel Rows (WS2)

## Summary

RFC #420 rows `tp_attention_7168`, `tp_ffn_14336`, `cp_full_attention` (Ulysses and ring),
`cp_metadata_coshard`, `cp_arbitrary_length`, `distributed_packed_io`, closeouts
`ws2_tp2_tp4_tp8`, `ws2_tp4_cp2`, `ws2_tp4_cp2_sp`, and `ws2_pipeline_parallel`. Contract `h3-parallel-v2`
(`rl_engine/backends/cuda/model_specific/minimax_h3/parallel.py`); the ring is
`.../minimax_h3/ring_attention.py` (`h3-ring-cp-v1`); the block that composes them is
`rl_engine/validation/models/h3_tp.py`, and the full 50-block model on a grid is
`rl_engine/validation/models/h3_parallel_model.py` (`h3-parallel-model-v1`). Cross-node reductions use
`rl_engine/distributed/algorithms/hierarchical.py` (`hierarchical_ipc_nccl_tree`).

Result (H100, 2 nodes x 4 GPUs, block 0 of the pinned checkpoint, 264 packed rows): every rank's
rows of the forward, the input gradient and every weight-gradient shard are **bitwise equal** to the
single-GPU canonical block for TP2, TP4, TP8 (two nodes), TP4 x CP2 (two nodes) and TP4 x CP2 + SP.
Evidence: `reports/experiments/h3-ws2-parallel-h100/*.json`. That evidence is `h3-parallel-v1`,
before the gate/up, O and down projections moved to their rows' kernel (next section).

**Run it end to end:** `scripts/h3_verl_omni/` packages the verl-omni RL recipe on this grid (image, setup,
the R/R gate, the stock baseline, and the actor layouts with their measured cost and memory); see its README,
section 4 for choosing a layout.

## The canonical reduction

All cross-rank sums are defined on **8 canonical units** (the divisors of 8 are the TP sizes):

| Layer | Sharding | Reduction | Rule |
| --- | --- | --- | --- |
| Q/K/V, gate/up forward | output rows (whole heads / halves) | none | the unsharded GEMM's columns (see the kernels below) |
| O (7168 -> 5376), down (14336 -> 5376) forward | reduction axis, `8/tp` K-units per rank | K | each K-unit is one fixed-order FP32 GEMM; a rank adds its units as a balanced tree; the collective adds ranks as the same tree; one BF16 rounding |
| O / down backward (`dX`, `dW`) | - | N / tokens | plain fixed-order GEMM, independent of the shard |
| Q/K/V, gate/up backward `dX` | output rows | N | unit `j` = block `j` of every fused weight, summed in the order q,k,v (hidden,gate); tree over units; collective; one rounding |

The unit of the O projection is 896 K (28 K-tiles of 32) and of down 1792 (56), so a unit never
splits a tile. FP32 partials cross ranks (`DeterministicCollective` fixed tree on a node;
`HierarchicalCollective` across nodes). The row-parallel contract differs from the single-sweep
K reduction of the unsharded O/down GEMM rows (claimed by another contributor): it is the
TP-invariant definition, and TP=1 is that definition, not the sweep.

A rank's unit sum (a unit's pieces in order, then the tree over its units) and the LoRA epilogue
`cast(base + scale * low)` each run as one CUDA kernel (`csrc/cuda/h3/fp32_fused.cu`,
`parallel.unit_sum` / `parallel.scaled_add_cast`): the same FP32 additions and product in the same
order, never contracted, and `Tensor.to`'s cast, so the bytes are those of the tensor expressions
they replace (tests compare them bit for bit, special values included). Without the extension, or
for other dtypes, the tensor expressions run.

### GEMM kernels (`h3-parallel-v2`)

Each projection runs the kernel of its RFC row:

| Projection | Kernel | Row operator (TP = 1) |
|---|---|---|
| Q/K/V | `h3-projection-gemm-v1` (BF16 tensor-core dot, 128x128x64) | `H3QKVGemmCudaOp` (`h3_qkv_gemm`) |
| gate/up, O, down | `fixed_fp32_gemm`: `_det_gemm_fp32_kernel` with `FixedFP32Backend`'s launch (BF16 dot, FP32 accumulate over ascending 32-wide K blocks, 64x64 tiles, 4 warps, 2 stages, no FP fusion, no split-K) | `H3FFNGateUpGemmOp`, `H3AttentionOGemmOp` (#554), `H3FFNDownGemmOp` (#535) |

The row operators accept the TP = 1 shapes on SM90 only; `fixed_fp32_gemm` is the same launch at any
shard shape and on any CUDA device. Against those operators on the same rows in the same order:

- bitwise: the gate/up forward (each output element is one program's K loop, independent of the
  shard), the O / down `dX` (reduction over the unsharded N), and every `dW` (a sweep over the
  logical rows; under CP the gathered rows are in packed order, which is the order of the rows'
  logical keys);
- not bitwise: the O / down forward and the gate/up `dX`, which are the 8-unit tree above instead of
  the operators' single K sweep.

`v1 -> v2` changed only gate/up, O and down, from `h3-projection-gemm-v1` to this kernel; Q/K/V and
every collective are unchanged. The LoRA products stay on `h3-projection-gemm-v1` (FP32 operands).

**quack (`h3-base-gemm-v1`).** Both kernels give the same bytes as quack's CuTe-DSL GEMM
(`quack.gemm_interface.gemm`, `tuned=False`, `split_k=1`) on SM100 and SM90: each output element is the FP32
sum of the exact BF16 products in ascending `K` order, whatever the tile. `base_gemm` therefore runs
every base GEMM of the grid (forwards, `dX`, `dW`, the row-parallel K-units) on quack when it applies
and on the kernel above otherwise; the choice changes no byte (`test_h3_base_gemm.py` checks every
transpose, a strided K-unit view and both output dtypes at the grid's shapes and odd ones). quack
applies to BF16 operands without a bias in its TMA layout (one unit stride, the other a multiple of 8
elements, 16-byte aligned start); a transposed `A` with `M` not a multiple of 8, a bias or FP32
operands run the kernel above. `RL_KERNEL_H3_BASE_GEMM`: `auto` (default; quack on SM100 and SM90 when
it imports), `quack` (refuse without it) or `triton`. Other architectures stay on Triton under `auto`
until the same check has run there. At the G6 actor's shapes quack is 3.0-3.7x faster than the
64x64 launch on B200; on H100 the 768p rollout takes 25.0 s per request instead of 48.8 s, with the
same bytes. The grid report records the backend (`base_gemm`).

## Cross-node collective

`DeterministicCollective` is CUDA IPC and therefore single node. `HierarchicalCollective(local_size)`
reduces each group of `local_size` ranks with that tree, moves the group partials with NCCL
`all_gather` (exact copies, no NCCL arithmetic) and adds them in one fixed balanced order. For
power-of-two sizes this is the 8-way tree; a unit test checks it equals the single-node tree of the
same world on 4 GPUs for FP32 and BF16 (`local_size` 1 and 2), and the TP8 run above uses it across
two nodes.

## Context parallelism

- `SeqShard`: contiguous row slices differing by at most one row, any length >= 0 (including fewer
  rows than ranks) for the data movement (`scatter_packed` / `gather_packed`, Ulysses all-to-all):
  `cp_arbitrary_length`. The compute paths (`seq_sharded_linear`, the parallel block) need at
  least one row per rank; a shorter sequence is refused on every rank alike, before any collective.
- `coshard`: hidden, AdaLN row index, token tags, rotary tables are cut with one `SeqShard` so the
  metadata follows its rows: `cp_metadata_coshard`.
- `ulysses_attention`: all-to-all sequence <-> head (ragged split sizes), attention on `H/cp` heads
  of the full sequence, all-to-all back; both moves are exact, so rows equal the unsharded
  attention's if the attention is head independent (the repo's deterministic attention is). Tested at
  lengths 1, 2, 7, 130 and in the block at 261 / 263 rows.
- `ring_attention` (`h3-ring-cp-v1`, `cp_mode="ring"`): no head split, so it also runs where
  `heads % cp != 0` (CP3, TP8 x CP2). Every rank keeps its query rows; the key/value blocks travel
  around the ring by point-to-point copies, and the H3 full-attention kernels run on the rank's rows
  over all keys in global order. The `dK` / `dV` FP32 chains are continued rank by rank in
  ascending row order, so each rounding is the unsharded one for any shard sizes. The backward is
  serial over the ranks by construction and each rank holds one full K/V: exactness, not speed or
  memory. It needs `attention="h3_full"` (the #553 kernels); the interim attention is Ulysses only.
- `attention="fa4"` (`h3-fa4-deterministic-v1`, `fa4_attention.py`): FlashAttention 4's CuTe
  kernels through the repo's strict FA4 core (no split-KV, `deterministic=True`). Each head is its
  own program and a row depends only on its own query and all keys in a fixed order, so the bytes
  repeat and do not depend on the batch or on the head count of the launch (56 / 28 / 14 / 7):
  TP, Ulysses CP and the single-GPU run agree bitwise. Ulysses only (FA4 has no entry that
  continues another rank's dK / dV accumulators). It rounds the softmax probabilities to BF16
  before `P @ V`, like SDPA, so its error against FP64 is the provider's (2.3e-3 relative L2 at
  4,296 rows), about 1.4x #553's (1.66e-3); #553 and FA4 are each deterministic, not equal to each
  other, so a grid and its canonical run use the same one. At 4,296 rows on B200, forward +
  backward of 7 heads takes 0.72 ms against #553's 44.5 ms. The rollout (`h3_omni_model`) takes the
  actor's attention (`rlk_h3_install(attention=...)`), and the grid report names the FA4 source and
  version (`attention_readback`).
- `scatter_packed` / `gather_packed`: exact packed IO, ragged gather by padding: `distributed_packed_io`.
  `scatter_from_root` (only one rank holds the packed input; point-to-point row ranges),
  `gather_selected` (only the selected rows travel, e.g. `video_indices`, with an adjoint that
  hands each rank its own rows) and `check_row_identity` (fails when the ranks' rows are not the
  packed sequence in order) complete it.
- `seq_sharded_linear`: weight gradient from gathered rows so it equals the unsharded token sweep.
  The TP x CP block does the same for its sharded projection weights: under CP the gradient of
  every column- and row-parallel weight shard (`to_q/k/v`, `to_out`, ff hidden / gate / down) is an
  exact gather of all CP ranks' rows followed by the same fixed-order token GEMM, so it equals the
  unsharded `dW` shard bit for bit (`run_tp_block_rows` passes `cp_shard` / `cp_group`). The
  block's unsharded parameters are not covered (see Limits).

## Sequence parallelism

With `sp=True` the residual stream is sharded by rows across the TP group: norm and gate-residual are
row-local, the column-parallel input is all-gathered (exact) and the row-parallel output is
reduce-scattered with the same tree (`rows % tp == 0` required, checked).

## Full model on a grid

`parallel_model_execution(model, grid, sp=...)` binds all 50 blocks of the real model to
`run_tp_block_rows`; the boundary rows keep their strict single-GPU bindings and run replicated.
Each block takes the packed sequence from the previous one, slices its rank's rows (CP rows, or
their TP share with SP), runs the parallel block and all-gathers the rows back (exact movement with
exact adjoints). The canonical reference is the same model on `Grid(1, 1, 0, 0)`.
`tools/validation/models/h3_parallel_full_model.py` (one process per GPU under `srun`) compares,
bit for bit, the video / audio velocity, the three input gradients, every block's output and output
gradient (`first_drift_*` names the first block, logical row, owning rank and modality) and this
rank's weight-shard gradients of all 350 sharded projections. `--inject BLOCK:ROW:RANK` perturbs one
row on one rank: a negative control that has to be reported at that block, row and owner. Every
rank loads the whole checkpoint and runs the canonical model first. By default the grid run then
uses that same model, cutting each projection shard out of the full weight on every call.

With `--sharded` the grid runs on a model that holds only this rank's projection shards:
`h3_sharded_load.load_sharded_model(transformer_dir, tp, tp_rank, device)` builds the transformer
with its parameters on `meta`, loads every other parameter in full, and reads each shard of the
seven sharded projections per block (Q / K / V, the attention output, the hidden and gate halves of
`ff.net.0.proj`, `ff.net.2`) through a safetensors slice, so the rest of the weight is never read.
The shards are stored on the block (`SHARDS_ATTR`) with the `(tp, tp_rank)` they were cut for, and
the block refuses another grid. Called outside `parallel_model_execution`, the projections whose
weights are on `meta` raise (a forward pre-hook), since `F.linear` would return a `meta` tensor. They are the bytes `parallel.shard_rows` / `shard_cols` cut from the
full weight, so the run is compared against the same canonical run. Each block's AdaLN projection
(`adaln_proj.linear`, the largest weight of a block: 24.2 GiB over the 50 blocks) is stored the same
way, as this rank's rows of the `3 x 6 x H` table (`tp_adaln_projection.adaln_column_shard`, the
whole weight at `tp=1`). With `tp > 1` the grid computes the table with `tp_adaln_3mod`
(`h3_tp.adaln_table`): every rank runs the WS1 `det_linear` kernel on its rows and the columns are
all-gathered in rank order, so every rank holds the single-GPU bytes, and a trained time embedder's
`d_temb` is the single-GPU one. The projection is frozen on the grid: a `tp > 1` call that would
build its weight gradient is refused. The grid report names the binding (`adaln_projection`).
Everything else (embedders, refiner, norms, boundary projections) is still held in full on every
rank.
`--provider-boundaries` (`parallel_model_execution(..., strict_boundaries=False)`) leaves the
boundary modules on the provider in both runs, for GPUs the strict boundary rows do not support.

Weight-shard gradients are reduced to their digest the moment
they are accumulated and freed (`ParallelState.digest_leaf`), so a run holds one block's shard
gradients at a time: without that, the canonical run's unsharded leaves and gradients need about
twice the 33B weights on top of the weights themselves, which does not fit a 94 GB H100. The digest
(`exact_digest`) is two wrap-around int64 checksums of the bytes, accumulated 2^24 words at a time
so its temporaries stay bounded. It is not a hash, but it always sees a change of one or two 16-bit
words.

## Pipeline stages (`h3-pipeline-v1`)

RFC #420 row `ws2_pipeline_parallel`: `rl_engine/validation/models/h3_pipeline.py` splits the 50 blocks
into `pp` contiguous stages (PP2 25/25, PP4 13/13/12/12; other splits on request), each on its own
TP x CP (x SP) grid. Global rank = `(pp_rank, cp_rank, tp_rank)` with TP fastest. The first stage also runs
everything before block 0, the last everything after block 49; `rope` and `time_proj` have no
parameters and are on every stage. `load_sharded_model(stage=...)` reads only what a stage owns and leaves
the rest on `meta` (calling it raises).

The tensors are moved by `torch.distributed.pipelining` (GPipe or 1F1B over passes, one pipeline per
`(cp_rank, tp_rank)` column); it is not reimplemented, because it is bitwise for H3 (see the PR for the
measurements). What it does not have is added here:

- **What crosses a boundary.** Forward: the packed `hidden_states` (BF16) and `temb` (FP32), unchanged.
  The rotary tables and the AdaLN row index are computed on every stage from the request, which every
  rank must hold (refused before anything runs if a rank holds another one).
- **The `temb` gradient.** Unsplit it is one FP32 chain, `norm_out + block 49 + ... + block 0`. The partial
  sum of the later stages comes back as the gradient of the `temb` the stage passed on; autograd adds
  it first and the stage's blocks continue the chain in the same order. Summing every stage's
  contribution on its own and adding the sums is a different FP32 result (tested). The chain needs whole
  rows on every rank, so a trainable time embedder is refused under CP and SP, where a rank's `temb`
  gradient is partial with or without stages.
- **Passes.** Several passes (micro-batches) accumulate their gradients in pass order on every stage,
  whatever the schedule interleaves: serial, GPipe and 1F1B give the same bytes. Passes of one shape share a
  schedule; a change of packed length starts a new one, and fewer passes than stages run as GPipe (1F1B
  needs one per stage). Several passes in flight are refused while a keyed strict row (`proj_in`, `proj_out`,
  the refiner) trains: one canonical backward session holds one pass.
- **Checks.** Both ends of every handoff reduce the tensor to the two checksums of `exact_digest` as it leaves
  and as it is used, forward and backward; after the passes the world compares them, and a difference
  raises `HandoffError` on every rank, naming pass, tensor and boundary. The columns of a stage must also
  have carried the same bytes.
- **First drift.** `stage_drift` compares a stage's block outputs, gradients and `handoff.<k>` (what the
  stage that starts at block `k` read; the unsplit counterpart is block `k - 1`'s output) with the single-GPU
  run; `merge_drift` picks the first one of the whole model and names the global owner ranks.

`h3_parallel_full_model.py --pp P [--sharded] [--pp-sizes a,b,...]` runs the comparison above for a pipeline:
velocities, input gradients (first stage), every block's output and output gradient, the weight-shard
gradients of the stage's blocks (and of the LoRA), with `--train-time-embedder` the time embedder's gradients
(on the provider boundaries with PyTorch's deterministic kernels: the provider's final AdaLN gathers rows, and
the default CUDA backward of that gather does not repeat, so the single-GPU run differs from itself), and on rank 0 that the stages hold every block exactly once. `--inject` (a block's row) and
`--inject-handoff BLOCK:ROW[:grad][:wire]` are the negative controls.

**Training step.** `H3GridActor(pipeline=layout)` (`h3-grid-train-v1`) is one stage of the LoRA training step:
tensors keep their global block names, the refiner LoRA is on the first stage (whose ranks alone
exchange its gradients), `forward_backward_many` pipelines the passes of an optimizer step and returns the
losses and outputs on every rank, the exact clip counts over all stages, and a checkpoint names its stage.
`export` gathers every stage's blocks to the first stage, checks every tensor's digest, and replaces the
files the rollout reads (`cp<c>/rank<t>.pt`, all 50 blocks, unchanged format) only after every file was
written and read back and the replicas agree. The replacement is one rename per file, so a failure
between two renames can leave files of two steps; every rank raises then.
`tools/validation/models/h3_grid_train_step.py --pp P` is G5 on a pipeline.

Both tools set `NCCL_RUNTIME_CONNECT=0` for `--pp > 1` unless it is already set (`pipe.set_nccl_env`, recorded
as `nccl_env` in the report). By default NCCL connects a pair at its first send, and with PXN a cross-node send
of a column of more than two ranks is relayed through a third rank of the column on the sender's node. NCCL
2.29.7 deadlocks at the first such send in the reverse direction (the library's backward warm-up): PP4 x TP2
and PP8 over two nodes hung on B200 and H100, PP2 x TP4 did not. Connecting every pair at init (or
`NCCL_PXN_DISABLE=1`) runs them, bitwise.

Weights resident on the fullest rank, 8 GPUs (GiB, from the checkpoint): TP8 9.1, TP4 x PP2 9.1, TP2 x PP4
9.4, PP8 10.0. TP shards `adaln_proj.linear` (about 0.5 GiB per block) by rows and stages split it; while TP
held it whole on every rank, these were TP8 30.3, TP4 x PP2 18.2, TP2 x PP4 12.5.

## Data-parallel replicas of the grid

`make_grid(..., dp=D)` builds `D` whole replicas of a `tp x cp` grid on `D * tp * cp` ranks (replica `r`
holds ranks `r * tp * cp ...`); `Grid.dp_rank` is this rank's replica and `Grid.dp_group` joins the `D` ranks
that hold the same position in every replica. `pp` and `dp` do not combine.

`H3GridActor` on such a grid splits the passes of an optimizer step: replica `r` runs passes `r, r + D, ...`,
and after each round of `D` passes `exchange()` adds the round's gradients in global pass order. During its
pass a replica records the contributions instead of adding them: the block LoRA shards' through the actor's
sink, the token-refiner LoRA's through a tensor hook (autograd's own accumulation is discarded). One pass's
gradients are one flat buffer in parameter order, cut into `D` equal chunks; replica `r` owns chunk `r`. In
`exchange()` each replica sends every owner its chunk of the pass it ran (one all-to-all over `dp_group`), and
the owner adds the chunks in pass order, the first one copied: the element-wise BF16 additions of the
one-replica run, each element on one replica. `finish_grads` (through `gather_grads`, one all-gather of the
owners' sums) then sets every replica's `.grad`. So a round moves one gradient per rank whatever `D` is, and
every rank's `.grad` holds the bytes of one replica running every pass in order, which is the single-GPU
run's; an all-reduce of per-replica sums would be deterministic but not those bytes, since BF16 addition is
not associative. A pass must give each LoRA tensor it reaches one gradient, every pass of an accumulation
must reach the same tensors, and they must share a dtype; anything else is refused on every replica.
Losses and outputs of every pass are gathered to every replica. `export` writes replica `r`'s
LoRA to `cp<r * cp + c>/` (one rollout replica per (DP replica, CP rank)) and checks that all replicas hold
the same tensors. `h3_grid_train_step.py --dp D` is G5 with data parallelism.

The rollout replicas of a `tp=1` grid may run a larger TP size `T` (`export(rollout_tp=T)`, `dp` a multiple
of `T`). A whole DiT and text encoder per GPU for the rollout does not fit next to a TP1 actor on one GPU, a
TP2 or TP4 rollout rank does. Every actor replica holds the whole LoRA, so replica `d` writes the cut of
the rollout TP rank it shares a GPU with: `cp<d // T>/rank<d % T>.pt`, the same slices `shard_lora` takes for
`(T, d % T)`, with the digests of the cut tensors.

On B200 (G6 workload, actor TP4 with FA4 and Ulysses, `lora_gemm="fast"`), TP4 x DP2 against TP4 x CP2 on the
same 8 GPUs: `update_actor` 52.7 -> 28.9 s and `old_log_prob` 11.2 -> 7.1 s per step, the step 98.3 -> 70.3 s,
the R/R gate 0 on every step (measured with the first exchange, which all-gathered every replica's
gradients to every replica).

## LoRA on the grid (`h3-parallel-lora-v2`)

`rl_engine/backends/cuda/model_specific/minimax_h3/parallel_lora.py` puts a LoRA,
`y = round(x W^T + s * (x A^T) B^T)`, on the six targets of the verl-omni H3 recipe (Q, K, V, the
attention output, `ff.net.0.proj`, `ff.net.2`; r = 64, alpha = 128). The base GEMMs run each
projection's kernel (above); every LoRA product is `h3-projection-gemm-v1` with FP32 operands. `A` and
`B` may be stored in BF16 (the recipe's adapters), are read as FP32,
and their gradients are rounded once to their dtype. Every sum that crosses ranks uses the canonical
units above, so every layout equals the canonical `Grid(1, 1)` run bit for bit:

| Target | A | B | Sum across ranks |
|---|---|---|---|
| Q / K / V, `ff.net.0.proj` (hidden and gate share one `A`) | whole on every TP rank | output rows, like the base | `dz = s * sum_N dy B`: the base `dX` units (output block `j` of every weight the `A` serves), tree, all-reduce |
| attention output, `ff.net.2` | input columns, like the base | whole on every TP rank | `z = sum_K x A^T`: the base's K-units, tree, all-reduce (also under SP; `z` is `T x r`) |

Under CP, `dA` and `dB` sum over tokens from the rows of every CP rank, gathered exactly (as the base
`dW`), so every CP rank holds the same gradient. A column-parallel forward is bitwise #574's
`strict_lora_linear`; where a sum crosses units, the canonical run sums the 8 units and is as close
to FP64 as `strict_lora_linear` (FP32 adapters: `dA` 3.7e-7 against 9.3e-7 for Q on the released
block 0). `lora_counted` says which rank counts each LoRA tensor in a gradient norm (TP-replicated
tensors on TP rank 0, CP rank 0 only), and `to_rollout_layout` gives upstream `map_lora_tensors`'s
vLLM-Omni names and `fc1` order (`[gate, up]`, `A` shared).

The full-model runner takes `--lora-rank R --lora-alpha A --lora-seed S [--lora-b-zero]`: every
block gets a seeded LoRA (`h3_lora.make_block_lora`: `A ~ N(0, 1/R)`, `B` random or the recipe's
zero), cut for each run's grid, and every LoRA shard's gradient is compared too
(`lora_gradients_bitwise`). With `B = 0` the outputs are the projections without LoRA (values; bytes
up to the sign of a zero). The two token-refiner blocks are not on the grid and carry no LoRA in the
runner; on every rank they would run `strict_lora_linear` alike.

### Tensor-core LoRA products (`lora_gemm="fast"`, `h3-parallel-lora-fast-v1`)

An opt-in grid option (`h3_tp.Grid.lora_gemm`, `make_grid(lora_gemm=...)`, `--lora-gemm` on the
runners, the rollout's `rlk_h3_install(lora_gemm=...)`); the default `"ieee"` is the contract above.
With `"fast"`, the four LoRA products whose operands are BF16 values run the grid's base GEMM program
(`base_gemm.gemm`: BF16 tensor cores, FP32 accumulate, quack on SM100 and SM90) with FP32 output:

| Product | Operands | `"fast"` |
|---|---|---|
| `z = x A^T`, column targets (one GEMM for Q, K, V) | `x`, `A` | base GEMM |
| `z = sum_K x A^T`, row targets, per K-unit | `x`, `A` shard | base GEMM, same units and tree |
| `dz = s * sum_N dy B`, column targets, per output unit | `dy`, `B` shard | base GEMM, same units and tree |
| `dz = s * dy B`, row targets | `dy`, `B` | base GEMM |
| `z B^T`, `dz A`, `dA = dz^T x`, `dB = dy^T z` | one FP32 operand (`K` or `N` = `r`) | `ieee`, as in `"ieee"` |

The products are exact in both programs; only the order of the FP32 additions inside a tile differs,
so the bytes differ from `"ieee"`. At the recipe's shapes the moved products run 5-12x faster
(B200 survey of RFC #420 `cuda_perf_closeout`, step 3), with an error to FP64 of ~6e-6 rel. L2 against ~7e-7 for `ieee`,
both far below one BF16 rounding (3.9e-3). The base GEMM is row- and column-invariant and each unit
keeps its shape for every `tp`, so with `"fast"` every layout still equals the canonical
`Grid(1, 1, lora_gemm="fast")` run bit for bit (`test_h3_parallel_lora.py`'s grid test runs both
settings). FP32 adapters run `ieee` in both settings. Actor, rollout, the canonical replays and the
token-refiner LoRA (`h3_lora.refiner_lora_gemm`, set by `parallel_model_execution`) take the grid's
setting, which the grid report records (`lora_gemm`; the actor's `parallel_lora` names the contract).

## Rollout on the grid (`h3-omni-rollout-v1`)

`rl_engine/integrations/engines/rollout/vllm/h3_omni_model.py` makes a vLLM-Omni rollout run the
actor's model. vLLM-Omni's `MiniMaxH3DiTModel` runs its own boundary modules around its blocks
(TP-sharded patch projections and time embedder with an FP32 all-reduce, fused Triton norms and
RoPE), so binding its blocks or projections alone cannot give the actor's bytes. Instead
`install_h3_omni_model` replaces the whole DiT call:

- `omni_to_diffusers` turns vLLM-Omni's packed keyword arguments (`x`, `audio_x`,
  `img_position_ids`, `unique_timesteps` / `inverse_indices`, `token_tags`, the position infos,
  `cu_seqlens`) into the Diffusers `MiniMaxH3Transformer3DModel` inputs that verl-omni's actor
  builds for the same request: the padding rows (tag -1) are dropped, the video / audio rows are
  taken at their positions and `torch.unique` is redone over the real rows' timesteps. This is data
  movement only;
- `H3OmniModelBinding` runs the actor's model (`h3_sharded_load.load_sharded_model` for this rank,
  LoRA from `h3_lora`) in `parallel_model_execution` on `Grid(tp, 1)`, built on vLLM's TP group
  (`tp_grid_from_group`). Like the actor's TP x CP grid, it equals the canonical `Grid(1, 1)` run;
- a step-mode batch (`num_requests > 1`) is split into its requests (each one's real rows and its
  padding document), and each runs alone, so a request's output does not depend on the batch;
- the call runs under PyTorch's default SDPA backends (`torch_default_sdpa`). Importing vLLM
  switches cuDNN attention off for the whole process, and without the strict boundaries (Hopper
  only) the token refiner's attention is SDPA, so the engine would otherwise run another attention
  kernel than the actor's process: on one B200 the replay of two recorded calls differed by up to
  0.33 before this, and matched bit for bit after;
- the return is vLLM-Omni's: video rows times `update_mask`, audio rows times `update_audio_mask`
  when given.

The engine's blocks are never called, which also bypasses their compiled forwards, the AdaLN cache
and block hooks. What would change the result is refused before anything changes: the reference-KV
cache, control hints, PDD steps, FastH3 sparse (VSA) attention, VDN attention, sequence / CFG / pipeline
parallelism, another TP size, cache backends, quantization, an engine LoRA (`lora_path`),
full-graph compile without `enforce_eager`, and a DiT whose instance `forward` is already replaced.
`release_weights=True` moves the engine's own DiT parameters to `meta`. With vLLM's sleep mode on, the
engine's weights live in `CuMemAllocator`'s `"weights"` pool, whose freed segments
`torch.cuda.empty_cache()` does not return (pytorch/pytorch#145168), so the release is followed by
`return_released_pool_memory()`: vLLM's own `CuMemAllocator._trim` on the weights pools, which are no
longer allocated from after loading, before the bound model loads. On the G6 rollout (TP4) it gave back
12.5 of the released DiT's 15.5 GiB per rank (the rest shares segments with the text encoder and VAE,
which stay); the install report records `sleep_pool_bytes_returned`. Without sleep mode it does nothing.

`h3_omni_worker.H3OmniWorkerExtension` is a vLLM-Omni `worker_extension_cls`; through
`collective_rpc` it installs the binding on every worker (`rlk_h3_install`), puts a LoRA on it
(`rlk_h3_attach_seeded_lora`, or `rlk_h3_load_lora` with the actor's shards) and reads back the
grid and a digest of every DiT output (`rlk_h3_report`). Actor and rollout both run TP4, so
`h3_lora.install_lora_shards` takes the actor's rank `r` shards on rollout rank `r` without a
gather and checks every shard's SHA-256 against the sender's.

`tools/validation/models/h3_omni_rollout_report.py` is the G3 check: an `engine` stage (vLLM-Omni
at TP4 with the bound DiT; requests A and B alone, then together in step mode with
`max_num_seqs=2`, since vLLM-Omni's step scheduler runs at most `max_num_seqs` requests (default 1)
in one DiT call; every rank's outputs
equal, and a request's outputs in a batch equal the same inputs alone), a `canonical` stage (the
recorded calls replayed on one GPU must give the rollout's bytes) and an `actor` stage (the recorded
vLLM-Omni kwargs through verl-omni's rollout storage and actor input builder must give the inputs
the binding passed to the model).

## Tests and evidence

`tests/models/minimax_h3/test_h3_parallel.py`: 70 tests on 4 H100 (sharding, canonical folding for
TP 2/4/8, accuracy against FP64, row independence, Ulysses ragged, ten block grids with backward,
hierarchical collective). `tools/validation/models/h3_parallel_run.py` runs a grid under `srun` on
any node count and compares against the single-GPU block.

| Grid | GPUs / nodes | Collective | Forward | dX | dW shards |
| --- | --- | --- | --- | --- | --- |
| TP2 | 2 / 1 | IPC tree | bitwise | bitwise | bitwise |
| TP4 | 4 / 1 | IPC tree | bitwise | bitwise | bitwise |
| TP8 | 8 / 2 | hierarchical | bitwise | bitwise | bitwise |
| TP4 x CP2 | 8 / 2 | IPC tree (TP in node), NCCL all-to-all (CP across) | bitwise | bitwise | not compared in these block reports (they predate the CP dW sweep); bitwise in the full-model runs below |
| TP4 x CP2 + SP | 8 / 2 | same | bitwise | bitwise | same |

Full model (50 blocks, 94 GB H100, `h3_parallel_full_model.py`, every check true on every rank:
video / audio velocity, the three input gradients, every block output and output gradient, and the
350 weight-shard gradients; `first_drift_*` is null):

| Grid | GPUs / nodes | Sizes | Result |
| --- | --- | --- | --- |
| TP2, TP4 | 2, 4 / 1 | 40 | bitwise |
| TP2 x CP2 (ring, Ulysses) | 4 / 1 | 40 | bitwise |
| TP4 x CP2 (ring) | 8 / 2 | 40, 925 (uneven CP shards 463 / 462) | bitwise |
| TP4 x CP2 + SP (ring) | 8 / 2 | 40, 928 (925 is refused: SP needs rows divisible by TP) | bitwise |
| TP8 (hierarchical collective) | 8 / 2 | 40, 925, 928 | bitwise |

The negative control (`--inject 17:5:3` on TP4 x CP2) is reported at block 17, row 5, and every
check that sees it fails.

Mean time per rank of one forward call (ms), from the `h3-ws2-parallel-h100/*.json` reports: TP2
33.1, TP4 32.6, TP8 32.4, TP4xCP2 31.5, TP4xCP2+SP 33.3 (tiny 264-row case, launch-bound; not a
scaling claim). Each call also rebuilds the block context, the operators and the weight shards, so
this is the time of a whole `block_case(..., backward=False)` call, not of the kernels alone.

## Limits

- Attention inside the block is the grid's `attention`: the #553 kernels (`h3_full`, the default
  of the tools, the actor and the rollout), FA4 deterministic (`fa4`) or the repo's interim
  operator (`interim`, tests only). SwiGLU is the interim operator, the QK norm is
  `h3_qk_rmsnorm_d128` and Q/K RoPE is `h3_mm_rope_3axis_partial` (the rows the one-block replay
  binds); the parallel rows only require them to be row/head independent, which the bitwise results
  confirm.
- The TP collective moves at most 256 MiB per call (`parallel.GRID_COLLECTIVE_BYTES`). A larger tensor (the
  FP32 partial of a sequence above 12,483 rows, 768p for one) crosses it in column slices
  (`ws2_comm.by_columns`): the same bytes, since the gathers and fixed-tree reductions treat every element
  alone. `h3_grid_train_step.py --collective-mib N` runs G5 with a small capacity to exercise that path.
- Data-parallel replicas (`make_grid(dp=...)`) do not combine with pipeline stages. A round with fewer
  passes than replicas leaves the remaining replicas idle until `exchange`.
- Pipeline stages (`h3-pipeline-v1`) cover the actor's forward and backward. The vLLM-Omni rollout
  still refuses pipeline parallelism (`h3_omni_model`).
- A stage that raises in the middle of a pass leaves the other stages waiting until the process
  group's timeout; only what can be checked before a pass (requests, schedule, trainable modules)
  and what is checked after it (the handoff digests) raises on every rank at once.
- dW under CP is the unsharded token sweep (exact gather of every CP rank's rows, then the same
  fixed-order GEMM), also in the TP x CP block, whose weight-gradient shards are compared with the
  single-GPU block's. The gather makes every rank hold all rows of the GEMM operands for the
  backward.
- Only the sharded projection weights get exact gradients. The block's unsharded parameters
  (`norm1` / `norm2` / `attn.norm_q` / `attn.norm_k` weights, and `adaln_proj.linear` at `tp=1`)
  are applied to the rows or heads this rank holds and their gradients are not reduced across
  ranks: under CP, SP or (for the QK norms) TP each rank holds a partial gradient. The full-model
  runner freezes them and compares the 350 shard gradients only; training them on a grid needs a
  reduction that is not part of `h3-parallel-v2`. At `tp > 1` the AdaLN projection is not a
  gradient leaf at all (`tp_adaln_3mod` computes no weight gradient; asking for one is refused).
- The compute paths (`seq_sharded_linear`, `run_tp_block`, `run_tp_block_rows`, hence the full
  model) need at least one row on every CP rank; the ring and the packed IO themselves accept ranks
  that hold no rows.
- The full-model runner keeps the whole 33B checkpoint on every rank for the canonical run. With
  `--sharded` the grid run holds only the 350 projection shards and the 50 AdaLN row shards of its
  TP rank; the other block parameters (norm weights, about 20 KB per block) stay replicated.
- `HierarchicalCollective` assumes ranks are packed node-major and node counts of 1/2/4/8.
  With several TP groups (CP > 1) it is given every TP group's ranks (`group_ranks`, as
  `make_grid` does) and every rank creates all their subgroups in one order, as
  `torch.distributed.new_group` requires; a TP subgroup without that list is refused. The
  hierarchical path with CP > 1 has a CPU test of the creation order only, no GPU run.

## Hopper evidence chart

These outputs and figures are not part of this diff; they are on the fork's `pr_assets` branch (links in the PR description).
Per-layout results of the 2 nodes x 4 H100 runs (`reports/experiments/h3-ws2-parallel-h100/*.json`): every layout is bitwise equal to the single-GPU reference
(forward and input gradient); mean per-rank forward time of block 0 is in the figure.
