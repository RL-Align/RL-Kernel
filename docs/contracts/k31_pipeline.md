# Kimi-K3.1 pipeline-parallel contract (`k31-pipeline-v1`)

This contract covers [RFC #924][rfc] work item 33 (`pp2_pp4_pipeline`) for
`moonshotai/Kimi-K3.1-Pro`: pipeline stage boundaries, the AttnRes state that crosses them,
per-stage LoRA ownership and adapter-sync consistency, and the full 93-layer stage map. It is
qualified on NVIDIA B200 (sm_100) on one node; the two-node cells are queued. It does not cover ROCm,
PP x TP / EP / CP (items 31, 32, 34) or the real checkpoint (items 27-29).

## What crosses a stage boundary

Kimi-K3.1 replaces the residual stream with block attention residuals (AttnRes, item 24,
`docs/contracts/attn_res.md`). A layer reads the running hidden state `h` *and* every block start
pushed so far (layers 0, 12, 24, ...). A stage boundary therefore carries the whole state:

| Tensor | Shape | Dtype | Gradient |
| --- | --- | --- | --- |
| `hidden` | `[T, H]` | activation (BF16) | full |
| `block_residual` | `[T, k, H]` | activation (BF16) | **partial**: later stages' mixes |

`k` is fixed by the cut: `attn_res_layer_schedule(L)[lo].entries_in` of the receiving stage
(1 inside block 0, 2 inside block 1, ...; 8 at most for 93 layers). A boundary moves
`(k + 1) * H * 2` bytes per token each way.

NeMo AutoModel's `_partition_attn_residual_blocks` only cuts at block starts and refuses more
stages than blocks (8 for 93 layers, 2 for the 13-layer fixture). Because the whole state is
handed over, a cut anywhere is exact. `plan_stages` keeps NeMo's split as the default policy
(`block_aligned`). It also takes explicit `cuts=` or `even_layers` and records for each boundary
whether it is `mid_block` and whether the receiving layer pushes the received hidden
(`receiver_pushes`, a cut at a block start).

### Backward order

Every mix after the cut adds to the gradient of the same block-start tensor. In the unsplit model
autograd adds the later layers' contributions first, then the earlier ones. A stage hands its
outputs on through identity nodes created last. Autograd therefore runs them first, and the
received partial sum heads the stage's own accumulation in the unsplit order. This is the rule the
H3 pipeline uses for `temb` (#874). The result is bitwise equal to the unsplit gradient. Summing
each stage's part and adding the sums afterwards would give a different BF16 sum.

## Public boundary

| Symbol | Role |
| --- | --- |
| `rl_engine.models.kimi_k31.pipeline_map.plan_stages` | `block_aligned` (NeMo), `even_layers` or `cuts=` -> `K31StageMap` |
| `K31StageMap.boundaries()` | per boundary: `layer`, `entries`, `mid_block`, `receiver_pushes`, wire shapes / bytes |
| `K31StageMap.owner(key)` | the one stage owning a checkpoint key or LoRA sync key (`layers.{i}.<group>.<target>.lora_{A,B}`) |
| `validate_stage_map(map, config)` | coverage, AttnRes entries per boundary, kernel limit (`k <= 16`); with the pinned `KimiK31Config`: every text checkpoint key on exactly one stage, KDA/DSA/dense layers and AttnRes blocks per stage |
| `assign_checkpoint_keys`, `stage_footprint_bytes` | per-stage key lists; checkpoint bytes per stage (#970 planner formulas) |
| `rl_engine.validation.models.k31_pipeline` | the 13-layer fixture decoder, `StageModule`, `Pipeline` (`torch.distributed.pipelining`), `run_serial` (one device), digests, negative controls |
| `tools/validation/distributed/ws2_k31_pp_matrix.py` | one matrix cell (torchrun) |
| `tools/validation/distributed/ws2_k31_pp_compare.py`, `ws2_k31_pp_plot.py` | comparison vs PP1, charts, 93-layer map report |

## Fail-closed rules

- **Wire agreement before the first send.** Each stage declares what it sends (from its own
  activation dtype and the map's `entries_out`). Each receiver declares what it expects (from
  the dtype of its own first layer and `entries_in`). The world compares the declarations, and
  any difference raises `WireSpecError` on every rank. Receive buffers are built from the
  receiver's own declaration, never from a meta placeholder of a parameter that lives elsewhere
  (a wrong size makes NCCL wait forever).
- **AttnRes state check on receipt.** A `block_residual` with the wrong `k` raises
  `AttnResStateError`.
- **Handoff digests.** Both ends checksum every handoff tensor with the #970 per-row 64-bit
  kernel (`k31_fixture_checksum_u64`). Forward tensors are checksummed as they leave and as they
  are used; gradients as they leave the receiver and as they reach the sender. The world compares
  the checksums after the run, and any difference or missing tensor raises `HandoffError` on every
  rank.
- **Same request everywhere.** Every rank digests the passes, and a difference is refused.
- **NCCL.** For `pp > 1`, `set_nccl_env` sets `NCCL_RUNTIME_CONNECT=0` unless the caller already
  set it. Lazy point-to-point connect with PXN deadlocks cross-node columns of more than two
  ranks (#874).
  The bootstrap interface (`NCCL_SOCKET_IFNAME`) is site configuration and is left to the
  launcher. Hosts with an interface that has no route to the other nodes need it pinned.

## LoRA ownership and sync

LoRA adapters (#968, `k31-lora-v1`, unmerged, CUDA only) live on the stage that owns their layer.
After the backward:

1. A global grad-norm clip. Each stage computes one FP32 sum of squares per parameter, every rank
   receives all of them and adds them in global key order in FP64, so every split produces the
   same clip factor.
2. AdamW on each stage's own adapters.
3. `K31LayerLoraBundle.export_sync_tensors` per stage. The world builds a manifest
   (`key -> owner, digest`) and checks it: no duplicate, missing or extra keys, and each owner is
   the stage the map names. A rollout-side `from_sync_tensors` reimport must reproduce every
   tensor.

## The fixture (what is real, what is a stand-in)

13 layers (one AttnRes boundary, at layer 12), K3.1 shapes (`H = 7168`, vocab 163840, KDA 96 x
128, dense 33792, shared experts 2 x 3072), weights from the #970 GPU synthesizer, seeded by
parameter name.

| Part | Implementation |
| --- | --- |
| AttnRes mixes (attention side, MLP side, output) | strict CUDA `attn-res-cuda-v1` (#935) |
| KDA layers | strict CUDA `kda-recurrent-cuda-v1` (#930) over packed `cu_seqlens`; q/k/v/b/f/o projections |
| Gated-DSA layers (3, 7, 11) | **stand-in** body (`q_a_proj` -> SiLU -> `o_proj`); DSA forward is item 17, the chain items 27/28 |
| Dense layer 0, shared experts | strict SiTU-GLU `situ-glu-cuda-v1` (#931) |
| Routed MXFP4 experts | **pending** (items 20-22, EP item 32) |
| LoRA | strict `k31-lora-v1` (#968), no fallback |
| Head | output AttnRes mix, RMSNorm, LM head, FP32 `log_softmax` selected-token logp |

The stand-ins do not weaken the pipeline claim. A boundary only sees what a layer hands on, and
each stage runs the same layer code on the same shapes as the unsplit model. When items 27/28
land, their layer replaces `K31PipelineFixture.layer`, and the same matrix re-qualifies it.

## Evidence

`docs/assets/validation/kimi-k31-pipeline/` holds the B200 matrix charts:

- `k31pp-consistency.png`: every cell vs PP1, including the negative controls.
- `k31pp-timing.png`: train-phase time and peak memory per cell. These are fixture timings, not
  throughput.
- `k31pp-wire.png`: AttnRes state bytes per token at each 93-layer boundary.
- `k31pp-footprint.png`: checkpoint GiB per stage for PP2/4/8.
- `full93_stage_maps.json`: the validated PP2/4/8 block-aligned and PP16 even-layer maps.

To regenerate: run `ws2_k31_pp_matrix.py` per cell, then `ws2_k31_pp_compare.py --ref <pp1>`,
then `ws2_k31_pp_plot.py --summary <cmp>/summary.json`.

## Tests

| File | Device |
| --- | --- |
| `tests/models/kimi_k31/test_k31_pipeline_map.py` | CPU |
| `tests/validation/distributed/test_k31_pipeline_serial.py` | 1 GPU (`ws2`): all stages in one process, bitwise vs unsplit, negative controls |

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
