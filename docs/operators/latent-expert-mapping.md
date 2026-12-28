# Latent MoE Projections and Expert Mapping (Kimi K3.1)

## Summary

Deterministic Hopper SM90 projections, canonical routed-expert dispatch mapping,
two shared experts, and dense-first-layer semantics for `moonshotai/Kimi-K3.1-Pro`
(RFC #924 work item 21).

- Enforces the Kimi-K3.1 architecture boundary (`modeling_kimi_linear.py:762-838`):
  layer 0 (`first_k_dense_replace=1`) is a dense `7168 -> 33792 -> 7168` SiTU-GLU
  MLP and rejects routed/latent/EP calls fail-closed, while layers 1–92 project
  routed inputs into the 3,584-wide latent space (`7168 -> 3584`), apply
  post-combine `routed_expert_norm` (`RMSNorm`, `eps=1e-5`, `[3584]`) before
  `routed_expert_up_proj` (`3584 -> 7168`), and add two full-width shared experts
  (`7168 -> 6144 -> 7168`).
- Builds deterministic `(local_expert_id, global_token_id, slot_idx)` CSR dispatch
  maps with `int64` cross-rank `global_slot_keys` (supporting `global_token_id` up
  to `2^59 - 1`, where `slot = 15` encodes `INT64_MAX`), two-tier EP uniqueness
  validation, and zero-atomic FP32 ascending-slot `gather_latent` backward for
  `ep_size=1`.
- Integrates parameter gradients with `CanonicalBackwardSession` using
  on-device active-key deduplication, all-padding microbatch handling, and
  stateless single-call `logical_keys` reductions supporting `retain_graph=True`.

## Entry Point

```python
import torch

from rl_engine.ops.moe.latent_expert_mapping import (
    build_k31_expert_dispatch_map,
    k31_dense_mlp,
    k31_latent_down_proj,
    k31_latent_moe_add,
    k31_latent_moe_provenance,
    k31_latent_norm_up_proj,
    k31_layer_weight_map,
    k31_shared_experts_mlp,
    regroup_k31_ep_received_rows,
    validate_k31_ep_token_ranges,
)

# Layer 0: dense SiTU-GLU MLP (intermediate_size=33792)
y_dense = k31_dense_mlp(x, w_gate_l0, w_up_l0, w_down_l0, layer_idx=0)

# Layers 1..92: Latent MoE projections + canonical dispatch + 2 shared experts
y_lat = k31_latent_down_proj(x, w_routed_down, layer_idx=1)
dispatch = build_k31_expert_dispatch_map(
    topk_ids, topk_weights, ep_size=1, ep_rank=0, layer_idx=1
)
x_rows = dispatch.gather_latent(y_lat)
# ... routed MXFP4 experts + ascending-slot combine (work item 22) -> comb [T, 3584] ...
up = k31_latent_norm_up_proj(comb, w_routed_norm, w_routed_up, layer_idx=1)
sh = k31_shared_experts_mlp(x, w_sh_gate, w_sh_up, w_sh_down, layer_idx=1)
y_moe = k31_latent_moe_add(up, sh, layer_idx=1)

print(k31_latent_moe_provenance())
```

Checkpoint key templates for layer 0 (dense) and layers 1–92 (router, latent
down/norm/up, shared experts, and per-expert MXFP4 `w1`/`w3`/`w2` keys) are
resolved via `k31_layer_weight_map(layer_idx, config)`.

## Backends

| Backend | Wrapper | Native symbol / kernel | Status |
| --- | --- | --- | --- |
| CUDA (Hopper SM90) | `rl_engine.backends.cuda.moe.latent_expert_mapping` | Fixed-tile `64 × 128 × 64` FP32-accumulating Triton GEMM, `_C.rmsnorm_forward` / `_C.rmsnorm_backward_dx`, `situ-glu-cuda-v1` (#931) and `k31_moe_combine` (#960) | Supported on SM90; fails closed on CPU, ROCm, and non-SM90 CUDA GPUs |
| ROCm | — | — | Not implemented; tracked under RFC #924 |
| PyTorch reference | `rl_engine.reference.moe.latent_expert_mapping` | Pure PyTorch (TF32-disabled FP32, FP64, HF-order RMSNorm, Python tuple-sort oracle) | Reference oracle only; not used as an implicit fallback from the SM90 projection API |

## Tensor Contract

### Projections and Shared / Dense MLPs

| Entry point | Inputs (BF16 on SM90 CUDA) | Output (BF16) | Requirements |
| --- | --- | --- | --- |
| `k31_dense_mlp` | `x [T, 7168]`, `w_gate [33792, 7168]`, `w_up [33792, 7168]`, `w_down [7168, 33792]` | `[T, 7168]` | `layer_idx == 0` only; optional `logical_keys: int32/int64 [T, 2\|3]` |
| `k31_latent_down_proj` | `x [T, 7168]`, `w_routed_down [3584, 7168]` | `[T, 3584]` | `layer_idx` in `1..92`; optional `logical_keys` |
| `k31_latent_norm_up_proj` | `comb [T, 3584]`, `w_routed_norm [3584]`, `w_routed_up [7168, 3584]` | `[T, 7168]` | `layer_idx` in `1..92`; `latent_moe_use_norm=True` required fail-closed; optional `logical_keys` |
| `k31_shared_experts_mlp` | `x [T, 7168]`, `w_gate [6144, 7168]`, `w_up [6144, 7168]`, `w_down [7168, 6144]` | `[T, 7168]` | `layer_idx` in `1..92`; operates on full `x [T, 7168]`, not latent `3584`; optional `logical_keys` |
| `k31_latent_moe_add` | `up [T, 7168]`, `sh [T, 7168]` | `[T, 7168]` | `layer_idx` in `1..92`; FP32 sum with single BF16 cast |

### Dispatch Map and EP Validation

| Entry point | Inputs | Output | Requirements |
| --- | --- | --- | --- |
| `build_k31_expert_dispatch_map` | `topk_ids: int32/int64 [T, 16]`, `topk_weights: float32 [T, 16]`, `ep_size ∈ {1,2,4,8,16,32}`, `ep_rank`, optional `global_token_ids: int64 [T]` or `token_base: int` | `K31ExpertDispatchMap` (`expert_offsets`, `local_expert_ids`, `global_expert_ids`, `token_indices`, `global_token_ids`, `slot_indices`, `route_weights`, `global_slot_keys: int64`, `output_slot: int32`) | Rejects `layer_idx == 0`, duplicate/out-of-range experts, non-finite weights, negative/duplicate IDs, and `global_token_id > 2^59 - 1` (`token_base + T - 1 > 2^59 - 1`); EP>1 CUDA Graph capture requires `expected_local_rows` |
| `regroup_k31_ep_received_rows` | `local_expert_ids: int32/int64 [M]`, `global_slot_keys: int64 [M]`, `ep_size` | `order: int64 [M]` | Verifies strict ascending `(local_expert_id, global_slot_key)` and owner-local uniqueness across all rows received by that owner |
| `validate_k31_ep_token_ranges` | `token_ranges: Iterable[tuple[int, int]]` (`(token_base, T)` per source rank) | `None` (raises `LatentMoEContractError` on overlap/out-of-bounds) | Pre-dispatch EP-group check that all source intervals lie within `[0, 2^59)` and are pairwise disjoint |
| `dispatch.gather_latent` | `y_lat: BF16 [T, 3584]` | `x_rows: BF16 [M_local, 3584]` | Autograd backward uses zero-atomic FP32 ascending-slot (`0..15`) reduction for `ep_size=1` and fails closed when `ep_size > 1` with `y_lat.requires_grad` |
| `dispatch.scatter_to_slots` | `y_rows: BF16 [M_local, 3584]`, `T: int` | `slot_out: BF16 [T, 16, 3584]` | Writes in place into a fresh zero buffer (`448.50 MiB` incremental peak at `T=4096, EP=1`) |

## Dispatch Behavior

The public entry points in `rl_engine.ops.moe.latent_expert_mapping` dispatch
directly to `rl_engine.backends.cuda.moe.latent_expert_mapping` and expose
resolved metadata via `k31_latent_moe_provenance()` (matching the repository's
direct-module MoE operator pattern).

- Non-CUDA, HIP/ROCm, and non-SM90 CUDA devices raise `LatentMoEContractError`
  fail-closed on all projection entry points.
- Missing `_C.rmsnorm_forward` / `_C.rmsnorm_backward_dx` symbols raise
  `LatentMoEContractError` fail-closed.
- The SM90 kernels resolve lazy negative views before reading raw tensor storage.
  The RMSNorm wrapper limits each forward and input-gradient launch to
  `floor(INT32_MAX / 3584)` rows. The scale gradient still uses one reduction
  over the entire logical batch.
- Dense and shared MLPs call the shared [SiTU-GLU operator](https://github.com/RL-Align/RL-Kernel/pull/931)
  with `impl="cuda"`, a contiguous packed `[gate | up]` tensor, `beta=4.0`
  and `linear_beta=25.0`. Failure to load that implementation is an error.
- EP=1 gather backward inverts the slot permutation and calls the shared
  [CUDA combine](https://github.com/RL-Align/RL-Kernel/pull/960). The kernel
  reads the BF16 gradients directly, adds slots 0 through 15 in FP32 and
  stores the final BF16 token gradient. Broadcast gradients can share one row.
  Misaligned or strided rows may need a BF16 copy.

### Parameter gradients and CUDA Graphs

Pass `logical_keys` to reduce parameter gradients in lexicographic order.
Rows with a negative first key are padding. Without keys, a single call uses
physical row order. A `CanonicalBackwardSession` requires keys on every call.
Reuse the same parameter across chunks. Recreating an equivalent transpose or
slice of that parameter is supported. Different offsets in a packed weight
identify separate parameters. Cloning the weight creates a new identity.

Eager execution sorts keys on the input device. It reads one status scalar to
report invalid keys before registering a call and skips all-padding chunks in a
session. The key vectors stay on device. For CUDA Graphs, put keys on the input device and
capture all chunks and their backward pass together in a fresh session.
Stateless single calls also support capture. Keep shapes fixed across replays.
The key values, order and number of active rows may change. The graph sorts
active rows first, zeros padded contributions, and checks duplicate active keys
on-device. For a session, the check runs across all chunks in backward.

On CUDA, `CanonicalRowOrder.from_keys(keys, fixed_size=True)` uses
`torch._assert_async` to reject duplicate active keys. The device-side
assertion may surface at a later kernel launch or synchronization point.
Check each parameter's active `logical_keys` for duplicates within and across chunks.

## Accuracy

Reference implementations live in `rl_engine.reference.moe.latent_expert_mapping`:

- **Full-width forward & backward:** All four projections pass `ws1-c1-v2`
  tolerances against TF32-disabled FP32 and independent FP64 at full K3.1 widths
  (`H=7168, H_lat=3584, I_shared=6144, I_dense=33792`).
  Reference projections disable ambient autocast. Wrap the reference forward
  and VJP in `reference_math(x.device.type)` when computing gradients under AMP.
- **RMSNorm rounding order** follows the HF reference. A unit weight in
  `_C.rmsnorm_forward` rounds the normalized value to BF16 before the BF16
  multiplication by gamma. The ordinary rounding witness produces `0.64453125`
  and the subnormal witness produces `0x0000`. Applying gamma in FP32 would
  give `0.640625` and `0x0004` respectively. The VJP multiplies the incoming
  gradient by gamma in BF16 before `_C.rmsnorm_backward_dx`. Each gamma
  contribution is rounded to BF16 before the canonical FP32 reduction.
- **SiTU-GLU** uses the same CUDA profile for all calls. Regression tests cover
  the rounding order, subnormals and lazy negative gradients.
- **Raw-bit invariance:** 0 raw-bit diffs across singleton `T=1` vs packed
  `T ∈ {17, 64, 512, 2048}` and row permutation for row-local outputs/`dX`/`d_comb`,
  and 0 raw-bit diffs for reduced `dW`/`dγ` across permutations and microbatch
  splits of the same active logical rows.

## Performance Notes

The [Hopper validation report](../assets/validation/kimi-k31-latent-moe-mapping/README.md)
records forward timing and the gather backward memory comparison. Run from
a checkout with the CUDA extension built for SM90.

```bash
python -m pytest -q tests/ops/moe/test_latent_expert_mapping_k31.py
PYTHONPATH=. python benchmarks/benchmark_kimi_k31_latent_moe_mapping.py \
  --gather-backward-tokens 16384 \
  --json artifacts/kimi-k31-latent-moe-mapping/benchmark.json
```

## Known Limitations

- **Hopper SM90 only:** Strict projections reject CPU, ROCm, and non-SM90 CUDA
  devices fail-closed; ROCm qualification remains open under RFC #924.
- **Single-device EP validation:** Multi-source and multi-owner EP checks in item
  21 are single-device simulations; multi-GPU NCCL collectives and cross-rank
  backward slot fan-in belong to work items 32 (PR #984) and 22.
- **EP>1 `gather_latent` backward:** Autograd backward through `gather_latent` is
  restricted to `ep_size=1` and fails closed for `ep_size > 1`; multi-rank EP
  callers must return all 16 slot gradients to the source rank before folding in
  ascending slot order.
- **Explicit global token IDs across EP ranks:** `validate_k31_ep_token_ranges`
  validates contiguous `(token_base, T)` intervals across the EP group; arbitrary
  explicit `global_token_ids` require caller-guaranteed or group-wide uniqueness
  before dispatch.
