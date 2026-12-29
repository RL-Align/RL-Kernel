# MXFP4 Grouped Expert GEMM (Kimi K3.1)

## Scope

RFC #924 item 22 runs the 16 routed slots of layers 1 through 92 on
NVIDIA Hopper SM90. It consumes the [item 21 dispatch map](latent-expert-mapping.md)
and the [item 10 packed weights](mxfp4-weight-dequant.md). Shared experts,
router normalization, latent projections and transport belong to their
respective operators.

The default uses BF16 activations. Both supported profiles multiply the
FP32 routing weight into SiTU-GLU on the expert owner before the BF16 store.
Training and rollout must share that placement. Passing weights to the home
combine or selecting `route_weight_placement="combine"` raises an error.
This changes the output and route-gradient bits from the previous default.
Use `k31-mxfp4-w4a16-grouped-v2` or `k31-mxfp4-w4a8-grouped-v2` on
both sides. Old scalar-kernel artifacts require requalification even if they
already used weighted SiTU. The new GEMM changes the accumulation order.

Strict execution requires Triton and a CUDA build of `rl_engine._C` with the grouped
expert symbols. Unsupported devices and missing kernels raise an error.
The independent Python reference is available for tests only. Place every
tensor on the same GPU. The Python wrapper accepts strided activations
and adapters and makes contiguous copies when necessary. For graph capture
keep the layout and storage fixed. Native entry points require contiguous
tensors with resolved negative views.

## Entry points

This EP=1 example assumes one layer's 896 checkpoint entries in global
expert order. Each entry maps layer-qualified keys to their CUDA tensors.
Load the frozen banks once outside graph capture. Pass the same global token
IDs whenever the logical input is repacked.

```python
from rl_engine.ops.moe.latent_expert_mapping import build_k31_expert_dispatch_map
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import (
    K31MXFP4GroupedGemmContract,
    k31_mxfp4_ep_combine,
    k31_mxfp4_routed_expert_mlp,
    load_k31_grouped_weight,
)


def load_layer(experts, layer_idx):
    cfg = K31MXFP4GroupedGemmContract(layer_idx=layer_idx)
    w13 = load_k31_grouped_weight(experts, "w13", contract=cfg)
    w2 = load_k31_grouped_weight(experts, "w2", contract=cfg)
    return cfg, w13, w2


def routed_layer(layer, latent, ids, weights, token_ids, lora13=None, lora2=None):
    cfg, w13, w2 = layer
    plan = build_k31_expert_dispatch_map(
        ids, weights, layer_idx=cfg.layer_idx, global_token_ids=token_ids
    )
    rows = k31_mxfp4_routed_expert_mlp(
        plan.gather_latent(latent), w13, w2, plan.expert_offsets,
        contract=cfg, global_slot_keys=plan.global_slot_keys,
        p_s=plan.route_weights,
        lora13=lora13, lora2=lora2,
    )
    return k31_mxfp4_ep_combine(rows, inv=plan.output_slot.argsort())
```

For one projection use `k31_mxfp4_grouped_gemm(x, bank, expert_offsets,
contract=cfg, lora=spec, global_slot_keys=q)`. A manually packed bank uses
`K31GroupedWeight(validated, projection, layer_idx, expert_ids)`. Supply the
original identity recorded at load time. A shape check alone cannot reconstruct
which checkpoint expert produced each row. The snapshot owns its bytes.
Retain the handles and keep the underlying private tensors immutable.

| Argument | Layout |
| --- | --- |
| `latent`, combined output | BF16 `[T,3584]` |
| `ids`, `weights` | Distinct int32/int64 IDs and finite FP32 weights `[T,16]` in router order |
| `x_rows`, `y_rows` | BF16 `[M,3584]` in owner order |
| `expert_offsets` | Int32 `[L+1]` from 0 through M, equal neighbors for empty groups |
| `global_slot_keys` | Unique nonnegative int64 `[M]` encoding `16 * global_token_id + slot` |
| `w13` | UInt8 `[L,6144,1792]` and `[L,6144,112]`, gate then up |
| `w2` | UInt8 `[L,3584,1536]` and `[L,3584,96]` |
| `inv` | Integer `[T,16]` or flat inverse permutation of returned rows |
| `p_s` | Required owner-aligned FP32 `[M]` for the MLP |

## Numerical order

### Grouped projections

`k31-mxfp4-triton-sm90-v3` decodes the packed E2M1 values and each
block-32 E8M0 scale into BF16 with the item 10 decoder. The loader rejects
non-finite decoded weights. The scale is applied to the corresponding K
block before GEMM. Two device-side prefix sums over expert lengths assign
slots to nonempty experts and partition row tiles. The decoder reuses
`min(16, L, M)` scratch slots across windows. Dummy slots skip decoding.
W13 uses 42 MiB per slot (up to 672 MiB) and W2 uses 21 MiB per slot
(up to 336 MiB). Neither projection keeps decoded weights in autograd.

Each Triton program owns a single output tile of one expert. Forward and
input-gradient GEMMs use BF16 tensor-core products and FP32 accumulation
in ascending reduction tiles, with no split-K, atomics or autotuning.
Row counts, expert permutation and EP size cannot select a new reduction.
Both directions use a fixed 128 × 256 × 64 (M, N, K) tile, eight warps and
three pipeline stages. Kernel provenance records these settings. Use the
same GPU architecture and software versions for bitwise comparisons.

- `W4A16` uses the original BF16 input in both projections.
- `W4A8` quantizes each projection input independently to block-32 MXFP8
  E4M3, expands each block to BF16 and uses the same GEMM. Backward uses
  an identity STE. This optional profile is reported separately from WS1.
- The shared `situ-glu-cuda-v1` implementation evaluates the gate at beta 4
  and the linear branch at beta 25. It applies the owner-aligned route
  probability once. Its probability gradient follows a fixed reduction over
  256 virtual threads. The down projection consumes the BF16 activation.
- The shared CUDA combine starts at slot zero, adds slots 1 through 15 in
  FP32 and casts to BF16 once. Its backward inverts the bijection and gives
  each row its token gradient. Supply `[T,16,3584]` for already ordered rows.

### Validation

Tests compare the grouped tensor-core results against separately decoded,
single-expert dense products, then check repacking and graph replay bitwise.
Independent FP32 and FP64 references audit isolated stages under the SM90
`cuda_bf16` tolerances from `ws1-c1-v2`. Each bound uses
`atol + rtol * abs(reference)`.

| Quantity | Forward (atol, rtol) | Backward (atol, rtol) |
| --- | --- | --- |
| BF16 elementwise | (0.02, 0.016) | (0.02, 0.016) |
| BF16 reductions | (0.05, 0.02) | (0.1, 0.02) |
| FP32 route reductions | — | (0.0001, 0.0001) |

## Training and graph capture

Pass `K31ExpertLoRASpec(a, b, alpha)` for either or both projections.
A is BF16 `[P,r,K]` and B is BF16 `[P,N,r]`. Use `P=L` for local expert
banks or `P=1` for a shared adapter. The [shared LoRA forward](https://github.com/RL-Align/RL-Kernel/pull/968)
reads the original BF16 input on both profiles. Its down dot folds groups of eight over 32 lanes, then
folds lanes in order. The rank activation rounds to BF16. Scale the up
delta once by `alpha/r` and add it before rounding the base output.
Backward keeps the scaled gradient and rank gradient in FP32 through
the joint input VJP and canonical parameter reductions.

For microbatches enter `canonical_backward_session()`, register every forward
before backward and call `session.validate_complete()` afterwards. Supply
stable keys even with one microbatch when parameter permutation invariance
is required. Shared gradients at EP>1 only support explicit
`shared_grad_scope="rank_local"`. A global canonical shared reduction
requires coordination across ranks.

Warm up before capture. Use a fresh session, fixed capacities, and a Boolean
`active_mask[M]` for variable occupancy. Inactive rows contribute zero.
CUDA finiteness checks use asynchronous device assertions in eager execution
and graph replay. Invalid results surface at a subsequent synchronization and
can invalidate the CUDA context. Test faults in a subprocess. Eager metadata
checks for offsets, inverse maps and logical keys can still synchronize to
raise a Python exception. Graph replay checks those values on the GPU. Collect
`k31_mxfp4_grouped_gemm_provenance` outside capture with the banks, adapters
and logical routes. Compare using `require_k31_grouped_compatibility`.

The snapshot describes kernel availability at collection time. It does not
launch a GEMM. The banks and adapters select the device, followed by the
route IDs or, if no tensors are supplied, the current CUDA device.
`arch` records the detected NVIDIA architecture or `None` on a CPU or
without NVIDIA CUDA. `requested_kernel` names the required implementation.
`actual_kernel` is the loaded extension ID and `fallback` is `False` only
when SM90, Triton, the ID and all required symbols match. Otherwise both
fields are `None`. Execution still raises on an unsupported configuration.

## Expert parallelism

For EP sizes 1, 2, 4, 8, 16 and 32 each rank owns `L = 896 // ep_size`
contiguous experts. Regroup all received fields by local expert and global
slot key, rebuild owner offsets and invert that permutation for return.
Return every slot before either home fold. Preserve participation for empty ranks.

`K31MXFP4ExpertCompute` implements the frozen three-argument item 32 payload
under `no_grad` with `route_weight_placement="situ_glu"`. Validate rank-ordered
token ranges with `validate_k31_dispatcher_ranges` before dispatch.
Use `global_slot_keys=ex.recv_keys` in a session. The dispatcher's `ret`
returns sender plan order. Apply `to_pairs` once. Backward sends gradients
in plan order via `ex.perm` and returns both `dx_rows` and `dp_s`.
Use the autograd MLP to train adapters.

## Tests and performance

Run `python -m pytest -q tests/ops/moe/test_mxfp4_grouped_expert_gemm_k31.py`
for the contract and CUDA tests. Rebuild the extension after upgrading.
Strict calls reject an outdated kernel ID. The
[Hopper validation report](../assets/validation/kimi-k31-mxfp4-grouped-gemm/README.md)
includes the forward and backward benchmark, active-expert BMM comparison,
checkpoint test, supported scopes and limitations.
