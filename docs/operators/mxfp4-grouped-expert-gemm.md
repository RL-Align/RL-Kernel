# MXFP4 Grouped Expert GEMM (Kimi K3.1)

## Scope

RFC #924 item 22 runs the 16 routed slots of layers 1 through 92 on
NVIDIA Hopper SM90. It consumes the [item 21 dispatch map](latent-expert-mapping.md)
and the [item 10 packed weights](mxfp4-weight-dequant.md). Shared experts,
router normalization, latent projections and transport belong to their
respective operators.

The default computes both projections with BF16 activations and applies
FP32 router weights at the home rank. The alternative MXFP8 profile and
owner-side weighting each change the arithmetic. Select them explicitly
and keep the same configuration through backward and replay.

Strict execution requires a CUDA build of `rl_engine._C` with the grouped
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
    early = cfg.route_weight_placement == "situ_glu"
    rows = k31_mxfp4_routed_expert_mlp(
        plan.gather_latent(latent), w13, w2, plan.expert_offsets,
        contract=cfg, global_slot_keys=plan.global_slot_keys,
        p_s=plan.route_weights if early else None,
        lora13=lora13, lora2=lora2,
    )
    return k31_mxfp4_ep_combine(
        rows, None if early else weights,
        inv=plan.output_slot.argsort(), route_weight_placement=cfg.route_weight_placement,
    )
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
| `p_s` | Owner-aligned FP32 `[M]` only in `"situ_glu"` mode |

## Numerical order

- `W4A16` multiplies original BF16 activations by E2M1 weights decoded
  with E8M0 scales. The FP32 accumulator carries across K blocks.
- `W4A8` independently quantizes the two projection inputs to block-32
  MXFP8 E4M3. It folds each block in K order, multiplies by the activation
  scale and then the weight scale, then folds the blocks. Both quantizers
  use an identity STE. WS1 excludes FP8, so report these checks separately.
- Both paths decode weights in registers. The `k31-mxfp4-tile16x128-sm90-v2`
  kernel divides the owner rows into 16-row windows. Each contiguous run of
  one expert in a window shares the decoded weights. Forward uses 128 threads
  across 128 output columns and stages 1, 4, 8 or 16 rows in shared memory.
  Unaligned packed buffers use single-row byte loads. Backward stages 2, 8
  or 16 rows. Each thread reads one packed byte for two adjacent K columns
  and uses a separate accumulator for each. It reads the original K scales,
  rounds weights to BF16 and folds over ascending N. Both paths write only
  the rows in the run. No output dot is split across threads.
- The packed SiTU-GLU implementation follows `situ-glu-cuda-v1` at beta 4
  and linear beta 25. The weighted backward uses 256 logical threads, groups
  of eight and a binary tree. For home weighting the router derivative
  uses 32 lanes, each with four accumulators over 28 groups. Fold the four
  values left to right and then use strides 16, 8, 4, 2, 1.
- Home output and latent input gradients start with slot zero, add slots
  1 through 15 in FP32 and cast to BF16 once. This preserves negative zero.
  Supply `[T,16,3584]` directly for already ordered rows.

Use the SM90 `cuda_bf16` tolerances from `ws1-c1-v2` on isolated operations
with identical stage inputs. Each bound is `atol + rtol * abs(reference)`.
The staged FP32 reference, permutations, batch splits and fixed-shape
replay require bitwise agreement, including the sign of zero.

| Quantity | Forward (atol, rtol) | Backward (atol, rtol) |
| --- | --- | --- |
| BF16 elementwise | (0.02, 0.016) | (0.02, 0.016) |
| BF16 reductions | (0.05, 0.02) | (0.1, 0.02) |
| FP32 route reductions | — | (0.0001, 0.0001) |

## Training and graph capture

Pass `K31ExpertLoRASpec(a, b, alpha)` for either or both projections.
A is BF16 `[P,r,K]` and B is BF16 `[P,N,r]`. Use `P=L` for local expert
banks or `P=1` for a shared adapter. LoRA reads the original BF16 input
on both profiles. Its down dot folds groups of eight over 32 lanes, then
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
Device assertions reject invalid replay inputs. A failing assertion invalidates
the CUDA context, so test it in a subprocess. Collect
`k31_mxfp4_grouped_gemm_provenance` outside capture with the banks, adapters
and logical routes. Compare using `require_k31_grouped_compatibility`.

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
for the contract and CUDA tests. The benchmark can check exact bit patterns
against a previous compiled extension outside timed regions. Rebuild the
extension after upgrading. Strict calls reject an outdated kernel ID.
On H200 the packed implementation beats active-weight expansion plus BF16
BMM at T=1. At larger measured sizes the BMM baseline runs faster and
produces different output bits. The
[Hopper validation report](../assets/validation/kimi-k31-mxfp4-grouped-gemm/README.md)
includes benchmark commands, exact timings, tested scope and limitations.
