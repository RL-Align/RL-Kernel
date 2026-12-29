# Kimi-K3.1 NoPE gated MLA projections

RFC #924 item 14 provides two first-order differentiable BF16 CUDA operators for
NVIDIA Hopper SM90. Attention and cache management sit between the operators.
The profile uses row-wise CUDA RMSNorm and one fixed-tile Triton GEMM for
linear and per-head projections. Every tile completes its K reduction in one
CTA, keeps partial sums in FP32, and casts once at the store. Loads, output
stores and K-loop pointer increments use 64-bit offsets.
`gated_mla_provenance()` identifies the execution and cast profiles.

## Projection boundaries

| Operator | Input | Returns at full geometry |
| --- | --- | --- |
| `gated_mla_qkv_proj` | Hidden states `[T, 7168]`, Q and KV weights | `q_lora [T, 1536]`, `q_absorbed [T, 96, 576]`, `kv_compressed [T, 576]` |
| `gated_mla_output_gate_proj` | Hidden states `[T, 7168]`, sparse MLA output `[T, 96, 512]`, KV B, gate and output weights | Layer output `[T, 7168]` |

The named `q_lora` result is contiguous and goes to the DSA indexer in item 15.
Items 17 and 18 consume the absorbed Q and compressed KV with scale
`192 ** -0.5`. Item 17 returns an FP32 latent output. Item 14 accepts that
tensor or an already rounded BF16 tensor and rounds to BF16 (nearest, ties to even)
before `w_vc`. This also fixes the input used for the `w_vc` weight gradient.
The original FP32 output and log-sum-exp remain available to item 18. An FP32
leaf receives the BF16 projection gradient widened to FP32. The output gate runs
once, after `w_vc`. A caller using item 18 must disable its optional gate.

`GatedMLAProjectionContract.kimi_k31()` pins the Kimi-K3.1-Pro geometry to
checkpoint revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`.
`from_text_config(text_config)` accepts either a mapping or an attribute-based
object. `from_config(cfg)` also accepts a container with `text_config`.
`weight_shapes()` uses the checkpoint weight layout. Each head of
`kv_b_proj` contains the NoPE key channels followed by the value channels.
The CUDA implementation requires Triton and the repository CUDA RMSNorm and
FP32 row-fold extension.

The profile requires `mla_use_nope=True` and `mla_use_output_gate=True`.
The last 64 dimensions of absorbed Q and compressed KV are the unrotated
`q_extra` and `k_extra`. Optional `position_ids` has shape `[T]` and integer
dtype. Changing it leaves those slices bitwise identical.

## BF16 output gate

The sigmoid rounds to BF16 before the value multiplication rounds to BF16.
The input to the sigmoid VJP, `d_s`, also rounds to BF16. Its VJP rounds
`1 - s`, then `d_s * (1 - s)`, then the product with `s` in BF16.
These roundings match the Hopper ATen BF16 gate VJP, including zero gradient
at logit 8 and gradient `0.2421875` at logit `-0.375` for unit input and
cotangent.

## Parameter gradients

The Q up-projection accumulates its input cotangent in FP32. It combines with
the external `q_lora` cotangent in FP32 and stays in FP32 through the Q RMSNorm
and into the Q down-projection VJP. Those GEMMs use IEEE FP32 arithmetic for
the mixed-dtype products with the BF16 weights and activations. Returned
hidden-state and parameter gradients are BF16.

### Query gradient contract under RFC #924 review

`gated_mla_provenance()["query_vjp"]` identifies `pre_round_fp32_v1`.
The public forward always uses BF16 inputs to RMSNorm, the Q up-projection
and the per-head projection. With gradients enabled, the Q backward uses
three additional values.

- RMSNorm uses the unrounded Q down-projection and the reciprocal RMS
  recomputed from those FP32 rows for its input and scale gradients.
- The Q up-projection weight gradient uses the corresponding FP32
  normalized and scaled rows.
- The absorbed-key weight gradient uses the unrounded Q up-projection
  result, whose forward input was still the BF16 normalized query.

In the T=64 ablation, this rule reduced the number of gradient elements
outside the WS1 tolerance against FP32 and FP64 references. It defines a
surrogate VJP. Differentiating the executed BF16
activations can give different gradients even when all forward bits agree.
The proposed rule is pending RFC #924 sign-off. The forward parity test
checks only the forward path. Agreement with the Megatron backward is
unverified. The long-sequence accuracy tests use explicitly scaled cotangents.
The [unscaled stress cases](../assets/validation/kimi-k31-gated-mla/README.md#unscaled-long-sequence-stress)
have gradient elements outside the WS1 tolerance.

Both operators support an optional `logical_keys` tensor with shape
`[T, 2]` or `[T, 3]` and dtype `int32` or `int64`. Keep the key width
consistent across chunks and reuse the same parameter tensor objects.
To get bitwise-identical parameter gradients across microbatch layouts:

1. Enter `canonical_backward_session()` and run every chunk forward with its keys.
2. Backpropagate through all chunks in any order.
3. Call `session.validate_complete()`.

The session reduces contributions in lexicographic key order. It ignores
padding rows (negative column 0) when reducing parameter gradients and rejects
duplicate active keys within or across chunks for a reduction. The disjoint
key and value slices of `kv_b_proj` each have a reduction over their own rows.
Omitting keys in an active session raises `ValueError`. Registering a later
forward after backward starts raises `RuntimeError`. A standalone call without
keys uses a fixed physical row order. Supplying keys to a standalone call
applies canonical order within that call.

The default `check_logical_keys=True` computes duplicate flags on the device
and reads a single status per trainable projection call to raise Python errors
before registration. For graph capture, supply device-resident keys that are
already known to be unique across all chunks of each parameter, then pass
`check_logical_keys=False` to both projections. This skips the host read.
The shared `CanonicalRowOrder` implementation sorts fixed-size buffers, masks
padding to zero before reduction and checks for duplicates asynchronously
in backward. An invalid trusted schedule can trigger a device assertion.
Validate untrusted schedules before capture or replay.

The FP32 reference uses TF32-disabled projections. Use
`fp32_reference_mode()` around the FP32 VJP as well. The independent FP64
reference and native BF16 baseline are in `rl_engine.reference.attention.gated_mla`.

## Accuracy and invariance acceptance boundary

| Gate | Conditions | Criterion |
| --- | --- | --- |
| Short-sequence accuracy | Full geometry `T ∈ {5, 17, 64}`, seeds `92414 / 92415 / 2026`, unscaled unit-RMS BF16 cotangents (plus reduced `T=17`) | 0 out-of-tolerance elements across all 4 outputs and 10 gradients vs TF32-disabled FP32 and FP64 references under unmodified `ws1-c1-v2` tolerances |
| Long-sequence accuracy | Full geometry `T ∈ {128, 512}`, seed `92414`, all 4 BF16 upstream cotangents scaled by `1 / sqrt(T)` (test-side variance normalization keeping summed row-contribution variance constant across `T`, distinct from a trainer's `1 / T` token-mean loss) | 0 out-of-tolerance elements across all 4 outputs and 10 gradients vs TF32-disabled FP32 and FP64 references under unmodified `ws1-c1-v2` tolerances |
| Bitwise semantics & invariance | ATen BF16 gate sweep (`513 × 3`) + saturated `v=1, g=8, dout=1` (`dg=0.0`); identical logical tokens in singleton `T=1` vs `T ∈ {17, 64, 512, 2048}`, row permutation, and chunking with identical per-token cotangents | 0 raw-bit differences (`.view(torch.int16)` / `.view(torch.int32)`) across all contracted forward and backward tensors |

See the [Hopper validation report](../assets/validation/kimi-k31-gated-mla/README.md)
for the tested shapes and benchmark results.
