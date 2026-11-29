# DeepSeek-V4.1-Flash on SM90: Design Delta from DSv4

A proposal for extending the DSv4 batch-invariant kernel set to DeepSeek-V4.1-Flash
(DSv4.1). It is written as a delta against `docs/architecture/dsv4-design.md` ("the base
doc"); anything not mentioned here is meant to carry over unchanged. Section numbers
written as "base 5.1" refer to that document.

- Status: **proposal, nothing implemented or measured.** Every "reuse" claim below is
  from reading code, not from a passing gate.
- Base: RL-Align/RL-Kernel #635 (`test-dsv4-cuda` at `6d974b9`)
- Branch: `test-dsv41-cuda`, a new branch created from `test-dsv4-cuda`
- Hardware: NVIDIA H100 / H200 (SM90). ROCm and SM100 stay out of scope.
- Model reference: vLLM main `3f86db3`, `vllm/models/deepseek_v41/` (the Hopper path,
  **not** batch-invariant); arXiv 2609.19969 for the architecture
- BI reference: none on Hopper. vLLM #62365 is open, validated on GB200 only
- Last updated: 2026-11-25

Contents:

1. Summary
2. What changes in the model
3. Decisions
4. Module delta
5. Exact sliding-window attention (D8)
6. Execution profile additions
7. Numeric profiles
8. Training
9. Validation
10. The vLLM rollout
11. Memory and performance expectations
12. Work plan
13. To confirm
14. References

## 1. Summary

The guarantees in base 1 are kept as written, including "a token's bytes do not depend
on whether its request runs as one prefill, chunked prefill or decode". DSv4.1 is the
same family of operators with a different wiring, so most kernels carry over.

| | Modules |
|---|---|
| **Reused as is** | Sparse attention core (FlashMLA), `fp8_ds_mla` KV record and insert, sparse attention backward, indexer query, MQA logits, stable top-k, router, route plan, routed experts, MXFP8 activation quant, combine, EP exchange, LoRA arithmetic, logprob head, RoPE tables, sampling gate, verl engine and plugin scaffolding |
| **Small change** | Config and loader; q side (per-head q-norm off); compressor (ratios 1 and 2); mHC (single-pass, H = 5120) |
| **New** | MXFP8 32x32 dense linear path; cross-layer KV / index sharing; indexer K from the compressor latent; two-level candidate selection; Engram; exact layer-staged SWA |
| **Not supported in v1** | DSpark, vision, the approximate SWA bounded replay, FP4 main KV and indexer K, DCP / CP attention |

The one fact that makes this tractable: on every architecture except SM100 (and vLLM's
Ampere kernels), vLLM keeps the **V4 KV record** for DSv4.1, 448 FP8 NoPE + 64 BF16
RoPE + 7 UE8M0 scales, 584 bytes (`attention.py`, `_use_v41_mxfp8_kv_record`). The V4.1
MXFP8 record and the NVFP4 compressed cache exist only in the SM100 kernels. So the
FlashMLA sparse forward, the insert kernel and the cuDNN backward are unchanged on
Hopper.

## 2. What changes in the model

### 2.1 Dimensions

| | DSv4-Flash | DSv4.1-Flash |
|---|---|---|
| Layers | 43 | 40 |
| `hidden_size` | 4096 | 5120 |
| Attention heads x head dim | 64 x 512 | 64 x 512 |
| `q_lora_rank` | 1024 | 1280 |
| Indexer heads x head dim | 64 x 128 | 32 x 128 |
| `index_topk` | 512 | 512 |
| Routed experts, top-k | 256, 6 | 384, 6 |
| `moe_intermediate_size` | 2048 | 2304 |
| Hash-routed layers | 3 | none described |
| `compress_ratios` values | 0, 4, 128 | 0, 1, 2 |
| Dense weight format | FP8, 128x128 block scales | MXFP8, 32x32 UE8M0 block scales |
| Routed expert format | MXFP4 | MXFP4 |
| mHC streams | 4 | 4 |
| Extra modules | MTP | Engram (layers 1, 14), DSpark, ViT |

All values match the release `config.json` (`deepseek-ai/DeepSeek-V4.1-Flash` at
`314113f8`, kept as `rl_engine/models/deepseek_v41/release_config.json`, read by
`Dsv41Config`): `vocab_size` 129280, `o_lora_rank` 1024, `o_groups` 8,
`routed_scaling_factor` 1.5, DSv4's YaRN values, no hash layers (vLLM's DSv4.1 MoE passes
`num_hash_layers=0`). Two values differ from DSv4:

- **`rms_norm_eps` is 1e-20** (DeepSeek's `norm_eps`), used by every RMSNorm, the mHC
  controller's rms and the Engram gate. `hc_eps` stays 1e-6. The DSv4.1 kernels take eps
  as a parameter; the golden defaults are 1e-20.
- `compress_ratios` has 43 entries: the 40 layers and 3 trailing MTP / DSpark zeros.

The release also ships DeepSeek's reference code (`inference/model.py`, `engram.py`,
`kernel.py`), which confirms vLLM's wiring: the delayed pre (`Block.forward`), the
identity pre at the entry, the final `hc_pre(h, pre_mix)` then `norm` (no `hc_head`), and
the Engram gate's operation order, which `dsv41-engram-v1` follows.

### 2.2 Forward

```text
streams = embed[input_ids] copied to 4 streams                          BF16 [T, 4, H]
pre     = identity (selects stream 0)                                   first sublayer only
per layer i:
    if i in engram_layer_ids:
        streams = engram_i(streams, ngram_hashes)                       gated lookup, 4.5
    x, post, comb, pre = mhc_pre(streams, pre, hc_attn_*, attn_norm)    4.3
    streams            = mhc_post(attention_i(x), streams, post, comb)
    x, post, comb, pre = mhc_pre(streams, pre, hc_ffn_*, ffn_norm)
    streams            = mhc_post(moe_i(x), streams, post, comb)
hidden = norm(collapse(streams, pre))       no learned hc_head            BF16 [T, H]
logp   = selected_logprob(hidden, head, targets)                        FP32 [T]
```

`mhc_pre` collapses the streams with the `pre` it is given and returns the `pre` its own
controller computed, for the next sublayer.

### 2.3 Layer map

vLLM does not implement an encoder and a decoder as separate modules. It is one 40-layer
stack, and the "causal encoder-decoder" falls out of three config fields:

- `compress_ratios[i]`: 0 = sliding window only, 1 = full-length compressed cache,
  2 = ratio-2 compressed cache.
- `kv_source_layer_ids`: layers that own a compressor and a compressed KV cache.
- `index_source_layer_ids`: layers that own an indexer and publish top-k indices.

A consumer uses the nearest source at or below itself. The paper's three modes map to:

| Mode | KV source | Index source |
|---|---|---|
| Full | yes | yes |
| Reindex | no | yes |
| Reuse | no | no |

Zero-indexed layer map, derived from the paper's one-indexed description:

| Layers | Ratio | Role |
|---|---|---|
| 0-1 | 0 | Sliding window only |
| 2, 8, 14 | 2 | Full |
| 3-7, 9-13, 15-19 | 2 | Reuse |
| 20 | 1 | Full, and the candidate source |
| 21-23 | 1 | Reuse |
| 24, 28, 32, 36 | 1 | Reindex |
| 25-27, 29-31, 33-35, 37-39 | 1 | Reuse |

So `kv_source_layer_ids = [2, 8, 14, 20]` and `index_source_layer_ids = [2, 8, 14, 20,
24, 28, 32, 36]`. Layer 20's compressor reads layer 20's input, which is the output of
layers 0-19 (the "encoder"); layers 20-39 (the "decoder") all read that one KV. This
map matches the release `config.json`. "Layer
20's input" means its normed attention input, the `x` of that layer's first `mhc_pre`.

Every layer, whatever its mode, still has its own `wq_a` / `wkv` / `wq_b` / `wo_a` /
`wo_b` and its own sliding-window KV.

## 3. Decisions

Base D1-D7 and the product decisions in base 4.2 stand. Additions:

| | Decision | Status | Why |
|---|---|---|---|
| D8 | Sliding-window attention is **exact**. The approximate bounded replay is never used | owner, 2026-11-24 | Bounded replay makes a token's bytes depend on where the replay started, which breaks base 1. Section 5 |
| D9 | **No DSpark.** The loader drops the drafter tensors | owner leans no; confirm | It changes rollout speed only; the log-prob comes from the main model's pass. Supporting it means a second small model (three blocks with their own MoE, a Markov head, a confidence head) plus verification scheduling under BI |
| D10 | **Text only.** The loader drops the ViT; the router uses the text bias | proposed | RL targets are text; the image-token bias path has no user |
| D11 | **Keep the V4 `fp8_ds_mla` KV record** on SM90 | proposed | It is what vLLM's Hopper path does, and it keeps FlashMLA, the insert kernel and the backward unchanged. In vLLM the paper's FP4 main KV exists only in the SM100 kernels |
| D12 | **Dense MXFP8 weights run as exact BF16** on DeepGEMM `bf16_gemm_nt`, **with every input rounded to MXFP8** (`mxfp8_fake_quant`, per 32 values, UE8M0; byte-equal to DeepSeek's `act_quant`), so the GEMM computes the release's MXFP8 x MXFP8 product up to accumulation order | owner, 2026-11-25 (activation rounding) | No new GEMM kernel; the release's training arithmetic. dX is a BF16 dgrad with the rounding passed straight through |
| D13 | **Topology comes from the config** (`kv_source_layer_ids`, `index_source_layer_ids`, `candidate_*`), with vLLM's field names | proposed | One loader for the checkpoint and for toy checkpoints of any shape |
| D14 | **Engram tables are frozen, live in host memory, and are not synced** | proposed | They are 196B parameters; rollout and actor read the release rows |
| D15 | **The indexer K cache stays FP8 on SM90** (DSv4's format, `compress_indexer_fp8`), not the release's FP4 | owner, 2026-11-25 | Same reasoning as D11: the K store tail and the FP8 MQA logits kernel stay unchanged, and nothing on Hopper needs FP4 |

Consequence of D11 and D15 worth stating in the user-facing docs: on Hopper the policy
is trained and sampled with an FP8 compressed KV and an FP8 indexer K, not the FP4
formats the release was QAT'd for. Rollout and actor still agree bitwise; the policy
is simply not the SM100 one.

## 4. Module delta

| Module | DSv4.1 change | Action |
|---|---|---|
| Config, loader | New fields, new checkpoint layout | Change, 4.1 |
| Dense linear | MXFP8 32x32 instead of FP8 128x128 | **New path**, 4.2 |
| mHC | Single-pass; H = 5120 exceeds the kernel's 4096 | Change, 4.3 |
| q side | No per-head q-norm after `wq_b` | Flag, 4.4 |
| Compressor | Ratios 1 and 2, no overlap, no APE | Change, 4.4 |
| Indexer K | `k_norm(wk(latent))`, not an indexer compressor | **New (small)**, 4.4 |
| Indexer query, logits, top-k | 32 heads | Parameter |
| KV / index sharing | Full / Reindex / Reuse | **New**, 4.4 |
| Candidate selection | Block-level preselection at layer 20 | **New**, 4.4 |
| Sparse attention, KV insert | None on SM90 | Reuse |
| Engram | Two gated n-gram lookups | **New**, 4.5 |
| Router | 384 experts, no hash layers expected | Reuse, 4.6 |
| Routed experts, combine, EP | H 5120, F 2304, E 384 | Parameter, 4.6 |
| Shared expert | MXFP8 weights | Follows 4.2 |
| LoRA | Dimensions only | Reuse |
| Logprob head | K = 5120 | Reuse, re-probe |
| RoPE | Same rule as ours | Reuse, 4.4 |

### 4.1 Config and loader

`Dsv4Config.check_supported` rejects the DSv4.1 checkpoint today on three checks:
`hidden_size > 4096`, `weight_block_size != [128, 128]`, and `compress_ratios` (it
accepts 0, 1, 4, 128; `compress_main` itself accepts only 4 and 128). `n_routed_experts
= 384` already passes.

- New fields: `kv_source_layer_ids`, `index_source_layer_ids`,
  `candidate_source_layer_id`, `candidate_topk_blocks`, `candidate_block_size`,
  `engram_layer_ids`, `engram_num_embeddings`, `engram_max_ngram_size`,
  `engram_n_heads`, `engram_head_dim`, `engram_vocab_size`,
  `engram_compressed_vocab_size`, `engram_pad_token_id`.
- A separate `Dsv41Config` (or a `variant` field) so the V4 checks stay strict.
- Loader: MXFP8 linears (E4M3 codes + 32x32 UE8M0 scales), `indexer.wk` and the
  compressor's `wkv` / `wgate` in BF16 without scales, Engram tables as FP8 codes plus
  scales (never upcast), and DSpark / vision tensors dropped (D9, D10).
- A toy-checkpoint generator at the real dimensions with a short layer map that has one
  of each role: window, Full r2, Reuse r2, Full r1 (candidate source), Reuse r1,
  Reindex r1, and one Engram layer.

### 4.2 Dense MXFP8 linear

`Fp8Linear` is `fp8_group_quant` (per-128 activation groups) plus DeepGEMM `fp8_gemm_nt`
with 128x128 weight scales. DSv4.1's dense weights carry one scale per 32x32 block, so
that path cannot represent them. Affected: `wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`, the
shared expert, the indexer's `wq_b`, and Engram's `wkv`.

| Option | What | For | Against |
|---|---|---|---|
| **A (proposed)** | Dequantize once at load to BF16 (exact: an E4M3 value times a power of two is representable) and run DeepGEMM `bf16_gemm_nt`, FP32 out | No new kernel; already probed BI at DSv4 shapes; dX becomes a BF16 dgrad | About 1 more byte per dense weight per GPU; a new numeric profile |
| B | Own SM90 MXFP8 x MXFP8 GEMM, derived from `sm90_fused_moe_mlp.cu` with `mxfp8_act_quant.cu` for the activations | Keeps weights at 1 byte; closest to the release's intended arithmetic | A new WGMMA kernel and its backward |
| C | A newer DeepGEMM with a K32 block-scaled GEMM on SM90, if one exists | Third-party kernel | Unknown on SM90; #62365 uses one but was validated on GB200 only |

By default vLLM itself runs these layers as BF16 GEMMs on weights dequantized at load on
H100 when TP > 1, so option A is not exotic. With A, `fp8_group_quant` drops out of the
DSv4.1 forward entirely, and base 7.2's "FP8 gradients carry 3.8% operand rounding"
caveat no longer applies to the dense layers.

Activation rounding (owner, 2026-11-25): every input of an MXFP8 weight is rounded to
MXFP8 before the BF16 GEMM, as DeepSeek's `linear` does: `wq_a` / `wkv`, `wq_b`, `wo_b`,
the indexer's `wq_b`, the shared expert's `w1` / `w3` / `w2`, Engram's `wkv`, and the
attention output before `wo_a` (the reference's in-place `act_quant`). The compressor,
`wk`, `weights_proj` and the router stay unrounded BF16 / FP32, as in the reference.
Rounding is exact arithmetic, so it is batch-invariant; it is byte-equal to the
reference kernel (`tests/models/deepseek_v41/test_dsv41_act_quant.py`), and on equal
MXFP8 operands our GEMM and the reference's `fp8_gemm` are equally far (BF16 rounding)
from FP64.

`wo_a` needs a decision inside A: the grouped einsum is `fp8_einsum` today. In BF16 it
becomes `o_groups` calls of `bf16_gemm_nt` (or DeepGEMM's grouped BF16 GEMM, which base
4.2 already probed for per-expert LoRA).

### 4.3 mHC single-pass (`dsv41-mhc-v1`)

The paper's update is `X_{l+1} = B_l X_l + C_l F_l(A_{l-1} X_l)`: the input mix comes
from the previous block. vLLM applies it per sublayer: attention collapses with the
pre-mix carried in from the previous layer's FFN, the FFN collapses with this layer's
attention pre-mix, and the first attention uses the identity (stream 0).

Checked against vLLM's reference (`mhc_pre_delayed_torch` in
`vllm/model_executor/kernels/mhc/torch.py` and `nvidia/model.py` at `3f86db3`):

- `mhc_pre` takes `pre_in` and returns `pre_out`, its controller's pre. The controller
  (GEMM, sigmoid, softmax, Sinkhorn) is DSv4's. The first sublayer's mix is **a copy of
  stream 0** (`residual[:, 0]`, as vLLM). DeepSeek's reference multiplies by `(1, 0, 0, 0)`
  and sums, which differs from the copy only in the sign of a zero.
- **There is no learned `hc_head`** ("v4.1 has no learned hc_head"): the model ends with
  `norm(collapse(streams, pre))`, the last FFN's pre applied as a plain mix.
- vLLM runs the first layer's controller on the embedding with `fn` summed over the four
  streams (all four streams are equal there). Same value, different rounding; we run the
  controller on the expanded residual, so one GEMM path serves every layer.
- Five chunks need no new reduction rule. The kernel does not add per-chunk partials:
  each of the 128 slices runs one `fmaf` chain over its runs in ascending chunk order,
  then the fixed slice tree. H = 5120 extends the chain; H <= 4096 never enters the
  fifth chunk, so `dsv4-mhc-v1` keeps its bytes. (An earlier draft proposed
  `((c0 + c1) + (c2 + c3)) + c4`; that is not how the kernel reduces.)
- `tf32_hc_prenorm_gemm` runs at K = 4H = 20480; re-probe the 16-split result.
- `POST_MULT` stays 2.0 (vLLM's `hc_post_alpha`).
- Implementation (`dsv41-mhc-v1`): the same `dsv4_mhc.cu` kernels, instantiated for 4 and
  5 chunks, with a block-uniform mix mode (own pre, carried pre, stream 0), plus a
  collapse kernel and its backward. Entry points `dsv41_mhc_pre`, `dsv41_mhc_collapse` and
  their backwards; golden `rl_engine/kernels/ops/pytorch/mhc/dsv41_mhc.py`. In the
  backward the controller's pre gradient is `d_pre_out` (from the next sublayer), and the
  op returns `d_pre_in`.

### 4.4 Attention

**q side.** vLLM calls its fused kernel with `apply_q_norm=False` ("qr is normed before
`wq_b`"). `dsv4_qo.cu`'s q-norm becomes optional; RoPE and the KV insert stay.

**RoPE.** vLLM's `build_deepseek_v4_rope` for DSv4.1 uses plain RoPE when
`compress_ratio == 0` and YaRN otherwise, including ratio 1. That is base 4.2's rule,
so the "YaRN on window-only layers" row of base 10 does not apply to DSv4.1.

**Compressor.** Only on KV-source layers.

| Ratio | Arithmetic | Kernel |
|---|---|---|
| 1 | `wkv` -> RMSNorm -> RoPE -> insert. No gate, no pooling, no state cache | The tail of `compress_main`, window 1 |
| 2 | Softmax gate over 2 consecutive tokens, no overlap, then the same tail | `compress_fp8.cu` instantiated at window 2, `coff = 1` (the C128 no-overlap path) |

No APE term in either (vLLM's `fused_save_compress_norm`: `pooled = sum(kv *
softmax(score))` over the pair at ratio 2, the raw row at ratio 1, then RMSNorm; RoPE at
`(pos // ratio) * ratio`). Implemented (`compress_fp8.cu`, golden `compressor.py`):

- `dsv41_compress_main`: ratio 2 through the existing window code at W = 2, `coff = 1`,
  from the paged FP32 state saved with a zero APE. The C4 / C128 paths are untouched.
- `dsv41_store_rows`: W = 1 reads one FP32 row per token instead of the state cache
  (`x` = the row exactly, which is also what a one-entry softmax gives), so ratio 1
  needs no state cache. D = 512 writes the fp8_ds_mla entry, D = 128 the FP8 indexer
  entry.
- Both can write the BF16 normed row before RoPE (`latent`), the indexer K's input.
- `dsv4_compressor_backward` takes ratio 2 (window 2, gated) and ratio 1 (no gate: the
  softmax weight is 1 and only d kv is written).

**Indexer K.** DSv4 pools hidden states with an indexer-local compressor
(`compress_indexer_cuda`, head 128, C4 with overlap). DSv4.1 derives the key from the
main compressor's pre-RoPE latent: `k = k_norm(wk(latent))` at group-boundary tokens
(`k_norm` an RMSNorm over 128), then RoPE at the group position and a store. The release
stores FP4; on SM90 the store stays DSv4's FP8 (D15), so the MQA logits kernel is
unchanged. vLLM has the same FP8 option (`indexer_k_norm_rope_store(use_fp4_cache=False)`:
per-token FP8 with one FP32 scale). `wk` is a 512 -> 128 BF16 linear without scales,
present only on KV-source layers.

- `wk` on DeepGEMM `bf16_gemm_nt` (FP32 out) over the latent rows.
- Norm, RoPE, FP8 quant and store: `dsv41_store_rows` at D = 128 on the `wk` output, at
  the layer's ratio (1 or 2).
- `compress_indexer_cuda` itself is not on the DSv4.1 path.

**KV and index sharing.** New in `Dsv4Layer`'s attention:

- A KV-source layer writes the compressed cache and the indexer K cache. Reuse and
  Reindex layers read the source's caches and write only their own sliding-window KV.
- An index source publishes top-k ids for its group; consumers read them. The
  canonical order of base 5.1 rule 2 is applied once, at publication.
- The workspace slab of base 5.1 rule 1 becomes one shared compressed slab per KV
  group plus per-layer window rows. With ratio 1, `N = max_model_len`.
- vLLM refuses a PP split inside a KV-sharing group. We are PP 1 (base D1), so nothing
  to do, but it should be an explicit check.

**Two-level candidates.** Layer 20 (the candidate source) scores every causal position,
takes the max over blocks of `candidate_block_size` (8) positions, and publishes the top
`candidate_topk_blocks` (2048) blocks. The four Reindex layers score only those
positions, at most 16,384, before their own top-512.

- Block max is order-independent, so it is exact. Block top-k can run on
  `stable_topk.cu`, whose `kMaxTopK` is already 2048.
- Reindex scoring: gather the candidates' K rows and call the existing MQA logits
  kernel. Each logit is one WGMMA over K = 128 plus a fixed-order head sum and does not
  read any other column, so gathered logits should equal dense-then-masked logits byte
  for byte. **This is an inference from base 5.2 and must be probed.**
- The top-512 tie-break key must use the original compressed position, not the
  position in the gathered list.
- No short-context shortcut (vLLM fills all indices when the context is at most
  `index_topk`; #62365 disables that under BI). One selector for every length.

### 4.5 Engram (`dsv41-engram-v1`)

From vLLM's `common/engram.py`:

```text
hashes[t, c]  = integer n-gram hash, c over (n-gram order 2..max) x n_heads           exact
rows          = table[hashes]                         FP8 codes + UE8M0 scales        exact copy
kv            = wkv(rows flattened)                   [T, (hc_mult + 1) * H]          dense linear, 4.2
per stream h in 0..hc_mult-1:
    key   = kv[:, h*H : (h+1)*H]
    dot   = sum(x_h * q_h * k_h * key) * rsqrt(mean(x_h^2) + eps)
                                       * rsqrt(mean(key^2) + eps) * rsqrt(H)
    g     = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))        0 where the token is masked
    out_h = x_h + g * value                                    value = kv[:, hc_mult*H :]
```

- Injection point: on the full `[T, 4, H]` streams, before the attention `mhc_pre` of
  layers 1 and 14.
- The hash is integer arithmetic, so it is batch-invariant by construction. It needs the
  previous `max_ngram - 1` token ids across chunk and decode boundaries, which is a
  `Dsv4Batch` field, not a numeric concern.
- The three H-long reductions reuse the fixed slice partition of the mHC kernel
  (extended to five chunks in 4.3). `sigmoid` through libdevice `expf` (base 5.1 rule
  10).
- `wkv` is one dense linear, roughly `[T, 6144] -> [T, 25600]` if the paper's
  dimensions hold (3 orders x 8 heads x 256 in, 5 x 5120 out).
- `q_h`, `k_h` are frozen BF16 `[hc_mult, H]` parameters. Nothing in Engram is a LoRA
  target, but both injections are on the dX path (layer 0's adapters sit below layer 1).

The numerics are small. The engineering is the tables: 196B FP8 parameters in host
memory, shared across the ranks of a node, with a gather and host-to-device copy per
step. The rollout plugin can keep vLLM's table storage and prefetch; the `rlkernel`
actor engine needs its own (shared memory across ranks, pinned staging).

### 4.6 MoE

- Router: vLLM's DSv4.1 MoE subclasses the DSv4 one (`sqrtsoftplus`, correction bias,
  hash layers from `mlp_layer_types`). `dsv4_router.cu` is already tested at E = 384.
  Expect zero hash layers; read it from the config.
- Routed experts: `sm90_fused_moe_mlp.cu` at H 5120, F 2304 (both multiples of 128),
  48 local experts at EP 8. Re-run its tests and benchmarks; no arithmetic change is
  expected.
- MXFP8 activation quant: 160 blocks of 32 per row instead of 128.
- Shared expert: follows D12. `silu_and_mul_clamp.cu` is unchanged.
- Persisted W8 expert weights (base 12): about 1.7 GB per layer per GPU at EP 8, 68 GB
  over 40 layers. `RL_KERNEL_DSV4_PERSIST_W8=0` should be the DSv4.1 default.

## 5. Exact sliding-window attention (D8)

### 5.1 The problem

Each layer's sliding-window KV comes from that layer's own hidden states and DSv4.1
does not persist it. The release rebuilds it with **bounded replay**: rerun only the
last `n_win` = 128 tokens, and truncate each replayed query's window at the replay
start `s`, so position `i` attends to `[max(s, i - 127), i]`. A token's bytes then
depend on `s`, which depends on the prefill boundary and the cache state.

D8: no truncation, ever. Two ways to get the exact bytes:

| | Decoder rows computed for an N-token prompt | Use |
|---|---|---|
| Full | N x 20 | v1 |
| Layer-staged | about 24,150 full + 2,540 KV-only, independent of N | v2 |

### 5.2 The layer-staged rule

Let `P` be the first position whose output is needed and layers 20-39 the decoder.

- **Layer 20's compressed KV and indexer K** are written for every token. That is the
  attention `mhc_pre`, `wkv`, the compressor and the stores; no attention.
- **Layer `l` runs in full** on positions `i >= P - 127 * (39 - l)`.
- **Layer `l` writes only its sliding-window KV** (`wq_a` / `wkv`, norm, RoPE, insert;
  no attention, no MoE) on the 127 positions before that.
- **Layers 0-19 run on every token.** Layer 20's KV needs their output everywhere.

Why: the top layer needs window KV for `[P - 127, P - 1]`, which needs layer 38's
output there, which needs layer 38's own window 127 further back, and so on down. The
decoder's compressed KV comes from layer 20's input and never from a decoder hidden
state, so nothing else reaches back.

| Prompt tokens | Full | Layer-staged (full rows) | Share of full |
|---|---|---|---|
| 4,096 | 81,920 | 24,150 | 29.5% |
| 32,768 | 655,360 | 24,150 | 3.7% |
| 131,072 | 2,621,440 | 24,150 | 0.9% |

With `P = N - 1` (5.4), layer `l` runs `127 * (39 - l) + 1` full rows: 127 * 190 + 20.

For comparison the approximate bounded replay computes 2,560 rows, so exact staging
costs about nine times that and is still a small fraction of a long prefill.

Generalized: with a set `R` of positions whose output is needed (every assistant turn
in a multi-turn sequence), layer `l` runs in full on `R` dilated backwards by
`127 * (39 - l)`. Each request carries the intervals as host integers.

**The rule is a derivation, not taken from an implementation.** Section 9 has the gate
that confirms or refutes it. vLLM #62365 goes the same direction (trailing rows kept so
outputs match the full forward; an optional layer-staged replay), on SM100.

### 5.3 Why skipping rows changes no byte

A skipped row is never read. With row-local, batch-invariant kernels, computing fewer
rows cannot change the rows that are computed. The same argument makes the backward
exact: a skipped row has zero gradient because it does not reach the loss.

### 5.4 Where it applies

- **Rollout prefill.** `P = N - 1` for an `N`-token prompt: the last prompt row's
  logits sample the first token, so layer 39 must run in full there. `N` is known when
  the request arrives, so each chunk of a chunked prefill knows which of its rows fall
  in the staged region.
- **Actor recompute and `forward_train`.** Same rule on the packed batch, with `P` one
  before the first response token (log-prob targets are `roll(ids, -1)`). Long-prompt
  agentic workloads save close to half the actor's prompt cost.
- **Decode.** Every new token runs all 40 layers. Unchanged.

### 5.5 Prefix cache

| Phase | Behaviour |
|---|---|
| v1 | The rollout does not reuse a prefix cache; every turn is a full prefill. Exact by construction, nothing to do in the KV manager |
| v2 | Staged replay on a prefix hit. With the cache boundary at `S`, layer `l` of 0-19 reruns from `S - 127 * (19 - l)`, at most 2,413 tokens back. The recomputed compressed KV equals the cached bytes, so it is not rewritten |

v2 must align the replay start to a ratio-2 group boundary, or cache the compressor's
pending state with the prefix.

## 6. Execution profile additions

Base 5.1 rules 1-12 stand. Additions:

13. **Shared attention state is written once and read only.** A KV group's compressed
    cache, indexer K cache, top-k ids and candidate blocks are written by their source
    layer and never by a consumer.
14. **One selector for every context length.** No short-context shortcut, and the same
    candidate path for prefill and decode.
15. **Candidate keys carry the original position.** Any top-k over a gathered subset
    breaks ties on the pre-gather index.
16. **Row sets are host integers.** Which rows a layer computes (section 5) is decided
    from request lengths on the host, never from device data, and never from the batch.

Reduction order for the new and changed modules:

| Module | Kernel | Reduction order |
|---|---|---|
| Dense linear (D12) | DeepGEMM `bf16_gemm_nt`, FP32 out | No split-K; weights exact BF16 from MXFP8 |
| mHC per-token math | `dsv4_mhc.cu`, five chunks | As base 5.2; each slice's FMA chain runs over five chunks (4.3) |
| Compressor r2 | `compress_fp8.cu`, window 2 | Per channel: max, `expf`, ascending sum, `kv * e` sum without FMA |
| Compressor r1 | same tail | Row-local |
| Indexer K | `bf16_gemm_nt` + norm / RoPE / FP8 store (D15) | Row-local |
| Candidate blocks | block max + `stable_topk.cu` | Max is exact; ties to the larger block index |
| Candidate logits | gather + DeepGEMM MQA logits | One WGMMA per logit, fixed head sum |
| Engram hash, lookup | integer kernel, indexing | Exact |
| Engram gate | new kernel | H-long dots on the fixed slice partition; libdevice `expf` |

## 7. Numeric profiles

| Profile | Module | Byte-equal to |
|---|---|---|
| `dsv41-mhc-v1` | Single-pass mHC at H = 5120 | its golden |
| `dsv41-dense-bf16-v1` | Dense linears under D12 | its golden; not equal to any MXFP8 kernel |
| `dsv41-engram-v1` | Engram gate | its golden |
| `dsv4-lora-v1`, `dsv4-logprob-v1`, `p5-sm90-fused-mlp-v1`, `p5-sm90-bwd-bf16-v1` | unchanged | as base 6 |

`dsv4-deepgemm-fp8-v1` (shared expert) is not used by DSv4.1 under D12. The reused
kernels (indexer query, stable top-k) keep the vLLM equalities of base 6. The new
profiles have nothing to be byte-equal to: there is no Hopper BI reference for DSv4.1.

## 8. Training

Base 7 stands. LoRA targets are unchanged and exist on every layer: attention `wq_a`,
`wkv`, `wq_b`, `wo_b`; routed and shared `fc1` / `fc2`. The compressor's `wkv` /
`wgate`, `indexer.wk`, Engram and mHC parameters are frozen.

| Module | Backward change |
|---|---|
| Attention | dKV from every layer of a KV group fans in to the one source, then through the main compressor's backward to the source layer's input. Order is free (base D5) |
| Compressor | Ratio-2 pooling backward (window 2); ratio 1 is norm and RoPE only |
| Indexer, candidates | No gradient (selection is a constant), as in DSv4 |
| mHC | dX through the carried `pre`: the gradient of a sublayer's collapse flows to the previous sublayer's controller |
| Engram | dX through the gate and the add; the tables and `wkv` get none |
| Dense linears | BF16 dgrad under D12 |
| Activation recompute | A Reuse layer's rerun needs its source's compressed KV and top-k ids. Either recompute per KV group or keep both as retained state next to the input streams |

The mHC row is the one real change in gradient structure: in DSv4 a sublayer's `pre` is
used inside the same `mhc_pre`; in DSv4.1 it is used one sublayer later.

## 9. Validation

Everything in base 8 at the new shapes, plus:

- **Probes to re-run at DSv4.1 shapes** (base 2.6; tile choice depends on N and K):
  DeepGEMM BF16 at K = 5120, 1280, 2304 and the Engram `wkv` shape; MQA logits at 32
  heads; FlashMLA sparse forward; the head GEMM at K = 5120;
  `tf32_hc_prenorm_gemm` at K = 20480.
- **Gathered vs dense logits**: candidate logits byte-equal to the same columns of the
  dense logits (4.4).
- **Sharing**: a Reuse layer's output is byte-equal whether its source ran in the same
  step, an earlier chunk, or a decode step.
- **Layerwise gate with staging**: full and staged forwards byte-equal on every row
  each layer is required to compute, for rollout, actor and train.
- **Negative control for staging**: shrink one layer's row set by one position; the
  gate must report that layer.
- **Negative control for Engram**: empty tables must change the bytes after layer 1.
  (Miles reports a log-prob gap jumping from about 0.02 to about 10 when its tables come
  back empty after a sleep / wake, so this failure is silent without a check.)
- **Reference check**: `check_dsv4_model_ref.py` against DeepSeek's DSv4.1 inference
  code on a toy checkpoint, for wiring errors.

There is no vLLM BI golden to compare against on Hopper. The gate is `Dsv4Model`
against itself across batch layouts, plus the wiring check above.

## 10. The vLLM rollout

Same mechanism as base 10: a general plugin registers the model class, no vLLM source
changes. What differs for DSv4.1 is that the plugin starts from vLLM's **non-invariant**
Hopper path, so more of it will need replacing than the base doc's table lists. Expected,
unverified until the gate runs:

| vLLM DSv4.1 (Hopper) | Expected handling |
|---|---|
| MXFP8 linears (stock kernel at TP 1) | D12 path |
| TileLang mHC with stream overlap and fused all-reduce | `dsv41-mhc-v1`, one stream |
| `DeepseekV4MoE` | `Dsv4MoE`, as in DSv4 |
| `fused_q_kv_rmsnorm`, fused q RoPE / KV insert | ours, q-norm off |
| Triton `fused_save_compress_norm`, `rope_quant_insert`, `indexer_k_norm_rope_store` | `compress_main` r1 / r2 and the indexer-K tail |
| `SparseAttnIndexer` or CuTe-DSL `CandidateIndexer`, short-context shortcut | one selector, 4.4 |
| `DecoderReplayLayers` (bounded replay) | never used; `swa_bounded_replay` off; row sets from section 5 |
| Engram Triton gate | `dsv41-engram-v1`; vLLM's table storage kept |
| DSpark, vision | not loaded |
| BF16 logits | FP32 head, as in DSv4 |

Note for the plugin: vLLM turns its decoder replay off when a LoRA config is set and
runs it only in eager prefill steps. Our plugin hides LoRA from vLLM (base 10.1), so
that switch would otherwise be on.

### 10.1 Plugin design (2026-11-25)

**Environment (owner, 2026-11-25): vLLM main `3f86db3` built from source** in a new env
`rlk41` (a clone of `rlk` with torch 2.14, which vLLM main pins; CUDA runtime 13.0, so the
existing forward-compat driver serves it). RL-Kernel's `_C`, its pinned DeepGEMM
(`e21c821f`) and FlashMLA (`a8f794d`) are rebuilt there; vLLM builds its own FlashMLA
(`b18ed744`) and vendored DeepGEMM. Job: `build_rlk41.sbatch` on the cluster.

**`rlk41` as built (2026-11-26).** Things that cost a build each:

- torch 2.14's headers require C++20: RL-Kernel's build picks `-std=c++20` for torch >= 2.14,
  and DeepGEMM's setup is patched to C++20. Its version stays the pinned `2.6.1+e21c821` only
  if the tree is clean (`setup.py` marked assume-unchanged, build markers outside the tree):
  DeepGEMM appends `+local` otherwise and RL-Kernel refuses it.
- vLLM main needs GCC >= 13 (C++20 `<format>`); the cluster's newest module is 12.5, so vLLM
  and `_C` build with the env's conda-forge GCC 14 (`_C` links `-lcuda` against the toolkit
  stub). vLLM's vendored DeepGEMM needs `elfutils` (`libdwfl.h`).
- vLLM main builds its own FlashMLA (`b18ed744`) into the torch op namespaces `_flashmla_C` /
  `_flashmla_extension_C`; loading ours too segfaults in `torch::Library::_def`. Our copy
  (`a8f794d`, the kernels the gates validated) registers `_rlk_flashmla_C` /
  `_rlk_flashmla_extension_C` instead. The DSv4 plugin's alias trick (vLLM's FlashMLA module
  pointed at ours) does not apply here; the DSv4.1 plugin calls ours directly.
- FlashInfer 0.7.4 requires `nvidia-cudnn-frontend>=1.32`; the attention backward was pinned
  to 1.31.0. On 1.32.3 the DSv4 sparse / attention backward tests and the DSv4.1 training
  tests pass, so 1.32.3 is accepted as validated (DSv4 envs keep 1.31.0).
- In `rlk41`: 256 DSv4.1 kernel and model tests pass, the toy layerwise gate passes.

**Split.** vLLM main has no batch-invariant DSv4.1 path on Hopper (its Hopper kernels are
TileLang / CuTe DSL / Triton, with aux-stream overlap and batch-shaped planning), so unlike
the DSv4 plugin, which kept vLLM's attention ops under the fork's BI mode, the DSv4.1
plugin keeps **only vLLM's scheduler, KV-cache allocation and attention metadata** and runs
every computation as `Dsv41Model` does:

| vLLM main (Hopper) | Plugin |
|---|---|
| `DeepseekV4SWACache` per layer (block size 32, V4 record, 584 B) | our SWA writes and window rows on that tensor and block table (block size from the cache, not 64) |
| Compressed cache of a KV source (`MLAAttentionSpec`, `tokens_per_state = ratio`), read by the group through the forward context | `LayerCaches.kv` / `kv_table` of the source, aliased by the group (as `new_group_caches`) |
| `DeepseekV4IndexerCache` (owned by the KV source) | `idx_k` (FP8 entry, `use_fp4_cache=False`, 132 B) |
| `CompressorStateCache`: a per-request ring of the open ratio-2 group | the state cache of `dsv41_compress_main` with a block table whose every entry is the ring block (row `p % capacity` is what our view computes for block size = capacity) |
| `fused_save_compress_norm`, `rope_quant_insert`, `indexer_k_norm_rope_store` | `save_states` + `dsv41_compress_main` / `dsv41_store_rows` |
| q / kv norm, q RoPE, KV insert | `rmsnorm` + `dsv41_q_rope_kv_insert` |
| `SparseAttnIndexer` / `CandidateIndexer`, short-context shortcut | `Dsv41Attention._index` (one selector) |
| FlashMLA sparse prefill / decode planning | `build_workspace` / `build_compact` + FlashMLA sparse forward (our pinned build) |
| `DecoderReplayLayers` | off (`swa_bounded_replay=False`) |
| mHC (TileLang, overlap, fused all-reduce), Engram Triton gate, MoE, MXFP8 linears, `wo_a` / `wo_b` | `Dsv41DecoderLayer` pieces (`dsv41-mhc-v1`, `dsv41-engram-v1`, `Dsv4MoE` + BF16 shared expert, D12 linears) |
| BF16 logits, sampler | FP32 head and log-prob (`RlkSampler`, as DSv4) |

Order of work once `rlk41` builds: load vLLM's DSv4.1 model on the toy checkpoint and dump
the attention metadata per cache prefix (slot mappings, block tables, ring capacity,
block strides); write the cache adapters; then the model class, registered under
`DeepseekV41ForCausalLM` by the plugin entry point; then the gate (rollout vs `Dsv41Model`,
bitwise), as `scripts/check_dsv4_vllm_gate.py` for DSv4.

**Plugin as built (2026-11-27)**, `rl_engine/integrations/dsv41/` (entry point:
`RL_KERNEL_DSV41_ROLLOUT=1`):

- `RlkDeepseekV41ForCausalLM` builds vLLM's attention layers (the Hopper class) on the meta
  device and drops their parameters: vLLM gets the cache specs and metadata builders, and
  allocates no weights, Engram tables or experts. `load_weights` ignores vLLM's iterator and
  loads `Dsv41Model` from the checkpoint directory (Engram tables mapped, EP slicing).
- vLLM main's caches as probed: SWA `[N, 32, 584]`, compressed KV and indexer K owned by the
  KV source at `64 / ratio` entries per block, compressor ring `[N, 8, 1024]` FP32, every view
  a slice of one page per block (stride 69696 B on the toy model). The kernels take block
  sizes and strides (`attention.block_sizes`); the indexer decode logits use DeepGEMM's
  paged MQA only at 64-entry blocks (layer 20) and gather otherwise.
- The ratio-2 state: a per-step scratch state, the open group's rows moved to and from
  vLLM's ring (`engine_caches.StepCaches`); padded slots of dummy forwards (ring slot -1)
  are skipped.
- Engram windows from vLLM main's `lookback_token_ids` (its `DeepseekV41ModelState`).
- A forward without metadata (profiling, an idle DP rank) runs the tokens as one request on
  scratch caches, so its memory and EP collectives are a real forward's.
- vLLM main API differences from the DSv4 fork: no V1 model runner (V2 only); the V2
  sampler's `get_top_k_top_p` takes the vocabulary size; FlashInfer autotune is turned off
  (it walks vLLM's layer weights).
- Gate `scripts/check_dsv41_vllm_gate.py` (toy, LoRA rank 16, 1 x H200, 2026-11-27): PASS,
  2102 tokens over 28 continuous-batching steps, every layer and the final hidden
  byte-identical to `Dsv41Model`'s prefill, 54 / 54 sampled log-probs bit-equal.
- verl `8c047f4d` against vLLM main 0.34.1: its rollout and trainer modules import; of the 92
  vLLM names it imports, the 4 missing ones are guarded fallbacks or older-version paths.

verl integration (base 10.1) is unchanged in shape. **As built (2026-11-27):**

- The `rlkernel` engine (`rl_engine/integrations/dsv4/verl_engine.py`) picks the model family
  from the checkpoint's architecture: DSv4.1 loads through the DSv4.1 loader with the Engram
  tables as a read-only mmap of the shards (shared by every process on the node), and each
  packed micro-batch passes its n-gram windows. Everything else (adapters, optimizer, EP,
  recompute, log-probs) is the DSv4 engine's.
- Rollout worker `rl_engine/integrations/dsv41/vllm_worker.py`: adapter sync onto
  `Dsv41Model` (`rlk_set_lora`), sleep kept at level 1, and verl's `monkey_patch_model`
  reduced to its logits mask (its MoE weight-loader patch walks vLLM's own model).
- Launchers: `MODEL_FAMILY=dsv41` in `scripts/verl_e2e_lora/` (env `rlk41`, no prefix
  caching); stages `D41` (eager) and `D41G` (decode graphs) of `experiments.sh`.
- Toy (7 layers, 2 x H200, actor EP 2, rollout DP 2 / EP 2): mismatch 0 at 3 steps; the
  negative control (sync off) mismatches every response token from step 2. The release
  (40 layers, 8 x H200, actor EP 8 with recompute, rollout DP 8 / EP 8,
  `gpu_memory_utilization` 0.55, `RL_KERNEL_DSV4_PERSIST_W8=0`): mismatch 0 at 2 steps of
  8 x 4 prompts, response <= 256; about 52 GB of weights per GPU on each side, 130 GB in
  use during the rollout, actor peak 59 GB; 112 s per step (generation 84 s: the eager
  rollout decodes at about 0.33 s per step).

**Decode CUDA graphs (2026-11-27, `rl_engine/integrations/dsv41/decode_graphs.py`).** vLLM
stays eager (`enforce_eager`); the plugin captures its own `torch.cuda.CUDAGraph` of a
decode-only step per bucket of padded request counts (1, 2, 4, 8, 16, 24, ... up to
`max_num_seqs`), launcher `GRAPH=1` (`RL_KERNEL_DSV41_GRAPH=1`). Prefill and mixed steps stay
eager. What the graph needs, and how it gets it without changing a byte:

- Static inputs: token ids, `seq_lens`, the block tables (one per distinct cache, padded rows
  point at the null block 0), the ratio-2 compressor's ring blocks and the Engram rows. The
  Engram rows are looked up from the host tables before replay (`Dsv41Model.engram_rows`), so
  no host work runs inside the graph.
- `Dsv41Batch.decode_static` builds the decode metadata on the device; the ratio-2 indexer
  scores a fixed `max_model_len / 2` columns, masked past each request's end.
- The ratio-2 compressor state: each request gets a scratch block; the ring is copied in and
  written back with `torch.where`, and a row without a ring rewrites the first valid row's
  target with that row's own bytes (no write race).
- MoE: the static EP exchange (`ep_static_tokens` = the bucket) and `check_finite="defer"`
  (a device flag, no `.item()`).
- Collectives replay in lockstep: each step the EP ranks all-reduce (MAX) their request count
  and a missing-graph flag per bucket; any missing bucket makes every rank capture it, and an
  idle rank replays the bucket with padding only. A different adapter layout resets the
  graphs.
- Capture fixes in shared kernels, same bytes: the FP8 max-inverse constant cached per device
  (`bf16_linear.py`), and `torch.where` instead of a boolean-mask write in `candidates.py`.

Checks: the toy gate in graph mode (`check_dsv41_vllm_gate.py --graph`) PASS, 0 of 122
log-probs differ; toy GRPO (DP 2 / EP 2) mismatch 0 at 3 steps.

**100-step runs on the release (8 x H200, 40 layers, W41: 32 x 8, response <= 2048).**

| Run | Mismatch | step (s) | gen (s) | update_actor (s) |
|---|---|---|---|---|
| `D41` eager (stopped at step 17) | 0 at all 17 | 557 | 495 | 40 |
| `D41G` graphs, first 17 steps | 0 | 220 | 161 | 40 |
| `D41G` graphs, all 100 steps | 0 at all 100 | 175 | 133 | 28 |

Means per step. Responses averaged 1142 (eager) and 1207 (graphs) tokens over the first 17
steps and 810 over all 100 steps of `D41G`. Graphs cut `gen` 3.1x and the step 2.5x; 100
steps took 4.9 h. Graphs are captured lazily, once per bucket and rank (about 10 small
buckets recaptured once more in the first 9 steps), not per rollout.

**Four-way comparison against native verl (owner's plan, 8 x H200, 100 steps each,
2026-11-28 / 29).** Means per step; mismatch is `training/rollout_logprobs_mismatch_count`.

| Run | Model | Workload | Mismatch per step | step (s) | gen (s) | update_actor (s) |
|---|---|---|---|---|---|---|
| Native DSv4.1 (verl, NeMo Automodel) | DSv4.1, first 8 layers | W41 | 523k mean, never 0 | 110 | 50 | 47 |
| Ours DSv4.1 (`D41G`) | DSv4.1, 40 layers | W41 | 0 at all 100 | 175 | 133 | 28 |
| Native DSv4 (`BL2`, verl #7483) | DSv4, 43 layers | W7 | 616k mean (344k to 1.01M), never 0 | 228 | 132 | 57 |
| Ours DSv4 (`E3`, graphs) | DSv4, 43 layers | W7 | 0 at all 100 | 296 | 233 | 45 |

- Native DSv4.1 cannot hold 40 layers: Automodel dequantizes the experts to BF16 (about
  1087 GB); the 8-layer cut already peaks at 100 GB per GPU. The cut model cannot generate
  (every response hits 2048 tokens, reward -2), so that row is a mismatch reference only.
- BL2 against E3 (same workload, 32 x 16, responses <= 4096; validation greedy on 960 rows,
  AIME 2024 repeated 32 times):
  - Training: BL2's entropy drifts 0.46 to 2.22 (means of the first and last 10 steps) and
    its reward 0.40 to 0.28; E3's entropy stays 0.32 to 0.29, reward 0.52 to 0.58.
  - Validation: BL2 0.61 to 0.65 (minimum 0.56); E3 0.63 to 0.80. E3's scores are all
    multiples of 1/30, because the 32 copies of each problem decode to the same bytes;
    BL2's are not (0.6125), so its greedy decode depends on the batch.
  - Speed: the step is 1.3x BL2's. `gen` is 1.77x (0.37 against 0.22 ms per token, mean
    responses 1250 and 1214); the actor side is faster (`update_actor` 45 against 57 s,
    `old_log_prob` 14 against 26 s). Validation took 423 against 296 s. 100 steps: 9.4 h
    against 7.1 h with validation. The `gen` gap is the open performance work of the DSv4
    doc (10.3): the EP exchange, the unmerged adapters' small kernels, the decode-size
    expert GEMM.
- Curves: `docs/assets/validation/dsv41-verl-100steps-reward-logprob-diff.png` (reward and the
  mean rollout / actor log-prob gap per step, D41G against native verl); the DSv4 pair is in
  the DSv4 branch's `docs/assets/validation/`.
- Logs on cluster u4478697: `outputs/{bl2_L43_100,e3_L43_100}/` and the native DSv4.1 run
  under `jobs/dsv41_native/`. Earlier BL2 / E3 attempts of 2026-11-28 ran the 4-layer cut
  (`experiments.sh` set `LAYERS` after sourcing `env.sh`, fixed in `1130b16d`) and are void.

### 10.2 verl engine provider (2026-11-29)

The plug-in keys (`model.external_lib`, the vLLM `worker_cls` / `worker_extension_cls`,
`model.lora_rank=0` with the rank in `actor.rlkernel.lora_rank`) become one declared boundary,
after RL-Align/vime PR 44. verl side: RL-Align/verl branch `rlk/engine-provider` (from fork
main `31290b9a`), `verl/utils/engine_provider.py` and `docs/advance/engine_provider.md`.
RL-Kernel side: `rl_engine/integrations/dsv4/verl_provider.py` (DSv4 and DSv4.1, the family
from `config.json`), launcher `PROVIDER=strict|audit|auto`.

- verl keeps data, reward, advantage, loss, scheduling and the weight-sync transport. The
  provider supplies the engine backend, the rollout worker classes, the adapters
  (`AdapterSpec`; verl records `model.lora.owner=provider`, so the reference policy is the
  actor without adapters and the rollout sleeps at level 1 without vLLM's own LoRA) and a
  bitwise claim with provenance (`backend_id`, `contract_id`).
- Modes: `off` native verl; `auto` falls back when the provider cannot load; `audit` logs
  `engine_provider/*`; `strict` fails the step whose `training/rollout_logprobs_mismatch_count`
  is not 0, after its metrics are logged. `RL_KERNEL_DSV4_NON_BI=1` drops the claim.
- Without `PROVIDER` the launcher passes the old keys, and `RlkWorker.sleep` still keeps
  level 1, so unmodified verl keeps working.
- The fork lacked two DSv4.1 pieces that upstream verl `10fc61ff` has, now on the branch:
  vLLM's config for `deepseek_v41` (transformers does not know it) and the DSv4.1 text
  prompt builder (the tokenizer has no chat template).
- Toy, 2 x H200, 3 steps on the branch (job 507921): `strict` mismatch 0 at every step,
  `engine_provider/bitwise_violation` 0; the negative control (`VARIANT=control`, adapters
  not installed in the rollout) 8192 mismatched tokens at step 2 and `strict` stops the run
  with `EngineProviderContractError`; the old keys without a provider mismatch 0 too.
  CPU: 30 boundary tests in the fork, 6 provider tests here.

## 11. Memory and performance expectations

Estimates from dimensions. Nothing here is measured.

| Item | Estimate | Basis |
|---|---|---|
| Routed experts, MXFP4, per GPU at EP 8 | about 36 GB | 384 x 3 x 5120 x 2304 x 40 = 543.6B weights |
| Persisted W8 experts, per GPU at EP 8 | about 68 GB | 1 byte per weight; default off |
| Dense weights as BF16, per GPU (replicated at TP 1) | about 13 GiB, about 6.5 GiB over FP8 | About 7.0B dense MXFP8 weights: 40 layers x about 167M (with DSv4's `o_groups` / `o_lora_rank`) plus Engram `wkv`. vLLM quotes 12.4 GiB for BF16 |
| Engram tables, host | about 196 GB per node | 196B FP8 parameters, shared by the ranks (SGLang reports 189 GiB) |

- H200 (141 GB) looks feasible at EP 8 with W8 persistence off. H100 (80 GB) is
  doubtful and needs a measured budget before promising it.
- The rollout baseline can run DSpark and ours cannot (D9), so the decode-latency gap
  of base 10.3 will look wider on DSv4.1 than on DSv4.
- Layer 20's indexer scores every position at ratio 1, four times the entries of a
  DSv4 C4 layer per token. The four Reindex layers score at most 16,384.
- Base D7 (within 1.3x per operator) applies to each new kernel against its vLLM
  counterpart.

## 12. Work plan

All DSv4.1 work goes on a new branch, `test-dsv41-cuda`, created from `test-dsv4-cuda`
(#635). It follows `test-dsv4-cuda` by merging from it, and the DSv4 regression of base
2.3 must stay green there: the shared kernels gain parameters and flags, and the DSv4
profiles keep their bytes.

Ordered so each step has a passing gate before the next starts.

| # | Step | Size |
|---|---|---|
| 0 | Create `test-dsv41-cuda` from `test-dsv4-cuda`; add this page as `docs/architecture/dsv41-design.md` | S |
| 1 | Config, loader, toy checkpoint; re-run the probes at DSv4.1 shapes | S |
| 2 | Dense linear under D12, including grouped `wo_a` | S |
| 3 | mHC: five chunks, single-pass, new profile, backward | M |
| 4 | Attention: q-norm flag, compressor r1 / r2 forward and backward, indexer K | M |
| 5 | Attention: KV / index sharing, candidates, backward fan-in, recompute | L |
| 6 | Engram: hash, gate kernel, host tables for the actor | M |
| 7 | Model wiring, layerwise gate (full rows), reference check | M |
| 8 | vLLM plugin and its gate; verl engine | L |
| 9 | Layer-staged SWA (section 5, v2) with its gate and negative control | M |
| 10 | Prefix-cache staged replay (5.5, v2) | M |

Progress (2026-11-25, 1 x H100; `tests/ops/{mhc,compressor,engram,topk}`,
`tests/models/deepseek_v41`):

| Item | State |
|---|---|
| 0 | Branch and this page |
| 1 | `Dsv41Config` on the release `config.json` (`release_config.json`); `checkpoint_spec` equal to the release's tensors (headers of `314113f8`); `random_checkpoint` / `toy_config()`. Probes: DeepGEMM `bf16_gemm_nt` batch-invariant at every DSv4.1 dense shape (`scripts/probe_dsv41_deepgemm_bf16_bi.py`), MQA logits at 32 heads, `tf32_hc_prenorm_gemm` at K = 20480 (reports `docs/validation/dsv41-*`) |
| 2 | `mxfp8_dequant` (exact) and `Bf16Linear`; `wo_a` per group in BF16 (`Bf16OutputProjection`); BF16 shared expert |
| 3 | mHC: carried pre, five chunks, final collapse, dX backward (`dsv41-mhc-v1`, eps = `norm_eps`); DSv4 bytes and speed unchanged |
| 4 | q-norm off (`dsv41_q_rope_kv_insert`); compressor ratio 2 / ratio 1, indexer K, the pre-RoPE latent, backward at both ratios |
| 5 (forward) | KV / index sharing (`new_group_caches`, `shared`), candidates; backward fan-in and recompute not started |
| 6 | Engram gate (`dsv41-engram-v1`), hashing equal to DeepSeek's reference (token map of the release tokenizer, 99092 ids), table lookup |
| 7 (forward) | `Dsv41Model`, `load_model`; the toy model (every role, an Engram layer) is batch-invariant and gives the same bytes in prefill, chunked prefill and decode. Reference check `scripts/check_dsv41_model_ref.py` against DeepSeek's `inference/model.py` on a random toy checkpoint: on equal inputs mHC agrees to 1e-5, the router picks the same experts, every layer's attention (window, Full r2 / r1, Reuse, Reindex with candidates) agrees to 3.3e-2 relative (our FP8 KV against the reference's BF16 with `--bf16-reference`), the shared expert to 4e-3, the MoE to 2e-2; no layer stands out. Through the stack the random toy model amplifies these (0.15 to 0.47 relative over 7 layers in BF16 mode) |
| 5 / training | `Dsv41Model.forward_train` (byte-equal to `forward_batch`) and the attention backward (`attention_backward.py`): no q-norm, BF16 dgrads with the MXFP8 rounding straight through, compressor backward at ratios 1 / 2, and the group handle: a KV source's attention returns a handle that the group's other layers take, so autograd sums their compressed-entry gradients into the source's compressor backward. LoRA on every target including the BF16 shared expert (`attach_lora` from DSv4). Checks: with the loss on a reuse layer only, dL/dx of the KV source matches finite differences (correlation 0.99, magnitude 0.93 to 0.98; steps below 0.2 drown in the FP8 KV rounding); every adapter gets a finite nonzero gradient |
| 5 / recompute | `forward_train(recompute=True)`: per layer, autograd keeps the input streams and the carried pre and reruns the layer in the backward; a KV source's recompute function also returns the group handle, so the rerun backpropagates the group's summed entry gradient. Same forward bytes, gradients within the attention backward's atomics (cosine > 0.999); held activations 1116 to 136 MiB on the toy model at 400 tokens |
| Gate | `scripts/check_dsv41_layerwise_gate.py`: rollout (staggered arrivals, chunked prefill, decode beside prefill) against the actor's packed prefill and the training forward, every layer byte-identical, LoRA rank 16. Toy model PASS; the release, all 40 layers (2026-11-26, 4 x H200, EP 4, Engram tables mapped from the shards, 2108 tokens): PASS, 0 differing tokens at every layer, final hidden and log-probs identical; loads in 20 s |
| 8 (plugin) | vLLM rollout plugin on vLLM main `3f86db3` in `rlk41` (10.1): toy gate PASS (eager, 1 GPU, LoRA); decode CUDA graphs (2026-11-27), graph gate PASS |
| 8 (verl) | `rlkernel` engine on DSv4.1 + adapter sync (10.1): verl GRPO mismatch 0 on the toy (2 GPUs) and the release (8 x H200, 2 steps), 2026-11-27; `D41G` (graphs) mismatch 0 at all 100 steps, 175 s per step, 2026-11-28; four-way comparison with native verl done (10.1), 2026-11-29 |
| 8 (provider) | verl engine provider boundary (10.2) on RL-Align/verl `rlk/engine-provider`: toy `strict` mismatch 0, control stopped at step 2, 2026-11-29 |
| Not started | layer-staged SWA (9), prefix-cache replay |

Step 9 comes after a green gate on purpose: it changes which rows are computed and no
kernel's arithmetic, so a failure there is easy to localize.

## 13. To confirm

- [x] `config.json`: the release's (2.1); every value of 2.3 and of 4.5 confirmed.
- [ ] D9 (no DSpark), D10, D11, D12, D13, D14: owner sign-off. D8 and D15 are decided.
- [x] Which indexer K format vLLM's DSv4.1 Hopper path stores: MXFP4 or per-token FP8
      (`use_fp4_cache`); D15 keeps the FP8 one, which is DSv4's indexer entry.
- [x] Whether the pinned DeepGEMM is batch-invariant at the DSv4.1 shapes: yes for the BF16
      GEMM and the MQA logits (2026-11-25, 12 progress table).
- [x] Gathered-candidate logits: not needed; the indexer gathers request-local rows of
      the dense logits and masks them (4.4, `tests/ops/topk/test_dsv41_candidates.py`).
- [ ] The staging rule of 5.2, by the gate in section 9.
- [x] Where `hc_head` sits: DSv4.1 has none; the output is `norm(collapse(streams, pre))`
      with the last FFN's pre (vLLM `nvidia/model.py`, 4.3).
- [ ] H100 memory budget.
- [x] DeepSeek's DSv4.1 inference code: in the release repository (`inference/`).

## 14. References

- Base: `docs/architecture/dsv4-design.md` (RL-Kernel #635, `6d974b9`)
- vLLM main `3f86db3`: `vllm/models/deepseek_v41/{attention,compressor,sparse_mla,decoder_replay_layers,quant_config}.py`,
  `common/{engram,rope}.py`, `nvidia/{model,quantization}.py`, `nvidia/ops/candidate_indexer.py`
- vLLM #62365: DSv4.1 batch invariance (open, GB200 only)
- DeepSeek-V4.1-Flash technical report, arXiv 2609.19969
- Release: `huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash` at `314113f8` (`config.json`,
  `inference/`, `DeepSeek_V41_Tech_Report.pdf`)
- Miles DeepSeek-V4.1 Flash docs (Engram host tables, bounded replay behaviour)
- Inferact `zero-mismatch-rl`, DeepSeek-V4.1-Flash case (SM100)
