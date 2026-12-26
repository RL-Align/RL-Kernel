# Kimi-K3.1 DSA Sparse Attention Forward Contract (`dsa_sparse_attention_fwd`)

This contract specifies the absorbed DeepSeek Sparse Attention (DSA) forward core for
`moonshotai/Kimi-K3.1-Pro` (RFC #924 work item #17, pinned HF revision
`80aff651e9b2d2f5b9f70f92a0a7a77054418e16`).

## Scope and Pinned Model Geometry

Kimi-K3.1-Pro uses 24 Gated DSA layers (`[4, 8, 12, ..., 88, 92, 93]`, 1-indexed) with
uncompressed BF16 latent KV (`kv_cache_scheme=null`, `mla_use_nope=true`, `rope_scaling=null`,
`index_topk_freq=1`, `index_topk=2048`):

| Parameter | Pinned Value | Notes |
| --- | --- | --- |
| `num_attention_heads` | `96` (`96 / TP` local: `96, 48, 24, 12, 6`) | Zero-padded to `{64, 128}` on SM90; unified `128` on SM100 for full `TP=1..16` bit equality |
| `kv_lora_rank` (`d_v`) | `512` | Absorbed value width |
| `qk_nope_head_dim` | `128` | Absorbed into `c_kv` via `W_kc` |
| `qk_extra_head_dim` | `64` | Unrotated (`mla_use_nope=true`) |
| `d_qk` | `576` (`512 + 64`) | Absorbed Q/K width `[c_kv, k_extra]` |
| `h_kv` | `1` | Shared latent KV head across all query heads |
| `top_k` | `2048` | Aligned to multiple of `128` for SM90 FlashMLA |
| `softmax_scale` | `192 ** -0.5` (`(128 + 64) ** -0.5`) | Unabsorbed head-dim scale, **not** `576 ** -0.5` |
| `use_attn_sink` | `False` | Kimi-K3.1 DSA has no attention sink |
| `lse_base` | `"natural"` | FP32 natural-log LSE (`+inf` when `topk_length == 0`) |

The core takes already-absorbed queries `q = [q_nope @ W_kc, q_extra]` (`[T_q, H, 576]` BF16) and
latent KV `kv = [c_kv, k_extra]` (`[S_kv, 1, 576]` or paged blocks `[B, BS, (1,) 576]` BF16), and
returns `(out, lse)` where `out` is `[T_q, H, 512]` BF16 and `lse` is `[T_q, H]` FP32. Downstream
output projection (`W_vc`, sigmoid output gate, `o_proj`) and upstream absorption (`W_kc`) remain
in their own deterministic GEMM / gating operators.

## Public API and Profiles

- Contract & factory: `rl_engine.contracts.operators.dsa_sparse_attn`:
  - `DSASparseAttnContract`, `DSASparseAttnProvenance`, `DSASparseAttnAux`
  - `kimi_k31_dsa_sparse_attn_contract(text_config, tp_size=..., profile=...)`
- Semantic entry points: `rl_engine.ops.attention.dsa_sparse_fwd`:
  - `dsa_sparse_attention_fwd(q, kv, indices, *, contract, seq_starts=None, impl="flashmla_sm90", check_indices=True, return_aux=False, buffers=None)`
  - `dsa_sparse_attention_paged_fwd(q, kv_cache, block_table, token_req, local_indices, *, contract, seq_lens=None, gather_mode="auto", impl="flashmla_sm90", check_indices=True, return_aux=False, buffers=None)`
  - `dsa_canonicalize_indices(...)`, `dsa_gather_latent_kv(...)`, `DSADecodeBuffers`
- Independent mathematical references (TF32 & autocast explicitly disabled):
  `rl_engine.reference.attention.dsa_sparse_attn`:
  - `dsa_sparse_attn_gather_reference` (FP32 / FP64 explicit gather)
  - `dsa_sparse_attn_masked_reference` (FP32 / FP64 explicit dense mask)
  - `dsa_unabsorbed_mla_masked_reference` (FP64 / FP32 unabsorbed `W_kc` / `W_vc` check)
  - `dsa_sparse_attn_paged_reference` (paged zero-copy & explicit-gather reference)

| Profile / Backend ID | Target | Execution |
| --- | --- | --- |
| `kimi-k31-dsa-fwd-flashmla-sm90-v1` | NVIDIA Hopper SM90 (H100 / H200) | Native `_C` canonicalize/pad/gather + pinned `vllm-project/FlashMLA` (`1.0.0+a8f794d` or `1.0.0+b70aff3`), `H_pad in {64, 128}` |
| `kimi-k31-dsa-fwd-flashmla-sm100-v1` | NVIDIA Blackwell SM100 (B100 / B200) | Native `_C` canonicalize/pad/gather + pinned `vllm-project/FlashMLA` (`1.0.0+a8f794d` or `1.0.0+b70aff3`, built for `sm_100f`), unified `H_pad = 128` |
| `kimi-k31-dsa-fwd-reference-fp32-v1` | CPU / CUDA / ROCm | FP32 explicit-gather PyTorch reference (no TF32, no autocast) |
| `kimi-k31-dsa-fwd-reference-fp64-v1` | CPU / CUDA / ROCm | FP64 explicit-gather PyTorch reference (no TF32, no autocast) |

`kimi-k31-dsa-fwd-flashmla-sm90-v1`, `kimi-k31-dsa-fwd-flashmla-sm100-v1`, and
`kimi-k31-dsa-fwd-reference-fp32-v1` are registered under `semantic_op="dsa_sparse_attention_fwd"`
in `rl_engine.runtime.registry` with `OperatorFallbackPolicy.ERROR`.

### SM100 (Blackwell B100 / B200) Head-Bucket Unification

On Hopper SM90, FlashMLA compiles a single sparse forward kernel template for both `H_pad=64` and
`H_pad=128`, so `TP=1 (H=96 -> 128)` and `TP>=2 (H<=48 -> 64)` are bitwise identical. On Blackwell
SM100, FlashMLA dispatches `head64` (`1-CTA`, `B_TOPK=64`) and `head128` (`2-CTA cluster`,
`B_TOPK=128`) to distinct UMMA kernels whose online-softmax tile rescale boundaries differ by 1-2
BF16 ULPs. To guarantee exact `0`-bit-diff cross-TP invariance across all `TP in {1, 2, 4, 8, 16}`,
`kimi-k31-dsa-fwd-flashmla-sm100-v1` unifies all head counts onto `H_pad = 128` (`sm100::fwd::head128`).
SM90 and SM100 are separate versioned profiles: each is strictly self-invariant within its
architecture and numerically equivalent (`~1e-4` vs FP64) across architectures, but SM90 WGMMA and
SM100 UMMA are not cross-architecture bit-identical.

## Canonical Index Ordering and Zero-Copy Flat Paged KV

1. **Strictly ascending logical key order (`index_order="ascending"`)**:
   FlashMLA's SM90 sparse prefill warpgroup kernel (`phase1.cuh`) distributes 64-key tiles across
   two compute warpgroups and merges online softmax states in index-list order. Consequently,
   permuting selected indices changes floating-point rounding bits. Every query row's valid
   indices (`>= 0`) are therefore sorted strictly ascending by **logical key position**
   (`k_0 < k_1 < ... < k_{n-1}`) with `-1` padding aligned to a multiple of `128`, and exact
   `topk_length[t] = n` passed to FlashMLA.
2. **Post-sort physical translation (`gather_mode="auto"` default)**:
   When a BF16 paged KV cache `[num_blocks, block_size, (1,) 576]` has uniform block stride
   (`stride(0) == block_size * 576`, `stride(1) == 576`, `stride(-1) == 1`) and
   `num_blocks * block_size <= INT32_MAX`, `gather_mode="auto"` selects **`zero_copy`**:
   the cache is viewed with zero copy as `[num_blocks * block_size, 1, 576]` and
   `kimi_k31_dsa_canonicalize_indices` translates sorted logical key positions to flat physical
   slots `phys_block * block_size + offset` **after** the ascending logical sort. Because the
   reduction order stays strictly ascending logical order, physical block shuffling never changes
   the sequence of KV rows seen by FlashMLA.
3. **Deterministic explicit-gather fallback**:
   When the paged cache is strided, exceeds `INT32_MAX` slots, or the caller requests
   `gather_mode="explicit_gather"`, `kimi_k31_dsa_gather_kv` performs an exact bit-copy BF16
   gather into a contiguous `[T_q * K_pad, 1, 576]` workspace. Both modes are bitwise identical
   to each other and to packed prefill on SM90.
4. **CUDA-graph capture**:
   Supplying preallocated `DSADecodeBuffers` with `check_indices=False` (and contiguous `int32`
   `token_req`/`seq_starts`/`seq_lens`; `int64` `token_req` is rejected when `check_indices=False`
   to avoid silent truncation and graph allocations) executes with zero host synchronizations and
   zero intermediate allocations.
5. **Coordinate space of `aux.canonical_indices`**:
   - **Packed (`dsa_sparse_attention_fwd`)**: packed global KV row indices
     (`logical_key + seq_starts[row]` when `seq_starts` is given), strictly ascending per row.
   - **Paged `zero_copy`**: flat physical KV slots (`phys_block * block_size + offset` indexing
     `kv_cache.view(-1, 1, 576)`), ordered by strictly ascending *logical* key position.
   - **Paged `explicit_gather`**: request-local strictly ascending logical key positions (while
     `aux.compact_indices` holds contiguous row indices into `aux.workspace`).

## Guarantees and Fail-Closed Rules

- **Fail closed (no silent fallbacks)**:
  - Unsupported hardware (non-SM90 for `sm90-v1`, non-SM100 for `sm100-v1`, or SM120 consumer
    Blackwell), unpinned/missing `flash_mla`, or uncompiled `rl_engine._C` helpers raise
    `FlashMlaUnavailable` or `RuntimeError`.
  - Invalid dtypes, non-unit last-dim stride, `index < -1`, duplicate valid indices in a row,
    out-of-bounds indices/blocks/slots, negative `seq_starts`, `int64` `token_req` when
    `check_indices=False`, `gather_mode="zero_copy"` on a strided cache, or config drift from
    pinned Kimi-K3.1-Pro raise `ValueError`.
  - Forward-only / frozen-indexer policy: passing `q` or `kv` with `requires_grad=True` while
    autograd is enabled raises `RuntimeError` (training must go through the Item 18 autograd
    wrapper; `torch.no_grad()` calls remain allowed), and `indices.requires_grad` raises
    `ValueError`.
- **Empty query rows (`n_valid == 0`)**:
  Produce `out = 0` (BF16), `lse = +inf` (FP32), and `max_logits = -inf` (FP32).
- **Invariance targets on SM90 and SM100** (verified by `tests/ops/attention/test_dsa_sparse_fwd_k31.py`):
  - Run-to-run, batch-size, packing, query-order, and index-permutation invariance (0 bit diffs).
  - Full prefill == chunked prefill == token-by-token decode == batched decode (0 bit diffs).
  - Packed == flat paged zero-copy (shuffled `block_table`, `block_size in {16, 32, 64, 128}`) ==
    explicit gather (0 bit diffs).
  - TP head-sharding invariance: `H=96` sliced matches direct `H=48/24/12` with 0 bit diffs
    (using `{64, 128}` on SM90 and unified `128` on SM100).
  - Single-GPU CP zigzag & contiguous query-sharding invariance (0 bit diffs).
  - Unselected KV NaN isolation (0 bit diffs).

## Explicit Non-Claims (Deferred Follow-Ups)

- **ROCm MI355X (`gfx950`)** sparse attention forward is out of scope for this CUDA PR and
  tracked in a follow-up Phase 5 PR.
- **Consumer Blackwell (`SM120`)** and `sgl-flash-mla` (`use_legacy=True`) qualification are
  deferred (work item #40); datacenter **Blackwell SM100 (B100 / B200)** is qualified under
  `kimi-k31-dsa-fwd-flashmla-sm100-v1`.
- **Backward (`dsa_sparse_attention_bwd`)** and autograd `torch.autograd.Function` wiring are
  owned by work item #18 (this forward exports natural-log FP32 `lse` and `canonical_indices`
  directly in the format Item 18 consumes).
- **Distributed multi-rank CP communication** (`all-gather KV` / `reduce-scatter dKV`) is owned
  by work items #29/#30.

## SM90 / SM100 Build, Probe, Test, and Benchmark Commands

Run on an NVIDIA Hopper (H100 / H200 SM90) or Blackwell (B100 / B200 SM100) machine:

```bash
# 1. Build RL-Kernel CUDA extension (includes csrc/cuda/attention/kimi_k31_dsa_fwd.cu)
pip install -e . --no-build-isolation

# 2. Verify pinned FlashMLA (1.0.0+a8f794d or 1.0.0+b70aff3) + BI probe
python scripts/probe_kimi_k31_flashmla_bi.py --output docs/assets/validation/kimi-k31-dsa-sparse-fwd/flashmla_bi_probe.json

# 3. Run CPU contract tests + SM90/SM100 GPU invariance & accuracy test suite
pytest tests/contracts/operators/test_dsa_sparse_attn_contract.py tests/ops/attention/test_dsa_sparse_fwd_k31.py -v

# 4. Run ablation, CUDA-graph latency, and roofline benchmark
python benchmarks/benchmark_kimi_k31_dsa_sparse_fwd.py --out-dir docs/assets/validation/kimi-k31-dsa-sparse-fwd
```
