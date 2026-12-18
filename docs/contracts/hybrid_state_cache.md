# Kimi-K3.1-Pro Hybrid State Cache Contract (`hybrid_state_cache`)

- **RFC / Issue:** [#924](https://github.com/RL-Align/RL-Kernel/issues/924) — Work Item `19` (`WS1 P1`)
- **Numeric Profile:** `k31-hybrid-cache-v1`
- **Target Architecture:** `moonshotai/Kimi-K3.1-Pro` (93 interleaved layers: 69 KDA + 24 Gated DSA)

## 1. Hybrid Cache Layout

Kimi-K3.1-Pro interleaves two fundamentally different state geometries across its 93 decoder layers:

| Layer Family | Count | Storage Layout | Dtype | Scaling vs Context `L` |
| --- | --- | --- | --- | --- |
| **KDA Recurrent State** | 69 | `[max_kda_slots, H, Dk, Dv]` | FP32 | `O(1)` per sequence |
| **KDA Short-Conv State** | 69 | `[max_kda_slots, H, W, Dk]` | FP32 | `O(1)` per sequence |
| **Gated DSA Latent KV** | 24 | `[max_dsa_pages, block_size, D_kv=576]` | BF16 | `O(L)` paged |
| **Gated DSA FP8 Index Keys** | 24 | `[max_dsa_pages, block_size, 32, 128]` | uint8 (FP8 payload) | `O(L)` paged |
| **Gated DSA Index Scales** | 24 | `[max_dsa_pages, block_size, 32]` | FP32 | `O(L)` paged |

## 2. Bit-Exact CUDA Kernels (`csrc/cuda/attention/k31_hybrid_cache.cu`)

Four zero-rounding 128-bit vectorized CUDA kernels manage cache placement:

- `k31_kda_state_scatter` / `k31_kda_state_gather`: Slot-major KDA recurrent and short-conv state movement; negative slots (`slot < 0`) are skipped on scatter and zero-filled on gather (cold-start / cache-miss).
- `k31_dsa_cache_scatter` / `k31_dsa_cache_gather`: Paged latent KV + FP8 index key + scale movement addressed by logical token slot `slot = page_id * block_size + offset`.

## 3. Invariance Contracts Verified

1. **Prefill-to-Decode Handoff:** Single-shot full prefill `[0..L)` produces bitwise-identical KDA states, DSA paged entries, top-k key selections, and attention outputs as `prefill[0..P)` followed by token-by-token decode `[P..L)`.
2. **Chunked Prefill Invariance:** Uniform (`[16, 16, 16, 16]`) and irregular (`[7, 19, 13, 25]`, `[1, 31, 2, 30]`) chunked prefill schedules match single-shot prefill with 0 bit diffs.
3. **Prefix Cache-Hit vs Cache-Miss Invariance:** Cold-start execution of `prefix + suffix` matches prefix snapshot fork (`fork_prefix_snapshot`) followed by chunked/decode continuation of `suffix` with 0 bit diffs, even when physical KDA slots and DSA page tables are scrambled.
4. **Fail-Closed Safety Guards:** Accessing a KDA state pool on a DSA layer (or vice versa), passing stale non-K3.1 layer kinds, or exceeding pool capacity raises `HybridCacheContractError`.
