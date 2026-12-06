# Kimi-K3.1-Pro Deterministic DSA Sparse Attention Backward (RFC #924 Item 18)

## Numerical & Determinism Contract

Existing SM90 cuDNN-frontend sparse attention backward (`rl_engine/kernels/ops/cuda/attention/dsa_backward.py`) uses non-deterministic FP32 atomics for `dKV` (`DETERMINISTIC = False`). This contract defines a **zero-atomic, bit-exact deterministic** Gated DSA sparse attention forward-recompute and backward implementation (`csrc/cuda/attention/k31_dsa_sparse_bwd.cu`, `rl_engine/ops/attention/k31_dsa_sparse_bwd.py`):

1. **Pinned Arithmetic & Cast Order** (compiled without `-use_fast_math`):
   - Inputs `q [T, H, D_qk]`, `k [S_kv, H_kv, D_qk]`, `v [S_kv, H_kv, D_v]`, `dy [T, H, D_v]`, and optional MLA output `gate [T, H, D_v]` are BF16; `topk_indices [T, K]` is `int32` (`-1` = invalid/masked).
   - Supports K3.1 expanded MLA (`D_qk=192, D_v=128`), absorbed MLA (`H_kv=1, D_qk=576, D_v=512`), GQA, and arbitrary head dimensions `D <= 576`, with single sequences `S_kv > 2048` and `K <= 2048` (packed CSR supports `T <= 1,048,576`, `K <= 4096`).
   - All dot products use stride-32 lane accumulation (`__fmul_rn`, `__fadd_rn`) followed by a 5-step balanced binary-tree warp sum (`__shfl_xor_sync` offsets `16, 8, 4, 2, 1`).
   - Forward recompute caches scores in shared memory when `K <= 2048` (single K pass) and reduces `sum_exp` and `o` in exact canonical ascending slot order `s = 0..K-1`.

2. **Zero-Atomic `dK` / `dV` Backward via Canonical Inverted CSR**:
   - **Stage A**: Packs valid `(key_id, query_id, slot)` edges into 64-bit integers `(key_id << 32) | (query_id << 12) | slot`, computes exact `key_offsets` via `cub::DeviceScan::ExclusiveSum`, and sorts edges into canonical ascending `(key_id, query_id, slot)` order via `cub::DeviceRadixSort::SortKeys`.
   - **Stage B**: Computes `dQ`, `d_gate`, pre-gate `dO`, `P`, and `dS` in canonical ascending slot order `s = 0..K-1` (zero atomics, caching `K` in registers so `K` is read once per slot).
   - **Stage C**: Assigns one warp per `(key_id, h_kv)` and reduces `dK` and `dV` in strictly ascending `(query_id, slot, head)` order, casting once to BF16 (`__float2bfloat16_rn`). **Zero FP32 atomics anywhere in backward.**

3. **Explicit Frozen-Indexer Gradient Policy**:
   - Under Kimi-K3.1 Phase A (`indexer_grad_policy="frozen"`), `topk_indices` is treated as a frozen discrete routing decision (`grad_topk_indices = None`).
   - Passing differentiable `index_scores` (`requires_grad=True`) or an unsupported policy fails closed with `FrozenIndexerPolicyError`.
   - Activation-checkpointed `recompute_in_backward=True` produces **0-bit diff** relative to saving `(pre_gate_o, lse)` from forward.
