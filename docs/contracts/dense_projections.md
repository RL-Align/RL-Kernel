# Dense projection contract (Kimi-K3.1)

This contract covers [RFC #924][rfc] work item 09 (`deterministic_dense_projections`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`: every non-quantized
BF16 `nn.Linear` of the text decoder, its forward, input gradient and weight gradient, under the
existing strict deterministic GEMM profiles. No new GEMM kernel is written; one host-side
overhead in the existing kernel is fixed (bytes unchanged). It does not cover ROCm, TP/EP
sharding (WS2 items 31/32), the MXFP4 routed experts (items 10/22), the FP32 router GEMM
(item 20), the AttnRes projections (item 24), LoRA adapters (item 25) or the fused selected-token
logp over `lm_head` (item 26). Evidence is produced by
`benchmarks/benchmark_kimi_k31_dense_projections.py` into
`docs/assets/validation/kimi-k31-dense-projections/`.

References read for the native behaviour:

- Trainer: NVIDIA-NeMo/Automodel @ `6797b5e9579a`, `components/models/kimi_k3/model.py`
  (one `nn.Linear` per projection; `gate_up = cat(gate_proj(x), up_proj(x))`).
- Rollout: sgl-project/sglang @ `9e29fd260f8b`, `srt/models/kimi_k3.py` (fused
  `fused_qkvg_proj` / `fused_qkv_proj`, `gate_up_proj`, `fused_qkv_a_proj_with_mqa`).
- Shapes, dtypes and layer indices: `model.safetensors.index.json` and the shard headers of the
  pinned revision.

## Why a contract is needed

1. **Native cuBLAS is not batch-invariant on K3.1 shapes.** With `F.linear` (what both the NeMo
   trainer and the SGLang rollout run), computing a token alone (decode) or inside a 1024-row
   batch (prefill) changes the forward bytes on 17 of 18 projection shapes, on up to 100 % of
   rows, and the input gradient on 13 of 18 (`mlp.down_proj`: 78 % of elements).
2. **The rollout fuses projections the trainer runs separately.** SGLang runs one GEMM over
   `cat(q, k, v, g)`, `cat(gate, up)` and `cat(q_a, kv_a)`. With native cuBLAS the
   `mla.fused_qkv_a_proj_with_mqa` slice differs from the split `q_a_proj` / `kv_a_proj_with_mqa`
   GEMMs on every row (the other four fused forms happen to agree on this GPU).
3. **The existing tree profile silently changes kernel per shape.** `det_gemm` runs its SM90 TMA
   kernel only when `N % 64 == 0`, `K % 32 == 0` and `K / 32 <= 1024`; otherwise it falls back to
   a scalar kernel whose leaves are 16-28 wide instead of 32, so the bytes differ and it is orders
   of magnitude slower. The repository's strict backend refuses a build without the SM90 kernel
   ("refusing naive fallback"), but this per-shape fallback is silent. On K3.1 it hits 9 GEMMs:
   the forward of `kda.b_proj` (N = 96), `dsa.indexer.weights_proj` (N = 32) and `mlp.down_proj`
   (K = 33792), and the input gradient of `mlp.gate_proj` / `mlp.up_proj` (K = 33792), `lm_head`
   (K = 163840) and the three fused forms.
4. **Fusing can switch the route.** `kda.b_proj` alone takes the scalar route; inside a 64-aligned
   fused GEMM it takes the SM90 route, and its slice then differs on 100 % of rows. A rollout
   that fuses `b_proj` (SGLang's ROCm path does below a token threshold) cannot match a strict
   trainer that does not.

## Contract

| Symbol | Role |
| --- | --- |
| `rl_engine.contracts.operators.dense_projections.ProjectionFamily` | name, group, weight key, `[out, in]`, 0-based layer indices, `keys(prefix)`, `gemms()` |
| `FusedProjection` | a rollout-side fused GEMM and its trainer-side parts |
| `kimi_k31_dense_projection_contract(config)` | builds every family and fused form from the pinned `config.json`; fails closed on tied embeddings, non-BF16, missing dimensions, `moe_layer_freq != 1`, layer lists that do not partition the decoder |
| `det_gemm_tree_route(n, k, sm90_compiled=, sm_major=)` | which tree kernel runs (mirrors `gemm_dispatch`), independent of M |
| `scalar_leaf_widths(k)` | leaf widths of the scalar kernel's mid-split tree |
| `rl_engine.ops.gemm.k31_projection.k31_projection` | one family under `profile="tree"` or `"nosplitk"`; forward, dx, dW |
| `k31_fused_projection` | the rollout's fused GEMM, split back into its parts |
| `projection_provenance` | profile, per-GEMM route and scalar leaf widths |

Families (26, in 18 distinct shapes; counts and layers match the checkpoint index):

| group | families `[out, in]` x layers |
| --- | --- |
| KDA attention (69 layers) | `q/k/v/g_proj [12288, 7168]`, `f_a_proj [128, 7168]`, `f_b_proj [12288, 128]`, `b_proj [96, 7168]`, `o_proj [7168, 12288]` |
| MLA attention (24 DSA layers 3, 7, ..., 91, 92) | `q_a_proj [1536, 7168]`, `q_b_proj [18432, 1536]`, `kv_a_proj_with_mqa [576, 7168]`, `kv_b_proj [24576, 512]`, `g_proj [12288, 7168]`, `o_proj [7168, 12288]` |
| DSA indexer (24) | `wq_b [4096, 1536]`, `wk [128, 7168]`, `weights_proj [32, 7168]` |
| dense MLP (layer 0) | `gate/up_proj [33792, 7168]`, `down_proj [7168, 33792]` |
| shared experts (layers 1..92) | `gate/up_proj [6144, 7168]`, `down_proj [7168, 6144]` |
| latent MoE (layers 1..92) | `routed_expert_down_proj [3584, 7168]`, `routed_expert_up_proj [7168, 3584]` |
| `lm_head` | `[163840, 7168]` (plain logits GEMM) |

Rollout fused forms (SGLang, TP = 1): `kda.fused_qkvg_proj [49152, 7168]`,
`kda.fused_qkv_proj [36864, 7168]`, `mla.fused_qkv_a_proj_with_mqa [2112, 7168]`,
`mlp.gate_up_proj [67584, 7168]`, `shared.gate_up_proj [12288, 7168]`.

**Rules.** A strict profile must give, for every family: per-row forward and input-gradient bytes
independent of the row count; fused-slice bytes equal to the split GEMM; a deterministic weight
gradient (it reduces over the tokens, so it is a function of the token count and order by
definition). Trainer and rollout must use the same profile, and with the tree profile the same
route for every GEMM.

**Profiles.**

- `det-gemm-tree-bf16-v1` (`_C.det_gemm_*`): fixed mid-split K tree, FP32 within a 32-wide leaf,
  BF16 rounding at every leaf and every merge. SM90 TMA kernel or scalar kernel per
  `det_gemm_tree_route`. `k31_projection(profile="tree")` refuses the scalar route unless
  `allow_scalar=True`.
- `det-gemm-nosplitk-bf16` (cuBLASLt, no split-K, FP32 accumulation, one BF16 rounding, startup
  contract `CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`, SM90 only). This is the
  profile the item 27/28 chains (#983, #998) use for every projection. Its row-count invariance
  rests on cuBLASLt's kernel selection and must be measured on Hopper.

## Change to the existing kernel

`sm_major()` in `csrc/cuda/gemm/det_gemm_kernel.cu` ran on every GEMM and called
`cudaGetDeviceProperties`, about a millisecond of host time during which the GPU idles. It now
reads the single attribute with `cudaDeviceGetAttribute`. It only selects the kernel, so the
output bytes are unchanged (the existing `tests/ops/gemm/test_det_gemm.py` and this item's tests
pass before and after). At decode size the tree forward drops from 2.1 to 0.37 ms for
`[128, 7168]` and from 1.8 to 0.51 ms for `[12288, 7168]`. The remaining decode floor is the
kernel itself: one row is padded to a 128-row tile and, without split-K, each of the few CTAs
walks all K tiles serially.

## Evidence

Tests:

- `tests/contracts/operators/test_dense_projections_contract.py` (CPU): every family's shape,
  instance count and 0-based layers against the pinned checkpoint, fused forms, GEMM shapes per
  direction, excluded projections, fail-closed configs, route table, scalar leaf widths.
- `tests/ops/gemm/test_k31_dense_projections.py` (GPU, per profile): forward and dx rows
  byte-identical for 1 row, 7 rows and 65 rows vs the 129-row batch on all 18 shapes; every
  fused form sliced equals its split GEMMs; dW run-to-run; accuracy vs FP64; scalar fallback
  fails closed and is reported; a route change breaks the slice equality.

### Results on RTX PRO 5000 72GB Blackwell (sm_120, CUDA 12.8; SM90 det-GEMM built for sm_120a)

Tests: tree profile 45 passed; the nosplitk cases skip (SM90 only). In the existing
`tests/ops/gemm/test_det_gemm.py`, `test_forward_correctness` and `test_backward_correctness`
(tolerance checks against the `_k_tree_gemm` reference) fail on this sm_120a build both before
and after this change; every byte-equality test in that file passes.

Consistency (`docs/assets/validation/kimi-k31-dense-projections/summary.md`; 48 rows computed
one at a time vs the same rows in a 1024-row batch):

| | native cuBLAS | det-gemm-tree |
| --- | --- | --- |
| forward decode vs prefill | 17 of 18 shapes differ, up to 100 % of rows | 0 on all 18 |
| input gradient decode vs prefill | 13 of 18 shapes differ (`mlp.down_proj`: 78 % of elements) | 0 on all 18 |
| fused vs split | `mla.fused_qkv_a_proj_with_mqa` differs on 100 % of rows | 0 on all 5 |
| relative L2 vs FP64 | 1.7e-3 (2.3e-3 for N <= 576) | 3.0e-3 .. 6.2e-3 (5.3e-3 typical) |

Ablations (strict tree trainer, one factor changed in the rollout, `[12288, 7168]`): native
decode, native fused `qkvg`, tree route change (`b_proj` fused) and native prefill all differ on
100 % of rows.

![consistency](../assets/validation/kimi-k31-dense-projections/dense-projections-consistency.png)

Performance (forward, median of CUDA events with a cold L2; read bandwidth 1150 GB/s, copy
1108 GB/s, measured dense BF16 232 TFLOP/s), ms (TFLOP/s):

| shape (family) | tree route | M = 1: native / tree | M = 128: native / tree | M = 4096: native / tree |
| --- | --- | --- | --- | --- |
| `[12288, 7168]` (KDA q/k/v/g, MLA g) | sm90 | 0.169 / 0.531 | 0.257 / 0.530 | 3.33 (217) / 14.1 (51) |
| `[7168, 12288]` (o_proj) | sm90 | 0.169 / 0.831 | 0.279 / 0.831 | 3.50 (206) / 13.9 (52) |
| `[24576, 512]` (mla.kv_b_proj) | sm90 | 0.031 / 0.123 | 0.040 / 0.121 | 0.50 (205) / 1.94 (53) |
| `[33792, 7168]` (mlp.gate/up) | sm90 | 0.431 / 1.22 | 0.565 / 1.27 | 9.50 (209) / 38.8 (51) |
| `[163840, 7168]` (lm_head) | sm90 | 1.97 / 5.10 | 2.13 / 5.96 | 45.6 (211) / 188 (51) |
| `[128, 7168]` (kda.f_a, indexer.wk) | sm90 | 0.019 / 0.371 | 0.019 / 0.369 | 0.151 / 0.489 |
| `[96, 7168]` (kda.b_proj) | scalar | 0.013 / 0.324 | 0.019 / 0.358 | 0.151 / not timed |
| `[32, 7168]` (indexer.weights_proj) | scalar | 0.013 / 0.309 | 0.015 / 0.350 | 0.160 / not timed |
| `[7168, 33792]` (mlp.down_proj) | scalar | 0.438 / 5.73 | 0.500 / 27.9 | 10.3 (193) / not timed |

- Large M: the tree profile plateaus at about 51 TFLOP/s (22 % of the measured BF16 peak),
  native cuBLAS at 205-217 TFLOP/s, so strict costs about 4x on prefill and training GEMMs.
- Decode: the tree profile is 1.3-28x slower than native; narrow outputs are worst because a
  few CTAs walk all K tiles serially (no split-K by contract).
- The scalar route is unusable for prefill: `mlp.down_proj` takes 27.9 ms at 128 rows (native
  0.5 ms); at 4096 rows it was not timed.
- These numbers are after the `sm_major()` fix; before it, every tree call paid about 1.5 ms of
  host time (decode `[128, 7168]` 2.1 ms, scalar `[32, 7168]` 17.6 ms).

![perf](../assets/validation/kimi-k31-dense-projections/dense-projections-perf.png)

![roofline](../assets/validation/kimi-k31-dense-projections/dense-projections-roofline.png)

Figures and `summary.md` can be regenerated from the JSON without a GPU:
`python benchmarks/benchmark_kimi_k31_dense_projections.py --plot-only`.

## Open items

- Qualify `det-gemm-nosplitk-bf16` on Hopper: decode vs prefill and fused vs split on all 18
  shapes. It is the profile the chains already use.
- Extend the SM90 tree kernel to `N % 64 != 0` and `K / 32 > 1024` (a deeper tree stack), so no
  K3.1 GEMM takes the scalar route. This changes the bytes of every existing shape that takes
  the scalar route today (for example Qwen3's `lm_head` input gradient), so it needs maintainer
  agreement and is not part of this item.
- Whether SGLang fuses `b_proj` on CUDA (it does not at TP = 1 today) must be pinned by the
  rollout adapter (item 40), since fusing changes the tree route.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
