# Dense projection contract (Kimi-K3.1)

This contract covers [RFC #924][rfc] work item 09 (`deterministic_dense_projections`) for
`moonshotai/Kimi-K3.1-Pro` @ `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`: every non-quantized
BF16 `nn.Linear` of the text decoder, its forward, input gradient and weight gradient, under the
existing strict deterministic GEMM profiles. No new GEMM profile is introduced; the existing tree
kernel gets two byte-preserving speedups (a host-side overhead fix and tree-aligned split-K). It does not cover ROCm, TP/EP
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
   `mla.fused_qkv_a_proj_with_mqa` result differs from the split GEMMs on every row: its `q_a`
   slice agrees, its `kv_a` slice differs on 39 % of the elements (the other four fused forms
   agree on this GPU).
3. **The existing tree profile silently changes kernel per shape.** `det_gemm` runs its SM90 TMA
   kernel only when `N % 64 == 0`, `K % 32 == 0` and `K / 32 <= 1024`; otherwise it falls back to
   a scalar kernel whose leaves are 16-28 wide instead of 32, so the bytes differ and it is orders
   of magnitude slower. The repository's strict backend refuses a build without the SM90 kernel
   ("refusing naive fallback"), but this per-shape fallback is silent. On K3.1 it hits 9 GEMMs:
   the forward of `kda.b_proj` (N = 96), `dsa.indexer.weights_proj` (N = 32) and `mlp.down_proj`
   (K = 33792), and the input gradient of `mlp.gate_proj` / `mlp.up_proj` (K = 33792), `lm_head`
   (K = 163840) and the three fused forms.
4. **cuBLASLt no-split-K is not row-count invariant for `kda.b_proj`.** The profile the item
   27/28 chains use for every projection is invariant on H200 for 17 of 18 shapes, but for
   `[96, 7168]` it selects another kernel at M = 1: the decode row differs from every larger M
   on 1 % of the elements (max 2.4e-4), so each decode step's KDA beta gate (69 layers) differs
   from training. M = 2..2048 match; `[32, 7168]`, `[128, 7168]` and `b_proj`'s input gradient
   are invariant. The contract runs that forward with the weight zero-padded to 128 outputs
   (invariant for M = 1..4096) and slices the padding off.
5. **Fusing can switch the route.** `kda.b_proj` alone takes the scalar route; inside a 64-aligned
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
  `det_gemm_tree_route`. `k31_projection(profile="tree")` refuses the scalar route of forward
  or dx unless `allow_scalar=True`. The weight gradient reduces over the tokens, so its route
  depends on the token count (`det_gemm_dw_route`: small-K kernel below 32 tokens, SM90 for a
  multiple of 32 up to 32768 tokens, scalar otherwise, e.g. 129 tokens); it is reported by
  `projection_provenance(..., tokens=n)`, not refused. Padding the token dimension to a multiple
  of 32 would keep dW on SM90 but changes its bytes, so it is left as a follow-up.
- `det-gemm-nosplitk-bf16` (cuBLASLt, no split-K, FP32 accumulation, one BF16 rounding, startup
  contract `CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`, SM90 only). This is the
  profile the item 27/28 chains (#983, #998) use for every projection. Its row-count invariance
  rests on cuBLASLt's kernel selection, which is version dependent: `NOSPLITK_PAD_OUT` lists the
  shapes whose forward must be zero-padded to stay invariant (`[96, 7168] -> 128`, measured on
  H200 with CUDA 13.0 / torch cu130), and `projection_provenance` reports it. Fused-slice
  equality under this profile is likewise a measured property of that build (all five fused
  forms on H200), not a guarantee: cuBLASLt may choose a different kernel for the fused N. A
  different cuBLAS build must be re-qualified with
  `test_nosplitk_narrow_outputs_are_invariant_at_every_row_count`, the row-invariance tests and
  the fused-vs-split tests.

## Changes to the existing kernel (bytes unchanged)

Both changes are in `csrc/cuda/gemm/det_gemm_kernel.cu`. A snapshot of forward, dx and dW for all
18 shapes at 1, 7 and 129 rows (54 cases) taken with the unmodified kernel is byte-equal to the
modified kernel with split-K disabled and enabled; `test_tree_split_k_is_byte_identical` checks
split against serial on every shape at 1, 7, 129 and 1024 rows.

1. **Host overhead.** `sm_major()` ran on every GEMM and called `cudaGetDeviceProperties`,
   about 1.5 ms of host time during which the GPU idles. It now reads one attribute with
   `cudaDeviceGetAttribute`. It only selects the kernel.
2. **Tree-aligned split-K.** The K reduction is a mid-split tree over the 32-wide leaf tiles,
   so the subtree over tiles `[lo, lo + n)` is exactly the tree the kernel builds for `n` tiles
   starting at `lo`. When there are fewer output tiles than SMs (decode, narrow outputs), the top
   `levels` of the tree (up to 4, i.e. 16 subtrees) run on `blockIdx.z` into a BF16 workspace,
   and a merge kernel adds the subtree results pairwise in tree order with the same BF16 add.
   Shapes the SM90 kernel declines (`K / 32 > 1024`) are never split, so no workspace is
   allocated for a launch that falls back to the scalar kernel.
   The result is the serial tree bit for bit whatever `levels` is, so the choice may depend on
   M without breaking row-count invariance. `RL_KERNEL_DET_GEMM_MAX_TREE_SPLIT=0` disables it.
   The route table is unchanged (`K / 32 <= 1024` is still required for the SM90 path), so no
   existing shape changes bytes.

Decode (one row) effect on `[128, 7168]`: 2.1 ms -> 0.37 ms (host fix) -> 0.039 ms (split-K);
native cuBLAS takes 0.019 ms.

Not addressed: large-M throughput stays near 50 TFLOP/s. Raising the pipeline from 2 to 4 stages
(byte-identical) changed nothing; `ptxas -v` shows the per-thread tree stack
(`tree_stk[10][2][8][2]`) in a 1312-byte local-memory frame touched every 32 K, and the
unswizzled tiles make `ldmatrix` bank-conflict. Fixing that without changing bytes needs a
kernel rewrite (larger tiles, swizzled shared memory, a different home for the pending tree
nodes) and is left as follow-up work.

## Evidence

Tests:

- `tests/contracts/operators/test_dense_projections_contract.py` (CPU): every family's shape,
  instance count and 0-based layers against the pinned checkpoint, fused forms, GEMM shapes per
  direction, excluded projections, fail-closed configs, route table, scalar leaf widths.
- `tests/ops/gemm/test_k31_dense_projections.py` (GPU, per profile): forward and dx rows
  byte-identical for 1 row, 7 rows and 65 rows vs the 129-row batch on all 18 shapes; every
  fused form sliced equals its split GEMMs; dW run-to-run; accuracy vs FP64; scalar fallback
  fails closed and is reported; a route change breaks the slice equality.

### Results on NVIDIA H200 (sm_90, CUDA 13.0, torch cu130)

Built with `KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1`, run with
`CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`: 148 passed, 0 skipped (both profiles on
all 18 shapes and 5 fused forms, split-K byte identity on all 18 shapes at 1/7/129/1024 rows, the
nosplitk narrow-output sweep at M = 1..2048). Before the `b_proj` padding,
`test_rows_are_batch_invariant[kda.b_proj-nosplitk]` failed at the 1-row subset; a sweep showed
only M = 1 differs. The two `test_det_gemm.py` tolerance tests that fail on sm_120a pass here.
The GPU was shared with a running inference service, so no performance numbers were taken on it.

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

Ablations (`[12288, 7168]` unless named). Each A row changes one factor within one backend; the
backend difference is reported once as B0, so it does not dominate the other rows:

| row | factor | elements / rows / max ulp |
| --- | --- | --- |
| B0 | backend only: native cuBLAS vs tree, same 1024-row batch | 69.86 % / 100 % / 30861 |
| A1 | row count only: native decode (1 row/call) vs native prefill | 0.40 % / 100 % / 164 |
| A2a | fusion only: native fused `qkvg` slice vs native split `q_proj` | 0 |
| A2b | fusion only: native fused `qkv_a` slice vs split `q_a_proj` | 0 |
| A2c | fusion only: native fused `qkv_a` slice vs split `kv_a_proj_with_mqa` | 39.18 % / 100 % / 30405 |
| A3 | tree route only: `b_proj` alone (scalar) vs inside a 64-aligned GEMM (SM90) | 70.47 % / 100 % / 30848 |
| A4 | control: tree split-K on vs off at decode | 0 |

On H200 the benchmark adds A5 (plain cuBLASLt `b_proj`, decode vs prefill: the drift
`NOSPLITK_PAD_OUT` removes) and B1 (nosplitk vs tree backend baseline).

![consistency](../assets/validation/kimi-k31-dense-projections/dense-projections-consistency.png)

Performance (forward, median of CUDA events with a cold L2; read bandwidth 1150 GB/s, copy
1108 GB/s; BF16 roof 248 TFLOP/s, the higher of an 8192^3 calibration GEMM (230) and the best
measured cell), ms, after both kernel changes. Cells are the
median of 20 samples, except the scalar-route tree cells (3 samples): those are
order-of-magnitude figures and are not directly comparable to the others:

| shape (family) | tree route | M = 1: native / tree | M = 128: native / tree | M = 4096: native / tree (TFLOP/s) |
| --- | --- | --- | --- | --- |
| `[128, 7168]` (kda.f_a, indexer.wk) | sm90 + split | 0.018 / 0.038 | 0.015 / 0.035 | 0.072 / 0.281 (27) |
| `[576, 7168]` (mla.kv_a_proj_with_mqa) | sm90 + split | 0.018 / 0.063 | 0.020 / 0.061 | 0.221 / 0.670 (51) |
| `[1536, 7168]` (mla.q_a_proj) | sm90 + split | 0.029 / 0.102 | 0.033 / 0.102 | 0.408 / 1.74 (52) |
| `[12288, 7168]` (KDA q/k/v/g, MLA g) | sm90 | 0.169 / 0.542 | 0.268 / 0.541 | 3.30 / 14.6 (50) |
| `[7168, 12288]` (o_proj) | sm90 | 0.168 / 0.856 | 0.279 / 0.856 | 3.47 / 14.5 (50) |
| `[24576, 512]` (mla.kv_b_proj) | sm90 | 0.029 / 0.120 | 0.039 / 0.121 | 0.506 / 1.97 (52) |
| `[33792, 7168]` (mlp.gate/up) | sm90 | 0.430 / 1.24 | 0.559 / 1.21 | 9.42 / 40.2 (49) |
| `[163840, 7168]` (lm_head) | sm90 | 1.97 / 5.27 | 2.13 / 6.19 | 45.6 / 195 (49) |
| `[96, 7168]` (kda.b_proj) | scalar | 0.012 / 0.395 | 0.016 / 0.414 | 0.072 / not timed |
| `[32, 7168]` (indexer.weights_proj) | scalar | 0.012 / 0.387 | 0.012 / 0.414 | 0.088 / not timed |
| `[7168, 33792]` (mlp.down_proj) | scalar | 0.440 / 5.78 | 0.500 / 28.7 | 9.83 / not timed |

Native columns time `F.linear` on the input itself (an earlier revision of the benchmark cloned
the input inside the timed call, which inflated small and narrow shapes).

- Narrow outputs at decode are now within 2-3.5x of native (they were 20x); wide outputs remain
  3-5x slower at decode and about 4x slower at large M (the tree profile plateaus near 50
  TFLOP/s, native at 202-221).
- The scalar route is still unusable for prefill (`mlp.down_proj`: 28.7 ms at 128 rows, native
  0.5 ms).

![perf](../assets/validation/kimi-k31-dense-projections/dense-projections-perf.png)

![roofline](../assets/validation/kimi-k31-dense-projections/dense-projections-roofline.png)

Figures and `summary.md` can be regenerated from the JSON without a GPU:
`python benchmarks/benchmark_kimi_k31_dense_projections.py --plot-only`.

## Open items

- The item 27/28 chains call cuBLASLt directly for `b_proj`; they should route projections
  through `k31_projection(profile="nosplitk")` (or apply the same padding) to keep decode
  consistent.
- Performance of both profiles on an idle Hopper GPU.
- Extend the SM90 tree kernel to `N % 64 != 0` and `K / 32 > 1024` (a deeper tree stack), so no
  K3.1 GEMM takes the scalar route. This changes the bytes of every existing shape that takes
  the scalar route today (for example Qwen3's `lm_head` input gradient), so it needs maintainer
  agreement and is not part of this item.
- Whether SGLang fuses `b_proj` on CUDA (it does not at TP = 1 today) must be pinned by the
  rollout adapter (item 40), since fusing changes the tree route.

[rfc]: https://github.com/RL-Align/RL-Kernel/issues/924
