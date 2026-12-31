# GLM-5.4 `projection_gemm` design (RFC #1388 work item 13)

| Item | Value |
| --- | --- |
| Work item | RFC #1388 row 13 `projection_gemm` (WS1 P1, Reuse / qualify, deps: 04) |
| Platform / hardware | CUDA first (target 1× NVIDIA H20 96GB, SM90), ROCm next |
| Owner | CUDA @Xingkai98 (issue marked In progress) |
| Base | `origin/main` @ `8d2aaa3d` (2026-12-24) |
| Scope of this round | **Design only + zero-context review closure**; no implementation code changes, no commit, no push, no PR, no GitHub comments |
| Related work items | 04 `capacity_and_fixture` (prerequisite); 12 embedding/norm/residual, 14 MLA/RoPE, 23 dense/shared MLP, 27 shared LoRA gradients, 28 vocab selected logp (downstream/boundary) |

> GLM-5.4 dimensions in this document come from RFC #1388 §2 and the upstream
> Miles snapshot `96842d30a508c2afd5846a1f8bc94f969e3c0eac`'s
> `scripts/models/glm5.4-754B.py` (`glm5.4-754B_15layer.py` is only a slice
> configuration); projection-module semantics follow the same snapshot's
> `miles_plugins/models/glm5/glm5.py` and `docs/models/glm/glm5-4.md`. Once the
> 04 fixture / architecture fingerprint lands, the implementation must reconcile
> against that fixture (see §3.3, §5 R5).

---

## 1. Background

### 1.1 Position of GLM-5.4 in the RFC

GLM-5.4 is a 754B-parameter model: the text decoder has 78 physical layers and 106
execution slots (26 prelude + 28 core layers executed twice + 24 coda), hidden 6,144,
64 attention heads, vocab 154,880; MLA uses low-rank projections (Q rank 2,048, KV rank
512), QK dimensions 192+64, V head dim 256; FFN has 3 dense layers followed by 75
layers of 256-expert top-8 MoE plus 1 shared expert; the LoRA recipe is rank 16, alpha
32, with attention adapter targets `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`,
`o_proj`, while `kv_b_proj`, indexer, router, and loop gate stay frozen (RFC #1388 §2,
Miles `glm5-4.md` §4). The RFC's WS1 goal is end-to-end reproduction of SGLang
response-token logprobs under a fixed layout and BF16 execution, requiring deterministic
operators to be bitwise reproducible; WS2 covers batch / packing / parallel layout
changes.

### 1.2 Why row 13 matters

- Most Transformer computation is matrix multiplication; GLM-5.4's MLA low-rank
  structure splits attention projections into four GEMMs Q-A/Q-B and KV-A/KV-B, plus
  output projection and LM projection. Every token passes through these projections in
  every layer (core layers twice), and the LM head performs one large projection with
  `vocab=154,880`.
- Existing `det_gemm` (WS1 #146) declares batch/chunk/padding bitwise invariance, but
  existing verification centers on Qwen3-8B's `hidden=4096` / `vocab=151,936` /
  projection dimensions such as `4096×12288`; GLM's hidden 6,144, MLA low-rank widths
  2,048/512/576/28,672, output K=16,384 and vocab 154,880 are not yet qualified.
- Row 13 is the projection foundation for downstream WS1 rows 14 (MLA/RoPE), 23
  (dense/shared MLP), 27 (shared adapter gradients), and 28 (vocab selected logp); if
  projection GEMMs have defects at GLM dimensions in row invariance, tiling / split
  behavior, or input gradients, subsequent operator and full-chain conclusions cannot
  be trusted.
- Row 13's nature is **Reuse / qualify**: prioritize reusing `det_gemm`, `lm_head`, and
  existing batch-invariance / precision comparison code, adding tests and H20 evidence
  at GLM dimensions; no kernel changes are expected. Only if qualification uncovers a
  real defect should a minimal fix be made and recorded separately.

---

## 2. Task & Acceptance

### 2.1 Issue row 13 text and interpretation

> **13 `projection_gemm`** — Qualify Q-A/B, KV-A/B, output and LM projections at
> GLM dimensions. Vary batch rows, tiling and split policy. Compare intermediate
> outputs and input gradients.
> Track: WS1 P1 / CUDA first, ROCm next · Reuse / qualify · Depends on 04.

This design defines "intermediate outputs" as the output tensors of the six projection
operators (`q_a`, `q_b`, `kv_a`, `kv_b`, `o_proj`, LM logits), excluding subsequent
RMSNorm / RoPE / attention / vocab-parallel logprob; "input gradients" means the
gradient `dX` of each projection with respect to its input `x`. `dW` (base weight
gradient) is not a required gate for this row: the GLM recipe freezes base weights, and
adapter `dA/dB` belongs to row 27; this row's precision gold and gate judge only
outputs and `dX`, and `dW` is retained only as an existing `det_gemm` regression in
unit tests (§4.5).

### 2.2 GLM-5.4 projection dimension table (Pinned)

Let `H = 6144`, `A = 64` (heads), `Rq = 2048`, `Rkv = 512`,
`Dn = 192` (QK nope), `Dr = 64` (QK rope), `Dv = 256` (V head dim),
`V = 154,880` (real vocab; below `V` means vocab only, and V head dim is `Dv`),
`Vpad = 155,648` (padded vocab, source in §5 R5).
All weights use the HF / Megatron native `[N, K]` layout with no bias
(Miles `--disable-bias-linear`; HF `attention_bias=False`).

| # | Projection | Megatron / HF name | Weight `[N, K]` | Input `[M, K]` | Output `[M, N]` | `dX` `[M, K]` | Recipe state | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | Q-A | `linear_q_down_proj` / `q_a_proj` | `[2048, 6144]` | `[M, 6144]` | `[M, 2048]` | `[M, 6144]` | LoRA target | Output enters `q_a_layernorm`; this row compares only projection output |
| P2 | Q-B | `linear_q_up_proj` / `q_b_proj` | `[16384, 2048]` | `[M, 2048]` | `[M, 16384]` | `[M, 2048]` | LoRA target | `16384 = 64 × (192 + 64)`; Megatron fuses Q-A RMSNorm into this layer, so the projection boundary input is normalized `[M,2048]` |
| P3 | KV-A | `linear_kv_down_proj` / `kv_a_proj_with_mqa` | `[576, 6144]` | `[M, 6144]` | `[M, 576]` | `[M, 6144]` | LoRA target | `576 = 512 + 64` (kv latent + k_pe); output splits 512/64 afterwards |
| P4 | KV-B | `linear_kv_up_proj` / `kv_b_proj` | `[28672, 512]` | `[M, 512]` | `[M, 28672]` | `[M, 512]` | **frozen** (no LoRA) | `28672 = 64 × (192 + 256)`; input is `kv_a_layernorm`-normalized latent `[M,512]` |
| P5 | O | `linear_proj` / `o_proj` | `[6144, 16384]` | `[M, 16384]` | `[M, 6144]` | `[M, 16384]` | LoRA target | `16384 = 64 × 256` (concatenated V dimensions) |
| P6 | LM | `lm_head` / `output_layer` (strict `_DeterministicTPOutputProjection`) | `[154880, 6144]` | `[M, 6144]` | `[M, 154880]` | `[M, 6144]` | **frozen** (untied) | Padded variant `[155648, 6144]`, real vocab columns `[0,154880)`, padding columns must be isolated |

Additional facts:

- `q_lora_rank=2048`, `kv_lora_rank=512`, `qk_head_dim=192`,
  `v_head_dim=256`, `qk_pos_emb_head_dim=64`, `heads=64`, `hidden=6144`,
  `vocab=154880` all come from Miles `glm5.4-754B.py`
  (`96842d30a508c2afd5846a1f8bc94f969e3c0eac` snapshot).
- P2's `16384` and P5's `16384` have different origins: the former is `64×(192+64)`
  (Q nope+rope head dims), the latter `64×256` (V head dim); the numbers coincide but
  the semantics differ, so tests must use their respective weight shapes.
- P4's `K=512` is short and `N=28672` is wide; its input-gradient `dX` reduction
  dimension is `N=28672`, different from forward's `K=512`, so the two use different
  GEMM shapes and both must be covered (§3.2, §4.3).
- The LM projection does not reuse embedding weights
  (`--untie-embeddings-and-output-weights`) and has no bias; the difference of 768 rows
  between padded vocab 155,648 and real 154,880 is outside accuracy comparison and is
  masked by row 28's vocab-parallel/target logic.
- GLM attention LoRA targets are P1/P2/P3/P5 with rank 16, alpha 32 (scale=2); P4 and
  P6 are frozen. LoRA composition arithmetic and `dA/dB` gradients belong to row 27;
  row 13 qualifies only base projection GEMMs (and the `lm_head` operation) and does
  not claim adapter numerical equality (§5 R6).

### 2.3 Acceptance points (A1–A9)

| ID | Acceptance item | Contract / pass criteria |
| --- | --- | --- |
| **A1** | GLM dimensions and contract | All six projections' `[N,K]`, input/output/`dX` shapes, no bias, BF16 input / FP32 accumulation (`det_gemm` actually uses FP32 leaves + BF16 tree-node rounding, see §2.4/R3) / BF16 output (`TritonLMHeadOp.forward_fp32`/prepared outputs FP32), real/padded vocab agree with §2.2; Python constant table agrees with tests/dim fixture; no second conflicting GLM architecture definition is added (reconcile with item 03/04 first). |
| **A2** | Forward output accuracy | For each actually executed path (§2.4 path table / §3.2), use the tolerance key matching output dtype; private tolerances forbidden: (a) BF16 output paths (`C-SM90-TREE`, `T-TREE`, `C-LMHEAD-BLOCK`, `C-CUBLASLT`) pass against their own gold under `forward_accuracy/reduction/bfloat16` (`atol=5e-2, rtol=2e-2`); (b) FP32 output path `T-LMHEAD-FP32` (`TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared`, with BF16 hidden/weight input) passes against `NativeLMHeadOp.forward_fp32` under `forward_accuracy/reduction/float32` (`atol=1e-4, rtol=1e-4`); also record `max_abs/mean_abs/max_rel` diagnostics vs the FP32 reference. |
| **A3** | Input gradient accuracy | For each projection's `dX` (paths `C-SM90-TREE`, `C-NAIVE-TREE`, `T-TREE`, `T-LMHEAD-BWD-FP32`; optional T7 `C-CUBLASLT` likewise; candidate outputs are all BF16), use random BF16 upstream gradients (not all ones) and pass against that path's arithmetic gold (§2.4) under `gradient_accuracy/reduction/bfloat16` tolerance (`atol=1e-1, rtol=2e-2`); likewise record FP32 diagnostics. `dW` is only an existing `det_gemm` regression, not a required gate for this row. |
| **A4** | Batch-row invariance | Every row of output and `dX` is **raw-bit identical** under `M` changes (alone vs batch, chunk, reorder, padding, restrided views); compare with existing `rl_engine.validation.common.batch_invariance.bits_equal` (distinguishing `+0/-0` and NaN payloads, supporting float32/bf16), not `torch.allclose`; cover §4.4's `M_DECODE_ROWS` / `M_PREFILL_ROWS` (and the LM FP32/block paths' small-M subset). |
| **A5** | Tiling and split policy | For same-path tiling/leaf-config/fused-schedule changes, output and `dX` are raw-bit identical; **tree paths** (`C-SM90-TREE`, `C-NAIVE-TREE`, `T-TREE`) tree-aligned K/N split positives (TP2; TP4/TP8 when topology permits) are raw-bit equal to the full GEMM (every partial must record and assert its actual backend/path); **non-tree paths** (`C-LMHEAD-BLOCK`, `T-LMHEAD-FP32`, `T-LMHEAD-BWD-FP32`, `C-CUBLASLT`) K/reduction split positives are not applicable and have explicit rationale, covered instead by row/output-column/repeat-run raw-bit invariance; non-tree-aligned/left-fold splits must compare unequal (negative control); unknown backend/split-K configurations must fail closed with no silent fallback. |
| **A6** | LM projection specifics | Cover both training-side `det_gemm_linear` LM projection (`C-SM90-TREE`/`C-NAIVE-TREE`/`T-TREE` forward and `dX`) and `lm_head` operator paths: `SM90LMHeadOp` (`C-LMHEAD-BLOCK` forward, `C-NAIVE-TREE` backward dX), `TritonLMHeadOp` (`T-TREE` BF16 forward, `T-LMHEAD-FP32` forward_fp32/prepared, `T-LMHEAD-BWD-FP32` backward dX, see §2.4/§3.2); real vocab 154,880 and padded 155,648 weight sets; real-column output and `dX` pass accuracy against gold for their own reduction dimensions; **forward** real-column output is raw-bit identical between real and padded weights and unaffected by padding-row values; **`dX`** is judged separately under real and padded weights against K=V / K=Vpad gold (padded dY padding columns are zero or masked by row 28), without claiming real/padded `dX` bitwise equality (padding rows change reduction length and tree grouping); padding columns do not participate in accuracy gates; no vocab-parallel logprob claim (row 28). |
| **A7** | Negative controls and fail-closed | Cover: wrong dtype/shape/device rejection (including `TritonLMHeadOp`'s `forward`/`forward_fp32`/`forward_fp32_prepared` requiring BF16 input and producing BF16/FP32 output respectively), CUDA `det_gemm` and `SM90LMHeadOp` empty `M=0` not launching kernels and returning correct empty shapes (Triton empty shape is recorded as measured, without new promises), non-contiguous input handled per existing contracts, `det_gemm_linear(out=...)` rejected on SM90 (only cublaslt supports it), missing compiled extension/SM90 symbol rejection, `SM90LMHeadOp` non-Hopper rejection, unknown `RL_KERNEL_DET_GEMM_BACKEND` rejection, `cublaslt_nosplitk` missing startup env contract rejection, raw-bit comparator and tolerance comparator single-bit perturbation negative controls. |
| **A8** | H20 verification plan and evidence | Target 1× H20 96GB/SM90; execute §4.6 commands and record complete device/driver/CUDA/PyTorch/Triton/Python/extension build flags/environment variables/git SHA; output structured JSON evidence; items that cannot run (e.g. ROCm, missing hardware/compilation) must be explicitly listed as pending and never treated as passed. |
| **A9** | PR and docs | Base `main`, one row per PR; link issue per issue #1388 §7 rules, describe work item 13 / target hardware / scope, and attach test commands, results, environment, and evidence in the PR body; update docs (design/one-pager/validation results); contributor DCO sign-off; do not modify Qwen3's existing WS1 manifest or default dimensions. |

### 2.4 WS1 precision contract, arithmetic gold and input distribution

**WS1 dtype and tolerances (read only from contract, no private thresholds):**

- Execution dtype: BF16; reference/accumulation: FP32; reference path disables TF32
  and autocast; FP8 out of scope; FP16 optional and unused in this row.
- `forward_accuracy` / `reduction` / `bfloat16`: `atol=5e-2, rtol=2e-2`.
- `gradient_accuracy` / `reduction` / `bfloat16`: `atol=1e-1, rtol=2e-2`.
- `forward_accuracy` / `reduction` / `float32`: `atol=1e-4, rtol=1e-4` (used only for
  `T-LMHEAD-FP32`'s FP32 output vs FP32 gold; inputs are still the same BF16
  hidden/weight).
- `forward_invariance` and `gradient_invariance`: `mode=bitwise, atol=0, rtol=0`.
- All thresholds are obtained through `rl_engine.contracts.numerical.resolve_tolerance`;
  reports record `judgment`, `comparison_lhs_role`, `comparison_rhs_role`, and actual
  resolution values (tree gold explicitly labeled with its arithmetic reference role).

**Path IDs, arithmetic topology and precision gold (key baseline facts, see §3.2):**

Existing `det_gemm` is not single-rounding FP32 accumulation: it uses tree reduction
along K, accumulating leaves in FP32 then rounding to BF16, and adding tree nodes in
FP32 then rounding to BF16. The repository already has
`rl_engine.reference.gemm.det_gemm.DetGemmTreeReferenceOp`, computing a mid-split tree
with **leaf-space 32-wide leaves**, matching the CUDA SM90 kernel topology; however the
repository's Triton tree and CUDA naive fallback recurse on **element-midpoint**
splits (leaf width ≤32 but not fixed 32), so their topology differs from
`DetGemmTreeReferenceOp` when K is not a power of two (GLM's K=6144/576/28672/154880).

**Weight and reference operator calling convention**: in this document `W` always
means native `[N,K]` weights; the reference operator interface is uniformly
`(a [M,K_red], b [K_red,N_out])`. Therefore forward projection `y = x W^T` passes
`(x, W^T)` (`W^T` is `[K,N]`); `dX = dY W` passes `(dY, W)` (native `W [N,K]` here is
exactly `[K_red=N, N_out=K]`). `_triton_tree_gemm` follows the same rule: forward
passes `(x, W.t().contiguous())`, dX passes `(dY, W)`.

Use path IDs to unify gates throughout the document:

| Path ID | Entry / candidate | Actual arithmetic topology | Precision gold | Tolerance key | T5 tree-split applicability |
| --- | --- | --- | --- | --- | --- |
| `C-SM90-TREE` | CUDA SM90: `det_gemm_linear` forward P1–P6; `det_gemm_linear_input_gradient` dX P1–P5 | leaf-space 32-wide leaves + BF16 mid-tree | existing `DetGemmTreeReferenceOp` (forward `(x, W^T)`; dX `(dY, W)`) | forward/gradient `reduction/bfloat16` | applicable (TP2/4/8 per leaf alignment; see §4.3.4 T5) |
| `C-NAIVE-TREE` | CUDA naive fallback: `det_gemm_linear_input_gradient` LM `dX` (`det_gemm_linear` P6 default projection `dX`; `SM90LMHeadOp.backward` uses the same underlying `_C.det_gemm_fwd`) | element-midpoint leaves (≤32) + BF16 mid-tree; reduction K=V=154,880 (padded K=Vpad=155,648) | new `ElementSplitTreeReferenceOp` (calls `(dY, W)`; computed separately for real/padded) | gradient `reduction/bfloat16` | TP2/TP4 only; TP8 switches to SM90 path, not applicable (see T5) |
| `T-TREE` | Triton: `TritonDetGemmOp`/`_triton_tree_gemm` (forward P1–P6 uses `_triton_tree_gemm(x, W.t().contiguous())`; dX P1–P6 uses `_triton_tree_gemm(dY, W)` or `_TritonDetGemmFn.backward`); `TritonLMHeadOp.forward` (BF16) | element-midpoint leaves (≤32) + BF16 mid-tree | `ElementSplitTreeReferenceOp` | forward/gradient `reduction/bfloat16` | applicable (TP2/4/8 per element alignment; not assumed bitwise equal to SM90) |
| `C-LMHEAD-BLOCK` | `SM90LMHeadOp.forward` | one CTA per logit, 256-thread FP32 block sum, single BF16 cast | existing `NativeLMHeadOp.forward_fp32` | forward `reduction/bfloat16` | not applicable (non-tree; no K-split positive) |
| `T-LMHEAD-FP32` | `TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared` (BF16 hidden/weight input, FP32 output) | `_triton_gemm_fp32` (single FP32 rounding, `allow_tf32=False`, no BF16 tree) | existing `NativeLMHeadOp.forward_fp32` | forward `reduction/float32` (1e-4/1e-4); also prepared vs unprepared raw-bit equality for the same weights | not applicable (non-tree FP32) |
| `T-LMHEAD-BWD-FP32` | `TritonLMHeadOp.backward` dX | `_triton_gemm(..., output_dtype=torch.float32)` (i.e. `_triton_gemm_fp32`) then cast back to BF16 | existing `NativeLMHeadOp` FP32 VJP (or FP32 formula `dY.float() @ W.float()` then BF16 cast) | gradient `reduction/bfloat16` | not applicable (non-tree FP32) |
| `C-CUBLASLT` (optional T7) | `det_gemm_backend=cublaslt_nosplitk` (explicit startup env contract) | cuBLASLt no-split-K BF16 GEMM | FP32 reference (TF32 off) | forward/gradient `reduction/bfloat16` | not applicable (non-tree; only same-backend row/column/repeat invariance) |
| ROCm next | `det_gemm` ROCm `triton_mfma`/`triton_tree`, `TritonLMHeadOp`/native | see §4.7; arithmetic differs from CUDA | respective platform contract/FP32 reference | defined separately in ROCm stage | defined per platform; no cross-vendor bitwise claims |

Notes:

- `_C.det_gemm_fwd_fp32` still uses BF16 leaves/tree nodes, only storing the final
  result as FP32, so it **cannot** be treated as an FP32 reference. FP32 diagnostics
  must use `a.float() @ b.float()` with TF32/autocast off and consume the same BF16
  input values as the candidate.
- For tree paths, the precision gate records both "same-topology tree-gold error" and
  "FP32 reference diagnostic error"; gating uses same-topology gold (existing repository
  `det_gemm` convention; see §5 R3 for known differences from
  `docs/contracts/ws1-numerical-precision-standard.md` §9.2/§9.3).
- `T-LMHEAD-FP32` and `T-LMHEAD-BWD-FP32` are non-tree FP32 paths: they do not
  participate in T5 K/reduction-split BF16 partial-sum positives; their split coverage
  is M-row/output-column raw-bit invariance and repeated runs (§4.3.2/§4.3.4 T4), with
  rationale in T5.
- `TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared` are **required paths** in
  A2/A6/§4.3.1 (not optional diagnostics); `SM90LMHeadOp.forward_fp32` is only an
  optional diagnostic (not a GLM execution path).
- Input construction: generated on GPU with a fixed seed; `x` ~ N(0, 1), `weight` ~
  N(0, 0.02) (GLM config `initializer_range=0.02`), upstream `dY` ~ N(0, 1), all cast
  to BF16 before feeding both candidate and gold (satisfying WS1 "same-source inputs").
  Default seed 123 covers the full matrix; boundary `M ∈ {1, 8, 129}` adds seed
  20261224. If the 04 fixture specifies a different synthetic weight distribution, the
  fixture takes precedence and is recorded in evidence (§5 R11).
- Raw-bit comparison strictly uses `bits_equal`/equivalent `int` views; never
  `torch.allclose`, which ignores `+0/-0` and NaN payloads (see WS1 standard §9.4).

---

## 3. Existing code baseline (on main)

### 3.1 Reusable implementation and validation code

| Path | Existing responsibility | How this row reuses it |
| --- | --- | --- |
| `rl_engine/backends/cuda/gemm/det_gemm.py` | `DetGemmOp`, `det_gemm_linear`, `det_gemm_linear_input_gradient`, `det_gemm_linear_weight_gradient`, `_DetLinearFn`; `RL_KERNEL_DET_GEMM_BACKEND` selects `auto`/`sm90`/`cublaslt_nosplitk`; `det_gemm_backend_id()` and route report | Main call entry for six-projection forward and `dX`; native `[N,K]` weights avoid materializing transpose; record actual backend id |
| `csrc/cuda/gemm/det_gemm_kernel.cu` | CUDA SM90 TMA + `mma.sync` kernel: `BM=128, BN=64, BK=32`, `K_TREE_LEAF=32`, `TREE_DEPTH=10` (SM90 only for K≤32,768), no split-K; naive scalar fallback (element-midpoint tree); `det_gemm_db_small_k` (dW path for tokens<32) | Unchanged; qualify its actual path selection and results; record LM `dX` fallback caused by the K limit |
| `rl_engine/backends/shared/triton/gemm/det_gemm.py` | `_BLOCK_M/N/K=64/64/32` fixed (no autotune/split-K); `_build_tree_plan` element-midpoint tree; `_TreeLeafConfig` + gfx942 table; `_triton_tree_gemm` (supports `out`, `transpose_output`, `preserve_a_strides`, `fused`); `TritonDetGemmOp` | Projection backend for the second WS1 profile (`triton_cuda_bf16`); reuse plan/leaf configs for tiling-invariance tests |
| `rl_engine/backends/shared/triton/gemm/det_gemm_fused.py` | CUDA-only fused canonical-leaf schedule: `GROUP∈{4,8}`, `block_m=16/32, block_n=64`; `tl.dot` IEEE leaf only on SM12x, scalar leaf on other CUDA | Use `fused=False/True` as a real tiling variant; `fused_dot=True` on SM90 as a negative control |
| `rl_engine/reference/gemm/det_gemm.py` | `NativeGemmOp` (non-deterministic torch.matmul, diagnostic only) and `DetGemmTreeReferenceOp` (leaf-space 32-wide tree gold, differentiable) | SM90 / leaf-space precision gold; add element-midpoint reference (see §4.2) |
| `rl_engine/backends/cuda/embedding/lm_head.py` + `csrc/cuda/embedding/embedding_lm_head_sm90.cu` | `SM90LMHeadOp`: one CTA per output logit, 256-thread FP32 `block_sum`, no split-K; supports bf16/fp16/fp32; backward `dHidden=_C.det_gemm_fwd(dY, weight)`, `dWeight=_C.det_gemm_fwd(dY.T, hidden)` | CUDA WS1 path for LM projection; qualify forward/dX at H=6144, V=154880/155648; record grid limit `M*V ≤ INT_MAX` |
| `rl_engine/backends/shared/triton/embedding/lm_head.py` | `TritonLMHeadOp`: `forward` uses BF16 tree `_triton_gemm`; `forward_fp32` / `forward_fp32_prepared` use FP32 `_triton_gemm_fp32`; backward `dHidden` uses FP32 output GEMM | Triton / rollout path for LM projection; qualify forward, FP32 rollout path, dX, and prepared consistency |
| `rl_engine/reference/embedding/lm_head.py` | `NativeLMHeadOp.forward_fp32`: row-wise fixed-K FP32 reference with TF32/autocast off | LM head accuracy gold; FP32 diagnostic for `forward` |
| `rl_engine/validation/operators/operator_specs.py`, `operator_inputs.py`, `op_checks.py` | `OP_SPECS`: `det_gemm` gold=`DetGemmTreeReferenceOp`, candidates=`cuda`/`triton`; `lm_head` gold=`NativeLMHeadOp`, candidates=`cuda-sm90`/`triton`; `run_operator_suite` resolves `forward_accuracy`/`gradient_accuracy` automatically | Reuse op loading, gold selection, tolerance resolution; do not modify Qwen3 default inputs (`DEFAULT_HIDDEN=4096`, `DEFAULT_VOCAB=151936`); GLM dimensions are passed explicitly by the new validation module/CLI |
| `rl_engine/contracts/numerical.py`, `profiles/precision/ws1.json`, `validation/operators/accelerator.py` | `load_contract` / `resolve_tolerance` / `BackendProvenance`; device, TF32, arch key, seed, synchronize, cache clearing | Read tolerances, construct provenance, record H20 environment |
| `rl_engine/validation/common/batch_invariance.py` | `bits_equal`, `RowwiseCase`, `differing_in_batch`, `differing_after_chunk_reorder_pad`, `differing_after_restride`, `differing_with_special_values`, `differing_between_runs` | Directly used for projection output and `dX` row-wise raw-bit invariance; `bits_equal` distinguishes `+0/-0`/NaN payloads |
| `rl_engine/validation/operators/forward_invariance.py`, `gradient_invariance.py`, `gradient_adapters.py`, `four_judgment_matrix.py` | Generic C3/C4/C8 WS1 framework (Qwen3 manifest-driven; `_compare_logical_tensors` uses FP32 upcast + `allclose`) | Reuse tolerance/provenance concepts and regressions; do **not** treat its `allclose` as raw-bit proof (standard §9.4); GLM raw-bit uses `bits_equal` |
| `rl_engine/distributed/algorithms/canonical_cp.py`, `rl_engine/integrations/engines/train/megatron/runtime.py`, `rl_engine/integrations/engines/rollout/vllm/{outputs,runtime}.py` | Strict Megatron attention projections/LM output layers use `det_gemm.linear`/`det_gemm_linear`; vLLM rollout LM head uses `TritonLMHeadOp`/`det_gemm.linear` (including prepared weight path) | Prove the actual call shapes and entries row 13 must cover; GLM engine binding itself belongs to rows 29/30 |
| `rl_engine/backends/rocm/gemm/det_gemm.py`, `mfma_gemm.py` | ROCm `det_gemm`: gfx942 defaults to `triton_mfma` (fixed `CHUNK_K=1024`, `BLOCK_K=64`, configs, `force_split=False/True` bitwise equal); others use `triton_tree` | ROCm next stage reuses the same dimension table and harness; not run in the H20 stage |
| `rl_engine/models/deepseek_v4/lora.py`, `rl_engine/contracts/operators/lora.py` | DSv4 LoRA profile (`dsv4-lora-v1`, rank align 64, `wq_a/wkv/wq_b/wo_b`) and ROCm FP32 LoRA | Reference boundary only: GLM's rank 16/alpha 32 and target set differ; adapter arithmetic/gradients belong to row 27 |

### 3.2 Actual execution paths and arithmetic topology (GLM shapes, SM90 default)

The following is derived from source conditions and must be verified on H20 with actual
runtime records in the first implementation step (§4.6); gold calling conventions are
unified in §2.4 (forward `(x, W^T)`, dX `(dY, W)`):

| Path ID | Computation | Reduction / output dimension | Path selection condition | Result | Actual topology |
| --- | --- | --- | --- | --- | --- |
| `C-SM90-TREE` | P1 Q-A forward | K=6144, N=2048 | K%32=0, N%64=0, K/32=192≤1024 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P2 Q-B forward | K=2048, N=16384 | 64 leaves; N%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P3 KV-A forward | K=6144, N=576 | 576%64=0; 192 leaves | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P4 KV-B forward | K=512, N=28672 | 16 leaves; N%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P5 O forward | K=16384, N=6144 | 512 leaves; N%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P6 LM forward (`det_gemm_linear`) | K=6144, N=154880 | 192 leaves; 154880%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P1–P5 `dX` (`det_gemm_linear_input_gradient`) | reduction K=N_out ∈ {2048,16384,576,28672,6144}; output N=K_in ∈ {6144,2048,6144,512,16384} | K/32 ∈ {64,512,18,896,192} all ≤1024; K%32=0 and output N are all multiples of 64 | SM90 | leaf-space 32-wide |
| `C-NAIVE-TREE` | P6 LM `dX` (`det_gemm_linear_input_gradient` and `SM90LMHeadOp.backward` share the same underlying `_C.det_gemm_fwd`) | reduction K=V=154880; output N=6144 (padded K=Vpad=155648 likewise) | K/32=4840 (padded 4864) > `1<<TREE_DEPTH`=1024 | naive scalar fallback (not cuBLAS) | element-midpoint leaves 18/19 (padded leaves 19) |
| `T-TREE` | Triton `TritonDetGemmOp`/`_triton_tree_gemm` (forward P1–P6 + dX P1–P6; `_TritonDetGemmFn.backward` equivalent to `_triton_tree_gemm(dY, W)`) and `TritonLMHeadOp.forward` (BF16) | K ∈ {512,576,2048,6144,16384,28672,154880} | always Triton tree; fuse leaf group when `fused` is available | Triton tree | element-midpoint (K=6144→256 leaves of 24; K=576→32 leaves of 18; K=28672→1024 leaves of 28; K=154880→8192 leaves of 18/19; power-of-two K coincides with leaf-space) |
| `C-LMHEAD-BLOCK` | `SM90LMHeadOp.forward` | K=6144, V=154880 | Hopper + `lm_head_sm90_forward` compiled | SM90 LM head kernel | one CTA per logit, 256-thread FP32 block sum, single BF16 rounding |
| `T-LMHEAD-FP32` | `TritonLMHeadOp.forward_fp32` / prepared | K=6144, V=154880 (FP32 output) | Triton available | FP32 GEMM | `_triton_gemm_fp32` single FP32 rounding, no BF16 tree |
| `T-LMHEAD-BWD-FP32` | `TritonLMHeadOp.backward` `dX` | reduction K=154880, N=6144 | Triton available | FP32 GEMM then cast BF16 | `_triton_gemm(..., output_dtype=torch.float32)` (`_triton_gemm_fp32`), no BF16 tree |
| `C-CUBLASLT` (optional T7) | `cublaslt_nosplitk` (explicit startup contract) | the shapes above | process startup env satisfied + SM90 | cuBLASLt | `torch.mm` no-split-K; not assumed bitwise equal to SM90 tree |

Key points:

- **All six `det_gemm_linear` forwards (including LM training projection) and five
  `dX` paths take `C-SM90-TREE` leaf-space tree on H20**, matching existing
  `DetGemmTreeReferenceOp` topology; only **LM `dX`** (`C-NAIVE-TREE`, and any
  reduction with K>32,768) falls to the naive scalar fallback. The naive path is still
  strictly deterministic and never falls back to cuBLAS, but is slow and has a tree
  topology different from `DetGemmTreeReferenceOp`, so it needs an independent
  element-midpoint gold and a separately listed risk (§5 R2). `SM90LMHeadOp.forward`
  (`C-LMHEAD-BLOCK`) uses an independent block-sum kernel, and
  `TritonLMHeadOp.forward_fp32`/backward dX (`T-LMHEAD-FP32`/`T-LMHEAD-BWD-FP32`) use
  FP32 non-tree paths; none belong to the leaf-space tree path (§2.4 path table).
- **Triton and SM90 not being bitwise equal on non-power-of-two K is the baseline
  state** (not a defect introduced by this row): Triton's K-tree bisects element space
  while SM90 bisects leaf space. Both must independently satisfy WS1 precision (against
  their own topology gold) and their own invariance; no cross-backend raw-bit equality
  is claimed. Whether to unify tree topology is a later implementation/contract decision
  (§5 R1).
- **`det_gemm_fwd_fp32` is not an FP32 reference**: it still rounds BF16 leaves/tree
  nodes, only storing the final output as FP32; therefore it cannot replace
  `a.float() @ b.float()` (TF32 off).
- **Grid limit**: `SM90LMHeadOp` grid has `num_tokens * vocab_size` CTAs and requires
  ≤ `INT_MAX=2,147,483,647`; for V=154,880, M ≤ 13,865 (padded V=155,648, M ≤ 13,797).
  Qualification M limits are far below this (§4.4).
- **Triton workspace/cost**: `_triton_tree_gemm` workspace is `node_count * M * N` BF16,
  row-chunked when exceeding `_MAX_TREE_WORKSPACE_ELEMENTS=128M`; LM projection
  `node_count=511, N=154880` uses about 158 MB per row, so larger M runs row-by-row
  with `rows_per_chunk=1`, very expensive; T-TREE LM dX (`det_gemm_linear_input_gradient`
  reduction K=154,880) has `node_count=16383` similarly; while `T-LMHEAD-BWD-FP32`
  dX uses a single FP32 GEMM and bypasses tree workspace. Therefore Triton LM head
  accuracy/invariance uses only small M subsets, and larger M is covered by SM90
  `det_gemm_linear` (tiled kernel, cost O(M·K·N)) (§4.4, §5 R9).

### 3.3 Status of dependency 04 `capacity_and_fixture`

- This round read-only checked the adjacent worktree `rlk-1388-04-capacity-fixture`: in
  the 2026-12-24 snapshot it was clean and had no design document or fixture artifact;
  this round did not modify it.
- Row 13 dimensions enter implementation as the pinned constants in §2.2 of this
  document; the first implementation step must reconcile against 04's 15-layer fixture
  / tiny CPU reference (and 03's architecture fingerprint): if constants/field names/
  weight layouts differ, correct per 03/04 and record, without keeping two conflicting
  definitions. This reconciliation does not block this design review round, but is a
  prerequisite check for the implementation PR (§5 R5).

---

## 4. Plan

### 4.1 Overall principles

1. **Zero kernel changes first**: this is Reuse / qualify; by default add only
   validation modules, tests, the qualification CLI, and docs. If qualification finds a
   real defect, first record a minimal reproduction and impact, then decide whether to
   make a minimal fix in the same PR (with regression tests) or split out a blocker; do
   not refactor existing kernels.
2. **Do not pollute existing Qwen3 WS1**: do not modify
   `rl_engine/config/workloads/qwen3_8b.json`, `operator_inputs.py` Qwen3 default
   dimensions, or existing Qwen3 cases in `OP_SPECS`. GLM dimensions and M/tiling
   matrices are passed explicitly in the new validation module and CLI.
3. **Single dimension source**: GLM projection dimensions are defined only once in the
   new validation module (citing the Miles snapshot and RFC source); tests, CLI, and
   docs share it; once 03/04 lands, switch to reconciliation/reference.
4. **Choose gold by actual path**: do not use an unachievable "tree candidate vs
   single-rounding FP32" elementwise tolerance as a gate; use same-topology gold for
   precision judgment and report FP32 reference transparently as a diagnostic field
   (§2.4, §5 R3).
5. **Raw-bit invariance is an independent gate**: use `bits_equal`/`RowwiseCase`; attach
   single-bit/left-fold negative controls to every check to prove the checker can detect
   differences (not a vacuously true assertion).
6. **ROCm deferred**: deliver the H20 CUDA qualification PR first; ROCm reuses the same
   dimension table and harness in a separate PR/stage, judged per platform contract,
   with no cross-platform bitwise claim against CUDA.

### 4.2 New / modified files and interfaces

| File | Change type | Content / interface |
| --- | --- | --- |
| `rl_engine/reference/gemm/det_gemm.py` | append (small) | Add `ElementSplitTreeReferenceOp`: standalone PyTorch implementation of the element-midpoint K-tree (leaves ≤32, FP32 accumulation within leaves then BF16, midpoint tree nodes in BF16; leaves vectorized with FP32 matmul, no bitwise claim on within-leaf element reduction order), input `a [M,K_red]`, `b [K_red,N_out]`, returns BF16; callers pass arguments per §2.4 (forward `(x, W.t())`, dX `(dY, W)`); reuse the topology idea (leaf boundaries and merge order) of tests' `_k_tree_gemm_sequential`, without elementwise Python loops; docstring clearly states "only for same-topology precision reference of Triton / CUDA naive paths, not a replacement for leaf-space `DetGemmTreeReferenceOp`; the two have different leaf boundaries on non-power-of-two K". Do not change `DetGemmTreeReferenceOp` or `NativeGemmOp`. |
| `rl_engine/validation/operators/glm54_projection.py` | add | Frozen constants and structures: `GLM54_HIDDEN=6144`, `GLM54_HEADS=64`, `GLM54_Q_LORA_RANK=2048`, `GLM54_KV_LORA_RANK=512`, `GLM54_QK_HEAD_DIM=192`, `GLM54_QK_ROPE_DIM=64`, `GLM54_V_HEAD_DIM=256`, `GLM54_VOCAB=154880`, `GLM54_PADDED_VOCAB=155648`, `GLM54_LORA_RANK=16`, `GLM54_LORA_ALPHA=32`; `Glm54Projection` dataclass and `GLM54_PROJECTIONS` (six items from §2.2, including `name`, `k`, `n`, `lora_target`, `frozen`, padded_vocab variant notes); `M_DECODE_ROWS`, `M_PREFILL_ROWS` and test matrix constants; `make_glm54_inputs(...)` (fixed seed, scale=0.02, BF16, optional real/padded vocab, K/N split, upstream dY); `tree_gold_for_path(...)` (returns gold or FP32 diagnostic function per §2.4 table); path/backend id recording helpers. Depends only on `torch` and existing reference/validation modules; importable on CPU. |
| `rl_engine/validation/operators/glm54_projection_qualification.py` | add | Reusable qualification harness: runtime adapters, qualification plan builders, preflight/environment collection, accuracy/invariance/tiling/LM checks, negative controls, path assertions, and evidence JSON construction. |
| `tools/validation/operators/check_glm54_projection_gemm.py` | add | Thin CLI wrapper over the library harness: **the only required GPU qualification command**. Arguments: `--device cuda`, `--candidate {cuda,triton,both}` (default `both`; `cuda` uses `DetGemmOp`/`det_gemm_linear` and `SM90LMHeadOp` and records `det_gemm_backend_id()` in preflight—main evidence requires `rlkernel.det_gemm.sm90.v1`, optional cublaslt subprocess uses `rlkernel.det_gemm.cublaslt_nosplitk.v1`; `triton` uses Triton tree / `TritonLMHeadOp`), `--output PATH` (JSON; default writes no file or writes to the given path), `--seed` (default 123), `--quick` (for local debugging only, not PR evidence; PR must run the full matrix). Flow: environment/extension/Triton preflight (fail-closed on missing items) -> dimension-table self-check -> A2/A3 accuracy matrix -> A4 row-wise invariance (`batch_invariance` helpers) -> A5 tiling/split variants -> A6 LM real/padded/prepared -> A7 in-process negatives and comparator negative controls -> output JSON and summary, exit 1 on any failure. JSON schema includes `schema_version`, `git_commit`, `dimension_source`, `environment` (§4.6 fields), `det_gemm_backend_id`, `accuracy` rows (projection/backend/path/M/seed/output+dX `N`, `max_abs`/`mean_abs`/`max_rel`, `gold`, `judgment`, `comparison_lhs_role`/`comparison_rhs_role`, `tolerance_resolution`, `thresholds`, `passed`), `invariance` rows (variant/M/`N`, `mismatches`, `mismatch_count`, `mean_abs_diff`, `max_abs_diff`, `first_mismatch_row_col`, `passed`; requires `N > 0`, `mismatches == 0`, `mean/max_abs_diff == 0`), `lm_head` rows, `negative_controls`, `failures`, `overall_passed`, `pending` (e.g. unrun ROCm/optional cublaslt). |
| `tests/ops/gemm/test_glm54_projection_gemm.py` | add | CPU tests (no GPU needed): dimension-table arithmetic (`576=512+64`, `16384=64×256`, `28672=64×448`, etc.), `ElementSplitTreeReferenceOp` topology/output agreement with leaf-space gold on power-of-two K, different leaf boundaries on non-power-of-two K (such as K=6144/576; assert with tree-plan metadata and fixed samples, not relying on a single seed differing), small synthetic tests for LM padded weight real-column isolation, raw-bit `bits_equal` positive/negative controls (`+0/-0`, single bit, NaN payload), backend env parsing and fail-closed, `SM90LMHeadOp` non-Hopper rejection under fake extension, `det_gemm_linear(out=...)` SM90 rejection, empty-shape behavior, etc. GPU tests (`@pytest.mark.cuda_only`/SM90 conditionally skipped, small focused set): `det_gemm` six projections M∈{1,8,129} output and `dX` vs tree gold; `SM90LMHeadOp`/`TritonLMHeadOp` forward/dX and padded real columns at GLM H/V with M=1,8; fixed seed and print/assert provenance. Heavy matrices run only in CLI to avoid slowing existing pytest. |
| `tests/validation/operators/test_glm54_projection_harness.py` | add (or merge into file above) | **Loads no real kernel**; tests CLI/harness logic with fake/CPU operators: matrix generation, JSON schema, failure propagation, comparator negative controls, M ladders, split variant combinations, `--quick` marking, etc.; ensures the harness itself is testable. |
| `docs/operators/det-gemm.md`, `docs/operators/lm_head.md` | append when implementing PR | Add a "GLM-5.4 qualification" section: point to this design and verification commands, record qualified shapes, backend/profiles, and known limitations (LM dX fallback for K>32,768, cross-backend topology differences); do not duplicate private thresholds. |
| `docs/architecture/glm54-projection-gemm-design.md`, `-onepager.md`, `-review-log.md`; `reports/experiments/glm54-projection-gemm/reviews/round-NN.md` | this-round outputs | Design, one-pager, review records and summary (no implementation changes this round). |

Interface conventions (shared by implementation and tests):

```python
# rl_engine/validation/operators/glm54_projection.py (draft)
@dataclass(frozen=True)
class Glm54Projection:
    name: str                 # "q_a" / "q_b" / "kv_a" / "kv_b" / "o_proj" / "lm_head"
    k: int                    # input width
    n: int                    # output width (real vocab for lm_head)
    lora_target: bool
    frozen: bool
    notes: str

GLM54_PROJECTIONS: tuple[Glm54Projection, ...]
GLM54_PADDED_VOCAB = 155_648
M_DECODE_ROWS = (1, 2, 8, 16, 31, 32, 64, 127, 128, 129)
M_PREFILL_ROWS = (256, 512, 1024, 2048, 4096)
# other matrix constants in §4.4
```

### 4.3 Test design

#### 4.3.1 Accuracy matrix (A2 / A3)

- Unified input: `x ~ N(0,1)`, `W ~ N(0,0.02)`, `dY ~ N(0,1)`, all BF16; same seed
  feeds the same BF16 inputs to candidate and gold;
  `torch.backends.cuda.matmul.allow_tf32=False`, reference disables autocast,
  `torch.set_float32_matmul_precision` set to `"highest"` when supported and restored at
  fixture teardown.
- Candidate paths: CUDA SM90 (`det_gemm_backend()` must resolve to `sm90`; `cublaslt`
  only in explicit policy tests), Triton CUDA (`TritonDetGemmOp`/`_triton_tree_gemm`:
  forward uses `(x, W.t().contiguous())`, dX uses `(dY, W)` or
  `_TritonDetGemmFn.backward`), `SM90LMHeadOp`, `TritonLMHeadOp`
  (BF16 / FP32 / prepared). Every report row records `actual_backend`, `kernel_id`,
  `det_gemm_backend_id()`, and candidate op path.
- Accuracy matrix:
  - P1–P5 (Q-A/Q-B/KV-A/KV-B/O): forward and `dX` at `M ∈ {1, 8, 64, 129, 256, 1024}`;
    candidates CUDA SM90 and Triton; gold per §2.4 table; additionally run a second seed
    for `M∈{1,8,129}`.
  - P6 LM training projection (`det_gemm_linear` / `_DetLinearFn`): CUDA
    `C-SM90-TREE` forward `M ∈ {1, 8, 64, 256, 512}`, `dX` (`C-NAIVE-TREE`)
    `M ∈ {1, 8, 64, 256}`; Triton `T-TREE` forward/dX uses a smaller
    `M ∈ {1, 8, 32, 64}` (same contract as `TritonLMHeadOp.forward`, avoiding excessive
    row-chunked full-vocab workspace cost). Rationale: full-vocab gold cost ∝ M·V·H and
    CUDA LM `dX` uses the naive scalar kernel; raw-bit invariance for all M is still
    covered by §4.3.2.
  - `SM90LMHeadOp`: forward / `dX` at `M ∈ {1, 8, 64, 256}`; forward compares real
    columns of real and padded weights (`C-LMHEAD-BLOCK`,
    `forward_accuracy/reduction/bfloat16` vs `NativeLMHeadOp.forward_fp32`), `dX`
    judged by each real(V) and padded(Vpad) `ElementSplitTreeReferenceOp` gold
    (`C-NAIVE-TREE`); padding columns do not participate.
    `SM90LMHeadOp.forward_fp32` is optional diagnostic only, not a required GLM path.
  - `TritonLMHeadOp`: BF16 `forward` at `M ∈ {1, 8, 32, 64}` (`T-TREE`,
    `forward_accuracy/reduction/bfloat16` vs `ElementSplitTreeReferenceOp`);
    `forward_fp32` / `forward_fp32_prepared` at `M ∈ {1, 8, 64, 256}` (`T-LMHEAD-FP32`,
    BF16 hidden/weight input, FP32 output, passing against
    `NativeLMHeadOp.forward_fp32` under `forward_accuracy/reduction/float32`
    `atol=1e-4, rtol=1e-4`; prepared and un-prepared produce raw-bit equal outputs for
    the same weights); `dX` at `M ∈ {1, 8, 64, 256}` (`T-LMHEAD-BWD-FP32`,
    `gradient_accuracy/reduction/bfloat16` vs `NativeLMHeadOp` FP32 VJP / FP32 formula).
- Diagnostic fields: each row must contain `N`, `max_abs`, `mean_abs`, `max_rel`,
  `passed`, `gold`, `judgment`, `comparison_lhs_role`, `comparison_rhs_role`,
  `tolerance_resolution`, `thresholds`; `N > 0` is required to pass; FP32 reference
  diagnostics and same-topology gold are listed separately, preventing diagnostics from
  being treated as gates. Invariance rows additionally need `mismatches`,
  `mismatch_count`, `mean_abs_diff`, `max_abs_diff`, `first_mismatch_row_col`, and
  assert `N > 0, mismatches == 0, mean/max_abs_diff == 0`.
- Full-vocab gold (P6/LM) is computed row-chunked (e.g. 64 rows at a time) to limit peak
  memory, and evidence records the gold chunk size and `torch.cuda.max_memory_allocated`;
  never retain `node_count * M * V`-scale intermediates at once (§5 R9).

#### 4.3.2 Row-wise raw-bit invariance matrix (A4)

Use `rl_engine.validation.common.batch_invariance`:

- `RowwiseCase`: define each projection's "row input" as `x` rows (forward) or `dY`
  rows (`dX`), with fixed weights and seed; `run(rows)` calls the corresponding backend
  to get output (or `dX` tensor). For `dX`, use `det_gemm_linear_input_gradient` on CUDA
  and `_triton_tree_gemm(dY, W)` on Triton (or an autograd path differentiating only
  w.r.t. `x`; do not let `dW`'s token reduction mix into row comparison and cost). For
  LM head output rows, compare real-vocab columns (padding row/column isolation in
  §4.3.3); `T-LMHEAD-FP32` (`forward_fp32` / prepared) FP32 output also enters
  `RowwiseCase`, since `bits_equal` supports float32.
- Checks:
  1. `differing_in_batch(case, M)`: for all applicable values in
     `M_DECODE_ROWS ∪ M_PREFILL_ROWS` (P1–P5 forward/`dX` up to 4096; P6 training
     `C-SM90-TREE` forward up to 4096, `C-NAIVE-TREE` dX up to 256; Triton `T-TREE` P6
     forward/dX (`TritonDetGemmOp`/`_triton_tree_gemm`) and `TritonLMHeadOp` BF16
     forward / `forward_fp32` / prepared / `dX` up to 64; `SM90LMHeadOp` up to 256)
     compare `min(M,8)` distinct rows computed alone vs at batch positions, including
     first/middle/last rows. This helper makes at most 9 calls (`min(M,8)+1`).
  2. `differing_after_chunk_reorder_pad`: P1–P5 take `M ∈ {257, 1024}`; CUDA P6 LM
     forward takes `{257, 1024}`, CUDA P6 LM `dX` takes `{64, 257}`; LM head ops take
     `{64, 257}` (all Triton paths including P6 T-TREE take `{32, 64}`), covering M
     bisection, row reordering, zero padding, random padding. Boundary chunk/reorder
     cases may slightly exceed `differing_in_batch` upper bounds (e.g. P6 dX 257, LM
     head 64/257); these are independent repeat checks of fixed shard shapes, not
     full-batch accuracy gold.
  3. `differing_after_restride`: take `M=64`, covering non-contiguous/strided input
     views.
  4. `differing_between_runs`: take `M=64`, repeated runs on the same input are
     raw-bit identical.
  5. `differing_with_special_values`: on a small synthetic shape (e.g. `M=5, K=64, N=64`)
     cover NaN/+Inf/-Inf/-0.0 row isolation and raw-bit payloads (do not force running
     special values on 1.9GB LM weights).
- Use `bits_equal` for all comparisons; assert `differing_* == []`; on failure report
  the first differing tensor name and logical row number (helpers return name lists;
  CLI then locates the first unequal `(row,col)`).
- Negative control: use a fake `RowwiseCase` intentionally depending on batch size/row
  position/neighbor rows (in the test file) to verify the helper really reports
  differences.

#### 4.3.3 LM projection specifics (A6)

- **Real vs padded weights**: construct `W_real [154880,6144]` and
  `W_pad [155648,6144]`, where `W_pad[:154880]=W_real` and padding rows are initialized
  to zero; for `det_gemm_linear`, `SM90LMHeadOp`, `TritonLMHeadOp` (`forward` /
  `forward_fp32`, etc.; forward paths), compare real-column output `y[:, :154880]`:
  required to be **raw-bit equal** to output from `W_real` (each output column is
  independent; padding rows do not participate in real-column dot products). Then
  change `W_pad[154880:]` to random values and repeat the real-column raw-bit
  comparison; padding-column results do not enter accuracy/logprob contracts (row 28
  owns masking/padding semantics). If padding-row weights are zero, additionally check
  padding-column outputs are numerically zero (accepting `±0`; `bits_equal` distinguishes
  signs, so no raw-bit `+0` claim). **`dX` does not use the real→padded raw-bit identity
  above**: `dX`'s reduction dimension is V, and real (V=154880) vs padded (V=155648)
  have different tree grouping and reduction lengths; even when padding rows/columns
  contribute zero, bitwise equality is not guaranteed; `dX` is accuracy-checked under
  real and padded weights against their respective K-reduction gold, with row-wise
  invariance checking each one's stability. For padded, dY padding columns should be
  zeroed (or masked by row 28), and results record `V` and `Vpad` as two independent
  result sets.
- **bias**: GLM has no bias; qualify `lm_head` paths with `bias=None`; do not test or
  depend on nonzero bias.
- **prepared weights**: `TritonLMHeadOp.forward_fp32_prepared(hidden, weight_t)` and
  `TritonLMHeadOp.forward_fp32(hidden, weight)` must be raw-bit equal for the same
  `weight_t = weight.t().contiguous()` (FP32 output; holds in parallel with the
  `T-LMHEAD-FP32` gold judgment; raw-bit self-consistency does not replace the
  `forward_accuracy/reduction/float32` judgment against
  `NativeLMHeadOp.forward_fp32`); also verify non-contiguous or wrong-shape prepared
  weights error per existing contract (A7). Record the `SM90LMHeadOp` grid limit
  (`M*V ≤ INT_MAX`; for V=154,880, M≤13,865; padded V=155,648, M≤13,797) and annotate
  it in tests/CLI docs.
- **Boundary**: do not include `logp`/vocab-parallel max/sum/lse/target gather in this
  row; only verify LM projection output logits and `dX`; row 28 performs reduction on
  top.

#### 4.3.4 Tiling and split-policy variants (A5)

**T1 · Triton legacy vs fused leaf-group schedule (`T-TREE` only, CUDA/SM90)**

- Compare only `T-TREE` BF16 tree calls: Triton profile's
  `TritonDetGemmOp`/`_triton_tree_gemm` (forward P1–P6 uses
  `_triton_tree_gemm(x, W.t().contiguous())`; dX P1–P6 uses `_triton_tree_gemm(dY, W)`
  or `_TritonDetGemmFn.backward`) and `TritonLMHeadOp.forward` (BF16). **Excludes**
  `T-LMHEAD-FP32` (`forward_fp32`/prepared) and `T-LMHEAD-BWD-FP32`
  (`TritonLMHeadOp.backward` dX), which are not BF16 tree paths.
- On `M ∈ {1, 8, 64, 256}` (P1–P5) and `M ∈ {1, 8, 64}` (P6/LM T-TREE; full-vocab cost
  constrained, see §3.2), call `_triton_tree_gemm(..., fused=False)` and `fused=True`
  (plus `fused_dot=False`; on SM90 `fused_dot=True` is expected to raise `RuntimeError`
  as a negative control), requiring raw-bit equal outputs. On SM90, fused uses scalar
  leaves (IEEE dot only allowed at `_DOT_CC_MAJOR=12`), changing leaf group (4) and
  `block_m=16/32, block_n=64`, so it is a real tiling-schedule variant.
- For `TritonLMHeadOp.forward` (BF16), likewise compare `fused=False/True` (if its
  internal path allows explicit calls; otherwise verify directly through
  `_triton_tree_gemm` on the same shape and note the entry in the report).

**T2 · Triton leaf tile config matrix (CUDA and ROCm next)**

- Directly call existing `_det_gemm_tree_leaf_kernel` (or follow
  `tests/ops/gemm/test_det_gemm.py`'s `_leaf_workspace` pattern) on GLM K values to
  compare leaf workspace raw bits across `_TreeLeafConfig`s:
  `(block_m, block_n, num_warps, n_fastest)` includes at least `(16, 32, 1, False)`,
  `(32, 128, 2, True)`, `(64, 64, 4, False)`, `(128, 64, 2, True)`; also include a
  ragged M/N (e.g. `M=3, N=37`) to verify masks do not affect arithmetic; zero-initialize
  workspace or compare only valid `(leaf_id, row, col)` areas to prevent uninitialized
  padding from affecting raw-bit comparison. K takes
  `{512, 576, 2048, 6144, 16384, 28672, 154880}`. Require leaf workspace raw-bit
  equality with the default config for all configs; workspace indexing convention is
  `leaf_node * M * N + row * N + col`; `n_fastest` only swaps grid pid dimension order
  without changing logical workspace layout (if tests find layout differences, normalize
  by `(leaf_id, row, col)` before comparing and record it); then run full tree-to-root
  final output comparison (default vs each config) for raw-bit equality. Execute this
  check separately on CUDA and ROCm machines as direct evidence that tiling does not
  change arithmetic.

**T3 · M chunking / workspace chunking**

- For `_triton_tree_gemm` (`T-TREE`), construct shapes that trigger workspace-limit row
  chunking (LM forward `K=6144,N=154880` with any M≥2; O `K=16384,N=6144` at `M=64`
  (`node_count=1023`, threshold M≥22 exceeds 128M; 64 triggers chunking at low cost)),
  compare default (internal chunking) output with explicitly chunked-by-`rows_per_chunk`
  then `torch.cat` output for raw-bit equality; ensure internal chunking does not change
  any row.

**T4 · Output-column splitting (forward output columns N + dX output columns; default seed 123)**

- **Forward output-column splitting**: for each projection, split weights along output
  dimension N into 2 and 4 shards, call the same backend for each and `torch.cat(dim=-1)`
  the outputs; require raw-bit equality with the full-N output (each column independent).
  Cover `C-SM90-TREE`/`T-TREE` forward, `C-LMHEAD-BLOCK` (`SM90LMHeadOp.forward`),
  `T-TREE` `TritonLMHeadOp.forward`, and `T-LMHEAD-FP32`'s `forward_fp32`/prepared
  (FP32 output uses `bits_equal`). Use small M sets: det_gemm projections `M∈{1, 8, 64}`;
  LM head ops `M∈{1, 8}`; Triton LM only `M∈{1, 8}` to control cost.
- **dX output-column splitting**: `dX` output columns are the projection input width
  `K_in` (hidden `6144` for LM). For `T-LMHEAD-BWD-FP32` (`TritonLMHeadOp.backward`
  dX), split weight `[V,6144]` hidden columns into 2 shards (`3072+3072`) and 4 shards
  (`1536×4`, all 64-aligned), call the same FP32 GEMM path per shard
  (`_triton_gemm(grad_2d, weight_shard_contiguous, output_dtype=torch.float32)` then
  BF16 cast, i.e. `TritonLMHeadOp.backward`'s actual `dX` arithmetic), and require
  `torch.cat` output raw-bit equal to full dX. For `C-NAIVE-TREE` LM `dX`, likewise
  split hidden columns (`|shard|` multiple of 64, `det_gemm_fwd(dY, weight_shard)`) and
  verify. Optional T7 `C-CUBLASLT`, if enabled, also performs output-column splitting
  inside its subprocess with the same 64-alignment rule (no cross-backend comparison
  with SM90/tree); if cuBLASLt chooses a different algorithm with different N causing
  raw-bit inequality, record it as a `C-CUBLASLT` limitation, without applying tree
  conclusions by default.
- **Slices must preserve the same execution path**: for `det_gemm` CUDA SM90
  (`C-SM90-TREE`), each shard must satisfy `N_shard % 64 == 0` (SM90 selection
  condition), e.g. P3 `N=576` uses `512+64` or 2 shards `256+320`, and 4 shards use
  `128+128+128+192` (**not** `288+288` or `144×4`, which would fall to the naive path
  and be incomparable with full-N SM90 output); the other projections' 2/4 equal splits
  already satisfy 64-alignment. LM real vocab and padded splits likewise use 64-aligned
  boundaries (e.g. `77440+77440`; padded `77824+77824`), and each partial call
  records/asserts actual backend/path. If any shard path changes, adjust the split or
  explicitly record the path change and switch to the corresponding path gold; never
  make cross-path raw-bit assertions.

**T5 · K / reduction-dimension split policy (tree paths only; tree-aligned positives + negatives; seed 123)**

- **Applicability**: tree-aligned K/reduction split positives apply only to
  `C-SM90-TREE`, `C-NAIVE-TREE` (LM dX), and `T-TREE` (`det_gemm` Triton forward/dX and
  `TritonLMHeadOp.forward` BF16); **not applicable** to `C-LMHEAD-BLOCK`,
  `T-LMHEAD-FP32` (`forward_fp32`/prepared), `T-LMHEAD-BWD-FP32`
  (`TritonLMHeadOp.backward` dX, single FP32 rounding), and `C-CUBLASLT`—these non-tree
  paths have no BF16 tree partial-sum composability semantics; they are covered by A4
  row invariance, T4 output-column splitting, and `differing_between_runs`, with
  K/reduction split positives explicitly excluded and the rationale recorded.
- **Mandatory path assertions**: each split partial call must record and assert the
  actual backend/path (`det_gemm_backend_id()`, whether K/output dims hit SM90
  conditions, whether naive/Triton), and verify it has the same arithmetic topology as
  the full call; if a partial triggers a path switch, do not make raw-bit equality
  assertions (adjust the split or explicitly exclude it, see below).
- **Forward K split**: for `C-SM90-TREE` and `T-TREE` P1–P6 forward, bisect input `x`
  along K and weights along K, compute tree partial outputs separately, then add BF16
  `left + right`; TP2 holds for all GLM forward K (K=6144/2048/512/16384/6144 have SM90
  leaf counts 192/64/16/512/192, all even; Triton element leaves are all powers of
  two). Use small M sets per projection (P1–P5 `{1,8,64}`, P6/LM `{1,8}`), asserting
  each partial path equals the full path (K/2 still satisfies K%32=0, N%64=0,
  K/32≤1024).
- **`dX` N split**: for `C-SM90-TREE` P1–P5 `dX`, `C-NAIVE-TREE` P6 LM `dX` (real
  V=154880 and padded Vpad=155648 separately), and `T-TREE` P1–P6 `dX`, bisect `dY`
  output columns and weight rows N, add partial `dX` in BF16; TP2 holds for all
  applicable reduction dimensions (N_out ∈ {2048,16384,576,28672,6144,154880} all even;
  C-NAIVE's V/2=77440, Vpad/2=77824 still >32768, preserving the naive path). Use
  `{1,8,32}` (LM naive) or `{1,8,64}` (others) for M, and record/assert each partial
  path; padded LM `dX` zeroes dY padding columns (or masks per row 28) and records the
  `Vpad` row in results.
- **TP4/TP8 balanced splitting (aligned to path and topology)**:
  - `C-SM90-TREE` forward: SM90 leaf-space requires split points on leaf boundaries;
    leaf counts for K=2048/6144/16384/512 are 64/192/512/16, all divisible by 4 and 8,
    so TP4/TP8 apply (partial K=K/8 still satisfies SM90 conditions). `C-SM90-TREE`
    `dX`: reduction N leaf counts Q-A 64, Q-B 512, KV-B 896, O 192 are divisible by
    4/8, so TP4/TP8 apply; P3 KV-A N=576 has SM90 leaf count 18 supporting only TP2
    (**not** TP4/TP8).
  - `T-TREE` (element-midpoint tree): GLM K/N element leaf counts are all powers of
    two (e.g. K=576→32 leaves, K=6144→256 leaves, K=154880→8192 leaves), and split
    points K/4, K/8 fall on tree-node boundaries; TP4/TP8 apply to P1–P6 forward and
    dX (e.g. K=576 element tree supports TP4/TP8; this differs from SM90 leaf-space's
    P3 restriction and must be judged separately and noted in the report).
  - `C-NAIVE-TREE` (LM `dX`, element-midpoint): TP2 (V/2=77440, Vpad/2=77824) and TP4
    (V/4=38720, Vpad/4=38912) remain >32768, preserving the naive path, so applicable;
    **TP8 is not applicable**: V/8=19360, Vpad/8=19456 ≤32768 and 32/64 aligned, so
    partial calls switch to the `C-SM90-TREE` leaf-space path, with topology different
    from the full naive element tree, so no raw-bit equality assertion is valid. To
    verify TP8 one would need to force the naive path (no public switch, beyond
    Reuse/qualify), so it is explicitly excluded and recorded (a negative may be
    "not applicable" rather than pass).
  - Composition order is fixed to balanced tree-node addition (not left-fold).
- **Negative controls**: use exactly the same aligned shard shapes as positives,
  changing only merge order to 8-way left-fold; fix the seed, and optionally use
  pre-constructed partials (making pairwise BF16 add order produce different rounding)
  to guarantee a falsifiable mismatch rather than tuning seeds. If additionally doing
  non-tree boundary splits, must assert partial and full calls share the path and
  record it; otherwise keep only left-fold. Every partial records the actual path,
  ensuring differences come from merge order rather than path switches. Unknown
  `RL_KERNEL_DET_GEMM_BACKEND` (e.g. `splitk`), `cublaslt_nosplitk` missing startup env,
  `fused_dot=True` on SM90, etc. must raise to reject (A7).

**T6 · CUDA SM90 fixed tile and fallback paths**

- CUDA SM90 kernel `BM=128, BN=64, BK=32` are compile-time constants with no runtime
  tile knob; this row does not modify the kernel. Qualification verifies:
  - All `C-SM90-TREE` forwards / five `dX` paths actually take SM90
    (`det_gemm_backend_id()` and `_C.det_gemm_sm90_compiled()` recorded; CLI checks
    shapes/paths; detects anomalies via actual output error differences against
    leaf-space gold).
  - Both non-128-multiple M (`1,2,31,32,63,64,127,129`) and 128-multiple M satisfy row
    invariance (the kernel pads M to a multiple of 128, zero-fills padding rows, and
    clips on write-back).
  - Contiguous weight views not 16B-aligned (`storage[1:].view(N,K)`) take the clone
    path and match the aligned view raw-bit (existing regression re-run on GLM shapes;
    can reuse `test_rhs_transposed_materializes_unaligned_contiguous_view_for_tma` idea).
  - LM `dX` (K=154880) explicitly falls to the naive scalar fallback: record actual
    path, compare with element-split gold; do not report "SM90 fast path covers LM dX"
    as passed.
- **Optional T7 · `cublaslt_nosplitk` second strict backend**: launch in a subprocess
  with `CUBLAS_WORKSPACE_CONFIG=:16:8`, `CUBLASLT_WORKSPACE_SIZE=1`; verify
  `det_gemm_backend_id()` is `rlkernel.det_gemm.cublaslt_nosplitk.v1`; per §2.4 use
  FP32 reference (TF32 off) for accuracy and raw-bit for same-backend row/output-column
  (reuse T4 N splitting per backend alignment rule) / repeated-run invariance; do not
  make cross-backend bit comparisons with SM90 tree. If the H20 environment/configuration
  does not allow it or the owner decides not to enable the policy, mark JSON
  pending/not_run with the reason (§5 R7).

#### 4.3.5 Negative controls and fail-closed (A7)

| Category | Case | Expected |
| --- | --- | --- |
| dtype | `det_gemm`/`TritonDetGemmOp` input fp32/fp16; `TritonLMHeadOp` `forward`/`forward_fp32`/`forward_fp32_prepared` non-BF16 input (hidden/weight must be BF16; output dtypes BF16/FP32 respectively) | Raise existing contract errors such as `TypeError`/`AssertionError`, no silent cast (note: `SM90LMHeadOp` source supports bf16/fp16/fp32 by existing contract; it is not required to reject fp32; GLM qualification only uses BF16) |
| shape / device | K-mismatched weights; `dY` shape mismatching output; CPU/CUDA mixing; M=0 empty shape | Shape mismatch raises; CUDA `det_gemm` and `SM90LMHeadOp` empty M do not launch kernels and return correct empty shapes (existing behavior); Triton empty shape only records measured behavior without new promises for this row; empty/zero gradients follow existing contract |
| non-contiguous input | restrided `x` / non-contiguous weights | Existing `.contiguous()`/layout contracts behave correctly; output raw-bit equals contiguous input (A4 restride) |
| direct output buffer | `det_gemm_linear(x, W, out=...)` on SM90 | Raises `RuntimeError` (existing: only cublaslt supports direct `out`); inference-only assertion under cublaslt |
| extension / hardware | no `_C` / no `det_gemm_sm90_compiled()` / no `lm_head_sm90_forward` / `SM90LMHeadOp` on non-Hopper | Raises `RuntimeError`, explicitly rejecting naive/cuBLAS fallback (existing messages preserved) |
| backend / split | `RL_KERNEL_DET_GEMM_BACKEND` set to `splitk`/invalid; `cublaslt_nosplitk` missing startup env; `fused_dot=True` on SM90 | Raises `RuntimeError`; no silent fallback |
| prepared weights | `TritonLMHeadOp.forward_fp32_prepared` weight non-contiguous / shape mismatch / requires grad | Raises `ValueError`/`RuntimeError` per existing contract |
| comparator negative controls | `bits_equal` for single-bit perturbation, `+0/-0`, NaN payload; `_compare_output`/tolerance for single ULP/perturbation | Must compare unequal; prevents vacuous gates |
| LM padding | Changing padding-row weights leaves real-column output unchanged; padding columns excluded from accuracy | Real columns raw-bit unchanged; no accuracy requirement on padding columns |

#### 4.3.6 Existing regressions (must not break)

- `tests/ops/gemm/test_det_gemm.py` (existing CUDA/Triton cases, leaf config table,
  fused/legacy, simulated TP2/8, empty shapes, rhs-transposed/db paths)
- `tests/ops/embedding/test_lm_head.py`, `tests/backends/cuda/test_sm90_linear_wrappers.py`
- `tests/distributed/tp/test_det_gemm_simulated_tp.py`
- `tests/validation/common/test_batch_invariance.py`
- CPU tests related to default dimensions/OP_SPECS in
  `tests/validation/operators/test_operator_inputs.py`, `test_op_checks.py`,
  `test_forward_invariance.py`, `test_gradient_invariance.py`
- `python ci/run.py layout -q` (if implementation changes imports/paths; this design does
  not change them by default)
- ROCm next: `RLK_REQUIRE_ROCM=1 python -m pytest tests/backends/rocm/test_rocm_mfma_gemm.py -q`
  plus new/extended GLM shape parameterization

### 4.4 Test matrix summary (for implementation and evidence review)

| Matrix | Applies to | M / variant | Notes |
| --- | --- | --- | --- |
| Accuracy forward+dX | P1–P5 | M ∈ {1, 8, 64, 129, 256, 1024}; seed 123 + boundary second seed | `C-SM90-TREE` + `T-TREE`; BF16 output `reduction/bfloat16` |
| Accuracy forward | P6 CUDA `det_gemm_linear` / Triton `TritonDetGemmOp` | CUDA `C-SM90-TREE` M ∈ {1, 8, 64, 256, 512}; Triton `T-TREE` M ∈ {1, 8, 32, 64} | Full-vocab gold cost constrained; Triton avoids heavy per-row workspace |
| Accuracy dX | P6 CUDA `det_gemm_linear` / Triton `_triton_tree_gemm` | CUDA `C-NAIVE-TREE` M ∈ {1, 8, 64, 256}; Triton `T-TREE` M ∈ {1, 8, 32, 64} | LM dX naive kernel / Triton tree |
| LM head accuracy | `SM90LMHeadOp` | M ∈ {1, 8, 64, 256}; real/padded | forward `C-LMHEAD-BLOCK` + dX `C-NAIVE-TREE` |
| LM head accuracy | `TritonLMHeadOp` | BF16 forward M ∈ {1,8,32,64}; `forward_fp32`/prepared M ∈ {1,8,64,256}; dX M ∈ {1,8,64,256} | BF16 `reduction/bfloat16`; FP32 output `forward_accuracy/reduction/float32` (1e-4/1e-4) vs `NativeLMHeadOp.forward_fp32`; dX `gradient_accuracy/reduction/bfloat16` |
| Row invariance | P1–P5 forward+dX | M ∈ M_DECODE_ROWS ∪ M_PREFILL_ROWS (up to 4096); `differing_in_batch` at most 9 calls | `M_DECODE_ROWS=(1,2,8,16,31,32,64,127,128,129)`, `M_PREFILL_ROWS=(256,512,1024,2048,4096)` |
| Row invariance | P6 `det_gemm_linear` | CUDA forward up to 4096, dX up to 256; Triton forward/dX up to 64 | Same as above |
| Row invariance | LM head ops | SM90 M ∈ {1,2,8,16,31,32,64,127,128,129,256}; Triton all paths (including P6 T-TREE) M ∈ {1,2,8,16,31,32,64} | Large M covered by CUDA `det_gemm_linear`; Triton includes BF16 forward, `forward_fp32`/prepared, dX |
| Chunk/reorder/pad | P1–P5 | M ∈ {257, 1024} | Helper includes chunk/reorder/zero-pad/random-pad |
| Chunk/reorder/pad | P6 / LM head | CUDA P6 forward {257,1024}, dX {64,257}; LM head {64,257} (all Triton paths including P6 {32,64}) | Boundary cases may slightly exceed row-invariance upper bounds, see §4.3.2 |
| Restride / repeat | All (including `T-LMHEAD-FP32`) | M=64 | Contiguous vs non-contiguous, repeated run |
| Special values | Small synthetic shape | M=5, K=64, N=64 | NaN/±Inf/-0.0 row isolation |
| Tiling T1 | `T-TREE` only (Triton BF16 tree) | fused False/True; P1–P5 M ∈ {1,8,64,256}; P6/LM M ∈ {1,8,64} | Excludes `T-LMHEAD-FP32`/`T-LMHEAD-BWD-FP32`; `fused_dot=True` negative control |
| Tiling T2 | Triton leaf kernel | 4 configs + ragged 3×37 (valid area or zero-init); K over all GLM K values | CUDA and ROCm next; `n_fastest` layout convention in T2 |
| Tiling T3 | Triton tree (`T-TREE`) | M exceeding workspace limit (LM M≥2; O M=64) | Internal chunking vs explicit chunking |
| Column split T4 | forward: `C-SM90-TREE`/`T-TREE`/`C-LMHEAD-BLOCK`/`T-LMHEAD-FP32`; dX output columns: `T-LMHEAD-BWD-FP32`/`C-NAIVE-TREE` (optional `C-CUBLASLT`) | forward N 2/4 shards (SM90 shard N%64=0, P3 uses 256+320 or 128+128+128+192); dX hidden columns 2 shards 3072+3072 / 4 shards 1536×4; small M {1,8,64}/{1,8}; seed 123 | raw-bit; path assertion on every partial |
| K/N split T5 | tree paths `C-SM90-TREE`/`C-NAIVE-TREE`/`T-TREE` | TP2 all; TP4/TP8 per path alignment; `C-NAIVE-TREE` LM dX only TP2/TP4 (TP8 excluded due to path switch); seed 123 | Path assertion on every partial; non-tree paths excluded; left-fold/unaligned negative controls |
| Optional T7 | cublaslt_nosplitk (`C-CUBLASLT`) | Accuracy + same-backend invariance | Explicit startup env; non-tree, K split not applicable; may be marked pending |
| Negative A7 | All | See §4.3.5 | Must fail closed |

### 4.5 Implementation steps and do/don't

1. **Step 1 (pre-implementation check)**: confirm `det_gemm_backend()`/SM90 compile
   flags, `_C` available symbols, Triton version, GLM dimensions aligned with 04
   fixture/03 fingerprint; on H20 use a minimal script to record §3.2 actual path
   selection (expected vs actual).
2. **Step 2 (validation module and reference)**: add `ElementSplitTreeReferenceOp`,
   `glm54_projection.py`, and CPU unit tests; get `pytest` CPU portion green first.
3. **Step 3 (harness + CLI + positive/negative tests)**: implement the reusable harness
   and thin `check_glm54_projection_gemm.py` wrapper plus
   `tests/ops/gemm/test_glm54_projection_gemm.py`; verify failure paths with fake
   operators; run small GPU set.
4. **Step 4 (H20 full qualification)**: run the full matrix and existing regressions on
   1× H20, produce
   `reports/experiments/glm54-projection-gemm/h20_qualification.json` and a summary;
   record environment, timing, and all pending items; if real kernel defects are found,
   minimize reproduction first and confirm with the owner whether to fix in this PR.
5. **Step 5 (PR)**: submit per §4.6; do not include ROCm, rows 14/23/27/28, or full-chain
   conclusions in this PR's completed scope.

**Explicitly out of scope**: do not modify `det_gemm`/`lm_head` kernels; do not modify
Qwen3 WS1 manifests/default dimensions; do not add GLM model assembly (belongs to
03/04/29/30); do not implement LoRA adapter composition (belongs to 27); do not implement
vocab-parallel logp (belongs to 28); do not do real checkpoint weights or full-chain
parity (belongs to 32/33); do not do performance tuning or throughput claims
(performance records provide timing context only).

### 4.6 H20 verification plan (A8)

**Target environment**: 1× NVIDIA H20 96GB, SM90; extension built with SM90/det_gemm
flags (`KERNEL_ALIGN_DET_GEMM_SM90=1`/equivalent build switch, subject to repository
build docs); Triton available. If actual hardware/build does not satisfy this, the CLI
must fail closed and write missing items into JSON/PR, without degrading to CPU or
cuBLAS.

**Environment record fields (both JSON `environment` and PR body):**

- `gpu_name`, `gpu_count`, `compute_capability` (expected `(9,0)`),
  `driver_version` (`nvidia-smi`), `nvcc_version` (`nvcc --version`),
  `cuda_runtime` (`torch.version.cuda`), `torch_version`, `triton_version`,
  `python_version`;
- `extension_available`, `det_gemm_sm90_compiled`, `det_gemm_backend_id`,
  `det_gemm_route` (actual `RL_KERNEL_DET_GEMM_BACKEND` value),
  `extension_build_flags` (actual effective SM90/det_gemm/lm_head build switches, such
  as `KERNEL_ALIGN_DET_GEMM_SM90`, `KERNEL_ALIGN_FORCE_SM90`, values or build-log
  summary), `TORCH_CUDA_ARCH_LIST` or compile target arch, extension build/commit
  identity, `CUBLAS_WORKSPACE_CONFIG`, `CUBLASLT_WORKSPACE_SIZE`, `RL_KERNEL_MODE`,
  `allow_tf32` (both candidate/reference False), `float32_matmul_precision`, `seed`;
- `git_commit` (full SHA), `work_item=rfc1388-13`, `dimension_source` (Miles snapshot
  96842d30a508 + RFC #1388 §2), `hw_role` (1× H20 SM90);
- wall time per test batch and optional `torch.cuda.max_memory_allocated` (recorded but
  not a pass threshold; clear cache before measurement to avoid large-tensor residue).

**Required commands (include actual output summary in PR and evidence):**

```bash
# 1) CPU contract / reference / negative tests (runnable on any host)
python -m pytest tests/ops/gemm/test_glm54_projection_gemm.py \
  tests/validation/operators/test_glm54_projection_harness.py -q

# 2) H20 GPU full qualification (the only required GPU command; both profiles on one host)
RL_KERNEL_DET_GEMM_BACKEND=sm90 python tools/validation/operators/check_glm54_projection_gemm.py \
  --device cuda --candidate both \
  --output reports/experiments/glm54-projection-gemm/h20_qualification.json

# 3) H20 existing regressions (run per environment; record skipped items)
python -m pytest tests/ops/gemm/test_det_gemm.py \
  tests/ops/embedding/test_lm_head.py \
  tests/backends/cuda/test_sm90_linear_wrappers.py \
  tests/distributed/tp/test_det_gemm_simulated_tp.py \
  tests/validation/common/test_batch_invariance.py -q

# 4) Optional: cublaslt_nosplitk second strict backend (subprocess explicit startup contract)
CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 \
  RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk \
  python tools/validation/operators/check_glm54_projection_gemm.py \
  --device cuda --candidate cuda \
  --output reports/experiments/glm54-projection-gemm/h20_cublaslt_qualification.json

# 5) Optional: Qwen3 WS1 regression (if environment permits; otherwise record not_run truthfully)
python ci/run.py ws1
```

Note: command 4's `--candidate cuda` resolves the actual strict backend from
`RL_KERNEL_DET_GEMM_BACKEND` in the CLI and records `det_gemm_backend_id()` in JSON; if
`cublaslt` is a standalone policy, the CLI must verify the startup env contract in
preflight and must not silently fall back to SM90 when unset. The main command
(command 2) on H20 should run with `RL_KERNEL_DET_GEMM_BACKEND=sm90` (or `auto`
resolving to `rlkernel.det_gemm.sm90.v1`), and must not mix cublaslt results into SM90
main evidence. Command 5 belongs to the existing Qwen3 suite; this row does not change
implementation and may record not_run if time/hardware does not allow, without replacing
H20 evidence.

**PR evidence content (per issue #1388 §7 and contributor guide):**

- Suggested PR title:
  `[WS1][CUDA][GLM-5.4] projection_gemm: qualify GLM-5.4 projection GEMMs (RFC #1388 row 13)`;
  base `main`; link issue #1388; state work item 13, target hardware 1×H20 SM90, CUDA
  first (ROCm pending).
- Behavior changes and layer ownership: no kernel behavior changes
  (tests/validation/docs); if defects are found and fixed, list the minimal diff and
  reason separately.
- Environment/versions, commands, result summary:
  - six projections × M × path `max_abs/mean_abs/max_rel` summary table and pass counts;
  - raw-bit invariance checks/variants/pass counts (mismatches=0/N), including negative
    control results;
  - LM real/padded/prepared results;
  - actual backend/kernel id and SM90/naive path selection;
  - unrun/uncovered items (ROCm, cublaslt if unrun, full checkpoint/chain, performance).
- Evidence file paths (e.g.
  `reports/experiments/glm54-projection-gemm/h20_qualification.json`) or PR attachments;
  note commit SHA and generating command.
- DCO sign-off (`git commit -s`); even without implementation changes, the standard PR
  checklist applies; run formatting/pre-commit and docs build (if adding docs pages)
  before submitting.
- State clearly in the PR: **row 13 passing does not constitute full-chain WS1
  passing**; rows 14/23/27/28/32 still need their own evidence.

### 4.7 ROCm next plan (same dimension table and harness)

- Target: record ROCm gfx942 (MI300X) and gfx950 (MI355X) separately; run with
  `RLK_REQUIRE_ROCM=1`, mark pending when hardware is missing, and do not present H20
  results as ROCm evidence.
- Backend: `RL_KERNEL_DET_GEMM_BACKEND=auto` defaults to `triton_mfma` on gfx942
  (`CHUNK_K=1024`, `BLOCK_K=64`, `MfmaGemmConfig` table, `force_split=False/True`
  bitwise equal), and `triton_tree` otherwise; `det_gemm_linear` and input/weight
  gradients share the same facade. LM on ROCm's `lm_head` registry prefers PyTorch
  native (`NativeLMHeadOp`) and `TritonLMHeadOp`/`det_gemm` paths must be recorded per
  actual dispatch; do not assume the same implementation as CUDA's `SM90LMHeadOp`.
- Reuse the dimension/M matrix and `batch_invariance` helpers from the GLM-5.4
  projection harness; precision uses ROCm's existing MFMA/triton contracts (FP32 error
  criterion in `tests/backends/rocm/test_rocm_mfma_gemm.py` + WS1 contract thresholds
  recorded separately), invariance uses raw-bit; cover `force_split`, config matrix,
  leaf config, row/column/K split, six GLM projections, and LM projection
  (`TritonLMHeadOp`/native).
- Cross-platform claim boundary: CUDA BF16 tree and ROCm MFMA arithmetic differ; **no
  cross-vendor bitwise equality claim**; each passes within its own contract and
  compares with its own FP32 diagnostics. ROCm evidence is submitted in a separate
  PR/stage after the CUDA PR merges (or per owner schedule), and is never fabricated in
  this H20 PR.

---

## 5. Risks, unknowns and items needing confirmation

| ID | Risk / unknown | Current handling / who must confirm |
| --- | --- | --- |
| **R1** | **K-tree topology mismatch**: CUDA SM90 and `DetGemmTreeReferenceOp` are leaf-space 32-wide; Triton `_build_tree_plan` and CUDA naive are element-midpoint (K=6144→24-wide, K=576→18-wide, K=28672→28-wide, K=154880→18/19-wide). The two are not bitwise equal on non-power-of-two K, while `OP_SPECS` labels `DetGemmTreeReferenceOp` uniformly as gold. | This design uses leaf-space / element-midpoint gold per actual path, without claiming cross-backend bit equality; no kernel changes. Owner/maintainer must confirm whether row 13 accepts "per-actual-path qualification" or requires unifying Triton/naive to 32-wide leaf-space first (a later kernel change beyond Reuse/qualify). |
| **R2** | **LM `dX` falls to scalar naive fallback**: reduction K=V=154,880 exceeds `TREE_DEPTH=10`'s 32,768 limit; `launch_sm90` returns false and `gemm_dispatch` uses the naive scalar kernel (element-midpoint tree, slow). Padded V=155,648 is likewise naive. | Row 13 qualifies the actual naive path (correctness/invariance/gold) and records actual path, timing, and topology; does not report SM90 fast path as covered. Must confirm: accept the naive path as this row's status (a later task may extend TREE_DEPTH/large-K support), or require fixing the kernel before implementation (becoming a non-Reuse change). |
| **R3** | **Known WS1 standard differences**: `docs/contracts/ws1-numerical-precision-standard.md` §9.2 notes `det_gemm` BF16 tree merge is not declared in `ws1.json`; §9.3 notes gold is not single-rounding FP32; §9.4 notes C3/C4 comparators use `allclose` rather than raw-bit. | Row 13 does not modify the standard/contract; uses contract tolerance values + same-topology tree gold + raw-bit `bits_equal`, and reports FP32 diagnostics alongside. Owner/maintainer must confirm whether this contract is accepted as row 13 qualification basis, or whether contract declarations/gold should be updated before judging row 13 pass. |
| **R4** | **"LM projection" path boundary**: the repository has `SM90LMHeadOp` (WS1 lm_head), `TritonLMHeadOp` (rollout raw/prepared), and Megatron strict `_DeterministicTPOutputProjection` using `det_gemm_linear`; the three have different arithmetic and uses. | By default cover all three (A6 + §2.4 respective gold), with a row 28 boundary: this row stops at logits/`dX` and does not touch vocab-parallel reduction. Must confirm whether all are required for row 13 or only `SM90LMHeadOp`/training path. |
| **R5** | **Source/alignment of padded vocab 155,648**: real vocab 154,880 (Miles `glm5.4-754B.py`/RFC); padded value 155,648 comes from row 28's existing PR description; specific alignment rules (per TP/padding constant) follow item 01/03/04 config/fixture. | This design keeps both values in the dimension table and tests, doing accuracy/invariance only on real columns; padding rows/columns checked separately for isolation; `dX` uses respective real/padded gold. First implementation step reconciles with 03/04; if the padded value differs, update only constants and test matrix and record in evidence. |
| **R6** | **LoRA rank 16 / alpha 32 and GEMM leaf width**: GLM adapter targets q_a/q_b/kv_a/o use rank 16; if `det_gemm` computes LoRA up-projection (K=rank=16), K%32≠0 falls to the naive scalar path (not cuBLAS), differing from DSv4 LoRA's rank-align 64 policy. | This row qualifies only base projections and LM projection; adapter composition arithmetic, rank alignment/padding, `dA/dB` and `dX` merging belong to row 27. Listed as an interface risk to confirm in row 27 (if row 27 reuses this row's GEMM shapes/backends, it should reuse this report's backend and topology conclusions). |
| **R7** | **`cublaslt_nosplitk` second strict backend**: default `auto` selects cublaslt when startup env is satisfied (cuBLASLt no-split-K); its arithmetic differs from SM90 tree, and it requires pre-startup env. | Default H20 evidence uses `RL_KERNEL_DET_GEMM_BACKEND=sm90` (or confirm `det_gemm_backend_id()`); cublaslt is qualified as optional T7 subprocess and marked pending/not_run. Must confirm whether cublaslt is required for this row (if so, PR must record startup env and accept separate gold for both strict arithmetics). |
| **R8** | **H20 environment and extension availability**: requires H20 SM90, `KERNEL_ALIGN_DET_GEMM_SM90` build artifact, Triton version; no GPU was run during design. | CLI preflight fails closed; record device/driver/CUDA/PyTorch/Triton/extension flags; if hardware/build unavailable, PR truthfully marks pending and does not present CPU tests as GPU evidence. |
| **R9** | **LM head large-M cost**: `SM90LMHeadOp` uses one CTA per logit (grid=M·V; V=154,880 gives M≤13,865, padded gives M≤13,797); `TritonLMHeadOp`/`det_gemm` LM workspace is ~158MB/201MB per row and chunks row-by-row for large M; full-vocab gold cost ∝ M·V·H (retaining leaf-tree intermediates at once could reach tens of GB, requiring row-chunked gold). | Accuracy matrix uses small-M subsets for LM (§4.4); large M uses `differing_in_batch` (at most 9 calls) for invariance; gold is row-chunked and records peak memory/wall time; must confirm small-M subset and "accuracy only at small M" contract are acceptable, or provide a dedicated H20 time budget for larger-M gold. |
| **R10** | **SM90 hand-written kernel has no tile-size knob**: `BM/BN/BK` are compile-time fixed; Triton leaf config/fused and naive/cublaslt are the current only variable tiling/split variants. | This design implements "tiling variation" via T1–T3, T6 existing executable variants (Triton leaf config/fused, M/N/K split, naive fallback, optional cublaslt), without kernel changes. Must confirm this satisfies issue "vary tiling"; explicitly sweeping SM90 tile shapes would need a new test hook/kernel change (beyond Reuse/qualify, separately discussed). |
| **R11** | **Input distribution and gold selection**: uses `x~N(0,1), W~N(0,0.02), dY~N(0,1)` with same-topology tree gold; 04 fixture or real weights may differ (e.g. scale, frozen/random weights, bias). | Prefer 04 fixture synthetic weights/distribution during implementation; otherwise use this section's distribution and record in evidence; report FP32 diagnostics transparently, and re-run the corresponding accuracy matrix if 04 specifies a different distribution. Owner must confirm precision input contract. |
| **R12** | **PR flow and scope**: row 13 is already In progress (CUDA @Xingkai98); this round must not touch GitHub. | Implementation PR base `main`, one row per PR, link #1388, attach test commands/environment/evidence and DCO; ROCm and downstream rows open separately/staged. Owner must confirm when to start implementation and whether to merge 04 first. |

---

## 6. Review closure and delivery

- After this document and `docs/architecture/glm54-projection-gemm-onepager.md` are
  complete, initiate independent zero-context review per the review-loop rules (model
  `deepseek-flash`, effort `max`; fresh session each time, given only the task
  requirements and the two files above, not reading repository code/tests/git/history).
- Review output has fixed format: `Blocking issues / Non-blocking suggestions /
  Conclusion` (`passed` or `changes required`); each round's raw record is saved at
  `reports/experiments/glm54-projection-gemm/reviews/round-NN.md`, with summary in
  `docs/architecture/glm54-projection-gemm-review-log.md`.
- At most 5 rounds; each round fixes only blockers/important issues and self-checks
  full-document consistency; if a round concludes **passed (0 blockers), freeze and stop
  immediately**, without folding non-blocking suggestions into the main draft; if not
  closed after 5 rounds, stop and truthfully record final status and remaining blockers.
- This round's deliverables: design document (this file), one-pager, review records and
  summary; **no implementation** until the owner confirms the design and §5 pending
  items and opens the implementation PR.
