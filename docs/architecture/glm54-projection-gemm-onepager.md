# RFC #1388 · row 13 `projection_gemm` One-Pager

> **WS1 dimension qualification** for the six GLM-5.4 projections (Q-A/B, KV-A/B, O, LM)
> on H20 CUDA: reuse existing `det_gemm` / `lm_head`, and verify outputs, input
> gradients, batch-row invariance, tiling / split policy, and LM padded vocab;
> **CUDA first, ROCm next**.

```mermaid
flowchart LR
    subgraph BG["1. Background"]
        G1["GLM-5.4 754B<br/>78 physical layers · 106 slots<br/>hidden 6,144 · 64 heads"]
        G2["MLA low-rank projections<br/>Q rank 2,048 · KV rank 512<br/>QK 192+64 · V 256"]
        G3["vocab 154,880<br/>(padded 155,648)<br/>untied LM head"]
        S["WS1 goal<br/>fixed layout BF16<br/>rollout ↔ trainer bitwise"]
        G1 --> S
        G2 --> S
        G3 --> S
        S --> P["projection GEMMs must be<br/>qualified at GLM dimensions"]
    end

    subgraph TASK["2. Task (issue row 13)"]
        T1["6 projections<br/>Q-A · Q-B · KV-A · KV-B<br/>O · LM"]
        T2["Vary batch rows M<br/>decode / prefill / boundaries"]
        T3["Vary tiling & split policy<br/>Triton leaf/fused · K/N split<br/>naive fallback · negatives"]
        T4["Compare intermediate outputs<br/>+ input gradients dX"]
        T5["WS1 precision contract<br/>reduction bf16 tolerance<br/>invariance raw-bit"]
        T6["H20 96GB SM90<br/>CUDA first · ROCm next"]
    end

    subgraph PLAN["3. Plan"]
        D["Pinned dimension table source<br/>Miles 96842d30 + RFC §2<br/>reconcile with 04 fixture"]
        R["Reuse main baseline<br/>det_gemm / SM90 TMA tree<br/>Triton tree · SM90LMHead<br/>TritonLMHead · Native gold"]
        H["New validation harness<br/>glm54_projection.py<br/>ElementSplitTreeReferenceOp<br/>check_glm54_projection_gemm.py"]
        V["Matrix<br/>accuracy (output + dX)<br/>row/chunk/pad raw-bit (bits_equal)<br/>tiling/split positive+negative<br/>LM real/padded"]
        E["H20 evidence JSON + PR<br/>device/driver/CUDA/PyTorch/Triton<br/>commands · results · pending"]
        D --> R --> H --> V --> E
    end

    BG --> TASK --> PLAN
```

## 1. Background

- GLM-5.4 is a 754B model (78 physical layers -> 106 execution slots, hidden 6,144,
  64 heads, vocab 154,880) whose MLA uses low-rank projections: **Q-A** `6144→2048`,
  **Q-B** `2048→16384` (`64×(192+64)`), **KV-A** `6144→576` (`512+64`), **KV-B**
  `512→28672` (`64×(192+256)`), **O** `16384→6144`, plus **LM** `6144→154,880` (padded
  `155,648`, untied, no bias). The LoRA recipe is rank 16 and alpha 32, targeting
  q_a/q_b/kv_a/o; `kv_b`, LM, indexer, router and gate remain frozen.
- RFC #1388 WS1 requires reproducible rollout and trainer behavior under a fixed
  layout; projection GEMMs are the most frequent operators in every layer. Existing
  `det_gemm` qualification centers on Qwen3-8B (hidden 4096, vocab 151,936);
  **GLM's 6,144 hidden, MLA low-rank widths and 154,880 vocab are not yet covered**.
- Row 13 is the projection foundation for downstream rows 14 (MLA/RoPE), 23
  (dense/shared MLP), 27 (adapter gradients) and 28 (vocab selected logp); its nature
  is **Reuse / qualify**, with no kernel changes by default.

## 2. Task

| Acceptance | Contract |
| --- | --- |
| **Projection dimensions** | All 6 projections follow the §2.2 table: `[N,K]` weights (HF/Megatron native), `[M,K]→[M,N]` outputs, `dX [M,K]`; no bias; BF16 input / FP32 accumulation / BF16 output |
| **Intermediate outputs + input gradients** | Compare forward output and `dX` for every projection; upstream gradients are random BF16 (not all ones); `dW` is not a required gate for this row (base weights are frozen; adapter gradients belong to row 27) |
| **WS1 precision** | Execute in BF16, reference/accumulation in FP32, TF32/autocast off; thresholds are read only from `ws1.json`: BF16 output paths use `forward_accuracy/reduction/bfloat16` (`atol=5e-2, rtol=2e-2`) and `gradient_accuracy/reduction/bfloat16` (`atol=1e-1, rtol=2e-2`); the FP32 output path `TritonLMHeadOp.forward_fp32/prepared` uses `forward_accuracy/reduction/float32` (`atol=1e-4, rtol=1e-4`) vs `NativeLMHeadOp.forward_fp32` (BF16 input); `det_gemm` actually rounds FP32 leaves to BF16 tree nodes (§2.4/R3) |
| **Invariance** | Every row of output and `dX` is **raw-bit identical** under M / chunk / reorder / padding / restrided views (`bits_equal`, distinguishing `+0/-0` and NaN payloads, supporting float32/bf16; no `allclose`) |
| **Batch rows** | `M_DECODE_ROWS={1,2,8,16,31,32,64,127,128,129}`, `M_PREFILL_ROWS={256,512,1024,2048,4096}`; LM accuracy uses a small-M subset (full-vocab gold cost ∝ M·V·H), while large M is covered for invariance by `differing_in_batch` |
| **Tiling / split** | Triton leaf configs and fused/legacy schedules are raw-bit equal; N column splits (SM90 shard `N%64=0`), tree-path K/N splits TP2 (TP4/8 per topology; `C-NAIVE-TREE` LM dX only TP2/TP4, TP8 excluded due to path switch) are raw-bit equal; non-tree FP32/block K splits are not applicable; unaligned/left-fold splits must compare unequal (negative control); unknown split/backend fails closed |
| **LM specifics** | `det_gemm_linear` training projection + `SM90LMHeadOp` + `TritonLMHeadOp` (BF16/FP32/prepared); real 154,880 and padded 155,648; forward real columns are raw-bit equal between real and padded weights; `dX` uses each real/padded reduction gold; prepared vs unprepared are raw-bit equal; padding columns are excluded from accuracy |
| **Hardware / stages** | Target **1× H20 96GB / SM90**; CUDA first (`cuda` + `triton` profiles on the same host); ROCm gfx942/gfx950 next with separate evidence, and no cross-vendor bitwise claims |
| **Negative controls** | dtype/shape/device rejection; CUDA empty M=0 returns empty shapes without launching; non-contiguous inputs; SM90 `det_gemm_linear(out=...)` rejection; missing extension/SM90 symbol/non-Hopper rejection; cublaslt missing startup env rejection; comparator single-bit perturbation negative controls |

## 3. Plan

- **Baseline fact (important)**: `det_gemm` uses a BF16 K-tree (leaves of 32 or
  element-midpoint ≤32, tree nodes rounded to BF16), not a single FP32 rounding; CUDA
  SM90 and the existing `DetGemmTreeReferenceOp` are **leaf-space 32-wide**; Triton and
  CUDA naive use **element-midpoint** (K=6144→24-wide, K=576→18-wide,
  K=154880→18/19-wide), and the two are not bitwise equal on non-power-of-two K.
  **LM `dX` reduces over K=154,880 > the `TREE_DEPTH=10` limit of 32,768**, so on H20
  it automatically falls back to the naive scalar kernel (still strictly
  deterministic, not cuBLAS), requiring element-midpoint gold and a separately listed
  risk.
- **Select gold by path** (path IDs in design §2.4): `C-SM90-TREE` (SM90 leaf-space)
  uses existing `DetGemmTreeReferenceOp`; `C-NAIVE-TREE` (LM dX) and `T-TREE` (Triton
  tree) use the new `ElementSplitTreeReferenceOp`; `C-LMHEAD-BLOCK`
  (`SM90LMHeadOp.forward`) and `T-LMHEAD-FP32` (`TritonLMHeadOp.forward_fp32`/prepared,
  FP32 output) use `NativeLMHeadOp.forward_fp32` (BF16 tolerance for the former, FP32
  `1e-4/1e-4` for the latter); `T-LMHEAD-BWD-FP32` (`TritonLMHeadOp.backward` dX,
  single FP32 rounding) uses the `NativeLMHeadOp` FP32 VJP; `TritonLMHeadOp` BF16
  forward uses the element tree. Every path also records an FP32 reference diagnostic,
  while the gate uses the corresponding same-topology gold + WS1 contract tolerance;
  **tree-aligned K/N split positives apply only to tree paths**, and non-tree
  FP32/block paths are covered by row/column/repeat invariance. No claim of CUDA vs
  Triton cross-backend bitwise equality.
- **Changes (no kernel changes by default)**:
  - `rl_engine/reference/gemm/det_gemm.py`: add standalone `ElementSplitTreeReferenceOp`
    (element-midpoint K-tree reference);
  - `rl_engine/validation/operators/glm54_projection.py`: GLM dimension constants,
    projection table, M/seed/input construction and gold selection; reusable
    qualification harness logic lives alongside it in
    `rl_engine/validation/operators/glm54_projection_qualification.py`;
  - `tools/validation/operators/check_glm54_projection_gemm.py`: **the only required
    GPU qualification command** (writes JSON evidence: environment, accuracy,
    invariance, tiling/split, LM real/padded, negatives, pending), kept as a thin CLI
    wrapper over the library harness;
  - `tests/ops/gemm/test_glm54_projection_gemm.py` +
    `tests/validation/operators/test_glm54_projection_harness.py`: CPU contract/reference/
    negative tests + small GPU smoke set; heavy matrices only in the CLI;
  - Update the GLM qualification section in `docs/operators/det-gemm.md` and
    `lm_head.md` when implementing the PR.
- **Reuse existing code**: `det_gemm_linear` / `det_gemm_linear_input_gradient` /
  `DetGemmOp`; `SM90LMHeadOp`, `TritonLMHeadOp`, `NativeLMHeadOp`;
  `validation/common/batch_invariance.py` (`bits_equal`, `RowwiseCase`,
  `differing_*`); `contracts/numerical.py`, `ws1.json`, `accelerator.py`.
  Do not modify Qwen3 WS1 manifests or default dimensions (do not pollute existing
  Qwen3-8B qualification).
- **H20 verification**: `RL_KERNEL_DET_GEMM_BACKEND=sm90 python tools/validation/operators/check_glm54_projection_gemm.py
  --device cuda --candidate both --output reports/experiments/glm54-projection-gemm/h20_qualification.json`
  plus existing det_gemm/lm_head/SM90/batch_invariance regressions; record GPU, driver,
  CUDA runtime, PyTorch, Triton, Python, extension SM90 flags, environment variables,
  and git SHA; list ROCm/unrun items as pending. PR base `main`, link issue #1388,
  attach commands/results/environment/evidence and DCO, and state clearly that row 13
  passing does not mean the full WS1 chain passes.
- **Pending owner/maintainer confirmations**: R1 per-path gold vs unified 32-wide tree;
  R2 accept the LM `dX` naive fallback vs extending the SM90 K limit first; R3 the
  det_gemm exception/comparator contract in WS1 standard §9.2–9.4; R4 which LM
  projection implementation paths are required; R5 padded vocab 155,648 alignment
  with the 04 fixture; R6 LoRA rank 16 boundary with row 27; R7 whether
  `cublaslt_nosplitk` is required; R8 H20 environment and extension availability; R9
  LM small-M accuracy subset; R10 tiling scope given the fixed SM90 tile size; R11
  input distribution; R12 implementation schedule and 04 dependency.

---

**Review status**: this one-pager and
[`glm54-projection-gemm-design.md`](glm54-projection-gemm-design.md) went through
zero-context independent review (`deepseek-flash` / effort `max`); after passing, they
were frozen for owner confirmation and did not proceed to implementation before
confirmation. Review records are in
[`glm54-projection-gemm-review-log.md`](glm54-projection-gemm-review-log.md).
