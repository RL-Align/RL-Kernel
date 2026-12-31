# Zero-context review · Round 2

Review basis: this task's requirements (all A/B/C clauses) +
`docs/architecture/glm54-projection-gemm-design.md` +
`docs/architecture/glm54-projection-gemm-onepager.md`

Scope statement: this round read only the task requirements and the two design files
above; it did not read repository code, tests, git history, other documents or prior
review records, and did not modify the design files.

## Blocking issues

### B1. P5 O projection `dX` reduction dimension and leaf count are wrong (§3.2 line 215; §4.3.4 T5 lines 504–505, 511)

- Corresponding requirements: C.2 self-consistency and feasibility (dimensions/formulas/
  shapes, including forward and `dX` reduction dimensions); A3 input gradients; T5
  split policy.
- Design locations: §3.2 path table line 215; §4.3.4 T5 lines 504–505; line 511.
- Issue: §2.2 table line 84 gives P5 O weights `[N,K]=[6144,16384]`, forward input
  `[M,16384]`, output `[M,6144]`, `dX [M,16384]`; therefore for
  `dX = dY[M,6144] @ W[6144,16384]` the reduction dimension should be `N_out=6144`,
  `K/32=192`, and SM90 leaf count 192. But:
  - §3.2 line 215 writes P1–P5 `dX` reductions as
    `{2048,16384,576,28672,16384}` (fifth entry 16384) and K/32 as
    `{64,512,18,896,512}` (fifth entry 512);
  - §4.3.4 T5 line 504 likewise writes `N_out ∈ {2048,16384,576,28672,16384}`;
  - §4.3.4 T5 line 511 writes O `dX` leaf count as 512.
  The correct values are 6144, 192, 192 respectively.
- Why blocking: this is a direct mathematical error in the P5 input-gradient reduction
  dimension and gold/partial shapes. Implementing literally would use the wrong
  reduction length, incompatible with P5 `dX [M,16384]`, or generate wrong split/leaf
  configurations; the A3/A5 P5 `dX` evidence chain cannot hold. (The TP2/TP4/TP8
  conclusions remain valid because 192 is divisible by 2/4/8, but the numbers, gold
  shape and split parameters must be corrected consistently.)
- Required fix: change P5 O `dX` reduction/leaf counts in §3.2 line 215, §4.3.4 T5
  line 504, and line 511 to 6144/192/192; self-check all `N_out`, `K_in`, `K/32`, leaf
  counts and partial shape lists for P1–P5 and P6.

### B2. `C-NAIVE-TREE` LM `dX` gold transpose notation conflicts with the rest of the document (§2.4 line 148; compare §2.2 line 85, §3.2 line 149, §2.4 line 152, §4.2 line 287)

- Corresponding requirements: C.2 self-consistency and feasibility (formulas/shapes);
  C.3 evidence chain; A3/A6 input gradient gold.
- Design locations: §2.4 path table `C-NAIVE-TREE` row line 148; compare §2.2 line 85,
  §3.2 line 149, §2.4 line 152, §4.2 line 287.
- Issue: line 148 writes `ElementSplitTreeReferenceOp` computing LM `dX` with
  "`dY, W^T`". Under the document's own §2.2 native `[N,K]` convention, LM weights are
  `W=[V,H]`, so `dX = dY[M,V] @ W[V,H]` should pass `(dY, W)`; passing `W^T=[H,V]` is
  incompatible with `dY`'s V dimension and directly contradicts §3.2 line 149
  `_triton_tree_gemm(dY, W)`, §2.4 line 152 `dY.float() @ W.float()`, and §4.2 line 287
  reference operator interface `a [M,K]`, `b [K,N]`. If the intent was to define `W` as
  the mathematical forward matrix `[H,V]`, then the `W.t()`/`W` notation on the same
  table lines 149, 152 is reversed and still undefined/self-contradictory.
- Why blocking: `C-NAIVE-TREE` is the only CUDA gold for P6 LM `dX` (including
  `det_gemm_linear_input_gradient` and `SM90LMHeadOp.backward`); the wrong transpose
  makes the reference shape wrong or errors directly, invalidating the A3/A6 LM `dX`
  precision gate and evidence chain.
- Required fix: unify the weight symbol convention and change line 148 to `(dY, W)`
  (native `[N,K]` weights are exactly `[K_reduction, N_out]` here); explicitly state in
  §4.2/§2.4 that forward uses `(x, W^T)` and `dX` uses `(dY, W)`, and self-check other
  reference operator call directions.

### B3. A5/T5 claim `T-LMHEAD-BWD-FP32` is covered by T4 output-column splitting, but T4 does not define that path (§2.3 A5 line 114; §4.3.4 T5 lines 487–490; §4.3.4 T4 lines 466–471; §4.4 line 601)

- Corresponding requirements: C.1/C.3 split/tiling coverage and input-gradient evidence
  closure; A5 (non-tree paths covered by row/output-column/repeat-run raw-bit
  invariance); A3 `T-LMHEAD-BWD-FP32`.
- Design locations: §2.3 A5 line 114; §4.3.4 T5 lines 487–490; §4.3.4 T4 lines 466–471;
  §4.4 T4 row line 601.
- Issue: T5 lines 487–490 explicitly claim `C-LMHEAD-BLOCK`, `T-LMHEAD-FP32`,
  `T-LMHEAD-BWD-FP32`, and `C-CUBLASLT` are covered by "A4 row invariance, T4
  output-column splitting and `differing_between_runs`"; but T4 lines 466–471 actually
  list only `C-SM90-TREE`/`T-TREE` `det_gemm_linear` forward, `C-LMHEAD-BLOCK`
  (`SM90LMHeadOp.forward`), `T-TREE` `TritonLMHeadOp.forward`, and `T-LMHEAD-FP32`
  `forward_fp32`/prepared, with **no** `T-LMHEAD-BWD-FP32` (`TritonLMHeadOp.backward`
  `dX`) and no `dX` output-column splitting; §4.4 T4 row is the same. `C-CUBLASLT` is
  at least mentioned separately in T7 lines 546–552 as reusing T4 N splitting, while
  `T-LMHEAD-BWD-FP32` has no corresponding coverage definition at all.
- Why blocking: after the A3/A5-required `T-LMHEAD-BWD-FP32` path is explicitly
  excluded from non-tree K splitting, it has neither output-column split raw-bit check
  nor other tiling/split variant definition; T5's "covered" claim does not hold, which
  is a missed key acceptance point and an evidence-chain gap.
- Required fix: add a `T-LMHEAD-BWD-FP32` `dX` output-column (hidden dimension `N=6144`,
  2/4 shards) raw-bit split test in T4 (and write it in §4.4 T4 row), or modify A5/T5 to
  explicitly give an alternative split/tiling coverage and rationale for that path; also
  clarify whether `C-CUBLASLT` is formally included in T4 (or only covered by its T7), to
  avoid again claiming coverage without a defined test.

## Non-blocking suggestions

1. **Realign T1's M subset and LM cost contract**: §4.3.4 T1 line 432 and §4.4 T1
   line 598 uniformly use `M ∈ {1,8,64,256}` for T-TREE, but §4.3.1 lines 335–337, 345
   and §4.4 lines 587, 590, 593 limit P6/TritonLMHeadOp to `M ≤ 64` (§3.2 lines 243–250
   explain the high per-row workspace cost). Suggest clarifying whether T1's M=256
   applies only to P1–P5 while P6/LM remains ≤64; also T3's O projection `M=4096` far
   exceeds the workspace trigger threshold (`node_count=1023, N=6144` exceeds 128M at
   `M≥22`), so a smaller M can reduce verification time.
2. **Determinism of negative-control construction**: T5 lines 524–530's 8-way left-fold
   negative control says "select multiple seeds/adversarial inputs if necessary"; suggest
   pre-constructing synthetic partials provably producing different BF16 rounding (or
   explicitly fixing a seed and recording why it falsifies the check), avoiding the
   appearance of tuning until it passes; also `K1=⌊0.3K⌋` does not satisfy `K%32=0` for
   most GLM K and may switch to the naive path, conflicting with "ensure differences
   come from merge order/splitting rather than a path switch"; suggest using only
   path-preserving left-fold, or explicitly asserting path consistency and excluding
   path-switch samples.
3. **RFC §4 strict-mode evidence fields**: §4.2 JSON schema invariance rows currently
   list only `variant/M/mismatches/passed`. Suggest explicitly recording and asserting
   `N > 0` (avoiding vacuous empty-tensor passes), `mismatches = 0/N`, `mean/max abs
   diff = 0`, and the first differing `(row,col)`; accuracy rows should explicitly
   include `comparison_lhs_role`, `comparison_rhs_role`, and tolerance resolution values
   to fully match RFC §4 strict/agreement evidence.
4. **LM gold memory/time estimate**: P6 CUDA forward `M=512` uses `DetGemmTreeReferenceOp`
   (leaf-space 192 leaves, 383 nodes; if the reference implementation also retains
   `[192,512,154880]`-scale leaves or tree intermediates, BF16/FP32 could reach tens of
   GB) with no memory estimate in R9. Suggest stating whether gold is computed row-chunked
   and recording peak memory, and if necessary limiting that M or adding a row-chunked
   gold path.
5. **Synchronize one-pager and design commands**: onepager lines 108–110's H20 command
   lacks the `RL_KERNEL_DET_GEMM_BACKEND=sm90` prefix, while design §4.6 lines 663–665's
   main command explicitly has it (lines 688–690 also require the main evidence to
   resolve to `sm90`). Suggest adding the same environment variable to the onepager to
   avoid operators accidentally using `auto`/cublaslt; also suggest locally rendering to
   check Mermaid subgraph links and `&` labels.
6. **Symbol and T2/T5 detail clarifications**: §2.2 uses symbol `V` for both `Dv = 256` (V head dim)
   and `V = 154,880`; suggest distinguishing vocab from V-head-dim; T2 lines 441–444's
   ragged `M=3,N=37` suggests explicitly comparing only valid `(leaf,row,col)` or
   initializing padding areas first, avoiding uninitialized workspace padding affecting
   raw-bit comparison; when T5 involves padded LM `dX`, suggest stating that dY padding
   columns are zeroed and where results are recorded.
7. **Accuracy of background sources**: §1.1 lines 28–31 add "256 experts top-8 MoE plus
   1 shared expert", beyond the task's provided "first 3 layers dense, following 75 layers
   MoE; information outside demo has limited relevance to this row". If this comes from
   RFC §2/Miles docs, suggest precisely citing the source location or trimming to facts
   relevant to this row's acceptance, avoiding disputed background assertions.

## Conclusion

`changes required`

There are 3 blocking issues (P5 `dX` reduction/leaf count error, LM `dX` gold transpose
notation self-contradiction, and `T-LMHEAD-BWD-FP32` T4 output-column coverage claim
inconsistent with actual test definitions). After fixing the above blockers and
self-checking full-document consistency, the design may be resubmitted for Round 3
review.
