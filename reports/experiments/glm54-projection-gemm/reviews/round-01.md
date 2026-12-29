# Zero-context review · Round 1

Review basis: this task's requirements +
`/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-design.md` +
`/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-onepager.md`

Scope statement: this round read only the task requirements and the two design files
above; it did not read repository code, tests, git history, other documents or prior
review records, and did not modify the design files.

## Blocking issues

1. **Triton LM `dX` arithmetic topology is mixed, A5/A6 split positives contradict
   §2.4/§3.2, and the acceptance contract for non-tree paths is undefined.**
   - Corresponding requirements: A6 requires covering `TritonLMHeadOp` forward/`dX`; A5
     requires raw-bit equality for output and `dX` split-policy positives and unequal
     negative controls; the review focus requires path/backend and arithmetic topology
     to be consistent throughout, without describing one path as another arithmetic
     topology.
   - Design locations: design §2.4 table (line 154, `TritonLMHeadOp.backward` `dX`
     row), §3.2 table (lines 211, 214) and workspace paragraph (line 237
     `node_count=16383`), §4.3.4 T5 (lines 437–440, 443–444); T1 (lines 393–400) also
     mixes "P1–P6 `dX` + `_triton_tree_gemm`".
   - Issue: the document gives two different Triton LM `dX` paths: a) training-side
     `det_gemm_linear_input_gradient` / `TritonDetGemmOp` LM projection `dX`, which
     belongs to the Triton element-midpoint tree (§3.2 line 211 K set includes
     154,880, with workspace `node_count=16383`); b) `TritonLMHeadOp.backward` `dX`,
     explicitly written as `_triton_gemm(..., output_dtype=float32)` /
     `_triton_gemm_fp32` "single FP32 rounding" and "different from the tree path: no
     BF16 tree intermediate rounding" (lines 154, 214), with `NativeLMHeadOp` FP32 VJP
     as gold. But T5 writes "for P1–P6 `dX` (including LM `dX` element tree) ... partial
     `dX` BF16 addition ... requires raw-bit equality with full `dX`. Triton `dX`
     (element tree) is also verified", without excluding b); if BF16 tree partial-sum
     positives are applied literally to `TritonLMHeadOp.backward`, that assertion
     conflicts with "single FP32 rounding, no BF16 tree" and is unsatisfiable, and gold
     selection should be the specified path's Native FP32 VJP rather than
     `ElementSplitTreeReferenceOp`. If the author intended T5 to apply only to tree
     paths, then §3.2 lines 211/237 and T5's "Triton `dX` (element tree)" wording still
     mix the paths, and give no A5 split-policy determination (or explicit
     not-applicable reason) for the required A6 path b).
   - Why blocking: A6 explicitly requires that path to qualify, while A5 requires `dX`
     split-policy evidence; the current wording cannot satisfy both and contains an
     arithmetic topology error describing a non-tree path as an element tree, so the PR
     evidence chain cannot close.
   - Required fix: add a path table in §3.2/§4.3.4 keyed by "specific entry/op ×
     candidate backend × forward or `dX` × reduction dimension × arithmetic topology ×
     gold", clarifying the coverage of `det_gemm_linear_input_gradient` (Triton tree),
     `TritonLMHeadOp.backward` (FP32 non-tree), `SM90LMHeadOp.backward` (CUDA naive
     element tree), and `TritonLMHeadOp.forward_fp32` (non-tree); bind T1/T5
     tree-aligned/BF16 partial-sum positives only to explicitly listed tree paths; for
     non-tree FP32 paths either define a satisfiable FP32 split criterion or explicitly
     exclude them with an A5-not-applicable explanation; synchronize §3.2 row
     titles/ownership and the corresponding one-pager text.

2. **Split positives do not preserve the same execution path: the SM90 LM `dX` TP8
   positive and P3 N splitting trigger backend path switches, so the raw-bit equality
   assertion cannot hold literally.**
   - Corresponding requirements: A5 requires tree-aligned K/N splits (TP2; TP4/TP8 when
     topology permits) to be raw-bit equal to the full GEMM, and requires unaligned/
     left-fold negative controls; the review focus requires the test matrix, path
     selection, and feasibility to be self-consistent.
   - Design locations: design §3.2 (SM90 selection conditions lines 203–209; P6 LM `dX`
     naive line 210; P3 line 205), §4.3.4 T5 (lines 437–444, especially lines 443–444
     "the LM `dX` element tree's 8192 leaves support TP8 balanced splitting"), T4
     (lines 424–428, combined with §2.2 line 82 P3 weight `[576, 6144]`).
   - Issue:
     - **SM90 LM `dX` TP8**: the full reduction `K=154,880` takes the naive scalar
       element-midpoint tree because `K/32=4,840 > 1<<TREE_DEPTH=1,024`. But TP8 splits
       the reduction into 8 parts of `K=154,880/8=19,360`, which satisfies §3.2's SM90
       selection conditions: `19,360 % 32 = 0`, `K/32=605 ≤ 1,024`, output
       `N=6,144 % 64 = 0`; therefore each partial call takes the SM90 leaf-space 32-wide
       fast path instead of the full computation's element-midpoint naive tree.
       Balanced BF16 partial sums cannot be raw-bit equal to the full naive-tree output
       (similarly for padded: `155,648/8=19,456`, `K/32=608 ≤ 1,024`). TP2 (77,440,
       2,420 leaves) and TP4 (38,720, 1,210 leaves) remain on the naive path; only TP8
       switches paths, yet T5 specifically claims 8192 leaves support TP8 balanced
       splitting.
     - **P3 KV-A forward N splitting**: full `N=576` satisfies `576 % 64 = 0`, but
       splitting N equally into 2/4 gives 288/144, violating `N % 64 = 0`; partial calls
       no longer satisfy the SM90 selection condition and may fall to another path; a
       raw-bit equality assertion against the full N=576 SM90 leaf-space output then has
       no basis. Arbitrary slices across the padded boundary have the same risk (the
       boundary must remain 64-aligned).
   - Why blocking: A5's two core positives (TP8 LM `dX`, N splitting for all
     projections) would cause path switches or depend on unspecified slice boundaries;
     tests either necessarily fail or compare different arithmetic topologies and
     misjudge the result as evidence; the TP8 assertion directly conflicts with the
     document's own 32,768 limit/selection conditions.
   - Required fix: T5 must record and assert the actual backend/path for every partial
     call (or force the naive/leaf-space path in the harness); for LM `dX` TP8, either
     restrict to TP4/TP2 and mark TP8 not applicable to the SM90 naive path, or verify
     at the tree-combination layer / forced naive path, and give the padded conclusion;
     T4 must require N splits to preserve tile/path alignment (e.g. P3 uses `512+64` or
     4 parts all multiples of 64), or explicitly record path changes caused by the split
     and adjust acceptance assertions accordingly.

3. **`TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared` lack explicit precision
   pass criteria (tolerance key/determination rule), and A2/A6/§4.3.1 are inconsistent.**
   - Corresponding requirements: A6 explicitly requires covering rollout's
     `forward_fp32` / `forward_fp32_prepared`; the WS1 precision contract requires
     thresholds to come only from the contract and every acceptance point to have an
     explicit pass criterion; the review focus requires precision gold and tolerances
     and a closed evidence chain.
   - Design locations: design §2.4 (lines 122–131 tolerance list, line 153
     `forward_fp32` gold row), A2 (line 111), A6 (line 115), §4.3.1 (lines 327–331),
     §4.3.3 (lines 381–384).
   - Issue: §2.4 only defines and references the two gate tolerances
     `forward_accuracy/reduction/bfloat16` and `gradient_accuracy/reduction/bfloat16`,
     while A2's pass criterion explicitly says "output BF16 and ... gold pass under
     `forward_accuracy/reduction/bfloat16` tolerance". But `forward_fp32` /
     `forward_fp32_prepared` candidate output is FP32 (`_triton_gemm_fp32` "single FP32
     rounding") and gold is `NativeLMHeadOp.forward_fp32` (FP32); §4.3.1 also lists
     them in the precision matrix without stating which `resolve_tolerance` key,
     tolerance values, or bitwise/raw-bit rule applies. Prepared vs unprepared raw-bit
     equality only covers self-consistency and cannot replace the precision judgment
     against gold. In addition, §4.3.1 line 326 marks `forward_fp32` "optional
     diagnostic", inconsistent with A6's required coverage and §4.3.1's precision
     matrix.
   - Why blocking: an A6-required path has no adjudicable pass criterion or threshold
     source; A2's "output BF16" gate does not cover FP32 output, so the acceptance table
     itself cannot decide passed/failed for this path, and the evidence chain fails.
   - Required fix: in §2.4/§4.3.1/A2/A6 explicitly state for
     `TritonLMHeadOp.forward_fp32` and `forward_fp32_prepared`: input dtype (BF16 input
     internally cast to FP32, or FP32 input), gold (`NativeLMHeadOp.forward_fp32` or a
     specified FP32 formula), the exact `resolve_tolerance` key and thresholds (if the
     contract has no matching key, explain extending the contract or using a
     reproducible raw-bit/FP32 check with rationale), and its relationship to the
     prepared/unprepared raw-bit equality check; if it is truly diagnostic only, then
     consistently downgrade it to diagnostic in A6/precision matrix/one-pager, not
     required in one place and optional in another. Also clarify whether A7's
     "`TritonLMHeadOp` rejects non-BF16" refers only to the BF16 `forward` path, to avoid
     conflicting with the `forward_fp32` path input dtype.

## Non-blocking suggestions

1. **A1/one-pager "FP32 accumulation" wording**: A1 (line 110) and one-pager §2 write
   "BF16 input / FP32 accumulation / BF16 output", while §2.4 (lines 135–141) explicitly
   states that `det_gemm` actually "accumulates FP32 leaves then rounds to BF16, adds tree
   nodes in FP32 then rounds to BF16", not a single-rounding FP32 accumulation; R3 also
   records the known difference from contract §9.2. Suggest changing A1/one-pager wording
   to "BF16 I/O, FP32 leaf accumulation + BF16 tree node rounding (see §2.4/R3)" or
   explicitly stating A1 describes the contract target while the actual gate uses the
   §2.4 same-topology gold, avoiding literal conflict with §2.4.
2. **Test matrix detail alignment**: T4/T5 do not state the M and seed used (default 123
   is inferable, but T4 only says Triton LM small-M subset and T5 does not specify M);
   suggest stating M/seed in T4/T5 and whether LM padded weights are included. Also
   §4.3.2 line 352 uses `{64,257}` for P6 `dX` chunk/reorder and `{64,257}` for LM
   head, while §4.3.2 lines 348–349 and §4.4 lines 510–511 write the related
   row-invariance upper bounds as `256`/`64`; §4.4 line 511's Triton LM head set
   `{1,2,8,16,32,64}` vs "up to 64" also omits 31. Suggest uniformly stating "boundary
   chunk/reorder cases may slightly exceed the normal row-invariance upper bound" and
   unifying the lists.
3. **Padding-column zero-output assertion**: §4.3.3 line 372 "if padding-row weights
   are zero, additionally check padding-column outputs are finite/zero (+0 without
   bias)" does not guarantee `+0` under IEEE semantics: if input `x` is all negative,
   products with zero weights are `-0` and the reduction may yield `-0`, while
   `bits_equal` distinguishes `+0/-0`. Suggest checking numeric zero (accepting `±0`) or
   explicitly stating the input/sign premise, rather than declaring raw-bit `+0` for
   padding columns.
4. **SM90LMHeadOp grid-limit number**: line 233 writes `M ≤ 13,864` for `V=154,880`;
   under `M*V ≤ INT_MAX=2,147,483,647`, `13,865 × 154,880 = 2,147,411,200` is still
   valid and `13,866` is the first to exceed, so the limit should be `13,865` (padded
   `155,648` gives `13,797`). This is a conservative arithmetic description; suggest
   correcting it so the evidence table is precise.
5. **Add "extension build flags" to the H20 environment schema**: A8 (line 117) requires
   recording extension build flags, but §4.6's environment field list (lines 555–568)
   only has `extension_available` / `det_gemm_sm90_compiled` booleans and no actual
   build flags/arch/build information. Suggest explicitly adding actual values such as
   `KERNEL_ALIGN_DET_GEMM_SM90` (or equivalent switch), `TORCH_CUDA_ARCH_LIST`/arch,
   extension build SHA or build-log summary to JSON `environment` and the PR body; and
   state in command 2 whether `RL_KERNEL_DET_GEMM_BACKEND=sm90` is set or preflight
   verifies `auto` resolution.
6. **T2 `n_fastest` workspace comparison contract**: T2 (lines 404–412) requires leaf
   workspaces for different `_TreeLeafConfig`s (including `n_fastest=False/True`) to be
   "raw-bit equal". If `n_fastest` changes workspace stride/layout, directly comparing
   raw tensor bytes may fail due to layout rather than value; suggest normalizing to the
   same logical layout/index order before comparison, or comparing corresponding
   `(leaf_id, M, N)` values, and recording the actual layout.
7. **Negative-control and naming consistency**: T5 negative-control `K` split by
   0.3/0.7 must specify integers and remain executable; to prove inequality comes from
   split arithmetic/reduction order rather than falling into another backend, prefer
   the same aligned chunk shape as positives and only change merge order to 8-way
   left-fold, recording the actual backend/path of each call (the 0.3/0.7 case can be
   an extra demonstration). Also §2.4 line 154 `_triton_gemm(..., output_dtype=float32)`
   and §3.2 line 214 `_triton_gemm_fp32` have inconsistent names; unify them and state
   whether they are the same entry point.
8. **TP4/TP8 examples and element-tree ownership clarification**: T5's example "K=576's
   18 leaves only support TP2" is the SM90 leaf-space leaf count; the Triton
   element-midpoint tree has 32 leaves at K=576 and theoretically supports TP4/TP8.
   Suggest labeling the example "SM90 leaf-space; Triton element tree is judged
   separately by its leaf count", and adding an explicit decision on whether Triton P3
   `dX` is included in TP4/TP8.

## Conclusion

Changes required
