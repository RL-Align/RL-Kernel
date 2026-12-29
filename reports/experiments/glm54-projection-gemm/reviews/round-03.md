# Zero-context review · Round 3

Review basis: this task's requirements + the two design file paths
- `/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-design.md`
- `/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-onepager.md`

Scope statement: this round read only the task requirements and the two design files
above; it did not read repository code, tests, git history, other documents or prior
review records, and did not modify the design files.

## Blocking issues

None.

## Non-blocking suggestions

1. **Cross-reference fix (design §2.1)**: the `dW` regression is written as "§4.5", but
   the actual content is in §4.3.6 "existing regressions"/§4.4 matrix; §4.5 is
   "implementation steps and do/don't". Suggest pointing to §4.3.6 to avoid a dead
   jump. Does not affect content.
2. **T5 negative-control path arity wording (design §4.3.4 T5 negative controls)**:
   suggest clarifying that "8-way left-fold" is a merge-order negative control on
   pre-constructed partials, and that it also covers paths supporting only TP2 (e.g.
   C-SM90-TREE P3 KV-A dX): two-way merge is identical to the balanced tree, so actual
   two-way partials cannot demonstrate left-fold inequality. Current wording has both
   "exactly the same aligned shard shapes as positives" and "pre-constructed partials",
   which may mislead readers into thinking every path actually runs 8-way. Also suggest
   spelling out the boundary "non-tree boundary splits are not used as raw-bit negatives
   because of path switches".
3. **P1–P5 row-invariance backend applicability (design §4.3.2/§4.4)**: §4.3.2's
   "P1–P5 forward/dX up to 4096" sits next to "Triton ... up to 64", making it unclear
   whether Triton P1–P5 must also run to 4096. Suggest explicitly stating each
   backend's M limit (if Triton P1–P5 also runs to 4096, explain that it triggers
   chunking via T3's `rows_per_chunk` and give approximate time/timeout policy). This is
   a clarity and executability budget issue, not changing matrix correctness.
4. **JSON output on CLI preflight failure (design §4.2/§4.6/A8)**: the design requires
   fail-closed preflight and "write missing items to JSON/PR". Suggest explicitly stating
   that on preflight failure the CLI still writes JSON containing `failures`/`pending`
   (when `--output` is specified) before `exit 1`; otherwise early exit makes the
   "write JSON then fail" order unimplementable or easy to omit.
5. **A2(b) candidate/gold wording (design §2.3 A2(b), one-pager §2 precision row)**:
   current "FP32 output path `T-LMHEAD-FP32` ... vs `NativeLMHeadOp.forward_fp32` passes
   under ..." can be read as both being candidate paths. Suggest writing explicitly
   "`T-LMHEAD-FP32` passes against `NativeLMHeadOp.forward_fp32`", and confirming the
   comparison dtype/tolerance-key resolution (candidate FP32 vs gold FP32 1e-4/1e-4) is
   explicitly recorded in JSON fields.
6. **Alignment wording in T5 TP8 exclusion rationale (design §4.3.4 T5)**:
   "V/8=19360, Vpad/8=19456 ≤32768 and 32/64 aligned": 19360 is not a multiple of 64
   (19360/64=302.5), but it satisfies SM90 reduction `K%32=0` (K/32=605≤1024), while LM
   dX output N=6144 satisfies `N%64=0`, so the "would switch to SM90" conclusion still
   holds. Suggest separating K and output N conditions to avoid reading both K values as
   64-aligned.
7. **Small terminology and boundary clarifications**:
   - Design §2.2 P6 table/notes `[155648,6144]` "real vocab columns [0,154880)" are
     actually weight real rows and logits real columns; suggest consistently writing
     "weight padding rows / logits padding columns";
   - §4.5 "explicitly out of scope" could add a line explicitly covering row 12
     (embedding/norm/residual) and WS2 (assembly-layer batch/packing/parallel layout),
     although the header, §1.1, §2.1 already give the boundary, so scope checks can be
     done in one place;
   - optional: in the JSON schema/report label `accuracy` rows as RFC §4 agreement and
     `invariance` rows as replay (or map via role fields) for item-by-item comparison
     with RFC §4 terminology.

## Conclusion

Passed (0 blockers). The design fully covers the background, six GLM projection
dimensions with forward/`dX` acceptance, batch rows/tiling/split policy variants, WS1
precision contract, CUDA first / ROCm next, H20 environment and command plan, PR/issue
#1388 §7 rules, risks and pending confirmations, and the one-pager; dimensions, path
selection, tree topology and split alignment are self-consistent, positive/negative
cases and evidence chain close, and scope/ownership boundaries are clear. All of the
above are non-blocking suggestions; per the review rule, the design is frozen on pass
and these are not required to be absorbed into the main draft.
