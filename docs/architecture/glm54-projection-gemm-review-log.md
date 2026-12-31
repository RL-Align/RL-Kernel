# GLM-5.4 `projection_gemm` design zero-context review log (RFC #1388 work item 13)

| Item | Value |
| --- | --- |
| Reviewed artifacts | `docs/architecture/glm54-projection-gemm-design.md`, `docs/architecture/glm54-projection-gemm-onepager.md` |
| Review method | Independent zero-context worker per round (new session; given only the task requirements + the two design files; did not read repository code/tests/git/prior review records) |
| Model / effort | `deepseek,deepseek-flash` / `max` (Orca `worker-start --agent claude --model 'deepseek,deepseek-flash' --effort max`) |
| Output format | `## Blocking issues` / `## Non-blocking suggestions` / `## Conclusion` (`passed` or `changes required`) |
| Round limit | At most 5 rounds; re-review only after fixing blockers/important issues; **pass (0 blockers) freezes and stops**, and non-blocking suggestions are not folded into the main draft |
| Raw records | `reports/experiments/glm54-projection-gemm/reviews/round-01.md`, `round-02.md`, `round-03.md` |
| Final status | **Round 3 conclusion "passed" (0 blockers), frozen and stopped; 3 rounds total, within the 5-round limit** |

---

## 1. Round summary

| Round | Time (local) | Review worker (dispatch / task) | Blockers | Non-blocking | Conclusion | Record |
| --- | --- | --- | ---: | ---: | --- | --- |
| Round 1 | 2026-12-24 18:37 | `ctx_4cfe41ffdb27` / `task_dabca611c787` | 3 | 8 | Changes required | [`round-01.md`](../../reports/experiments/glm54-projection-gemm/reviews/round-01.md) |
| Round 2 | 2026-12-24 18:59 | `ctx_00f1d833baa1` / `task_885bc35ce2d9` | 3 | 7 | Changes required | [`round-02.md`](../../reports/experiments/glm54-projection-gemm/reviews/round-02.md) |
| Round 3 | 2026-12-24 19:07 | `ctx_66b0b90e46ea` / `task_0e14eb77b212` | 0 | 7 | **Passed** | [`round-03.md`](../../reports/experiments/glm54-projection-gemm/reviews/round-03.md) |

### Round 1 — conclusion: `changes required` (3 blockers / 8 non-blocking)

**Blocking issues and fixes:**

1. **Triton LM `dX` path/arithmetic topology mixed**: the document contained both the
   `TritonDetGemmOp` / `_triton_tree_gemm` element-midpoint tree dX (LM projection)
   and the `TritonLMHeadOp.backward` single-FP32-rounding non-tree dX; T1/T5 did not
   distinguish them, and `TritonLMHeadOp.backward` was incorrectly given BF16 tree
   partial-sum positive cases.
   - Fix: added §2.4 "path IDs, arithmetic topology and precision gold" table,
     separating `C-SM90-TREE`, `C-NAIVE-TREE`, `T-TREE`, `C-LMHEAD-BLOCK`,
     `T-LMHEAD-FP32`, `T-LMHEAD-BWD-FP32`, and `C-CUBLASLT`; T1/T5 now bind only to
     explicitly listed tree paths; non-tree FP32/block-path K/reduction splits are
     explicitly excluded and covered instead by row/output-column/repeat invariance;
     §3.2, §4.3.1 and the one-pager were synchronized.
2. **Split positives triggered execution path switches**: (a) TP8 splitting of
   `SM90LMHeadOp.backward`/LM dX made partial K=19,360 (padded 19,456) ≤32,768,
   switching from the naive element tree to the SM90 leaf-space path; (b) equal N
   splitting for P3 `N=576` produced 288/144, violating `N%64=0`, so the SM90 path
   condition failed.
   - Fix: T5 explicitly limits `C-NAIVE-TREE` to TP2/TP4 and excludes TP8 due to the
     path switch; T4 requires SM90 shard `N_shard%64==0` (P3 uses `256+320` or
     `128+128+128+192`); every split partial records and asserts the actual
     backend/path.
3. **`TritonLMHeadOp.forward_fp32` / prepared lacked precision pass criteria**: the
   document did not state BF16/FP32 input/output, gold, or `resolve_tolerance` key,
   and "optional diagnostic" conflicted with A6 required coverage.
   - Fix: §2.4/§2.3 A2/§4.3.1 explicitly make `T-LMHEAD-FP32` a required path: BF16
     hidden/weight input, FP32 output, `NativeLMHeadOp.forward_fp32` gold, tolerance
     key `forward_accuracy/reduction/float32` (`atol=1e-4, rtol=1e-4`);
     `SM90LMHeadOp.forward_fp32` remains an optional diagnostic; A7 clarifies input
     dtype rejection scope.

### Round 2 — conclusion: `changes required` (3 blockers / 7 non-blocking)

**Blocking issues and fixes:**

1. **P5 O `dX` reduction/leaf count wrong**: O weights are `[N,K]=[6144,16384]`, so
   `dX` reduction should be `N_out=6144` with 192 leaves; §3.2/T5 mistakenly wrote
   16384/512.
   - Fix: §3.2 P1–P5 dX rows, T5 `N_out` set, and TP4/TP8 examples were all corrected
     to `{2048,16384,576,28672,6144}` / `{64,512,18,896,192}`, giving O dX leaf=192.
2. **`C-NAIVE-TREE` LM dX gold transpose notation wrong**: written as `(dY, W^T)`,
   conflicting with the native `[N,K]` convention, `dx=dY W`, and T-TREE `(dY, W)`.
   - Fix: §2.4 adds weight/reference calling conventions (forward `(x, W^T)`, dX
     `(dY, W)`), changes the `C-NAIVE-TREE` gold to `(dY, W)`, and synchronizes the
     §4.2 reference operator interface.
3. **`T-LMHEAD-BWD-FP32` claimed covered by T4 but T4 did not define it**:
   - Fix: T4 was extended to "output-column splitting (forward N + dX output
     columns)", adding `T-LMHEAD-BWD-FP32` dX output columns (hidden 6144, 2 shards
     3072+3072 / 4 shards 1536×4) and `C-NAIVE-TREE` dX output-column raw-bit splits;
     the optional `C-CUBLASLT` scope in T7/T4 is explicit (if cuBLASLt changes its
     algorithm with N, record it as a limitation instead of applying tree
     conclusions); §4.4 T4 row was synchronized.

**Non-blocking suggestions handled**: Round 2's factual/consistency suggestions
(T1/T3 M and cost, negative-control construction, RFC §4 evidence fields
`N>0/mismatches`, LM gold row-chunked memory, one-pager
`RL_KERNEL_DET_GEMM_BACKEND=sm90` prefix, `V` symbol distinction, T2 ragged workspace
zero initialization, T5 padded dY zeroing) were folded into the Round 3 design while
fixing the blockers.

### Round 3 — conclusion: `passed` (0 blockers / 7 non-blocking)

The reviewer confirmed that the design fully covers the background, the six GLM
projection dimensions with forward/`dX` acceptance, batch rows/tiling/split policy
variants, WS1 precision contract, CUDA first / ROCm next, H20 environment and command
plan, PR/issue #1388 §7 rules, risks and pending confirmations, and the one-pager;
dimensions, path selection, tree topology and split alignment are self-consistent, the
positive/negative cases and evidence chain close, and scope and ownership boundaries
are clear.

Round 3 non-blocking suggestions (**frozen per the rule, not folded into the main
draft; left for optional absorption during implementation**):

1. §2.1 `dW` reference points to §4.5 but should be §4.3.6/§4.4;
2. T5 negative-control wording: clarify that the 8-way left-fold is a pre-constructed
   partial merge-order negative control, and that paths supporting only TP2 (such as
   KV-A dX) cannot prove left-fold using two-way partials;
3. explicitly state the Triton backend M limit for §4.3.2/§4.4 P1–P5 row invariance;
4. on CLI preflight failure, write the JSON containing `failures`/`pending` before
   `exit 1`;
5. clarify A2(b) candidate/gold wording and explicit dtype/tolerance resolution fields
   in JSON;
6. split the K%32=0 and output N%64=0 conditions in the T5 TP8 exclusion rationale
   (19360 is not a multiple of 64);
7. minor terminology/boundary clarifications (weight padding rows vs logits padding
   columns; add row 12/WS2 to §4.5 "explicitly out of scope"; map JSON
   accuracy/invariance to RFC §4 agreement/replay terminology).

---

## 2. Conclusion summary

- **Review closure**: 3 rounds total (limit 5); Round 1 -> Round 2 -> Round 3 (passed).
  **Frozen and stopped at Round 3**; Round 3 non-blocking suggestions were not folded
  into the main draft.
- **Final design status**: `passed`; the design document and one-pager are frozen,
  pending owner confirmation of the §5 R1–R12 items before implementation.
- **Outstanding items**: all are environment/contract/scope confirmations (§5 R1–R12)
  and do not block the design; Round 3's 7 non-blocking suggestions remain for optional
  absorption during implementation.
- **No implementation code was modified in this round; no commit, push, PR, or GitHub
  comment was made.**
