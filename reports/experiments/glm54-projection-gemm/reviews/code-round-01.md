# 零上下文代码审阅 · Round 1

审阅对象：实现 commit `bb2884cc`（diff 基线 `aa734b0d`），改动文件：
`rl_engine/reference/gemm/det_gemm.py`、`rl_engine/validation/operators/glm54_projection.py`、
`tools/validation/operators/check_glm54_projection_gemm.py`、
`tests/ops/gemm/test_glm54_projection_gemm.py`、
`tests/validation/operators/test_glm54_projection_harness.py`、
`docs/operators/det-gemm.md`、`docs/operators/lm_head.md`。

审阅依据：任务要求 + `docs/architecture/glm54-projection-gemm-design.md` +
`docs/architecture/glm54-projection-gemm-onepager.md` + 代码 diff 与上述改动文件
（独立 worker `deepseek,deepseek-flash` / effort `max`，dispatch `ctx_e8943885566e` /
task `task_26880f9bb60f`；未读取历史审阅记录，未修改文件）。

## 阻断问题

1. **T4/T5 路径切换后仍执行跨路径 raw-bit 相等断言，且 `passed` 未受路径断言门控**
   - 位置：`tools/validation/operators/check_glm54_projection_gemm.py:2567-2589`（`_check_path_same`）、`2994-3048` / `3085-3132`（`_execute_t4`）、`3194-3244` / `3268-3314`（`_execute_t5`）。
   - 设计依据：T4/T5 明确要求“若任一 shard / partial 触发路径切换，则不得做跨路径 raw-bit 相等断言”；T5 还要求确保差异来自合并顺序而非路径切换。
   - 问题与后果：`_check_path_same` 只记录 `matched` 并追加 failure，但 `_execute_t4` / `_execute_t5` 仍无条件计算 `combined` / `full_out` 的 raw-bit 比较，并由 `compare_invariance_tensors` 决定 `row["passed"]`。若发生路径切换但输出偶然相同，JSON 会出现 `partial_path_checks[*].matched=false` 同时 invariance 行 `passed=true` 的自相矛盾证据；若输出不同，`T5 ... failed` 与路径切换 failure 混在一起，无法证明差异来自合并顺序。虽然 failures 非空会让 `overall_passed=false`，但这违反了设计禁止跨路径断言的条款，并使证据行语义失效。
   - 最小修复：在任何 shard/partial 路径检查 `matched=false` 时，跳过 raw-bit 相等断言（或改用对应路径 gold），显式记录 `path_switch=true` 并将该行 `passed` 置为 `False`；同时让 `test_tiling_split_failure_and_path_switch_are_reported` 覆盖“路径切换但输出恰好相等”的场景。

2. **T1 对 `lm_head` 入口直接调用 `_triton_tree_gemm` 的替换未在报告中注明，且 fused 正例未断言真实 fused 生效**
   - 位置：`tools/validation/operators/check_glm54_projection_gemm.py:960-975`（TilingCase 的 `entry_note`）、`2723-2737`（`_execute_t1` 构造 `extra` 时未合并 `case.params`）、`284-302`（`triton_variant` 对 `entry_point=="lm_head"` 直接调用 `_triton_tree_gemm`）、`2738-2750`（`fused_eligible` 仅作诊断）。
   - 设计依据：设计 §4.3.4 T1 明确要求：“对 `TritonLMHeadOp.forward`（BF16）同样比较 `fused=False/True`（若其内部路径允许显式调用；否则通过 `_triton_tree_gemm` 同形状直接验证并在报告中注明入口）”，并要求 fused 变化是“真实的 tiling 调度变体”。
   - 问题与后果：`build_tiling_cases` 已设置 `entry_note="TritonLMHeadOp.forward BF16 uses _triton_tree_gemm"`，但 `_execute_t1` 遗漏 `case.params`，JSON 中不包含该入口说明；报告行只写 `entry_point="lm_head"`，会让读者误以为测试了 `TritonLMHeadOp.forward` 的 fused 调度。另外，SM90 下 `fused=True, fused_dot=None` 的 `fused_auto` 实际由 `_fused_plan` 返回 `None` 回落 legacy（`fused_eligible=false` 仅记录不门控）；真正运行 fused 的是 `fused_scalar`，但 harness 也未断言其 `fused_eligible=true`，若基线资格条件变化，T1 可能退化为 legacy-vs-legacy 的恒真比较。
   - 最小修复：将 `entry_note` / `direct_tree_gemm_entry` 写入 T1 `extra`；对 `fused_scalar` 断言 `fused_eligible=true`（或显式记录实际走的 kernel/schedule），并把 `fused_auto` 回落 legacy 的行为在报告中明确标注。

3. **A7 明细负例矩阵未完整落地**
   - 位置：`tools/validation/operators/check_glm54_projection_gemm.py:3567-3911`（`run_negative_controls`）、`tests/ops/gemm/test_glm54_projection_gemm.py:868-914`；现有覆盖为 fp32 `DetGemmOp`（`3737-3754`）、fp32 `_triton_tree_gemm`（`3821-3830`）、权重 K 不匹配（`3727-3736`、`3831-3837`）、仅 Triton 设备混用（`3838-3844`）、prepared 契约（`3877-3909`）；T6 仅覆盖连续但未 16B 对齐权重（`3364-3425`）。
   - 设计依据：设计 §2.3 A7 与 §4.3.5 负例表明确列出：`det_gemm`/`TritonDetGemmOp` 的 fp32/fp16 输入拒绝；`dY` 形状与输出不符拒绝；CUDA `det_gemm`/`SM90LMHeadOp` 的 CPU/CUDA 混用拒绝；非连续权重按契约输出与连续输入 raw-bit 相同；梯度为空/零按既有契约；容差比较器对单 ulp/扰动的负控制。
   - 问题与后果：当前实现/测试未覆盖 `fp16` 拒绝、`TritonDetGemmOp` 类本身、`dY` 形状错误、CUDA det_gemm/LM head 的 CPU/CUDA 混用、非连续权重 raw-bit 等价、梯度空/零等；容差负控制只有 `value + 1.0`（`3607-3643`），未验证接近阈值/单 ulp 扰动是否会被门禁拒绝。任务要求“A1–A9、T1–T6、A7 负例要求都必须落到实现与测试中”，这些是明确遗漏。
   - 最小修复：在 `run_negative_controls` / CPU 测试中补齐上述子例，并增加刚超过 contract 阈值的扰动负控制；对非连续权重复用 GLM 投影形状做 raw-bit 比较。

4. **R1–R12/R5/R11 待确认项与 row04 对账在证据中缺失，且存在无对账产物支撑的“已 reconciled”声明**
   - 位置：`rl_engine/validation/operators/glm54_projection.py:5-13`、`49-53`（`GLM54_DIMENSION_SOURCE` 写有 `shapes reconciled with RFC #1388 row 04 capacity_and_fixture design`）；`docs/operators/det-gemm.md:185-187`；`tools/validation/operators/check_glm54_projection_gemm.py:1503-1654`（`pending` 构造）、`4089`（report `pending`）、`4189-4195`（notes）；输入分布默认值见 `glm54_projection.py:539-607`，但未写入环境/证据。
   - 设计依据：设计 §3.3 明确记录设计快照中 row 04 worktree 尚无设计文档或 fixture，要求实现步骤先对账并记录（R5）；任务要求“设计 §5 R1–R12 待确认项按设计假设实现并在汇报中列为待确认/阻塞项”，且“不得被伪造成已确认或已通过”；设计 §2.4/R11 要求若使用默认输入分布则在证据记录。
   - 问题与后果：在允许输入中没有任何 row04 fixture/commit 对账产物，但模块 `dimension_source` 与文档写成已与 row04 design reconciled，等于把 R5/03-04 前置对账标为已确认；同时 harness 的 JSON `pending` 仅含 ROCm、C-CUBLASLT、未选 profile、`SM90LMHeadOp.forward_fp32`，未列 R5 padded vocab 155648 待确认，也未列 R1–R12 其他假设/待确认项；`x~N(0,1)`、`weight~N(0,0.02)`、`dY~N(0,1)` 的输入分布只存在于代码默认参数，未进入 JSON 证据/环境字段。这样 H20 证据可能在未记录 R11 输入口径与 R5 待确认的情况下报告 `overall_passed=true`。
   - 最小修复：在证据 `environment`/`notes` 或专门字段记录实际输入分布与生成方式；在 `pending`/`confirmations` 中显式列出 R1–R12（至少 R1、R2、R3、R5 padded 155648、R6 边界、R7、R8、R9、R11、R12）的实现假设与未确认状态；对 row04 给出具体 fixture 文件/commit 对账记录，否则把 `dimension_source` 与文档中的 `reconciled` 改为“按冻结设计 pinned 常量，R5 对账 pending”。

## 非阻断建议

- **T5 Triton LM-head 不适用分支存在参数错位，未来可能抛 TypeError**：`tools/validation/operators/check_glm54_projection_gemm.py:1286-1297` 的 `TilingCase` 多传了位置参数 `lm_head.k, 0, {...}`，第 8 个位置参数落到 `applicable` 后还与关键字 `applicable=False` 冲突；当前 `lm_head.k=6144` 对 TP2/4/8 均适用，分支不可达。建议改为 `m=0, params={"tp": tp, "split_kind": "forward_k"}, applicable=False`。
- **T2 报告行 seed 硬编码为 123**：`_execute_t2` 在 `2838` 行写死 `"seed": 123`，但 `2817` 行实际用 `plan_seed(case)`；`--seed` 非默认时证据与实际输入 seed 不一致。应改为 `plan_seed(case)`。
- **`lm_head_op` 路径断言的 dX 行列字段写反**：`run_path_assertions:3512-3547` 对所有 LM-head 入口都写 `k_red=lm_head.k, n_out=vocab_width`；对 `lm_head_dx` 实际是 `k_red=vocab_width, n_out=lm_head.k`，与 det_gemm dX 行不一致。建议按 operation 交换。
- **`gold_chunk_calls` / `gold_chunk_rows` 对非 LM 行不准确**：`_execute_accuracy_cases:2226-2227` 对所有投影按 `ceil(M/64)` 记录 `gold_chunk_calls`，但 `_compute_gold` 在 `full_vocab=False` 时并不分块（`_compute_gold:1828-1833`）；建议仅在 LM/全词表行计算 chunk calls，或记录实际调用次数。
- **失败 diagnostics 的 `first_mismatch_row_col` 并非逻辑 batch 行号**：`_diagnostics_in_batch:1909-1913` 比较的是 `batch_output.index_select(0, positions)` 的子集，回报的行号是子集内行号；`_diagnostics_chunk` 的 reordered 分支与 `_diagnostics_special` 也存在类似相对位置问题。建议把子集行号映射回原始逻辑行号。
- **CUDA naive LM dX 的 `kernel_id` 证据易误导**：`_make_cuda_runtime.det_gemm_path:140-153` 对 C-NAIVE-TREE 也返回 `kernel_id=backend_id`（`rlkernel.det_gemm.sm90.v1`），`_make_cuda_runtime.lm_head_path:155-172` 对 `lm_head_dx` 返回 `_C.det_gemm_fwd`。建议在 C-NAIVE-TREE 下记录 naive scalar kernel 标识，区分实际执行 kernel。
- **T1/T4/T5 证据与限制记录细节**：T1 负控制名称未包含 M/entry_point，49 次 T1 产生重复名称（`_execute_t1:2784-2790`）；`T4` cublaslt 限制说明只在 forward 分支写入（`3037-3041`），dX 列切分失败行无 `limitation` 字段；cublaslt 的 T5 跳过记录与 `static_not_applicable` 会产生重复 C-CUBLASLT 项（`2625-2641`、`3960-3970`）。建议统一去重并补全 dX limitation。
- **C-CUBLASLT 的 A6 real-vs-padded raw-bit 硬门禁风险**：`_execute_lm_invariance_case:2473-2510` 对 cublaslt 也强制 raw-bit 相等；但 N 从 154880 变为 155648 时 cuBLASLt 可能更换算法/累加顺序，设计 T7 只允许将此类 N 变化差异记录为 `C-CUBLASLT` 限制（T4 已这样处理，`enforced=False`）。建议对 cublaslt 采用同样的 limitation 语义，或明确其不在 T7 必过范围。
- **CPU harness / GPU smoke 覆盖可进一步补强**：`tests/validation/operators/test_glm54_projection_harness.py:_tiny_plan:284-390` 未执行 T1/T2/T3 路径（`_fake_runtimes` 未提供 `triton_leaf_checks`），`_run_execution_functions` 的 `gold_chunk_rows=2` 但 tiny 精度 M 均为 1，未触发 `_compute_gold` 分块；`test_compare_accuracy...:660-669` 用方阵 `gold.t()` 实际形状相同，`shape_mismatch` 分支未被真正测试；GPU smoke 的 Triton `det_gemm` 只覆盖 `q_a/kv_a/o_proj`（`tests/ops/gemm/test_glm54_projection_gemm.py:1037`），未覆盖 LM 和 padded；建议补上 fake T1/T3、fake T2 leaf checker、M>chunk_rows 及非方阵 shape mismatch 测试。
- **`run_qualification` 容错边界**：`4107-4115` 的 runtime 构造位于 `try`（`4125`）之外，`_make_triton_runtime` / provenance 异常会未写 JSON 直接崩溃；另外 programmatic 传入非法 `candidate` 时 `selected_candidates` 为空可能得到空 plan 且 `overall_passed=true`（CLI argparse choices 可挡住正常入口，但建议在 `run_qualification` 内显式断言）。建议把 runtime 构造纳入 try 并校验非空 selected candidates。
- **文档措辞**：`docs/operators/det-gemm.md:133` 写“`det_gemm` is reused (not modified)”，而 `rl_engine/reference/gemm/det_gemm.py` 新增了 `ElementSplitTreeReferenceOp`；建议明确“det_gemm kernel/backend 未修改，reference gold 模块新增 element-midpoint reference”，避免与 diff 字面冲突。

## 结论
需要修改
