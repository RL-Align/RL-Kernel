# 零上下文代码审阅 · Round 3

审阅对象：修复 commit `01a3db69`（diff 基线 `aa734b0d` -> `01a3db69`），改动文件：
`rl_engine/reference/gemm/det_gemm.py`、`rl_engine/validation/operators/glm54_projection.py`、
`tools/validation/operators/check_glm54_projection_gemm.py`、
`tests/ops/gemm/test_glm54_projection_gemm.py`、
`tests/validation/operators/test_glm54_projection_harness.py`、
`docs/operators/det-gemm.md`、`docs/operators/lm_head.md`。

审阅依据：任务要求 + `docs/architecture/glm54-projection-gemm-design.md` +
`docs/architecture/glm54-projection-gemm-onepager.md` + 代码 diff 与上述改动文件
（独立 worker `deepseek,deepseek-flash` / effort `max`，dispatch `ctx_e712113a276a` /
task `task_d667882aaa18`，启动 `2026-12-24 13:17:51 UTC`；该 worker 末轮未发 worker_done，
审阅结果取自其完整最终输出，输出完成约 `2026-12-24 13:33:54 UTC`；未读取历史审阅记录，
未修改文件）。结论：`通过`（0 阻断）；按任务规则“通过即冻结停止”，本轮非阻断建议未再改动代码。

## 阻断问题
无

## 非阻断建议
1. `tools/validation/operators/check_glm54_projection_gemm.py:2929-2934`（`_execute_t1` 的 `fused_dot=True` 负例）：当前 `except Exception: rejected = True` 会把任意非 `RuntimeError` 异常（含 OOM/编译错误等）都当作“已拒绝”。建议只接受 `RuntimeError` 且消息含 `SM12x` 的拒绝（与其他异常分开记录），避免负控制被偶然异常误判为通过。
2. `tools/validation/operators/check_glm54_projection_gemm.py:2584-2613`、`:3204-3233`（C-CUBLASLT 的 `lm_real_vs_padded`/T4 路径）：当前可能出现 `enforced: false`、`passed: false`、`limitation: ...` 的行，但 `overall_passed` 仍为 `true`。设计允许把 C-CUBLASLT 差异记录为限制，但建议把此类行显式标成 skipped/limited（而不是与失败门禁共用 `passed: false`），或在汇总中明确说明非强制行不参与 `overall_passed`，避免证据 JSON 自相矛盾。
3. `tools/validation/operators/check_glm54_projection_gemm.py:1109-1139`（T4 dX hidden 列切分）与 `:820-863`（LM real-vs-padded/padding perturbation）：LM 相关原始位相等性目前只覆盖 `M ∈ (1, 8)`，且 cuda C-NAIVE-TREE LM dX 的 hidden 列切分只有实数词表、M=(1,8)；设计 §4.3.4/§4.4 对 dX 的 M 集表述有歧义（forward 明确 `det_gemm 投影 M ∈ {1,8,64}`）。建议补充 M=64（及 padded 的 T4 dX hidden 切分），或在 JSON 中显式记录“按 LM head 小 M 子集 (1,8)”的理由。
4. `tools/validation/operators/check_glm54_projection_gemm.py:1307-1335`（Triton LM T5 dX）：`t5_m_dx_other=(1,8,64)` 被用于 T-TREE 的 LM dX。该用法与设计 §4.3.4 T5 字面“其余 {1,8,64}”一致，但 §3.2/`GLM54` 小 M 成本说明更接近 LM naive 的 `(1,8,32)`；若主人对“LM 小 M 子集”作宽泛解释，建议统一到 32 以降低 H20 上 T-TREE LM dX 的重复整批成本，并在文档中写明口径。
5. `tools/validation/operators/check_glm54_projection_gemm.py:4528-4577`（`static_not_applicable`）：主 SM90 运行时 C-CUBLASLT 不在 `not_applicable` 列表中，只在 `notes`/`pending` 说明其非 tree 排除理由；建议始终输出一条 C-CUBLASLT 的 N/A 记录（status=not_run/pending 或用独立字段），使 A5 的“非 tree 路径明确排除并记录理由”在 JSON 中可直接检索。
6. `tools/validation/operators/check_glm54_projection_gemm.py:4735`、`:2357/:2526/:2818`：`max_memory_allocated` 只在开始时 reset 一次，`invariance`/`tiling` 阶段的峰值会包含前序阶段的峰值；同时 `wall_seconds` 只记录在 accuracy 行，invariance/tiling 批次没有耗时。设计 §4.6 希望“每个测试 batch 的 wall time 与可选 max_memory_allocated、测量前清缓存”，建议按阶段 reset 峰值并给 invariance/tiling 行补耗时字段（非门禁）。
7. `rl_engine/validation/operators/glm54_projection.py:1100-1103`、`:1179-1194`、`:1333-1339`：shape mismatch 等失败路径使用 `float("inf")`，`compare_accuracy` 遇到 NaN 时派生字段也可能为 NaN；`json.dump` 会写出非标准 JSON 的 `Infinity`/`NaN`。建议在 `_write_report` 前统一清洗（如 `None` 或字符串），保证证据可被严格 JSON 解析器读取。
8. `tools/validation/operators/check_glm54_projection_gemm.py:2974-3015`（T2 行）：若仅 `legacy_equal` 失败，`mismatch_count` 仍为 0、`first_mismatch_row_col` 恒为 `None`，且 T2 行缺少 `backend_profile`；建议把 legacy 差异计入 mismatch/第一差异定位，并补齐 `backend_profile` 以与其他 invariance 行一致（设计 §4.3.2 失败定位、§4.2 schema 一致性）。
9. `tools/validation/operators/check_glm54_projection_gemm.py:1818`（`collect_environment`）：`hw_role` 固定写成 “1x NVIDIA H20 96GB SM90”，而预检只校验 capability major==9；若在 H100 等其他 SM90 机器上运行，报告会误标 H20。建议从 `gpu_name`/显存校验或派生该字段；另外 `extension_module_path` 记录的是 `rl_engine.__file__`、`extension_build_flags` 仅运行期环境快照，如仓库有真实扩展构建元数据可补充（设计 §4.6）。
10. `rl_engine/validation/operators/glm54_projection.py:5-13` 模块 docstring 写 “shapes were reconciled against RFC #1388 row 04”，而 `GLM54_ROW04_RECONCILIATION` 与文档都标记为 `pending_confirmation` 且无 fixture 产物；建议措辞收紧为“按 row 04 设计文档做只读核对，待 fixture 对账”，避免与 pending 状态冲突。

审阅说明（非阻断）：已运行 `python3 -m pytest tests/ops/gemm/test_glm54_projection_gemm.py tests/validation/operators/test_glm54_projection_harness.py -q -p no:cacheprovider`，结果 `71 passed, 24 skipped`（GPU/Vulkan 类用例在 CPU 环境跳过）。为核对改动代码调用的既有接口签名，仅只读查看了 `rl_engine/reference/gemm/det_gemm.py`、`rl_engine/reference/embedding/lm_head.py`、`rl_engine/backends/cuda/gemm/det_gemm.py`、`rl_engine/backends/cuda/embedding/lm_head.py`、`rl_engine/backends/shared/triton/{gemm,embedding}`、`rl_engine/contracts/numerical.py`、`rl_engine/validation/common/batch_invariance.py` 及相关 CUDA kernel 的最小片段；未读取历史审阅记录、git 历史或 GitHub 内容。

## 结论
通过
