# GLM-5.4 `projection_gemm` 方案零上下文审阅记录（RFC #1388 work item 13）

| 项目 | 内容 |
| --- | --- |
| 审阅对象 | `docs/architecture/glm54-projection-gemm-design.md`、`docs/architecture/glm54-projection-gemm-onepager.md` |
| 审阅方式 | 每轮独立零上下文 worker（新建会话；仅提供任务要求 + 两份方案文件；不读取仓库代码/测试/git/历史审阅记录） |
| 审阅模型 / effort | `deepseek,deepseek-flash` / `max`（Orca `worker-start --agent claude --model 'deepseek,deepseek-flash' --effort max`） |
| 审阅输出格式 | `## 阻断问题` / `## 非阻断建议` / `## 结论`（`通过` 或 `需要修改`） |
| 轮次上限 | 最多 5 轮；仅修阻断/重要问题后复审；**通过（0 阻断）即冻结并停止**，不把非阻断建议继续改入主稿 |
| 原始记录 | `reports/experiments/glm54-projection-gemm/reviews/round-01.md`、`round-02.md`、`round-03.md` |
| 最终状态 | **Round 3 结论「通过」（0 阻断），已冻结并停止；共 3 轮，未超过 5 轮上限** |

---

## 1. 轮次摘要

| 轮次 | 时间（本地） | 审阅 worker（dispatch / task） | 阻断 | 非阻断 | 结论 | 记录 |
| --- | --- | --- | ---: | ---: | --- | --- |
| Round 1 | 2026-12-24 18:37 | `ctx_4cfe41ffdb27` / `task_dabca611c787` | 3 | 8 | 需要修改 | [`round-01.md`](../../reports/experiments/glm54-projection-gemm/reviews/round-01.md) |
| Round 2 | 2026-12-24 18:59 | `ctx_00f1d833baa1` / `task_885bc35ce2d9` | 3 | 7 | 需要修改 | [`round-02.md`](../../reports/experiments/glm54-projection-gemm/reviews/round-02.md) |
| Round 3 | 2026-12-24 19:07 | `ctx_66b0b90e46ea` / `task_0e14eb77b212` | 0 | 7 | **通过** | [`round-03.md`](../../reports/experiments/glm54-projection-gemm/reviews/round-03.md) |

### Round 1 — 结论：`需要修改`（3 阻断 / 8 非阻断）

**阻断问题与修复：**

1. **Triton LM `dX` 路径/算术拓扑混用**：文档同时存在 `TritonDetGemmOp` /
   `_triton_tree_gemm` 的 element-midpoint tree dX（LM 投影）与
   `TritonLMHeadOp.backward` 的 FP32 单次舍入非 tree dX；T1/T5 未区分，且
   `TritonLMHeadOp.backward` 被误套 BF16 tree 部分和正例。
   - 修复：新增 §2.4「路径 ID、算术拓扑与精度 gold」表，拆分
     `C-SM90-TREE`、`C-NAIVE-TREE`、`T-TREE`、`C-LMHEAD-BLOCK`、
     `T-LMHEAD-FP32`、`T-LMHEAD-BWD-FP32`、`C-CUBLASLT`；T1/T5 仅绑定明确
     列出的 tree 路径；非 tree FP32/block 路径 K/reduction split 明确排除并
     改由行/输出列/重复不变性覆盖；§3.2、§4.3.1 与一页图同步。
2. **split 正例触发执行路径切换**：(a) `SM90LMHeadOp.backward`/LM dX 的 TP8
   切分使 partial K=19,360（padded 19,456）≤32,768，由 naive element tree
   切到 SM90 leaf-space 路径；(b) P3 `N=576` 等分 N 得到 288/144 不满足
   `N%64=0`，SM90 路径条件失效。
   - 修复：T5 明确 `C-NAIVE-TREE` 仅支持 TP2/TP4，TP8 因路径切换明确排除；
     T4 要求 SM90 shard `N_shard%64==0`（P3 用 `256+320` 或
     `128+128+128+192`）；所有 split partial 必须记录并断言实际 backend/path。
3. **`TritonLMHeadOp.forward_fp32` / prepared 缺少精度通过条件**：未说明
   BF16/FP32 输入输出、gold 与 `resolve_tolerance` 键，且「可选诊断」与
   A6 必覆盖冲突。
   - 修复：§2.4/§2.3 A2/§4.3.1 明确 `T-LMHEAD-FP32` 为必覆盖路径：输入
     BF16 hidden/weight、输出 FP32，gold `NativeLMHeadOp.forward_fp32`，
     容差键 `forward_accuracy/reduction/float32`（`atol=1e-4, rtol=1e-4`）；
     `SM90LMHeadOp.forward_fp32` 仍标可选诊断；A7 明确输入 dtype 拒绝口径。

### Round 2 — 结论：`需要修改`（3 阻断 / 7 非阻断）

**阻断问题与修复：**

1. **P5 O `dX` reduction/leaf 数错误**：O 权重 `[N,K]=[6144,16384]`，`dX`
   reduction 应为 `N_out=6144`、leaf 数 `192`，文档 §3.2/T5 误写为
   16384/512。
   - 修复：§3.2 P1–P5 dX 行、T5 `N_out` 集合与 TP4/TP8 例全部改为
     `{2048,16384,576,28672,6144}` / `{64,512,18,896,192}`，O `dX` leaf=192。
2. **`C-NAIVE-TREE` LM dX gold 转置记法错误**：写成 `(dY, W^T)`，与 native
   `[N,K]` 约定、`dx=dY W` 及 T-TREE `(dY, W)` 冲突。
   - 修复：§2.4 增加权重/参考调用约定（forward `(x, W^T)`，dX `(dY, W)`），
     `C-NAIVE-TREE` gold 改为 `(dY, W)`；§4.2 参考算子接口同步。
3. **`T-LMHEAD-BWD-FP32` 声称由 T4 覆盖但 T4 未定义**：
   - 修复：T4 扩展为「输出列切分（forward N + dX 输出列）」，补充
     `T-LMHEAD-BWD-FP32` dX 输出列（hidden 6144，2 片 3072+3072 / 4 片
     1536×4）与 `C-NAIVE-TREE` dX 输出列 raw-bit 切分；可选 `C-CUBLASLT`
     在 T7/T4 中明确口径（若 cuBLASLt 因 N 变化换算法则记录限制，不套用 tree
     结论）；§4.4 T4 行同步。

**非阻断建议处理**：Round 2 的事实/一致性类建议（T1/T3 的 M 与成本、负控制
构造、RFC §4 evidence 字段 `N>0/mismatches`、LM gold 行分块显存、一页图
`RL_KERNEL_DET_GEMM_BACKEND=sm90` 前缀、`V` 符号区分、T2 ragged workspace
零初始化、T5 padded dY 置零）已在修复阻断时一并落入 Round 3 方案。

### Round 3 — 结论：`通过`（0 阻断 / 7 非阻断）

审阅者确认方案完整覆盖背景、六个 GLM 投影维度与 forward/`dX` 验收、batch
rows/tiling/split policy 变体、WS1 精度口径、CUDA first / ROCm next、H20 环境
与命令计划、PR/issue #1388 §7 规则、风险与待确认事项及一页图；维度、路径选择、
tree 拓扑与 split 对齐关系自洽，正反例与证据链闭合，范围与职责边界清晰。

Round 3 非阻断建议（**按规则冻结，未再改入主稿，留待实现阶段可选吸收**）：

1. §2.1 `dW` 引用指向 §4.5 应为 §4.3.6/§4.4；
2. T5 负控制措辞：明确 8 路 left-fold 为预构造 partial merge-order 负控制，
   并说明仅支持 TP2 的路径（如 KV-A dX）不能以二路 partial 证明 left-fold；
3. §4.3.2/§4.4 P1–P5 row-invariance 中 Triton backend 的 M 上限显式化；
4. CLI 预检失败时先写出含 `failures`/`pending` 的 JSON 再 `exit 1`；
5. A2(b) 候选/gold 措辞与 JSON 中 dtype/tolerance resolution 显式字段；
6. T5 TP8 排除理由中 K%32=0 与输出 N%64=0 条件分开写（19360 非 64 倍数）；
7. 术语/边界小澄清（权重 padding 行 vs logits padding 列；§4.5「明确不做」
   补 row 12/WS2；JSON accuracy/invariance 与 RFC §4 agreement/replay 术语对照）。

---

## 2. 结论摘要

- **审阅闭环**：共 3 轮（上限 5 轮）；Round 1 → Round 2 → Round 3（通过）。
  **Round 3 起冻结并停止**；未把 Round 3 非阻断建议继续改入主稿。
- **最终方案状态**：`通过`；设计文档与一页图已冻结，待主人确认 §5 的
  R1–R12 待确认事项后进入实现。
- **遗留事项**：均为环境/口径/范围确认（§5 R1–R12），不构成方案阻断；
  Round 3 的 7 条非阻断建议留待实现阶段按需吸收。
- **本轮未修改实现代码、未 commit、未 push、未开 PR、未评论 GitHub。**
