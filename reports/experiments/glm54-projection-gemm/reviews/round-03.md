# 零上下文审阅 · Round 3

审阅依据：本任务要求 + 两份方案文件路径
- `/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-design.md`
- `/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-onepager.md`

审阅范围声明：本轮只阅读上述任务要求与两份方案文件；未阅读仓库代码、测试、
git 历史、其他文档或历史审阅记录，也未修改方案文件。

## 阻断问题

无。

## 非阻断建议

1. **交叉引用修正（设计 §2.1）**：`dW` 回归写在“§4.5”，但实际内容在 §4.3.6
   “既有回归”/§4.4 矩阵中；§4.5 是“实现步骤与做/不做”。建议改为指向
   §4.3.6，避免读者跳转落空。不影响内容本身。

2. **T5 负控制的路径 arity 表述（设计 §4.3.4 T5 负控制）**：建议明确“8 路
   left-fold”是预构造 partial 的 merge-order 负控制，并说明它同样覆盖仅支持
   TP2 的路径（如 C-SM90-TREE 的 P3 KV-A dX）：二路合并与平衡树相同，不能用
   实际二路 partial 证明 left-fold 不等。当前“与正例完全相同的对齐 shard 形状”
   与“预构造的 partials”并存，读者可能误以为每条路径都会实跑 8 路。另建议把
   “非 tree 边界 split 因路径切换不作 raw-bit 负例”的边界再写实一句。

3. **P1–P5 row-invariance 的 backend 适用范围（设计 §4.3.2/§4.4）**：§4.3.2
   中“P1–P5 forward/dX 到 4096”与后文“Triton ... 到 64”并列，容易让读者
   不确定 Triton 的 P1–P5 是否也要跑到 4096。建议显式写出各 backend 的 M 上限
   （若 Triton P1–P5 也到 4096，说明会按 T3 的 `rows_per_chunk` 触发切块并给出
   大致耗时/超时策略）。这是澄清与可执行性预算问题，不改变矩阵正确性。

4. **CLI 预检失败时的 JSON 产出（设计 §4.2/§4.6/A8）**：方案要求预检缺项
   fail-closed，且要求“把缺项写入 JSON/PR”。建议明确 CLI 在预检失败时仍先写出
   含 `failures`/`pending` 的 JSON（若指定 `--output`）再 `exit 1`，否则早退会
   导致“写 JSON 再失败”的顺序不可实现或被实现遗漏。

5. **A2(b) 候选/gold 措辞（设计 §2.3 A2(b)、一页图 §2 精度行）**：当前“FP32
   输出路径 `T-LMHEAD-FP32` ... 与 `NativeLMHeadOp.forward_fp32` 在 ... 下通过”
   可读成二者都是候选路径。建议明确写成“`T-LMHEAD-FP32` 对 `NativeLMHeadOp.
   forward_fp32` 通过”，并确认对比 dtype/容差键的解析口径（candidate FP32 vs
   gold FP32 的 1e-4/1e-4）在 JSON 字段中显式记录。

6. **T5 TP8 排除理由中的对齐措辞（设计 §4.3.4 T5）**：“V/8=19360、Vpad/8=19456
   ≤32768 且 32/64 对齐”中，19360 不是 64 的倍数（19360/64=302.5），但它满足
   SM90 的 reduction `K%32=0`（K/32=605≤1024），而 LM dX 的输出 N=6144 满足
   `N%64=0`，所以“会切到 SM90”的结论仍成立。建议改为分开写 K 与输出 N 的条件，
   避免被读成两个 K 都是 64 对齐。

7. **术语与边界的小幅澄清**：
   - 设计 §2.2 P6 表/备注中 `[155648,6144]` 的“真实词表列 [0,154880)”实际上
     是权重的真实行与 logits 的真实列，建议统一写成“权重 padding 行 / logits
     padding 列”；
   - §4.5“明确不做”可补一行显式覆盖 row 12（embedding/norm/residual）与 WS2
     （装配层 batch/packing/parallel layout），虽然 header、§1.1、§2.1 已给出
     边界，这样范围核对可在一处完成；
   - 可选：在 JSON schema/报告里把 `accuracy` 行标为 RFC §4 的 agreement、
     `invariance` 行标为 replay（或由 role 字段映射），便于与 RFC §4 术语逐项
     对照。

## 结论

通过（0 阻断）。方案完整覆盖了背景、六个 GLM 投影维度与 forward/`dX` 验收、
batch rows/tiling/split policy 变体、WS1 精度口径、CUDA first / ROCm next、
H20 环境与命令计划、PR/issue #1388 §7 规则、风险与待确认事项，以及一页图；
维度、路径选择、tree 拓扑与 split 对齐关系自洽，正反例与证据链闭合，范围和
职责边界清晰。以上均为非阻断建议，按审阅规则通过后即冻结，不要求吸收到主稿。
