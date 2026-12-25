# 零上下文审阅 · Round 1

审阅依据：本任务要求 +
`/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-design.md` +
`/root/orca/workspaces/RL-Kernel/rlk-1388-13-projection-gemm/docs/architecture/glm54-projection-gemm-onepager.md`

审阅范围声明：本轮只阅读上述任务要求与两份方案文件；未阅读仓库代码、测试、git 历史、其他文档或历史审阅记录，也未修改方案文件。

## 阻断问题

1. **Triton LM `dX` 的算术拓扑被混用，A5/A6 的 split 正例与 §2.4/§3.2 自相矛盾，且未界定非 tree 路径的验收口径。**
   - 对应任务要求：A6 要求覆盖 `TritonLMHeadOp` 的 forward/`dX`；A5 要求输出与 `dX` 的 split policy 正例 raw-bit 相等、负控制可判不等；审阅重点要求路径/后端与算术拓扑前后一致，不得把一条路径说成另一算术拓扑。
   - 方案位置：design §2.4 表（第 154 行 `TritonLMHeadOp.backward` 的 `dX` 行）、§3.2 表（第 211、214 行）与 workspace 段（第 237 行 `node_count=16383`）、§4.3.4 T5（第 437–440、443–444 行）；T1（第 393–400 行）也混用「P1–P6 `dX` + `_triton_tree_gemm`」。
   - 问题：文档同时给出两条不同的 Triton LM `dX` 路径：a) 训练侧 `det_gemm_linear_input_gradient` / `TritonDetGemmOp` 的 LM 投影 `dX`，属于 Triton element-midpoint tree（§3.2 第 211 行 K 集含 154,880，及其 workspace `node_count=16383`）；b) `TritonLMHeadOp.backward` 的 `dX`，明确写为 `_triton_gemm(..., output_dtype=float32)` / `_triton_gemm_fp32`「单次 FP32 舍入」「与 tree 路径不同：无 BF16 tree 中间舍入」（第 154、214 行），gold 为 `NativeLMHeadOp` FP32 VJP。但 T5 写「对 P1–P6 `dX`（含 LM `dX` 的 element tree）……部分 `dX` BF16 相加……要求 raw-bit 等于完整 `dX`。Triton `dX`（element tree）同样验证」，未排除 b)；若按该文字对 `TritonLMHeadOp.backward` 套用 BF16 tree 部分和正例，该断言与「FP32 单次舍入、无 BF16 tree」冲突且不可满足，gold 选择也应是指定路径对应的 Native FP32 VJP 而不是 `ElementSplitTreeReferenceOp`。若作者本意是 T5 只适用于 tree 路径，则 §3.2 第 211/237 行与 T5 的「Triton `dX`（element tree）」措辞仍把路径混在一起，且未给 b) 这条 A6 必过路径定义 A5 的 split policy 判定方式（或明确声明不适用及理由）。
   - 为什么是阻断：A6 明确要求该路径通过资格化，A5 又要求 `dX` 的 split policy 证据；按现有文字无法同时满足，且存在把非 tree 路径描述成 element tree 的算术拓扑错误，PR 证据链不能闭合。
   - 必须修复：在 §3.2/§4.3.4 增加按「具体入口/op × 候选 backend × 前向或 `dX` × reduction 维 × 算术拓扑 × gold」的路径表，明确 `det_gemm_linear_input_gradient`（Triton tree）、`TritonLMHeadOp.backward`（FP32 非 tree）、`SM90LMHeadOp.backward`（CUDA naive element tree）、`TritonLMHeadOp.forward_fp32`（非 tree）各自覆盖范围；T1/T5 的 tree-aligned/BF16 部分和正例只绑定明确列出的 tree 路径；对非 tree FP32 路径要么给出可满足的 FP32 split 判定口径，要么明确排除并说明 A5 不适用；同步修正 §3.2 的行标题/归属与一页图相应描述。

2. **split 正例未保持同一执行路径：SM90 LM `dX` 的 TP8 正例与 P3 的 N 切分会触发后端路径切换，raw-bit 相等断言按字面不可成立。**
   - 对应任务要求：A5 要求 tree-aligned K/N split（TP2；拓扑允许时 TP4/TP8）raw-bit 等于完整 GEMM，并要求非对齐/left-fold 负控制；审阅重点要求测试矩阵、路径选择与可实现性自洽。
   - 方案位置：design §3.2（SM90 选中条件第 203–209 行；P6 LM `dX` 走 naive 第 210 行；P3 第 205 行）、§4.3.4 T5（第 437–444 行，尤其第 443–444 行「LM `dX` element tree 的 8192 leaves 支持 TP8 平衡切分」）、T4（第 424–428 行，结合 §2.2 第 82 行 P3 权重 `[576, 6144]`）。
   - 问题：
     - **SM90 LM `dX` TP8**：完整 reduction `K=154,880` 因 `K/32=4,840 > 1<<TREE_DEPTH=1,024` 走 naive scalar 的 element-midpoint tree。但 TP8 把 reduction 切成 8 份后，每份 `K=154,880/8=19,360`，满足 §3.2 的 SM90 选中条件：`19,360 % 32 = 0`、`K/32=605 ≤ 1,024`、输出 `N=6,144 % 64 = 0`；于是每个 partial 调用会走 SM90 leaf-space 32-wide fast path，而不是完整计算的 element-midpoint naive tree。balanced BF16 部分和不可能与完整 naive tree 输出 raw-bit 相等（padded 情形同理：`155,648/8=19,456`，`K/32=608 ≤ 1,024`）。TP2（77,440，2,420 leaves）与 TP4（38,720，1,210 leaves）仍落在 naive 路径，只有 TP8 发生路径切换；而 T5 恰好宣称 8192 leaves 支持 TP8 平衡切分。
     - **P3 KV-A forward 的 N 切分**：完整 `N=576` 满足 `576 % 64 = 0`；但按 2/4 等分 N 会得到 288/144，分别违反 `N % 64 = 0`，partial 调用不再满足 SM90 选中条件，可能落到其他路径；此时与完整 N=576 的 SM90 leaf-space 输出做 raw-bit 相等断言没有依据。跨 padded 边界的任意切片也有同样风险（边界需保持 64 对齐）。
   - 为什么是阻断：A5 的两项核心正例（TP8 LM `dX`、N 切分所有投影）按当前写法会出现路径切换或依赖未说明的切片边界，测试要么必然失败、要么把不同算术拓扑比较后误判为证据；TP8 的断言与文档自身给出的 32,768 上限/选中条件直接冲突。
   - 必须修复：T5 明确对每个 partial 调用记录并断言实际 backend/path（或在 harness 内强制指定 naive/leaf-space 路径）；LM `dX` 的 TP8 要么限制不适用于 SM90 naive 路径并只保留 TP4/TP2，要么在 tree 组合层/强制 naive 路径上验证，且给出 padded 情形的结论；T4 明确 N 切分必须保持 tile/path 对齐（例如 P3 用 512+64 或 4 份均为 64 倍数），或明确记录该切分导致的路径变化并相应修改验收断言。

3. **`TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared` 缺少明确的精度通过条件（容差键/判定规则），A2/A6/§4.3.1 口径不一致。**
   - 对应任务要求：A6 明确要求覆盖 rollout 的 `forward_fp32` / `forward_fp32_prepared`；WS1 精度口径要求阈值只从 contract 读取且每个验收点有明确通过条件；审阅重点要求精度 gold 与容差、证据链闭合。
   - 方案位置：design §2.4（第 122–131 行容差列表、第 153 行 `forward_fp32` gold 行）、A2（第 111 行）、A6（第 115 行）、§4.3.1（第 327–331 行）、§4.3.3（第 381–384 行）。
   - 问题：§2.4 只定义并引用了 `forward_accuracy/reduction/bfloat16` 与 `gradient_accuracy/reduction/bfloat16` 两个门禁容差，而 A2 的通过条件明确写成「输出 BF16 与…… gold 在 `forward_accuracy/reduction/bfloat16` 容差下通过」。但 `forward_fp32` / `forward_fp32_prepared` 候选输出是 FP32（`_triton_gemm_fp32`「FP32 单次舍入」），gold 是 `NativeLMHeadOp.forward_fp32`（FP32）；§4.3.1 又把它们列入精度矩阵，却未说明使用哪个 `resolve_tolerance` 键、容差数值或是否要求某种 bitwise/raw-bit 规则。prepared 与 un-prepared 的 raw-bit 相等只覆盖自一致性，不能替代与 gold 的精度判决。此外 §4.3.1 第 326 行又把 `forward_fp32` 标为「可选诊断」，与 A6 的必覆盖/§4.3.1 精度矩阵不一致。
   - 为什么是阻断：A6 要求的必过路径没有可裁决的通过条件与阈值来源；A2 的「输出 BF16」门禁不覆盖 FP32 输出，导致验收表本身无法判定该路径 passed/failed，证据链不成立。
   - 必须修复：在 §2.4/§4.3.1/A2/A6 中为 `TritonLMHeadOp.forward_fp32` 与 `forward_fp32_prepared` 明确写出：输入 dtype（BF16 输入内部转 FP32，还是 FP32 输入）、gold（`NativeLMHeadOp.forward_fp32` 或指定 FP32 公式）、使用的 `resolve_tolerance` 精确键与阈值（若 contract 无对应键，需说明扩展 contract 或改用可复现的 raw-bit/FP32 判定并记录理由）、以及它与 prepared/unprepared raw-bit 相等检查的关系；若确实只作诊断，则从 A6/精度矩阵/一页图中一致地降级为诊断，不能一处必过一处可选。同时明确 A7 中「`TritonLMHeadOp` 非 BF16 拒绝」是否仅指 BF16 `forward` 路径，避免与 `forward_fp32` 路径的输入 dtype 矛盾。

## 非阻断建议

1. **A1/一页图的「FP32 累加」措辞**：A1（第 110 行）与一页图 §2 写「BF16 输入 / FP32 累加 / BF16 输出」，而 §2.4（第 135–141 行）明确说明 `det_gemm` 实际是「FP32 叶子累加后舍入 BF16，树节点 FP32 相加后再舍入 BF16」，并非单次舍入 FP32 累加；R3 也记录了 contract §9.2 的已知差异。建议把 A1/一页图表述改为「BF16 I/O，叶子 FP32 累加 + BF16 tree 节点舍入（见 §2.4/R3）」或明确 A1 是对 contract 目标的描述、实际门禁按 §2.4 同拓扑 gold，避免字面上与 §2.4 冲突。
2. **测试矩阵细节对齐**：T4/T5 未写明所用 M 与 seed（虽可推断默认 123，但 T4 只说 Triton LM 小 M 子集、T5 未指定 M）；建议在 T4/T5 明确 M/seed 及是否包含 LM padded 权重。另 §4.3.2 第 352 行给 P6 `dX` 的 chunk/reorder 取 `{64,257}`、LM head 取 `{64,257}`，而 §4.3.2 第 348–349 行与 §4.4 第 510–511 行把相关 row invariance 上限写为 `256`/`64`；§4.4 第 511 行 Triton LM head 集合 `{1,2,8,16,32,64}` 与「到 64」也少了 31。建议统一说明「chunk/reorder 边界用例可略超出常规 row-invariance 上限」并统一列表。
3. **padding 列零输出断言**：§4.3.3 第 372 行「若 padding 行权重为零，额外检查 padding 列输出为有限值/零（无 bias 时为 +0）」在 IEEE 语义下不保证 `+0`：若输入 `x` 全为负，零权重乘积为 `-0`，归约可能得到 `-0`；而 `bits_equal` 区分 `+0/-0`。建议改为检查数值为零（接受 `±0`）或明确输入/符号前提，不要对 padding 列声明 raw-bit `+0`。
4. **SM90LMHeadOp grid 上限数字**：第 233 行写 `V=154,880` 时 `M ≤ 13,864`；按 `M*V ≤ INT_MAX=2,147,483,647`，`13,865 × 154,880 = 2,147,411,200` 仍合法，`13,866` 才超界，即上限应为 `13,865`（padded `155,648` 时为 `13,797`）。属保守化的一处算术描述，建议更正以便证据表精确。
5. **H20 环境 schema 补齐「扩展编译标志」**：A8（第 117 行）要求记录扩展编译标志，但 §4.6 环境字段列表（第 555–568 行）只有 `extension_available` / `det_gemm_sm90_compiled` 两个布尔项，没有实际 build flags/arch/build 信息。建议在 JSON `environment` 与 PR body 明确增加如 `KERNEL_ALIGN_DET_GEMM_SM90`（或等价开关）实际值、`TORCH_CUDA_ARCH_LIST`/arch、扩展构建 SHA 或构建日志摘要；并在命令 2 明确写出是否设置 `RL_KERNEL_DET_GEMM_BACKEND=sm90` 或由预检校验 `auto` 解析结果。
6. **T2 `n_fastest` 的 workspace 比较口径**：T2（第 404–412 行）要求不同 `_TreeLeafConfig`（含 `n_fastest=False/True`）的 leaf workspace「原始比特相等」。若 `n_fastest` 改变 workspace 的 stride/布局，直接比较张量原始字节可能因布局不同而非数值不同失败；建议明确比较前规范化到同一逻辑布局/索引顺序，或比较 `(leaf_id, M, N)` 对应值，并记录实际 layout。
7. **负控制与命名一致性**：T5 负控制的 `K` 按 0.3/0.7 切需给出整数、保持可执行；为证明不等来自 split 算术/归约顺序而非落入另一 backend，建议优先用与正例相同的对齐 chunk 形状、仅把合并顺序改为 8 路 left-fold，并记录每次调用的 actual backend/path（0.3/0.7 用例可作为额外展示）。另 §2.4 第 154 行 `_triton_gemm(..., output_dtype=float32)` 与 §3.2 第 214 行 `_triton_gemm_fp32` 名称不统一，建议统一并说明是否同一入口。
8. **TP4/TP8 例子与元素树归属澄清**：T5 例子「K=576 的 18 leaves 只支持 TP2」是 SM90 leaf-space 的 leaf 数；Triton element-midpoint tree 在 K=576 有 32 leaves，理论上支持 TP4/TP8。建议在例子中标注「SM90 leaf-space；Triton element tree 单独按其 leaf 数判断」，并补上 Triton 侧 P3 `dX` 是否纳入 TP4/TP8 的明确决定。

## 结论

需要修改
