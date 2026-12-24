# 零上下文审阅 · Round 2

审阅依据：本任务要求（A/B/C 全部条款）+
`docs/architecture/glm54-projection-gemm-design.md` +
`docs/architecture/glm54-projection-gemm-onepager.md`

审阅范围声明：本轮只阅读上述任务要求与两份方案文件；未阅读仓库代码、测试、
git 历史、其他文档或历史审阅记录，也未修改方案文件。

## 阻断问题

### B1. P5 O projection 的 `dX` reduction 维与 leaf 数写错（§3.2 第 215 行；§4.3.4 T5 第 504–505、511 行）

- 对应任务要求：C.2 自洽性与可实现性（维度/公式/形状，含 forward 与 `dX`
  reduction 维）；A3 输入梯度；T5 split policy。
- 方案位置：§3.2 路径表第 215 行；§4.3.4 T5 第 504–505 行；第 511 行。
- 问题：§2.2 表第 84 行给出 P5 O 的权重 `[N,K]=[6144,16384]`、forward 输入
  `[M,16384]`、输出 `[M,6144]`、`dX [M,16384]`，因此 `dX = dY[M,6144] @ W[6144,16384]`
  的 reduction 维应为 `N_out=6144`，`K/32=192`，SM90 leaf 数 192。但：
  - §3.2 第 215 行把 P1–P5 `dX` 的 reduction 写成
    `{2048,16384,576,28672,16384}`（第五项为 16384），K/32 写成
    `{64,512,18,896,512}`（第五项为 512）；
  - §4.3.4 T5 第 504 行同样写成 `N_out ∈ {2048,16384,576,28672,16384}`；
  - §4.3.4 T5 第 511 行写 `O` 的 dX leaf 数为 512。
  正确值应分别为 6144、192、192。
- 为什么是阻断：这是 P5 输入梯度 reduction 维与 gold/partial 形状的直接数学
  错误。按字面实现会用错 reduction 长度，形状与 P5 `dX [M,16384]` 不相容，或
  生成错误的 split/leaf 配置，A3/A5 的 P5 `dX` 证据链无法成立。（TP2/TP4/TP8
  结论本身仍成立，因为 192 仍可被 2/4/8 整除，但数字、gold 形状和 split
  参数必须统一修正。）
- 必须修复：把 §3.2 第 215 行、§4.3.4 T5 第 504 行、第 511 行的 P5 O `dX`
  reduction/leaf 数改为 6144/192/192；同时自检 P1–P5 与 P6 的所有 `N_out`、
  `K_in`、`K/32`、leaf 数及 partial 形状列表。

### B2. `C-NAIVE-TREE` LM `dX` 的 gold 转置记法与全文冲突（§2.4 第 148 行；对照 §2.2 第 85 行、§3.2 第 149 行、§2.4 第 152 行、§4.2 第 287 行）

- 对应任务要求：C.2 自洽性与可实现性（公式/形状）；C.3 证据链；A3/A6 输入
  梯度 gold。
- 方案位置：§2.4 路径表 `C-NAIVE-TREE` 行第 148 行；对照 §2.2 第 85 行、
  §3.2 第 149 行、§2.4 第 152 行、§4.2 第 287 行。
- 问题：第 148 行写 `ElementSplitTreeReferenceOp` “按 `dY, W^T`” 计算 LM
  `dX`。按文档自身 §2.2 的 native `[N,K]` 约定，LM 权重 `W=[V,H]`，因此
  `dX = dY[M,V] @ W[V,H]`，应传 `(dY, W)`；若传 `W^T=[H,V]`，与 `dY` 的 V
  维不相容，且与 §3.2 第 149 行 `_triton_tree_gemm(dY, W)`、§2.4 第 152 行
  `dY.float() @ W.float()`、§4.2 第 287 行参考算子接口 `a [M,K]`、`b [K,N]`
  直接矛盾。若本意是把 `W` 定义为数学 forward 矩阵 `[H,V]`，则同表第 149、
  152 行使用的 `W.t()`/`W` 记法相反，仍是未定义/自相矛盾的记法。
- 为什么是阻断：`C-NAIVE-TREE` 是 P6 LM `dX`（含 `det_gemm_linear_input_gradient`
  与 `SM90LMHeadOp.backward`）的唯一 CUDA gold；错误转置会使参考形状错误或
  直接报错，A3/A6 的 LM `dX` 精度门禁与证据链失效。
- 必须修复：统一权重符号约定，并把第 148 行改为 `(dY, W)`（native `[N,K]`
  权重在这里正好是 `[K_reduction, N_out]`）；在 §4.2/§2.4 明确写出 forward 使用
  `(x, W^T)`、`dX` 使用 `(dY, W)`，并自检其他参考算子调用方向。

### B3. A5/T5 声称 `T-LMHEAD-BWD-FP32` 由 T4 输出列切分覆盖，但 T4 未定义该路径（§2.3 A5 第 114 行；§4.3.4 T5 第 487–490 行；§4.3.4 T4 第 466–471 行；§4.4 第 601 行）

- 对应任务要求：C.1/C.3 split/tiling 覆盖与输入梯度证据闭合；A5（非 tree
  路径由行/输出列/重复运行 raw-bit 不变性覆盖）；A3 中 `T-LMHEAD-BWD-FP32`。
- 方案位置：§2.3 A5 第 114 行；§4.3.4 T5 第 487–490 行；§4.3.4 T4 第
  466–471 行；§4.4 T4 行第 601 行。
- 问题：T5 第 487–490 行明确声称 `C-LMHEAD-BLOCK`、`T-LMHEAD-FP32`、
  `T-LMHEAD-BWD-FP32`、`C-CUBLASLT` 由 “A4 行不变性、T4 输出列切分与
  `differing_between_runs`” 覆盖；但 T4 第 466–471 行实际只列出了
  `C-SM90-TREE`/`T-TREE` 的 `det_gemm_linear` forward、
  `C-LMHEAD-BLOCK`（`SM90LMHeadOp.forward`）、`T-TREE` 的
  `TritonLMHeadOp.forward`、`T-LMHEAD-FP32` 的 `forward_fp32`/prepared，
  **没有** `T-LMHEAD-BWD-FP32`（`TritonLMHeadOp.backward` 的 `dX`），也没有
  任何 `dX` 输出列切分；§4.4 T4 行同样如此。`C-CUBLASLT` 至少由 T7 第 546–552
  行单独提到复用 T4 N 切分，而 `T-LMHEAD-BWD-FP32` 完全没有对应覆盖定义。
- 为什么是阻断：A3/A5 要求的 `T-LMHEAD-BWD-FP32` 路径在非 tree 的 K split
  被明确排除后，既无输出列切分 raw-bit 检查，也无其他 tiling/split 变体
  定义；T5 的“已覆盖”声明不成立，属于关键验收点遗漏与证据链缺口。
- 必须修复：在 T4 中补充 `T-LMHEAD-BWD-FP32` `dX` 的输出列（hidden 维
  `N=6144`，2/4 片）raw-bit 切分测试（并写入 §4.4 T4 行），或修改 A5/T5
  明确给出该路径的替代 split/tiling 覆盖与理由；同时明确 `C-CUBLASLT` 是否
  正式纳入 T4（或仅由其 T7 覆盖），避免再次出现“声称覆盖但测试未定义”。

## 非阻断建议

1. **T1 的 M 子集与 LM 成本口径再对齐**：§4.3.4 T1 第 432 行及 §4.4 T1
   第 598 行对 T-TREE 统一取 `M ∈ {1,8,64,256}`，但 §4.3.1 第 335–337、345 行
   与 §4.4 第 587、590、593 行将 P6/TritonLMHeadOp 限制在 `M ≤ 64`（§3.2
   第 243–250 行说明逐行 workspace 成本很高）。建议明确 T1 的 M=256 是否只
   适用于 P1–P5，P6/LM 仍取 ≤64；另外 T3 的 O 投影 `M=4096` 远超 workspace
   触发阈值（`node_count=1023, N=6144` 时 `M≥22` 即超 128M），可用更小 M 降低
   验证耗时。
2. **负控制构造的确定性**：T5 第 524–530 行的 8 路 left-fold 负控制写“必要时
   选多 seed/对抗输入”，建议改为预先构造可证明会产生不同 BF16 舍入的合成
   partials（或明确固定 seed 并记录为何可证伪），避免看起来像调参直至通过；
   此外 `K1=⌊0.3K⌋` 对多数 GLM K 不满足 `K%32=0`，可能切换到 naive 路径，
   与“确保差异来自合并顺序/切分而非路径切换”的要求冲突，建议只使用保持
   路径一致的 left-fold，或显式断言路径一致并排除路径切换样本。
3. **RFC §4 严格模式证据字段**：§4.2 JSON schema 的 invariance 行目前只列
   `variant/M/mismatches/passed`。建议明确记录并断言 `N > 0`（避免空张量
   恒真通过）、`mismatches = 0/N`、`mean/max abs diff = 0` 以及首个差异
   `(row,col)`；accuracy 行建议显式包含 `comparison_lhs_role`、
   `comparison_rhs_role` 与 tolerance resolution 值，以完整对应 RFC §4
   的 strict/agreement 证据口径。
4. **LM gold 的内存/耗时估算**：P6 CUDA forward `M=512` 使用
   `DetGemmTreeReferenceOp`（leaf-space 192 叶、383 节点；若参考实现同时保留
   `[192,512,154880]` 级叶子或树中间张量，BF16/FP32 下可能达数十 GB）未在
   R9 中给出内存估算。建议说明 gold 是否按行分块计算并记录峰值显存，必要时
   限制该 M 或增加 row-chunked gold 路径。
5. **一页图与设计命令同步**：onepager 第 108–110 行的 H20 命令没有
   `RL_KERNEL_DET_GEMM_BACKEND=sm90` 前缀，而设计 §4.6 第 663–665 行的主命令
   明确带该前缀（第 688–690 行还要求主证据解析为 `sm90`）。建议在 onepager
   中补上相同环境变量，避免执行者误用 `auto`/cublaslt；同时建议本地渲染
   检查 Mermaid subgraph 链接与 `&` 标签。
6. **符号与 T2/T5 细节澄清**：§2.2 中 `Dv = 256（V）` 与 `V = 154,880` 同时
   使用符号 `V`，建议区分 vocab 与 V-head-dim；T2 第 441–444 行的 ragged
   `M=3,N=37` 建议明确只比较有效 `(leaf,row,col)` 或先初始化 padding 区，
   避免未初始化 workspace padding 影响 raw-bit 比较；T5 涉及 padded LM `dX`
   时建议明确 `dY` padding 列置零与结果记录位置。
7. **背景信息的来源精度**：§1.1 第 28–31 行加入 “256 专家 top-8 MoE 加 1 个
   shared expert” 等信息，超出本 task 给出的“前 3 层 dense，之后 75 层 MoE；
   demo 以外信息与本 row 相关性有限”。若来自 RFC §2/Miles 文档，建议精确
   标注引用位置或精简到与本 row 验收相关的事实，避免背景断言争议。

## 结论

`需要修改`

存在 3 个阻断问题（P5 `dX` reduction/leaf 数错误、LM `dX` gold 转置记法
自相矛盾、`T-LMHEAD-BWD-FP32` 的 T4 输出列覆盖声明与实际测试定义不一致）。
修复上述阻断并自检全文一致性后，可再提交 Round 3 审阅。
