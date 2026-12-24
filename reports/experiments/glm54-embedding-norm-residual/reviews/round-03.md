# Round 03 零上下文审阅记录 — GLM-5.4 `embedding_norm_residual`（RFC #1388 row 12）

- 审阅对象：
  - `docs/architecture/glm54-embedding-norm-residual-design.md`
  - `docs/architecture/glm54-embedding-norm-residual-onepager.md`
- 审阅基准：本轮任务原始要求（work item 12 原文、Issue #1388 相关事实、本轮方案覆盖要求）。
- 审阅范围声明：仅阅读上述两份方案文件与任务要求；未阅读仓库代码、测试、git 历史、其他文档、之前审阅记录或任何其他文件；未调用网络；未修改方案文件；未做任何 commit/push/PR/GitHub 操作。
- 日期：2026-12-24

---

## 1. 阻断问题

无。

已对照任务要求逐项核对，未发现阻断级事实错误、数学/接口错误、无法实现或自相矛盾：

- **覆盖完整性**：背景（§1：GLM-5.4 位置、row 12 对 13/14/22/23/28/32 的基础作用、embedding/RMSNorm/residual/cast/packed-padded/adapter 梯度五类重要性）、具体任务与验收点（§2.2 A1–A7 + §2.4 范围边界）、方案（§3 基线/差距、§4 算术契约/接口/测试/证据/相邻 row/PR）、H20 验证计划（§5 环境、构建、命令、证据模板）、风险与需确认事项（§6 R1–R11）、一页图（三部分 + Mermaid）均覆盖任务要求。
- **关键数值自洽**：RMSNorm eps 敏感例 `x=1e-3` 的 `y≈0.30151 / 0.70711 / 0.99010`、差值 `≈0.4056 / 0.6886`、阈值 `≈0.0560` 与公式和 `ws1.json` 口径一致；residual cast 敏感例 `BF16(1.0 + 2^-8)=1.0`（ties-to-even）与错误 FP32 跨层累加 `1.0078125` 正确；LoRA zero-init 期望（`B=0 → dB≠0, dA=0`；`A=0 → dB=0, dA≠0`）与 staged 公式一致；`q_b_proj=64×(192+64)=16384`、`kv_b_proj=64×(192+256)=28672`、`kv_a_proj_with_mqa=576`、`q_a_proj=6144→2048`、`o_proj=16384→6144` 与 issue 维度一致；embedding 表 BF16 1.772 GiB / FP32 3.545 GiB 正确；106 slots = 26 prelude + 28 core×2 + 24 coda 与 78 物理层及 core 26–53 自洽。
- **测试设计**：正例/反例、packed/padded/permuted/chunked、3D/4D/非连续、cast 点、RMSNorm epsilon 正负例、RMSNorm `mask` 与 canonical `keys=-1` 语义、embedding 重复 id/非法 id、adapter 路径（WS1 C4 与 LoRA 双解释）、两 visit 共享 norm 的 canonical 多 use、确定性与 layout 不变性均覆盖；并正确区分 row 12 自有 row-wise 路径的 bitwise 与 LoRA/GEMM 链的容差断言。
- **诚实性与口径**：明确声明本机无 GPU、H20 结果未运行；不声称跨引擎 strict parity；ROCm 明确 pending；row 27 两 visit 求和、row 13/23/28 职责边界清楚；R1–R11 对未知点与待主人拍板事项披露充分。
- **一页图一致性**：背景/任务/方案三部分与设计文档一致；数值敏感例、cast 表、layout 口径、LoRA 边界、H20 命令、PR 规则与设计文档无实质冲突。

---

## 2. 非阻断建议

1. **A4 负例表述与正文语义相反，建议修正**
   - 位置：设计文档 §2.2 A4 表格「对应验证」负例「非零 padding 上游梯度必须改变 dweight（证明确实被 mask/key 排除）」；one-pager A4 有相近压缩表述。
   - 问题：按字面是“被 mask/key 排除后 dweight 仍改变”，与 §4.3.2、§4.3.5 的“未 mask/未设 `key=-1` 时 dweight 改变（敏感度）；启用 mask/keys=-1 排除后 padding 不贡献、dweight 与无 padding 相同”相反，实现者可能写反断言。
   - 建议：改为“未 mask 且未设 `key=-1` 时，非零 padding 上游必须改变 dweight；启用 mask/`keys=-1` 后，padding 行（含非有限上游）不贡献 active dweight”，并同步 one-pager。

2. **Residual 契约权威性与 `torch.add` 的验证顺序需写死**
   - 位置：设计文档 §4.1 第 3 条、§4.2 `glm54_residual_add`、§6 R2。
   - 问题：§4.1 将 `BF16(FP32(h)+FP32(delta))` 称为“冻结的算术契约”，但同条又写“若 PyTorch 实际行为有差异，以实测为准”；§4.2 又写返回“`hidden + delta`（或经 H20 验证的 `(hidden.float()+delta.float()).to(bfloat16)`，二者取逐 bit 一致者）”。若两者在 H20 上不一致，“以实测为准”会把实现行为凌驾于契约与上游语义之上。
   - 建议：明确显式 FP32 相加后单次 BF16 cast 为契约真值，`torch.add` 是候选实现、必须验证一致，不一致时默认使用显式 cast 并记录；若上游 Miles/SGLang 语义（含 residual stream dtype、norm weight dtype）不同，则属于 R2 契约变更，需主人重新确认，不在测试中静默吸收。建议把 R2 的关键口径核对列为进入实现的前置 gate。

3. **Triton 的“核心测试 vs 可选 cross-check”定位不一致**
   - 位置：设计文档 §4.3.2 A1 正例梯度条目「triton 与 canonical_embedding（family `"cuda"`）与稳定 FP32 left-fold 参考逐 bit」；对比 §4.3.6、§4.6、§5.2 第 3 条与 one-pager A6 的“Triton 为可选 cross-check，缺依赖可 skip 单列，核心 0 skipped”。
   - 问题：A1 正文把 Triton 梯度 parity 写成无条件正例；缺 Triton 时该测试是否允许 skip 不明确，与核心 0 skipped 口径可能冲突。
   - 建议：统一标记为 optional（例如 `pytest.mark.optional_triton` 或证据中明确“Triton 可用则必跑并记录，缺依赖按非核心 skip 单列”）；核心 A1 证据以 canonical/FP32 left-fold bitwise 为准。若希望 H20 上 Triton 必跑，则从“可选”列表中移出并在 §5.2 写明。

4. **`glm54_rms_norm` 的 “fail-closed” 与 CPU gold 路径表述歧义**
   - 位置：设计文档 §4.2 `glm54_rms_norm` 条目；§4.3.3 与 §4.6 CPU 测试命令。
   - 问题：「CUDA 走 `RMSNormCudaOp`/`RMSNormCuda`，CPU gold 走 `NativeRMSNormOp`；无 CUDA extension 时 fail-closed（不静默切 CPU）」可被读成所有 device 都要求 CUDA extension，与无 GPU/无 `_C` 机器可运行 CPU 测试相矛盾。
   - 建议：明确按输入 device 显式分派：CPU tensor 走 `NativeRMSNormOp`；CUDA tensor 走 CUDA op，且 `_C` 不可用时 fail-closed，不通过 device 分派静默切换到不同执行语义；`glm54_embedding` 同样写明。

5. **`glm54_layer_shell` canonical 模式的 shape 与 callback 契约需明确**
   - 位置：设计文档 §4.2 `glm54_layer_shell`；§4.3.4、§4.3.5。
   - 问题：提供 `logical_keys` 时“shell 将 hidden 展平为 `[T,H]`”，但未说明返回值是否恢复输入 `[...,H]`，以及 `attn_fn`/`mlp_fn` 收到 `[B,S,H]` 还是 `[T,H]`。A4 在 padded `[B,S,H]` 上比较 active 输出时，这会带来接口分歧。
   - 建议：规定 canonical 模式输入为 `[T,H]`（或显式声明自动展平并恢复原 shape），返回与输入同 shape；明确 callback 输入/输出 shape 及与 `logical_keys` 行数的对应关系；在 A4 生成器中固定 2D logical 展平 + keys 用法。

6. **Evidence 模板拆分 `model revision` 与 `fixture/checkpoint`，并固定 synthetic 资产标识**
   - 位置：设计文档 §5.3 证据模板「Fixture / model identity」；§4.4。
   - 问题：RFC §4 要求分别记录 model revision 与 fixture/checkpoint；模板合写为“model revision/fixture”。本行测试使用 synthetic seeded tensors、不下载 checkpoint，容易漏记实际参考的 config/model revision（如官方 `config.json` 来源与读取日期、Miles spec commit `96842d30...`、shape/spec/seed）。
   - 建议：模板拆为独立字段：`Model/config revision`、`Fixture/checkpoint`（synthetic 时写 seed/spec/dtype/shape；接入 row 04 时写 fixture id）、`Token counts`（各测试 active/padding N）；负例逐项记录 first failing op。

7. **“bitwise” 比较需统一 raw-bit helper 并定义 NaN / `-0.0` 语义**
   - 位置：设计文档 §4.3.2（`-0.0`、次正规）、§4.3.5（避免 signed-zero 歧义）、§4.4、§5.2 第 5 条。
   - 问题：多处要求逐 bit/raw bits，但未规定比较 helper；`torch.equal` 对 NaN 返回 False、对 `-0.0/+0.0` 视为相等，无法覆盖 raw-bit invariance 与 signed-zero 断言（如 dweight 未索引行、masked padding 行）。
   - 建议：定义 raw-bit helper（BF16/FP16 `view(torch.int16)`，FP32 `view(torch.int32)`），或对非 NaN 用 `assert_close(atol=0, rtol=0)` 且额外断言 sign bit；NaN 位置单独用 `isnan` 或 bit 模式断言；§4.4 明确 mismatch 按 raw bits 计。

8. **LoRA 容差映射与 rank/alpha 负例的落点需明确**
   - 位置：设计文档 §4.3.5 核心实现、断言与负例；§6 R4。
   - 问题：(a) `ws1.json` 无 LoRA op class，测试拟映射到 `reduction` 的 BF16 `atol=0.1, rtol=2e-2`（待主人确认）；若硬编码进测试，owner 改口径会牵动测试。(b) 纯 PyTorch pinned 公式无生产 LoRA wrapper（归 row 27），“错 rank=8 / 错 alpha / A/B dtype 非 BF16 报错”缺少明确校验归属；若由测试 helper 自检，则只测了辅助代码。
   - 建议：把 op class / tolerance 映射参数化并在证据中标注 “contract mapping pending owner confirmation”，始终输出 raw `max_abs/max_rel`；明确 rank/alpha/dtype 校验由测试辅助构造函数负责，并保留“错误 scale/公式导致容差失败”为真正的数值负例；R4 确认后固化。

9. **A5 链 (ii) 关于 base 权重作用的表述易误读**
   - 位置：设计文档 §4.3.5「两段 shape-correct 链 (ii)」尾注；one-pager A5。
   - 问题：「否则 `q_a_proj` 的 `dA` 经 base 路径可能为零，只剩 adapter 路径」表述不清：adapter 路径正是被测对象；实际需求是 `q_up`/`o_proj` 的 base/stand-in 权重非零，保证上游 `dL/dq` 不为零，避免 A/B 因上游零梯度而“假零”。
   - 建议：改为“`q_up`/`o_proj` 的 base 权重取非零随机值，避免上游梯度恒为零导致 `q_a_proj` A/B 梯度为零”，并明确 loss 定义（如 active 行 hidden 的确定性加权和）与 mask 方式。

10. **直接 SM90 embedding 梯度判定的“或记录实际差异”需有明确 gate**
    - 位置：设计文档 §4.3.2 A1 正例「直接 SM90 反向」。
    - 问题：“按 WS1 容差判定或记录实际差异”给了失败逃生口；qualification 需明确 pass/fail。重复 id/大幅值放大用例下 BF16 累加可能超容差，应给出明确处置。
    - 建议：明确“核心验收不依赖 SM90 直接反向精度”：固定 layout 仅做确定性与容差报告；重复 id 放大用例定位为诊断/敏感度用例；超容差时记录为 R3 已知限制，由主人决定修共享 backward 或在 GLM 路径固定使用 canonical，不得将超容差写为资格通过。

11. **一页图风险与 ROCm 措辞可补全**
    - 位置：one-pager「关键风险 / 待主人确认」；Plan「ROCm shortcut」。
    - 问题：一页图只列 6 条风险，未列 R8（H20/镜像可用性，直接影响 A6 的 0-skipped 证据承诺）与 R11（LoRA target shape 来源/剩余 attention targets）；“ROCm shortcut 仅 gfx942 + 2 的幂宽 (H=6144 不支持)”省略了设计文档 §3.1 的“退回 `F.rms_norm` 参考”，可能被误读为 ROCm 完全不可用。
    - 建议：补 H20 可用性/构建失败走向与 target shape 归属两条关键风险；将 ROCm 表述改为“H=6144 不走已验证 shortcut，退回 `F.rms_norm`；本行不声称 ROCm 资格，row 50 承接”。（不要求复述 §6 全部 11 条。）

12. **PR 分支表述应与既有工作分支对齐**
    - 位置：设计文档 §4.6「分支/底座」vs 文档头部表格。
    - 问题：头部已明确工作分支 `feat/rfc1388-12-embedding-norm-residual`（base `8d2aaa3d`），§4.6 却写“新分支从 main @ `8d2aaa3d`（或合并时最新 main）切出”；若照此另切分支，会与任务给定的工作区/分支约定不一致。
    - 建议：改为“在既有工作分支 `feat/rfc1388-12-embedding-norm-residual` 上提交；若需同步最新 main，则记录 rebase/merge 后的 base commit；PR base 为 `main`”。

---

## 3. 结论

**通过**（0 阻断问题）。

按本轮规则，方案应立即冻结并停止吸收上述非阻断建议改主稿；上述建议可由主人决定是否留待实现阶段或后续 row 顺带处理。
