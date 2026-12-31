# GLM-5.4 `embedding_norm_residual` 方案审阅（Round 01）

审阅对象：
- `docs/architecture/glm54-embedding-norm-residual-design.md`
- `docs/architecture/glm54-embedding-norm-residual-onepager.md`

## 1. 阻断问题

1. **A2 `eps` 敏感度负例的数值判据不成立，错误 `eps`/公式可能静默通过**
   - 位置：设计文档 §4.3.3 “A2 RMSNorm epsilon / cast 测试” → “**eps 敏感正例**”（约第 262 行）；一页图 §2 A2 也声称该用例可区分 `1e-5`、`1e-6` 与 `1/(sqrt(mean)+eps)`。
   - 问题：方案给出用 `x = full((T,H), 1e-2)`（`mean(x^2) ≈ 1e-4`）来证明错误候选相对 `eps=1e-5` “超出 `forward_accuracy` 容差（差值 ~4% 远大于 BF16 ulp 与容差）”。但按 §3.4 的 `reduction` BF16 `forward_accuracy` 容差 `atol=5e-2, rtol=2e-2`，当 weight≈1 时：`eps=1e-5` 的正确输出约 `0.9535`；`eps=1e-6` 输出约 `0.9950`，绝对差约 `0.0416`；错误公式 `1/(sqrt(mean)+eps)` 输出约 `0.9990`，差约 `0.0455`。对应容差阈值约 `0.05 + 0.02×0.9535 ≈ 0.069`（及约 `0.070`），两者都**不会**被判为超出容差。即使 weight 用随机分布，也只有 `|w| > 约 2.22` 的元素才可能触发，依赖权重尺度而非方案写出的构造；`~4%` 的说法忽略了 `atol`。
   - 为什么阻断：A2 是 row 12 的核心验收点（GLM 特有 `eps=1e-5` 与 `1/(sqrt(mean)+eps)` 的区分）。按方案构造，负例可能通过，无法证明测试能检出错误 epsilon 或错误公式，属于数值/数学错误，资格证据会失真。
   - 建议修复方向：把敏感度向量建在 `mean(x^2)` 与 `eps` 可比处（例如 `x≈1e-3`，`m≈1e-6`：正确 `y≈0.30`，`eps=1e-6` 时 `y≈0.71`，错误公式时 `y≈0.99`，均远超容差）；或把 weight 放大到约 `10–100`；或改用 raw-bit/元素 mismatch 判据而非 `forward_accuracy` 容差。在方案中写明所选向量的期望 `max_abs` 与对应容差计算，并同时覆盖 BF16/FP32 weight 及 `(x*r)*w` 顺序的可区分向量。

2. **A5 LoRA 测试链的 `residual_add` 维度不匹配，`q_a_proj`/`gate_proj` 输出无法直接进入 residual**
   - 位置：设计文档 §2.2 A5 表（约第 51 行）与 §4.3.5 “A5 Adapter 梯度测试 → LoRA adapter 路径 → 小链”（约第 301 行）。
   - 问题：小链写成 `embedding -> pre-RMSNorm -> LoRA projection (rank 16, alpha 32; A/B trainable) -> residual_add -> post-RMSNorm -> LoRA MLP (or stub returning BF16) -> residual_add -> loss`，同时要求覆盖 `q_a_proj` `6144→2048`、dense `gate_proj` `6144→12288`、shared `gate_proj` `6144→2048`。这些投影的输出维分别是 2048 或 12288，不是 `hidden=6144`，无法与 `[T, 6144]` 的 `hidden` 做 `glm54_residual_add`（§4.2 要求 residual 两侧为 `[*, 6144]` BF16）。把它们直接接 `residual_add` 会形状错误；若只是把 loss 挂在 2048/12288 输出上，则没有覆盖方案声称的“从 residual→RMSNorm→embedding 的梯度进入 A/B”路径。只有 attention/MLP 的输出投影（`o_proj`、`down_proj`）才直接回到 `H=6144` 的 residual。
   - 为什么阻断：A5 的核心验收要求以 GLM LoRA target 形状测试进入 adapter 路径的梯度；当前链路对 `q_a_proj`、dense/shared `gate_proj` 不可实现，也无法验证方案声明的梯度路径，属于接口/形状错误。
   - 建议修复方向：明确每个节点的 shape。若走“经 residual 回到 norm/embedding”的链，使用 `out=6144` 的 target（如 `o_proj 6144→6144`、dense `down_proj 12288→6144`、shared `down_proj 2048→6144`），或注入返回 BF16 `[T, 6144]` 的 block stub，在 stub 内部执行 `q_a_proj`/`gate_proj` LoRA 及后续投影；若要测试 `q_a_proj`/`gate_proj` 的 A/B 梯度，请给出从 residual/loss 经 `q_b_proj`/attention→`o_proj` 或 MLP `gate/up/down` 到该 A/B 的完整前向与反向形状链，并逐节点列出维度。

3. **A5 LoRA zero-init 的梯度结论写反（zero-B 时是 `dA=0`、`dB≠0`）**
   - 位置：设计文档 §4.3.5 “A5 Adapter 梯度测试 → LoRA adapter 路径 → 断言”（约第 302 行）。
   - 问题：按 §3.3 与 §4.1 第 4 条的公式 `h = BF16(x A^T)`、`delta = FP32(h B^T) * scale`、`y = BF16(FP32(y_base) + delta)`，其中 `A [r,in]`、`B [out,r]`：当 `B=0` 时，`dL/dB = scale · g^T h ≠ 0`（`h` 非零），而 `dL/dh ∝ g B = 0`，因此 `dL/dA = 0`；当 `A=0` 时则 `dL/dB=0`、`dL/dA≠0`。方案写“**zero-B 初始化时 B 首步零梯度属正常**”恰好相反。并且只要求“random 非零 B”时，如果 `A` 为零初始化，仍不能保证 A、B 两者梯度都非零。
   - 为什么阻断：A5 要求断言 A/B 梯度 finite 且非零；按错误结论实现的测试会得到错误的零/非零期望（或误把合法的首步零梯度判为失败），属于核心数学错误。
   - 建议修复方向：修正推导描述；测试固定 A、B 均为非零（或按 `LoraAdapter` 实际初始化约定断言：zero-B 时 `dB` 非零、`dA` 为零，并明确这是首步预期；zero-A 反之）；增加首步 zero-init 的对照用例，显式验证正确的零/非零分布。

4. **logical key 的重复语义自相矛盾：“同 key 跨 chunk 合并”与“重复 logical keys 被拒绝”不能同时成立**
   - 位置：设计文档 §4.3.1 “多 visit / 共享权重 keys”（约第 239 行）写“测试验证同 key 跨 chunk 合并、不同 visit 不冲突”；§4.3.5 A4/A5 负例（约第 296 行）写“重复 logical keys … 被拒绝”。
   - 问题：canonical session 对 logical key 的契约未定义且两处矛盾。若同一 `(visit, sample, position)` 或 `(sample, position)` 在多个 chunk/use 中出现时被合并（“跨 chunk 合并”），则重复 key 属于合法输入，不能同时作为非法输入拒绝；若 session 对重复 key fail-closed 拒绝，则“同 key 跨 chunk 合并”不可能成立。A4/A5 的 `chunked`、多 use、共享 norm 权重与负例都依赖这一契约，当前方案无法唯一实现。另，3 列 keys `(visit, sample, position)` 下 padding 通过 `keys[:,0] = -1` 过滤，剩余两列的占位约定也未明说。
   - 为什么阻断：这是 A4/A5 测试设计的直接自相矛盾，且涉及 canonical session 的接口语义；实现者无法同时满足两条测试。
   - 建议修复方向：明确区分“同一 `parameter_id` 的多次 use/chunk，各行 logical key 互不重复，session 合并贡献/梯度”与“同一 use 或同一逻辑集合内重复 key”；若 session 实际拒绝重复 key，删除/改写“同 key 跨 chunk 合并”；若允许合并，删除拒绝负例并改为重复贡献顺序的确定性断言。同时明确 3 列 keys 下 padding 行 `keys[:,0]=-1` 后 `sample_id`/`position` 的占位规则。

## 2. 非阻断建议

1. **证据字段与 RFC §4 / issue 约定对齐**：§4.4 与 §5.3 evidence 模板已覆盖 device/driver/CUDA/PyTorch/Triton/commit/命令/token 数/mismatch/max abs，但 §5.3 模板缺少 `mean_abs`、拓扑（1× H20）、model/fixture（synthetic seeded table 或 row 04 fixture id）、policy version、replay settings。建议在模板中显式列入，对 row 12 单算子资格不适用的 `policy version/replay/topology` 明确写 `N/A (single-op qualification)`，并保留 `first failing op`、未运行项。§4.6 PR 计划建议补充 issue 约定中的 claim comment 步骤（work-item ID、target hardware、proposed PR scope），并在 PR 中链接证据。
2. **A1 FP32 golden 表达式会分配整表拷贝**：§4.3.2（约第 245 行）写“避免分配整个 FP32 拷贝时用 `weight.float()[ids]`”，但 `weight.float()` 会先分配完整的 `[154880, 6144]` FP32 表（约 3.545 GiB）；应改为 `weight[ids].float()`（先按行采样再上采样）。同时“预计 < 10 GiB”的峰值显存偏乐观（candidate/gold dweight、FP32 表、FP32 临时量可能超过），建议实现时记录 `torch.cuda.max_memory_allocated/reserved` 实际值。
3. **A1/A2 “逐 bit” 比较口径表述**：BF16 输出不能与 FP32 golden 直接 `torch.equal`；请明确所有 bitwise 断言是“在声明 dtype 下比较 raw bits，golden 先 cast 到该 dtype”，而 FP32 golden 与 BF16 candidate 的差异按 `elementwise`/`reduction` 容差或记录；对齐 §4.3.2、§4.3.3 与 §4.4 的表述，区分 `weight[ids]` 的 bitwise 与 `weight.float()[ids]` 的数值比较。
4. **输入接口契约的内部不一致**：§4.2 `glm54_rms_norm` 声明支持 `[..., H]`，但 §4.3.3 负例要求“x 非 2D/3D 报错”（4D 是否允许未定）；§4.3.3 正例要求“非连续 strided 输入前向逐 bit 相同”，但 §3.1 说明 `RMSNormCuda` 断言 contiguous。请明确 wrapper 对 4D 与非连续输入是 `.contiguous()` 规范化还是拒绝。另 §4.2 `glm54_residual_add` 写“校验 dtype 均为 BF16（reference 测试可显式用 FP32）”，请给出显式 `allow_fp32`/`dtype` 参数，或说明 reference 直接调用公式而非该 wrapper。
5. **A3 cast 可区分性用例需要具体化**：§4.3.4 的单个 `a=1.0, b=2^-9` 用例中 `b` 已是精确 BF16，且“FP32 加后转 BF16”与“BF16 加”都会得到 `1.0`，本身不能区分两种 cast 路线（“多组值放大”未给具体值）。建议加入能区分“每层 BF16 residual”与“FP32 residual 跨层保留”的具体序列（例如 `hidden=1.0`，两次 residual 的 BF16 delta 均为 `2^-8`：逐层 ties-to-even 后保持 `1.0`，FP32 累加后为 `1.0078125`），并为 `(x*r)*w` 与 `x*(r*w)` 构造能跨 BF16 rounding boundary 的 crafted 向量；否则 cast 顺序错误可能通过测试。
6. **A4 `mask` 路径与 canonical 的 bitwise 断言、signed zero 与 NaN padding 边界**：FP32 left-fold 对补零的 padding 行与 canonical 过滤后的左折叠通常在数值上一致，但 `-0.0/+0.0` 的累加符号可能产生 raw-bit 差异（尤其测试含零行与 signed gradient 时）；建议明确 signed-zero 政策，或对 `dweight` bitwise 比较排除零行/规范符号。另 `mask` 路径不排序，仅在 padded-left/right 等 active 相对顺序等于 canonical 的布局下可声明与 canonical 逐 bit 相同，不适用于 `permuted`；请写明范围。`padding 行输出要求有限` 与“NaN padding 行”测试冲突，应限定为有限 padding 行。
7. **`glm54_layer_shell` 与 canonical session 的接线**：§4.2 的 shell 使用直接 `glm54_rms_norm`，签名没有 `logical_keys`/session 参数；若 A4 的“参数梯度逐 bit layout 不变”也包含 shell 中两层 norm 的 `dw`，需在活跃 session 下像 Qwen3 `_rms` 一样切换到 `canonical_cuda_rmsnorm`，否则应明确 shell 只承诺 forward/per-token 梯度，参数梯度由 `glm54_canonical_rms_norm` 单独测试。
8. **容差与 op class 明确化**：§4.3.3 用 `NativeRMSNormOp.forward_fp32` vs FP64 公式时却按 `reduction` BF16 容差（`atol=5e-2`）断言，过于宽松，可能掩盖 golden 实现问题；建议 FP32 golden 对 FP64 用 FP32 容差或至少记录实际 max_abs。A5 的 `dA/dB`/`dx` 梯度判定请明确采用 `ws1.json` 的哪个 op class（`reduction` 还是 `elementwise`），不要写“对应容差”留白。
9. **T=0 行为的假设需先验证**：§4.2/A1 声称 `glm54_embedding` 的 `T=0` 返回空且“与现有 embedding 实现一致”，但 §3.1 已知 RMSNorm binding 无 `T=0` 保护（`<<<T,...>>>`）。请确认 `_C.embedding_sm90_forward` / SM90 embedding 是否也支持 grid=0；若不支持，应与 R6 一致改为 fail-closed 或记录明确的 kernel 修复需求，并补充 `glm54_residual_add`/`glm54_layer_shell` 的 `T=0` 策略。
10. **Triton candidate 与测试标记**：§3.1/§3.2 将 Triton RMSNorm/embedding 列为 candidate，但 A2 测试清单未列 Triton RMSNorm，§4.2 wrapper 默认只说明 SM90/Native；请明确 `op` 注入如何选择 Triton、是否作为 CUDA-first 的补充证据以及不通过时的 fail-closed 行为。另请区分哪些 canonical session 测试依赖 `canonical_cuda_rmsnorm`/GPU（CPU 逻辑测试无法覆盖），避免一页图“CPU 逻辑 + H20”造成覆盖误读。
11. **A5 frozen/unfrozen 的梯度路径说明**：frozen 模式下 embedding/norm 权重 `requires_grad=False`，embedding 输出通常不再 `requires_grad`，梯度不会真正“经过 embedding/norm 回到参数”；请分别写清 frozen 模式（只验证 A/B 与 base 不被更新）与 unfrozen 模式（验证 embedding/norm 梯度）的断言，避免 §4.3.5 “经共享权重路径回到 embedding/norm”在 frozen 模式下被误读。另建议明确 LoRA 链中 `h_ad = BF16(xA^T)`、`delta = FP32(hB^T)*scale`、epilogue 三个 cast 点分别的测试。
12. **文档/一页图一致性与基线完整性**：一页图 A6 写 H20 pytest “0 failed/0 skipped”，设计文档 §5.2 允许“因明确未实现依赖 skip 并记录”；建议统一为“0 failed；skip 仅允许有记录的非核心依赖项”或反之。设计文档第 24 行 “BF16/BF16” 表述不清（建议明确 embedding/LM head 均为 BF16 或模型精度）。§2.3 可补全 task 给出的 MLA 维度（64 heads、Q/KV LoRA ranks 2,048/512、QK 192+64、V 256）以便基线自洽；R10 中 “GDN” 不属于任务给出的 GLM-5.4 事实，建议删除或注明来源/范围。设计文档与一页图引用的 `reports/.../reviews/summary.md` 需确认最终生成，避免交付死链。

## 3. 结论

不通过
