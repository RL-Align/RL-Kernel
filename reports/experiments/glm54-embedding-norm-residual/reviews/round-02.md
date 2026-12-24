# GLM-5.4 `embedding_norm_residual` 方案审阅记录（Round 02）

审阅范围：`docs/architecture/glm54-embedding-norm-residual-design.md`、`docs/architecture/glm54-embedding-norm-residual-onepager.md`，对照任务原始要求与 Issue #1388 事实；本轮只审阅方案，不读仓库代码/测试/历史/其他文档。

## 1. 阻断问题

1. **B1｜LoRA/GEMM 链的 per-token `d_hidden`/`dx` 被要求跨 layout 逐 bit，超出实际可保证范围且与文档自身说明矛盾**
   - 位置：设计文档 §2.2 验收表 A5 行（layout 栏，约 line 51）；§4.3.5「梯度进入 adapter 路径（A5）」的 **Layout 边界**（约 line 329）；一页图 §2 A5 行（line 50）。
   - 问题：方案要求 LoRA adapter 链（dense/shared MLP 与 `q_a_proj` 链）的 per-token `d_hidden`/`dx` 在 canonical / packed / padded / permuted / chunked 下逐 bit 相同，只把 `dA/dB` 排除在逐 bit 之外。但该链的 per-token 梯度要经过 base + LoRA 的 matmul（K 可达 6144/12288/16384，SM90 上还可能走 DeepGEMM），GEMM 每行输出会随 batch 维度 M、行序、对齐/分块与 kernel 选择而变化；文档 §3.3 自己写明 `lora_backward` 的 `dA/dB` 用 `torch.mm`、run-to-run 确定但不 batch-invariant，而 `dx`/`d_hidden` 同样经过 matmul，不能据此承诺跨 M/跨 layout 逐 bit。真正可承诺逐 bit layout 不变的，是 row 12 自有的 row-wise 路径：embedding gather、RMSNorm per-row、residual add、token-wise stubs，以及 `canonical_cuda_rmsnorm` / `canonical_embedding` 的 logical-key 参数归并（A4 已另行覆盖）。
   - 影响：按现文在 H20 写测试时，padded（如 M=32）vs packed（M=20）vs chunked（M=5/15）vs canonical 的 LoRA per-token 梯度可能出现 bit mismatch，导致核心 A5 测试假失败；若为了通过改成 tolerance，则与 §2.2 A5 和 §4.4 的 bitwise 验收口径冲突。这是测试设计层面的不可保证断言，不是实现细节。
   - 建议修复方向：把 A5 的梯度断言拆开并同步修改设计文档与一页图：
     - LoRA/GEMM 链的 `d_hidden`/`dx`/`dA`/`dB` 用 WS1 `gradient_accuracy` 容差对比 FP64/FP32 参考，并只要求同一输入重复运行的确定性；不承诺 packed/padded/chunked 跨 M 逐 bit（若确需 permuted 同 M 的逐 bit，须在 H20 实测确认后再声明，并写入风险）。
     - 逐 bit layout invariance 仅断言 row 12 自有的 embedding / RMSNorm / residual / token-wise stub 路径，以及 canonical 参数梯度。
     - 若要在 adapter 上测试 layout invariance，使用无 GEMM、逐行确定的 test stub，或交给 row 27 的 canonical 行折叠；在 §2.2 A5、§4.3.5 Layout 边界、一页图 A5 和 R4 中统一口径。

2. **B2｜两 visit `dw` 测试使用“frozen norm 权重”与 frozen 模式定义自相矛盾，按现文无法观察 `dw`**
   - 位置：设计文档 §4.3.5「梯度进入 adapter 路径（A5）」的 **两 visit 边界**（约 line 328）；对照同节 **frozen / unfrozen 的区分**（约 lines 324-326）、§2.2 A5 行（约 line 51）、§4.2 `glm54_canonical_rms_norm` 描述（约 line 217）。
   - 问题：两 visit 测试写成“用同一组 **frozen norm 权重**（`parameter_id` 相同）在两个 slot/visit 下经 canonical session 调用……验证 `dw` 等于两次 visit 贡献按 logical 顺序之和（逐 bit）”。但文档将 frozen 模式定义为 `norm weight requires_grad=False`、断言 `.grad is None`，并且“只验证 A/B 的梯度”，不声称梯度回到 embedding/norm 参数。若按 frozen 定义执行，权重没有 `.grad`，无法验证 `dw`；若依赖 canonical session 在权重冻结时仍独立记录/返回 dweight rows，则文档没有说明该行为与读取 API。该测试按现文不可实现或自相矛盾。
   - 建议修复方向：明确该 `dw` 多 use 归并测试中 norm 权重设为 `requires_grad=True`（作为测试专用的 unfrozen 设置，与 GLM LoRA 训练冻结 norm 分开），并说明如何读取 canonical 合并后的 `dw`；或者明确 canonical session 在 `requires_grad=False` 时仍提交 rows 的机制与 API，并同步 frozen 模式断言。另建议在该条明确两次 visit 的参考折叠顺序为 `(visit, sample, pos)` 主序（见非阻断建议），避免“按 logical 顺序”产生歧义。

3. **B3｜核心 A5 LoRA 验收依赖 DeepGEMM，却与“核心/GPU 项 0 skipped”及 R8 的 skip 策略冲突**
   - 位置：设计文档 §4.6 本地测试命令段（约 line 399：“若 H20 环境缺少某些依赖（如 DeepGEMM），测试必须明确 skip 并记录原因”）；§5.2 第 3 点（约 line 429：“核心/GPU 项 0 failed、0 skipped；仅可选对照（如 Triton 或 DeepGEMM）skip 非核心”）；§6 R8（约 line 467：“LoRA 测试如缺 DeepGEMM 用独立 FP32/FP64 test oracle 或 skip 并记录”）；一页图 A5（line 50）与 A6（line 51）。
   - 问题：A5“测试进入 adapter 路径的梯度”是 issue 原文的核心验收点，方案中其 LoRA 部分依赖 `LoraAdapter`，而 §3.3 注明 `LoraAdapter` 在 SM90 依赖 DeepGEMM。R8/§4.6 允许缺 DeepGEMM 时“oracle 或 skip”，§5.2/A6 又承诺核心/GPU 项 0 skipped。这导致（a）LoRA adapter 梯度路径没有保证在 H20 上执行的 core 测试；（b）若 H20 缺 DeepGEMM 而 skip，则违背 A6 的 0 skipped；（c）若用 oracle 替代，文档未定义 oracle 是核心测试还是可选对照。A5 与 A6 的验收口径因此不一致。
   - 建议修复方向：定义一个不依赖 DeepGEMM 的 core LoRA 梯度路径测试（例如按冻结公式用纯 PyTorch `torch.mm` / 确定性 test oracle 实现 forward+backward，或确认 `LoraAdapter` 的 PyTorch fallback），在 H20 上必须运行并纳入“核心/GPU 0 skipped”；把 `deepseek_v4.lora`/DeepGEMM 的对照明确标为可选 cross-check。若 DeepGEMM 是必需前置，则写入 §5.1 前置检查与 H20 环境要求，并调整 A6/一页图的 0 skipped 口径，同时更新 R8。需要在实现前把“核心 vs 可选”分类固定下来。

## 2. 非阻断建议

1. **补全 RFC §4 证据字段与模板对齐**：§4.4 提到 model revision/fixture、effective precision、版本、命令、token 数、mismatch、max/mean abs、first failing op，但 §5.3 模板只列 `max_abs/tol`，且未明确 `topology`、`policy version`、`replay 设置`、`mean_abs`、fixture/seed 身份。建议在 §5.3 增加这些字段，或明确标注 row 12 的 operator 级证据中 topology（单卡 H20、无互联）、policy version、replay 为 N/A，并记录 synthetic fixture 的 spec/seed 作为 fixture 身份。
2. **PR/Issue 流程补一条认领评论**：Issue 约定要求 “comment with the work-item ID, target hardware and proposed PR scope”。§4.6 覆盖了 PR body 的 Refs/Labels/证据，但未写实现前在 #1388 评论认领（work-item 12、1× H20 96GB/SM90、proposed PR scope）；建议加入 PR 计划，并保留不擅自添加 GitHub labels 的说明。
3. **现有代码基线补 RFC §3 的跨 row 复用点**：任务给出的 RFC §3 复用起点还包括 `rl_engine/backends/cuda/gemm/det_gemm.py`、`.../cuda/ffn/ffn.py`、`.../cuda/logprob/vocab_parallel_logp.py`；§3 详细覆盖了 RMSNorm、embedding、canonical、residual/adapter，但未说明这三个文件与 row 12 的关系（哪些 cast/residual 边界从 row 13/23/28 继承、是否存在可复用的 residual helper）。建议补一行映射，增强 baseline 可追溯性。
4. **A1 正向断言的 BF16/FP32 口径措辞**：§4.3.2 正例（约 line 249）写“vs `NativeEmbeddingOp.forward_fp32`（FP32）与 `weight[ids]`（BF16）：逐 bit 相同”，容易被理解为 BF16 输出与 FP32 golden 做 bitwise 比较（跨 dtype 不可能）。后续 real-size 条目已说明“BF16 输出逐 bit 等于 `weight[ids]`；不直接对 BF16 做 `torch.equal`”。建议把两句统一：BF16 路径对 `weight[ids]` 逐 bit，FP32 路径对 `forward_fp32` 逐 bit，BF16 vs FP32 golden 只做数值/容差对照。
5. **LoRA 梯度 op class 映射需显式声明**：§3.4 的 `ws1.json` 表中没有 LoRA class，§4.3.5 将 LoRA `dx/dA/dB` 映射到 `reduction` 容差（BF16 `atol=0.1, rtol=2e-2`）。建议写明这是 row 12 为 LoRA 做的 contract 映射决策、请 owner 确认，而不是暗示 `ws1.json` 原生定义；也可同时记录实际 max_abs/max_rel 与两种容差下的判定。
6. **`glm54_rms_norm` 的 CPU gold 与 fail-closed 选择语义**：§4.2 写“CUDA 走 `RMSNormCudaOp`/`RMSNormCuda`，CPU gold 走 `NativeRMSNormOp`；无 CUDA extension 时 fail-closed（不静默切 CPU）”。建议明确 CPU 测试如何显式选择 gold（device=CPU / `op=NativeRMSNormOp`）以及 CUDA device 但无 `_EXT_AVAILABLE` 时如何报错，避免实现时语义含糊。
7. **`glm54_layer_shell` 的 `norm_parameter_ids` 默认值存在跨层碰撞风险**：默认 `("input_layernorm", "post_attention_layernorm")` 未带 layer/slot 前缀；同一 session 若对两个不同层使用默认 id，canonical session 会把不同权重梯度合并。建议在接口 docstring/§4.2 要求调用方按 weight tensor 提供全局唯一的 `parameter_id`（仅共享权重的两 visit 才复用同一 id），或默认值要求显式传入带 scope 的 id。
8. **明确两 visit 的 `dw` 参考顺序**：§4.3.1/§4.3.5 用 `(visit, sample, pos)` 3 列 keys，session 排序为 visit 主序；两 visit `dw` 的“两次 visit 贡献按 logical 顺序之和”应明确参考是按 visit-major 左折叠，还是按 `(sample, pos)` 交错折叠。二者 FP32 累加顺序不同可能产生 bit 差异，建议在测试设计里给出与 session 排序一致的明确公式或示例。
9. **A3 shell cast 敏感序列需固定 norm 配置**：`hidden=1.0`、两次 delta `2^-8` 的示例用于捕获隐式 FP32 residual，但 shell 中间有 RMSNorm；需明确测试中 norm weight 取 1（或通过 stub/阶段直接测 residual）以保证 `RMSNorm(1.0)` 在 BF16 下回到 `1.0`，否则随机 norm weight 会掩盖或改变该 crafted 序列。也可补一个投影输出 BF16 单次舍入 vs 省略 cast 的 crafted 可区分向量，直接覆盖 C3/C6 边界。
10. **A4 补充 prompt/response 边界用例**：layout 生成器提到 packed 含 prompt/response 分界，但测试重点在 padding 行的 `keys=-1` 与 mask；建议增加 prompt-masked 但 active 的 token（上游 `dy=0` 或 loss mask）以及 `cu_seqlens` 分段隔离的梯度用例，更贴近 RL packed 输入，同时验证 prompt 不污染 response 的 adapter/norm 梯度。
11. **A5 unfrozen embedding 梯度路径与容差**：unfrozen 模式断言 `dembed` vs FP64 autograd 参考，但未说明用 `glm54_embedding` 的 SM90 直接反向（BF16 累加）还是 canonical FP32 路径；若用真实词表 + SM90 直接路径 + 重复 id，BF16 累加误差可能接近或超过 elementwise 容差。建议指定 accuracy 用 canonical 路径（或 reduced fixture），把 SM90 直接路径差异按 R3 单独量化记录。
12. **A2 错误候选与 wrapper 拒绝的测试分工**：`glm54_rms_norm` 对 `eps != 1e-5` 会 fail-closed，错误 `eps=1e-6` / 错误公式候选必须绕过 wrapper 调用底层 `RMSNormCudaOp` 或 Python reference；建议在 §4.3.3 写明错误候选的构造方式与 seed，并把“wrapper 拒绝错误 eps”和“错误候选被容差判失败”两个测试分开。
13. **A5 链路记号显式包含 embedding 节点**：§4.3.5 chain (i)/(ii) 从 `hidden [T,6144]` 开始，但 unfrozen 断言 `dembed` 并称梯度回到 embedding；建议在链路开头显式写 `hidden = glm54_embedding(ids, E)`，并注明 frozen/unfrozen 两种模式的输入 requires_grad 设置，以及 chain (ii) 中 `o_proj` base/stand-in 需为非零才能让梯度经 base 路径回到 `q_a_proj`。
14. **A5 LoRA target 覆盖范围请与 owner 固化**：§2.3 列出 attention 4 个 target，而测试只覆盖 `q_a_proj`/`o_proj` + dense/shared MLP 三个 target；R11 已提出交由 row 13/27 全量覆盖。建议在 PR scope 与验收表 A5 中明确写出该分工，避免被误读为 row 12 已验证 `q_b_proj`/`kv_a_proj_with_mqa`。
15. **H20 符号检查与构建命令一致性**：§4.6 的 `python -c` 只检查 `rmsnorm_forward` 与 `embedding_sm90_forward`，§5.1 前置检查还要求 `rmsnorm_backward_dx`，若跑 FP32 embedding 还需 `_fp32` 符号；建议统一检查列表，并在构建命令中给出 `TORCH_CUDA_ARCH_LIST` 等实际环境变量。
16. **T=0 行为作为待确认项标注**：§4.3.3/A2 将 `glm54_rms_norm` 的 T=0 固定为 fail-closed，但 R6 又列为待主人确认是否改为返回空；建议在验收表与测试注释中标明该断言为 provisional，避免在主人决定前被冻结为最终行为。
17. **A3 stub 非连续输出契约对齐**：§4.3.4 负例要求 `attn_fn`/`mlp_fn` 返回非连续 tensor 时 shell 报错，但 §4.2 接口描述只写拒绝 FP32/形状不符；建议统一为“拒绝或复制并保持 bitwise”，避免接口与测试不一致。
18. **一页图与设计文档的常量/文件措辞对齐**：一页图 §3 写“不复制常量/文件”，而设计文档允许 row 12 在 row 04 落地前先在自身模块定义 GLM 常量、之后再去重。建议改为“不复制既有文件/常量，row 04 合入后以单一来源去重”，避免读者误解。
19. **row 04 worktree/接口状态更新**：设计文档 R1 写“目前该 worktree 为空”；任务背景说明相邻 worktree 也在做方案。若 row 04 方案文件已落盘，建议更新 R1 的实际状态和已知 API/字段，进一步降低接线返工；不阻塞本方案。

## 3. 结论

**不通过**

阻断问题：B1（LoRA/GEMM per-token 梯度 layout 逐 bit 断言不可保证且自相矛盾）、B2（两 visit `dw` 测试与 frozen norm 权重语义冲突）、B3（核心 A5 LoRA 验收依赖 DeepGEMM 与 0-skipped/可 skip 策略不一致）。修复上述三项并同步设计文档、一页图与 R4/R8 后，可进入下一轮审阅。
