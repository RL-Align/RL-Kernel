# GLM-5.4 `embedding_norm_residual` 方案设计（RFC #1388 row 12）

| Field | Value |
| --- | --- |
| Issue | [RL-Kernel #1388](https://github.com/RL-Align/RL-Kernel/issues/1388) work item 12 (`embedding_norm_residual`) |
| Track / 优先级 | WS1 P1 · **CUDA first, ROCm next** · Reuse / qualify |
| 依赖 | row 03 `architecture_fingerprint`（@abinzzz，PR #1407）、row 04 `capacity_and_fixture`（相邻 worktree `rlk-1388-04-capacity-fixture`，本轮只读） |
| Owner | CUDA @Xingkai98 |
| 工作区 / 分支 | `/root/orca/workspaces/RL-Kernel/rlk-1388-12-embedding-norm-residual` · `feat/rfc1388-12-embedding-norm-residual`（base `test-glm-54`；PR #1438） |
| 目标硬件 | 1× NVIDIA H20 96GB（SM90） |
| 状态 | **已实现并提交 PR #1438**：设计结论冻结；H20/SM90 实跑证据见 PR（`40a089d4` 全文件 74 passed / 0 failed / 0 skipped）；本轮 review 修复后的 H20 全文件复跑（含新增 CUDA canonical 测试）仍 pending |
| 相关资产 | 本文 · [一页图](glm54-embedding-norm-residual-onepager.md) · 审阅摘要 [`reports/experiments/glm54-embedding-norm-residual/reviews/summary.md`](../../reports/experiments/glm54-embedding-norm-residual/reviews/summary.md) |

> 说明：设计阶段在无 GPU 的 CPU 工作站完成（`torch 2.15.0+cpu`），文中“现状”对照 `main` @ `8d2aaa3d` 的源码/测试核对；GLM-5.4 的维度与配置来自 issue #1388 与上游 Miles `96842d30a508` 的模型 spec/launcher（经 GitHub API 读取）。实现 PR 已 retarget 到 `test-glm-54`；H20/SM90 结果以 PR #1438 证据为准（截至 `40a089d4` 全文件 74 passed / 0 failed / 0 skipped；review 修复后的复跑 pending），ROCm 仍未验证。

---

## 1. 背景

RFC #1388 要在 **GLM-5.4（754B，78 个物理层、106 个执行 slot，28 个核心层被两次 visit 复用，LoRA GRPO，BF16 起步）** 上，让 Megatron/Miles 与 SGLang 对同一批 logical token 的 response logprob 逐 bit 复核；WS1 先覆盖固定 layout 的确定性算子与完整 text decoder。row 12 是 WS1 P1 的 **reuse / qualify** 项，依赖 row 03（106 slot 记录与共享权重校验）与 row 04（15 层 fixture 与 tiny CPU reference），目标硬件 1× H20 96GB / SM90，CUDA 先行、ROCm 随后。

row 12 位于 text decoder 的最前端和每一层内部，是后续 row 13/14/22/23/28/32 的共同基础：

1. **Embedding lookup 是 token 序列进入模型的唯一入口**。GLM-5.4 的 embedding 表为 BF16 `[154,880, 6,144]`，与输出 head 均为 BF16 且彼此不共享权重（Miles launcher 使用 `--untie-embeddings-and-output-weights`；row 28 负责 padded LM-head 的 `155,648` 词表宽度，二者不可混淆）。如果 lookup、dtype 或 padding/packing 行顺序处理有误，后续所有层都会看到错误的 hidden state 或错误的词表行梯度。
2. **RMSNorm 是逐层高频 reduction，epsilon 与 GLM-5.4 不同**。GLM-5.4 的 hidden 为 **6,144**，RMSNorm epsilon 为 **`1e-5`**（RFC §3：`Qualify 6,144-wide rows, epsilon 1e-5 and a 154,880-token vocabulary`）。现有 Qwen3-8B 基准是 hidden 4096、eps `1e-6`；仓库的 `rmsnorm_residual` 算子（DSv4 task 5）把 eps 冻结为 `1e-6`，loop damp gate（row 22）又使用 weightless RMSNorm 且 eps 为 `finfo(dtype).eps`。row 12 必须显式固定并验证 GLM 的 `1e-5`，不能复用错误的默认值，也不能把三种 eps 语义混在一起。
3. **Residual add 与 cast 点决定 BF16 字节和梯度口径**。GLM-5.4 的 decoder layer 采用 pre-norm：`norm -> attention -> residual add`、`norm -> MLP -> residual add`；LoRA 只训练 attention（`q_a_proj`、`q_b_proj`、`kv_a_proj_with_mqa`、`o_proj`）、dense MLP 与 shared experts 的 adapter（rank 16 / alpha 32），embedding、norm、base 权重、router、indexer、damp gate 均冻结。必须明确投影输出、LoRA delta 与 residual 的每一次 BF16 舍入位置；否则同一位点少一次/多一次 cast 就会破坏 WS1 的逐 bit 不变性与训练/rollout 一致性。
4. **Packed 与 padded 输入是 RL 的常态**。packed（按 logical token 扁平化、`cu_seqlens` 分段）与 padded（左/右 padding、attention/loss mask）对同一批 logical token 必须给出逐 bit 相同的输出与按 logical key 归并后逐 bit 相同的参数梯度；padding 行不能污染 active token 的输出或梯度。
5. **“梯度进入 adapter 路径”需要同时覆盖两层含义**：
   - **WS1 C4 的 gradient adapter**：`embedding` 与 `rms_norm` 已登记在 `rl_engine/validation/operators/gradient_adapters.py`，需要按 GLM 维度/eps 验证 `dx` / `dweight` 的 accuracy 与 layout invariance；`residual_add` 在 `elementwise_inventory.py` 中登记为 `torch.add` pass-through；
   - **GLM 的 LoRA adapter 路径**：从 loss 反传经过 residual、RMSNorm、embedding 进入 LoRA 目标（A/B）的梯度必须正确、有限、非零，冻结参数不得被误更新；shared core 的两次 visit 共用同一 adapter/norm 权重时，梯度归并路径必须自洽（完整的两 visit 共享 adapter 梯度求和属于 row 27，本行给出边界与接入测试）。

row 12 的定位是 **复用现有确定性算子并补齐 GLM 维度、eps、layout、cast 与 adapter 梯度资格**，不是新写 kernel，也不是完整 106-slot 模型组装。

---

## 2. 具体任务与验收点

### 2.1 Issue row 12 原文

> **12 `embedding_norm_residual`** — Check embedding lookup, RMSNorm epsilon, residual add and cast points on packed and padded inputs. Test gradients into the adapter path.
> Depends on: 03, 04 · WS1 P1 · CUDA first, ROCm next · Reuse / qualify · Owner: CUDA @Xingkai98 · Status: In progress

### 2.2 验收点拆解

| # | 验收点 | 本方案落实 | 对应验证 |
| --- | --- | --- | --- |
| A1 | Embedding lookup：GLM-5.4 词表/宽度/边界/重复 id/非法 id；BF16 gather 与 FP32 golden 的 cast 点 | 复用 `SM90EmbeddingOp` / `TritonEmbeddingOp` / `NativeEmbeddingOp` 与 `canonical_embedding`；在 `rl_engine/models/glm_loop/embedding_norm_residual.py` 中提供已验证参数的 `glm54_embedding` wrapper；固定 id 集合 `[0, 154,880)`、BF16 raw-row copy、FP32 上采样 golden | 正例：`torch.equal` 逐 bit、边界 id `0` / `154,879`（vocab-1）/ config EOS `[154820, 154827, 154829]` / pad `154820`、重复 id、T=0；负例：-1 / 154,880 / 非整型 / 非连续/错误 dtype；packed/padded/permuted/chunked 输出逐 bit；canonical dweight 逐 bit |
| A2 | RMSNorm epsilon：GLM `H=6,144, eps=1e-5`；epsilon 位置、dtype、单次 BF16 舍入、权重 dtype；与 eps=1e-6 / 错误公式的区分 | 复用 `RMSNormCuda` / `RMSNormCudaOp` / `NativeRMSNormOp` / `canonical_cuda_rmsnorm`；`glm54_rms_norm` 默认且强制 GLM eps `1e-5`（不接受静默落入 1e-6 默认），显式区分 row 22 damp gate 的 `finfo(dtype).eps` 与 DSv4 `rmsnorm_residual` 的 `1e-6` | 正例：vs FP64 golden（reduction BF16 容差）、小幅度行对 eps 敏感、零行、BF16/FP32 权重、精确重复、batch slice/padding/重排逐 bit、3D→2D 重排；负例：eps=1e-6、`1/(sqrt(mean)+eps)`、错误 weight dtype/shape、T=0 明确拒绝；mask 非有限值 IEEE 语义测试 |
| A3 | Residual add 与 cast 点：每层两次 residual、投影/LoRA/最终 norm 的 cast 位置、BF16 流不隐式提升为 FP32 residual | `glm54_residual_add` 与 `glm54_layer_shell`（注入 `attn_fn` / `mlp_fn`，只允许 BF16 输出）；固定 `(x * r) * w` 顺序与 `BF16(FP32(a)+FP32(b))` 单次舍入；显式 cast 表（§4.1） | 正例：crafted BF16 值逐 bit 对 staged reference；逐阶段 shell 输出 vs FP64/golden；梯度 `dx = ddelta = dy`；负例：把 FP32 投影直接加入 BF16 residual 的错 cast 顺序、FP32 delta 被拒绝、隐式 FP32 residual 被拒绝；padding/重排逐 bit |
| A4 | Packed 与 padded 输入的 forward/backward 不变性（WS1 `forward_invariance` / `gradient_invariance` 的 `batch_chunk_padding_layout`，bitwise；范围为 row 12 自有 row-wise 路径） | 定义 packed/padded/permuted/chunked 生成器与 logical keys；active 行用 `atol=0, rtol=0` 比较；参数梯度通过 `canonical_cuda_rmsnorm` / `canonical_embedding` 的 logical-key 归并（`-1` 表示 padding 行）保证字节不随物理顺序变化 | 正例：同一逻辑 token 集合在 5 种 layout 下 row-wise 路径输出与 per-token 梯度逐 bit 相同；canonical dweight 逐 bit 相同；padding 行输出/梯度不污染 active；负例：非零 padding 上游梯度必须改变 dweight（证明确实被 mask/key 排除）、单次重复/错位 logical keys 由 wrapper 拒绝、全 padding 被拒绝、非有限 padding 行在 canonical 路径被排除 |
| A5 | 梯度进入 adapter 路径 | 两条路径都测：(a) WS1 C4 `embedding`/`rms_norm` adapter 的 `dx`/`dweight` accuracy + invariance；(b) rank 16 / alpha 32 LoRA 目标：经 shape-correct 的 dense/shared MLP 链（`gate_proj`/`up_proj` 6144→12288 或 2048，`down_proj` 12288/2048→6144 回 residual）与 attention `q_a_proj` 链（6144→2048，经显式标注的 2048→16384→6144 stand-in 回 residual）测试从 residual→RMSNorm→embedding 的梯度进入 A/B；核心 LoRA 用测试内纯 PyTorch test-only helper 按 pinned 公式实现（**非生产代码**；反向 `dh` 保持 FP32，Option A；不依赖 DeepGEMM），`deepseek_v4.lora`/DeepGEMM 仅可选 cross-check；冻结 base/embedding/norm 无梯度；单次 visit 边界与 row 27 的两 visit 共享 adapter 求和边界写清 | 正例：A/B 梯度有限非零（非零初始化；并按 zero-init 数学预期分别断言）、vs 独立 FP64/FP32 reference 在 WS1 gradient 容差内；unfrozen 模式下 embedding/norm 梯度正确；frozen 模式 base/norm/embedding 无 `.grad`；cast 边界（`BF16(FP32(base)+scale*delta)`）对照；负例：错误 cast 顺序、padding 行非零 upstream 不应影响 A/B（canonical/active 过滤）、错 rank/alpha/dtype 拒绝；layout：仅 row 12 自有 row-wise 路径（embedding/RMSNorm/residual/token-wise stub）与 canonical 参数梯度逐 bit；LoRA/GEMM 链的 `d_hidden`/`dx`/`dA`/`dB` 用 WS1 容差 + 同输入确定性，不承诺跨 layout 逐 bit（见 §4.3.5） |
| A6 | CUDA first（H20 96GB / SM90）证据；WS1 精度口径；ROCm next | 记录设备/driver/PyTorch/CUDA/Triton/commit/构建 flags；按 `ws1.json` 使用 contract 容差不自造阈值；ROCm 现状如实列为未支持/后续 | H20 命令、test 计数、max abs/rel、bitwise mismatch 0/N、跳过项；ROCm 单独跟踪，不在本 PR 声称 |
| A7 | PR 计划与可复现证据 | 单 row 单 PR，base `main`，标题/Labels/说明遵循 #1388 与仓库贡献流程；PR body 附测试命令、结果、硬件与未运行项 | PR 模板（§4.6） |

### 2.3 GLM-5.4 关键尺寸与约束（本方案冻结的常量）

| 项目 | 值 | 来源/说明 |
| --- | --- | --- |
| 文本 decoder 层数 / slots | 78 物理层 · 106 执行 slot（26 prelude + 28 core × 2 + 24 coda） | RFC #1388 §2；row 03 PR #1407 的 `build_slot_records` |
| 核心层复用 | 28 个中间层（26–53）两次 visit 共用权重与 adapter，每层有独立 KV/执行状态 | RFC §2；row 27 负责共享 adapter 梯度求和 |
| `hidden_size` | **6,144** | RFC §3 row 12 行；Miles `glm5.4-754B.py` |
| 词表 `vocab_size` | **154,880** | RFC §3 row 12 行；Miles spec；官方 `config.json`（2026-12-24 经 hf-mirror 读取）同值；row 28 padded LM-head 宽 **155,648**，embedding 不包含 extra padding 行 |
| RMSNorm `eps` | **`1e-5`** | RFC §3 row 12 行；官方 `config.json` `rms_norm_eps=1e-05`；row 28 PR #1406 `GLM54_FINAL_RMSNORM_EPS = 1e-5` |
| token 边界 | `vocab_size-1 = 154,879`；config `pad_token_id = 154,820`；config `eos_token_id = [154820, 154827, 154829]` | 官方 `config.json`（2026-12-24 经 hf-mirror）；row 04 fixture 的 `pad_token_id` 应以该值或主人确认值为准 |
| 模型 dtype / tie | BF16（`text_config.dtype=bfloat16`）；`tie_word_embeddings=false`（`--untie-embeddings-and-output-weights`） | 官方 `config.json`；Miles `glm5.4-754B.py`；embedding 表与 LM head 独立 |
| Attention / MLA 维度 | 64 heads（`num_attention_heads=64`，`num_key_value_heads=64`）；`q_lora_rank=2048`、`kv_lora_rank=512`；`qk_nope_head_dim=192` + `qk_rope_head_dim=64`（`qk_head_dim=256`）；`v_head_dim=256` | 官方 `config.json`；RFC §2；row 13/14 负责投影/注意力验证，本行只用于 LoRA 目标 shape |
| dense FFN | 前 3 层 dense，`6144 -> 12288 -> 6144` | RFC §2/§5 row 23；row 23 PR #1405 |
| shared expert | `6144 -> 2048 -> 6144` | RFC §5 row 23；Miles spec `moe_ffn_hidden_size=2048` |
| MoE | 256 routed experts，top-8，1 shared expert，scaling 2.5，sigmoid router FP32 | RFC §2/§5；row 24/26 |
| LoRA | **rank 16, alpha 32**；目标：attention `q_a_proj` / `q_b_proj` / `kv_a_proj_with_mqa` / `o_proj`、dense MLP `gate/up/down`、shared experts `gate/up/down`（可选 routed experts）；两次 visit 共享同一 adapter；`kv_b_proj`、indexer、router、damp gate、embedding、norm、base 权重冻结 | Miles `run_glm_loop_754b_lora.py` `TARGET_MODULES` 与模型 guide §4 |
| loop damp gate | `GlmLoopDampGates`：weightless `F.rms_norm(cycle_input, (H,))`，**eps = `torch.finfo(dtype).eps`**；`beta = sigmoid(Linear(x))`；`cycle_input + beta * (hidden - cycle_input)` | Miles `reference.py` / `loop_region.py`；row 22 PR #1404；**不是**本行的 `1e-5` RMSNorm |
| WS1 precision | execution `bfloat16`，accumulation `float32`，reference `float32`，TF32 disabled，FP8 out of scope | `rl_engine/contracts/profiles/precision/ws1.json`（`ws1-c1-v2`） |

### 2.4 范围边界（明确不属于 row 12）

- 不实现完整 GLM-5.4 decoder / 106-slot 组装（row 32/33）；不实现 attention/MLA/RoPE/DSA（row 14–21）、GEMM（row 13）、MLP（row 23）、MoE/router/combine（row 24–26）、LM head/logprob（row 28）、loop damp gate（row 22）、shared adapter 两次 visit 梯度求和（row 27）、完整 106-slot 指纹（row 03）与 fixture（row 04）。
- 不新增或修改共享 kernel 语义；除非验证发现必须修复的阻断缺陷且主人确认，否则本行只新增 GLM 侧 wrapper/测试并复用现有 CUDA/Triton/canonical/reference 实现。
- 不做 ROCm 资格声明；ROCm 现状与缺口写入 §6，作为下一步（ROCm next / row 50）执行。
- 不声称跨引擎（SGLang ↔ Megatron）逐 bit parity；row 12 只对 RL-Kernel 内 CUDA 路径与 FP32/FP64 reference 做 WS1 资格，跨引擎 strict chain 属于 row 32/33/43。

---

## 3. 现有代码基线（main @ `8d2aaa3d`）与差距

### 3.1 RMSNorm

| 文件/符号 | 现状与关键行为 | 对 row 12 的可用性与差距 |
| --- | --- | --- |
| `rl_engine/backends/cuda/norm/rmsnorm.py`：`RMSNormCuda`、`rmsnorm_cuda`、`RMSNormCudaOp` | FP16/BF16/FP32 `x [T,H]` 与 `weight [H]`；`weight` dtype 可与 `x` 不同；`eps` 参数默认 `1e-6`；CUDA 扩展 `_C.rmsnorm_forward` / `_C.rmsnorm_backward_dx`；断言 `_EXT_AVAILABLE` 与 contiguous/2D；无静默 fallback；反向 `dx` 由 CUDA kernel 完成，`dw` 由 `rmsnorm_dweight_rows_fp32`（FP32）+ `reduce_rows_fp32`（FP32 升序左折叠）完成，再 cast 到 `weight.dtype`；`mask [T]` 只影响 `dw`：`rows * mask`（注释明确保留 IEEE 非有限传播，`NaN * 0 = NaN`）；`record_backward` 记录 kernel/impl/family | 可直接复用；**差距**：默认 eps `1e-6` 不能直接用于 GLM（必须显式传 `1e-5` 并 fail-closed）；未验证 `H=6144`、GLM eps、BF16/FP32 权重、packed/padded、canonical 多 visit 共享、T=0 边界；`RMSNormCudaOp` 接受 `[..., H]` 并展平为 2D，无 `forward_fp32`（gold 用 `NativeRMSNormOp`） |
| `csrc/cuda/norm/rmsnorm.cu` + `csrc/bindings/ops.cpp` | 前向每行独立：`for col=tid; col<H; col+=blockDim.x` 在 FP32 累加平方，`block_reduce_sum` 固定二叉树，`rsqrtf(sum / float(H) + eps)`；写回 `out = xv * row_rstd * wv`（左结合 `(x*r)*w`）一次舍入为 `x.dtype`；`choose_threads(6144)=512`（每线程 12 列）；反向 `dx` 行内、`rmsnorm_partial_dw`/`reduce_dw` 存在但当前 Python `RMSNormCuda.backward` 走 `vjp_fp32` 路径；`reduce_rows_fp32_left_fold_cuda` 固定升序左折叠 | 复用；`H=6144` 无需 kernel 修改（`H<=131072` 由 Python/Triton 侧约束；CUDA kernel 无显式 H 上限）；**注意**绑定 `rmsnorm_forward` 未对 `T=0` 做保护（`<<<T,...>>>`），本行 wrapper 需显式处理/拒绝并测试；`mask` 的非有限语义需在 GLM 测试中明确 |
| `rl_engine/ops/autograd/vjp_fp32.py` | `rmsnorm_dweight_rows_fp32` = `grad32 * x32 * rstd`；`reduce_rows_fp32` 在 CUDA 走 `_C.reduce_rows_fp32_left_fold`，否则 Python 升序左折叠 | 复用于 GLM dweight 与 layout 不变性 |
| `rl_engine/ops/norm/canonical_rmsnorm.py`：`canonical_cuda_rmsnorm`、`canonical_row_rmsnorm`、`canonical_ascend_rmsnorm` | 在 `canonical_backward_session` 中注册 `parameter_id` 与 `logical_keys [rows,2/3]`；前向 `_C.rmsnorm_forward`；反向 `dx` + `rows = dy.float()*x.float()*rstd`，由 session `submit_rows` 过滤 `keys[:,0] < 0`（padding 行）、按 key 列升序稳定排序后 `reduce_rows_fp32().to(weight.dtype)`；要求活跃 session，否则报错；无 `mask` 参数 | **关键复用**：GLM packed/padded/permuted/chunked 的参数梯度逐 bit 不变性与多 visit 共享参数都靠它；`eps` 可传 `1e-5`；session 支持同 `parameter_id` 多次 use（例如核心层两 visit 共用同一 norm 权重）——keys 需含 slot/visit 维度（宽度 3），否则不同 visit 的同一 `(sample, pos)` 会冲突；全 padding（无 `keys[:,0]>=0`）会抛 `no active logical rows` |
| `rl_engine/backends/shared/triton/norm/rmsnorm.py`：`RMSNormTritonOp` / `rmsnorm_triton` | Triton 前向 `ss = tl.sum(x*x)`（`BLOCK_H=next_power_of_2(H)`）、`rstd = tl.rsqrt(ss/H+EPS)`、`y = x*rstd*w`；反向 `dx` + FP32 `partial_dw` 再 `reduce_rows_fp32`；H 支持到 131072；可用于 CUDA Triton profile（`triton_cuda_bf16`）与跨后端对照 | 作为 GLM `rms_norm` 的 Triton candidate 复用/补测（`H=6144` 时 `BLOCK_H=8192`）；`tl.sum` 归约树与 CUDA kernel 不同，与 FP32 golden 走容差、不同 layout 重复执行要求逐 bit |
| `rl_engine/backends/rocm/norm/rmsnorm.py` | gfx942 + PyTorch 2.12 的 eager 复刻；`supports()` 限制 dtype BF16、`x.ndim in (2,3)`、`4 <= H <= 8192`、**H 为 2 的幂**、行数 ≤1024、gfx942；`H=6144` 不满足 power-of-two → 不走快捷路径，退到 `F.rms_norm` 参考 | **ROCm next**：H=6144 不在已验证快捷路径；row 12 不声称 ROCm 资格，写入 §6 与后续计划 |
| `rl_engine/reference/norm/rms_norm.py`：`NativeRMSNormOp`、`shape_invariant_rstd`、`strict_rms_norm`、`strict_add_rms_norm` | gold：`shape_invariant_rstd` 对 `hidden % 32 == 0` 先按固定 32 宽 chunk 求和再归并（6144 = 32×192，满足）；`forward_fp32` 输出 FP32；`forward` 输出 `x.dtype`；`strict_rms_norm` 的 ROCm 分支与 `strict_add_rms_norm`（vLLM eager residual+norm 合约） | 复用为 FP32 golden；`strict_add_rms_norm` 是 fused residual+norm 参考，不是 GLM layer shell 的 cast 顺序，不直接当实现 |
| `rl_engine/ops/norm/rmsnorm_residual.py`、`rl_engine/contracts/operators/rmsnorm_residual.py` | DSv4 task 5：`y` BF16 + `residual` 原始行副本；`EPS = 1e-6` 冻结，`validate_forward` 拒绝其他 eps；backend 仅 `"reference"`/`"rocm"`；不带 residual 加法 | **不复用为 GLM 主路径**：eps 1e-6 与 GLM 1e-5 冲突，且语义是“fork 原始行”而非 layer residual add；可在 §6 说明避免误用 |
| `rl_engine/models/deepseek_v4/layer_end.py`、`rl_engine/ops/mhc/training.py` | 调用 `rmsnorm_residual`，最终 norm 用 `NORM_EPS=1e-6` | 与 GLM 无关，不改动 |

### 3.2 Embedding

| 文件/符号 | 现状与关键行为 | 对 row 12 的可用性与差距 |
| --- | --- | --- |
| `rl_engine/backends/cuda/embedding/embedding.py`：`SM90EmbeddingOp`、`_SM90EmbeddingFunction` | 要求 CUDA + Hopper（compute capability major == 9）；weight `[vocab, hidden]` fp32/fp16/bf16 且 contiguous；`token_ids` 任意 shape，内部展平 int64；校验 `[0, vocab)`；前向 `_C.embedding_sm90_forward[_fp32]` 纯行拷贝；反向 `_deterministic_embedding_grad_weight`（在 `ops/autograd/embedding.py`）；要求 `_C.embedding_sm90_forward` 已编译（`KERNEL_ALIGN_FORCE_SM90=1`） | **复用**：H20/SM90 的正向与反向候选；**注意**其反向把 `grad_output`（BF16）直接传给 `_deterministic_embedding_grad_weight`，函数内 `acc` dtype 为 `grad_rows.dtype`，即**同一 token id 的多次出现按 BF16 逐次累加**（与 canonical/Triton 的 FP32 累加不同）；本行需如实测量并把训练/资格路径选择写清 |
| `rl_engine/backends/shared/triton/embedding/embedding.py` | `TritonEmbeddingOp`：前向 Triton gather（token 范围异步 assert）；反向 `_embedding_grad_weight`：stable sort 后 segment 内 FP32 累加、写回 `weight_dtype`；支持 fp32/fp16/bf16；不要求 Hopper；CPU/ROCm 无（ROCm fallback native） | 作为 Triton candidate 复用/补测；FP32 累加与 canonical 一致；仍按原物理出现顺序累加 |
| `rl_engine/ops/embedding/canonical_embedding.py` | `canonical_embedding(token_ids, weight, logical_keys, forward_op, family, parameter_id)`：活跃 session；`logical_keys` 末尾宽 2 或 3；前向 `forward_op`；反向 session `submit_linear`，过滤 `keys[:,0] < 0`，按 logical key 稳定排序后调用 reducer；`family` 归一化 `cuda* -> cuda`、`ascend -> cuda`、支持 `pytorch`/`triton`；cuda/pytorch 路径调用 `_deterministic_embedding_grad_weight(ids, grad_rows.float(), ...)`（FP32 累加，最后 cast 到 weight dtype） | **关键复用**：GLM padded/packed/permuted/chunked/多 use 的 embedding dweight 逐 bit 不变性；inactive 行用 `keys[:,0]=-1` 排除；重复 id 在 stable 排序后按 logical 顺序累加；全 inactive 抛 `no active logical rows` |
| `rl_engine/ops/autograd/embedding.py` | `_deterministic_embedding_grad_weight`：按 id stable sort、unique groups、逐 slot 累加、含 padded `+0.0` 保持 `-0.0` 语义；返回 `weight_dtype`；在 `grad_rows` dtype 上累加 | 复用；BF16 `grad_rows` 与 FP32 `grad_rows` 的差异必须被测试覆盖并在方案中记录 |
| `rl_engine/reference/embedding/embedding.py` | `NativeEmbeddingOp`：`F.embedding(ids.long(), weight)`，`forward` 保持 weight dtype，`forward_fp32` 上采样；无损 gather | gold；CPU/任意 device |
| `rl_engine/validation/operators/operator_specs.py` | `OP_SPECS["embedding"]`：gold `NativeEmbeddingOp.forward_fp32`，candidates `pytorch` / `triton` / `cuda-sm90` / `ascend`，`grad_input_names=("weight",)`；`rms_norm`：gold `NativeRMSNormOp.forward_fp32`，candidates `pytorch` / `triton` / `cuda` / `cuda-sm90` / `ascend`，`grad_input_names=("x","weight")` | gtest CLI 可直接以 GLM 维度/eps 跑 `rms_norm`（`--candidate cuda`）与 `embedding`（`--candidate cuda-sm90`）；无需新增 OP_SPECS 条目 |
| `rl_engine/runtime/registry.py` | `CUDA_SM90_EMBEDDING`、`TRITON_EMBEDDING`、`PYTORCH_NATIVE_EMBEDDING` 等注册与优先级 | 复用注册表；FAIL-CLOSED 由调用方/模型选择显式 backend，不做静默降级 |

### 3.3 Residual add / cast 点 / LoRA adapter

| 文件/符号 | 现状 | 对 row 12 的可用性与差距 |
| --- | --- | --- |
| `rl_engine/models/qwen3/reference.py`（`_linear`、`_rms`、残差处） | Qwen3 WS1 组装约定：projection 公开节点值为 BF16（内部可保留 FP32 累加）；残差为 `hidden + projected.to(dtype=hidden.dtype)`；`final_layernorm` 输出 BF16 后再 LM head；`_rms` 在活跃 `canonical_backward_session` 下走 `canonical_cuda_rmsnorm`，否则普通 op | **复用约定**：GLM 的 residual/cast 以同样 staged BF16 流为准；不复制 Qwen3 模型代码；Qwen3 维度/eps 与 GLM 不同，不能直接套用 |
| `rl_engine/validation/operators/elementwise_inventory.py` | `residual_add`：`entry_point="torch.add (no dedicated WS1 kernel; C9 residual stream)"`，`reduction="none (elementwise add, no cross-batch reduction)"`，`differentiable=True`，三个后端 verdict 均 `pass`；无独立 operator 实现、无 `OP_SPECS["residual_add"]`、无 `GRADIENT_ADAPTERS["residual_add"]` | **复用**：residual add 由 `torch.add` / `hidden + delta` 完成，不新增 kernel/adapter；row 12 通过 shell 与 grad 测试验证 elementwise 语义与 cast 边界 |
| `rl_engine/models/deepseek_v4/lora.py` | `LoraAdapter`（BF16 A `[r,in]`、B `[out,r]`、alpha、scale=alpha/rank）；`lora_hidden` / `lora_delta` / `lora_apply`：`h=BF16(x A^T)`（FP32 累加一次 round），`delta = FP32(h B^T) * scale`，`y = BF16(FP32(y_base) + delta)`；`lora_backward` 返回 FP32 `dx/dA/dB`，其中 `dh = dd @ B` 保持 FP32（`dsv4-lora-v1` 合约），注明 `dA/dB` 用 `torch.mm`，run-to-run 确定但**不 batch-invariant**；SM90 依赖 DeepGEMM | **复用为 GLM adapter 算术参考**（形状参数通用；rank 16/alpha 32）；核心 LoRA 梯度测试用测试内纯 PyTorch **test-only helper**（非生产代码；不依赖 DeepGEMM；反向 `dh` 保持 FP32 与 `dsv4-lora-v1` 一致），`LoraAdapter`/`lora_apply` 仅作可选 cross-check；**边界**：GLM shared adapter 与两次 visit 梯度求和、最终 GLM LoRA 梯度合约由 row 27 拥有；row 12 只验证“梯度进入 adapter 路径”和 cast 点；`dx`/`dA`/`dB` 经 GEMM，不承诺跨 layout 逐 bit |
| `rl_engine/ops/autograd/canonical_backward.py` | `CanonicalBackwardSession`：`register(parameter_id, keys [rows,2/3])`、`submit_linear`、`submit_rows`；按 key 列从尾到头稳定排序（最终主键为第 0 列）；过滤 `keys[:,0] < 0`；支持同参数多次 use 合并；`expect_uses` 声明 schedule；`validate_complete` | 复用；row 12 中 RMSNorm/embedding 的共享参数与多次使用（多 visit/多 chunk）用 logical keys 宽度 3（如 `(slot_or_visit, sample, position)`）避免冲突 |
| `rl_engine/models/glm_loop/` | main 上**尚不存在**；open PR：#1407（row 03 `architecture_fingerprint.py`）、#1404（row 22 `damp_gate.py`）、#1405（row 23 `mlp.py`）、#1406（row 28 `vocab_logp.py`）、#1416/#1417（row 24/25 `moe_router.py`/`visit_routing_replay.py`） | row 12 新增 `rl_engine/models/glm_loop/embedding_norm_residual.py` 与测试；不修改上述 PR 的文件；`__init__.py` 冲突按同内容合并；不 import 未合并模块（集成点以可选注入/后续接线说明） |
| `rl_engine/ops/norm/canonical_rmsnorm.py`、`rl_engine/ops/embedding/canonical_embedding.py` | 已有 canonical 行归并；Qwen3/Qwen3-Ascend 测试覆盖 chunk/permutation；缺 GLM 维度、eps 1e-5、BF16 权重、多 visit keys、padded mask 路径 | row 12 补 GLM 资格测试；如需最小复用接口（例如 GLM 常量注入），在 GLM 模块内完成，不改 shared canonical 语义 |
| RFC §3 其他复用起点：`rl_engine/backends/cuda/gemm/det_gemm.py`、`rl_engine/backends/cuda/ffn/ffn.py`、`rl_engine/backends/cuda/logprob/vocab_parallel_logp.py` | 分别属于投影 GEMM、FFN、vocab-parallel logprob 的确定性实现；不是 row 12 的改动对象 | 由 row 13（GEMM）、row 23（FFN）、row 28（vocab logprob）负责资格化；row 12 只继承其 **输出进入 residual/norm 前的 BF16 cast 边界** 与 final norm 的 eps/cast 口径，不重复其算子测试、不修改这些文件 |

### 3.4 精度契约与梯度 adapter 基线

`rl_engine/contracts/profiles/precision/ws1.json`（`version: ws1-c1-v2`）是本行唯一数值口径来源：

| 判定 | op class | BF16 容差 | FP32 容差 | 说明 |
| --- | --- | --- | --- | --- |
| `forward_accuracy`（candidate vs FP32 reference） | `reduction`（rms_norm） | `atol=5.0e-2, rtol=2.0e-2` | `atol=1.0e-4, rtol=1.0e-4` | embedding/residual 属于 elementwise：BF16 `atol=2.0e-2, rtol=1.6e-2`；FP32 `atol=1.0e-5, rtol=1.0e-5` |
| `gradient_accuracy`（candidate vs FP32 reference） | `reduction`（rms_norm） | `atol=1.0e-1, rtol=2.0e-2` | `atol=1.0e-4, rtol=1.0e-4` | elementwise（embedding/residual）BF16 `atol=2.0e-2, rtol=1.6e-2`；FP32 `atol=1.0e-5, rtol=1.0e-5` |
| `forward_invariance` / `gradient_invariance`（`batch_chunk_padding_layout`） | 所有 float class | **bitwise `atol=0, rtol=0`** | 同左 | 变换配置 vs canonical 配置必须逐 bit |
| chain logprob aggregates（仅完整链，row 32/33 使用） | `logprob` | `max_abs_dlogp <= 6.0e-2`；`approx_kl0 <= 5.0e-2`；`clipfrac0 == 0` | `1e-5` 等 | **不用于** row 12 单算子测试；不得把 chain 阈值套到 operator 检查 |

`rl_engine/validation/operators/gradient_adapters.py` 中 `rms_norm`（`tensors=(dx, dweight)`，`requirement="required"`，source files 含 `rl_engine/backends/cuda/norm/rmsnorm.py`、`.../shared/triton/norm/rmsnorm.py`、`csrc/cuda/norm/rmsnorm.cu`）与 `embedding`（`tensors=(dweight,)`，`requirement="required"`，source files 含 cuda/triton embedding 与 `embedding_lm_head_sm90.cu`）已登记；`residual_add` 不在 `GRADIENT_ADAPTERS`，只在 `elementwise_inventory.py` 审计（pass-through）。本行复用这两套清单，不新增 adapter 条目；`test_gradient_invariance.py` 提供报告/bitwise 判定结构，GLM 测试可复用 `load_contract`、`resolve_tolerance` / `GradientTensorSpec` 等 helper，不自造私有阈值。

### 3.5 测试基线（main）

- `tests/ops/norm/test_rms_norm.py`：Qwen3 `_HIDDEN=4096`、`_EPS=1e-6`，含 CUDA/Ascend 前向/梯度、masked dw layout invariance、batch slice/padding；**没有** 6144/1e-5、BF16 weight、packed、canonical 多 visit、residual/cast shell。
- `tests/ops/norm/test_rmsnorm_residual.py`：DSv4 task 5 的 CPU contract（eps 1e-6、残差 fork），不能作为 GLM 验收入口。
- `tests/ops/embedding/test_embedding.py`：`NativeEmbeddingOp` 逻辑互证 + Qwen3 151936×4096 FP32 smoke；`test_triton_embedding.py`：stable sort、per-permutation 原始顺序 left fold（**不是**跨 permutation 不变）、flatten 等价、fake autograd；`test_canonical_embedding.py`：logical key 置换不变、inactive 行排除、多 use 合并、非法输入；**没有** 154,880×6,144 BF16、SM90 v.s. canonical 累加差异、GLM padded 行 NaN 语义。
- `tests/validation/operators/test_gradient_invariance.py`：C4 报告结构与 bitwise invariance 规则（合成 op）；`tests/validation/operators/test_forward_invariance.py` 等覆盖 Qwen3 4096 配置。
- `tests/ops/packing/test_pack.py`：普通任意的 pack/unpack；GLM 的 packed/padded 生成与 logical key schema 应来自 row 04 fixture，而非复制 Qwen3 manifest。
- 本机环境：Python 3.12.3、PyTorch 2.15.0+cpu、pytest 9.2.0；无 `nvidia-smi`、无 GPU、无 `rl_engine._C` 编译产物；**本轮未执行 GPU 测试**。

---

## 4. 方案

### 4.1 冻结的算术契约与 cast 点

本行以 WS1 C1 为准：**BF16 执行、FP32 累加、FP32 reference、TF32 关闭**。GLM-5.4 的 staged forward 定义如下（`H=6144`，`eps=1e-5`，`hidden`/`delta` 均为 BF16）：

1. **Embedding**（exact row gather，无算术）：
   `h = E[token_ids]`，其中 `E` 为 BF16 `[154880, 6144]`。输出与 `E` 对应行逐 bit 相同；FP32 golden 为 `E.float()[token_ids]`（上采样无损，二者关系与 `NativeEmbeddingOp.forward_fp32` 一致）。`token_ids` 必须为整型且 `0 <= id < 154880`；`154880..155647` 是 LM-head 的 padded 宽度，**不是** embedding 合法 id。
2. **RMSNorm**（pre-attention / post-attention / final）：
   ```
   x32  = FP32(x)                                  # BF16 -> FP32 无损
   s    = sum_d (x32[d] * x32[d])                  # FP32 固定顺序（CUDA kernel 的线程内升序 + 固定树）
   m    = s / 6144.0                               # FP32
   r    = rsqrt(m + 1e-5)                          # rsqrt(mean + eps)，不是 1 / (sqrt(mean) + eps)
   y    = BF16((x32 * r) * FP32(weight))           # 单次 BF16 舍入；乘法顺序 (x * r) * w
   ```
   生产 checkpoint 的 norm `weight` 预期为 BF16（row 01/04/28 待最终确认；PR #1406 的 final norm 已验证 BF16 权重）；FP32 weight 作为 reference/测试路径同样支持（现有 CUDA kernel 分别 dispatch `x` 与 `weight` dtype，计算时转为 FP32）。输出 `y` 只有一处 cast（写回 BF16）；`r` 为 FP32 `[T]`。
3. **残差加法**（每个 decoder layer 两次：`residual_attn`、`residual_mlp`）：
   ```
   h_next = BF16(FP32(h) + FP32(delta))            # h、delta 均为 BF16；单次 BF16 舍入
   ```
   其中 `delta` 是 attention/MLP 的输出，**在进入 residual 前已经是 BF16**（投影 GEMM 的 FP32 累加结果先舍入一次为 BF16；row 13/23 拥有 GEMM/MLP，本行冻结边界）。期望上等价于 `torch.add` / `h + delta`（ATen 对 BF16 add 以 FP32 计算后一次舍入）；H20 上必须用 crafted BF16 值逐 bit 验证 `torch.add` 与 `(h.float() + delta.float()).to(torch.bfloat16)` 一致，若 PyTorch 实际行为有差异，以实测为准并在 PR 证据中注明，不能静默假设。
4. **LoRA adapter 边界**（row 13/27 拥有实现；本行测梯度进入与 cast）：
   ```
   h_ad   = BF16(x @ A^T)                          # FP32 累加后一次 BF16 round
   delta  = FP32(h_ad @ B^T) * (alpha / rank)      # alpha=32, rank=16
   y      = BF16(FP32(y_base) + delta)             # base 为 BF16，加在 FP32 后一次 BF16 round
   ```
   与 `rl_engine/models/deepseek_v4/lora.py` 的 `lora_apply` 公式一致。
   **反向梯度合约（row 12 结论，Option A）**：`dh = scale * g @ B` 保持 FP32（不在 `dh` 上再做 BF16 舍入），与 `rl_engine/models/deepseek_v4/lora.py` 现有 CUDA 合约 `dsv4-lora-v1` 一致；`h_ad` 的 BF16 只是前向 cast 点。参考中仅 `h_ad` 的 `_bf16_ste` 使用 `round_grad=False`；`y_base` 与最终 `y` 的 `_bf16_ste` 保持默认 `round_grad=True`（对应 BF16 输出边界），候选与 `dsv4-lora-v1` 反向全路径均不对 `dh` 做 BF16 舍入。参考还在 `_ref_lora64` 与 `_ref_norm64` 的输入入口用 `_bf16_ste` 建模 BF16 张量的 per-edge 梯度边界（前向值不变，反向按消费边把上游梯度舍入到 BF16），以匹配候选 BF16 输入上 PyTorch 对算子 FP32 输入梯度的逐边 cast。测试文件中的 LoRA（`_StagedLoraFunction` / `_staged_lora`、`_ref_lora64`）只是 **test-only helper，不是生产代码**；本行只结清 row 12，**最终 GLM LoRA 梯度合约归 row 27**。Native Miles 似乎通过 BF16 autograd 对 `dh` 舍入，这与 Option A 不同，已记录在案。
5. **Layer shell**（只含 norm/residual/cast 的组合，注入 attention/MLP 可调用体）：
   ```
   x      = glm54_rms_norm(hidden, input_norm_w, eps=1e-5)
   attn   = attn_fn(x)                              # 必须是 BF16 [..., H]
   h_attn = glm54_residual_add(hidden, attn)
   x2     = glm54_rms_norm(h_attn, post_norm_w, eps=1e-5)
   mlp    = mlp_fn(x2)                              # 必须是 BF16 [..., H]
   out    = glm54_residual_add(h_attn, mlp)
   ```
   `attn_fn` / `mlp_fn` 返回 FP32 时 wrapper 必须报错（`TypeError`），以强制 cast 在 owner 边界显式发生，禁止隐式 FP32 residual 流。
6. **Cast 点总表**（从输入到 LM head；标注 owner）：

| # | 位置 | 输入 | 算术 | 舍入/转换点 | 输出 | Owner |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | Embedding lookup | `token_ids` int | 行拷贝 | 无（BF16 表 → BF16） | BF16 `[T,H]` | row 12 |
| C2 | Pre-attn RMSNorm | BF16 hidden | FP32 sumsq/rstd/mul | 写回时一次 BF16 | BF16 hidden | row 12 |
| C3 | Attention 投影输出 | BF16 normed | GEMM FP32 累加 | 投影输出一次 BF16（进入 residual 前） | BF16 delta | row 13 实现，row 12 固定边界 |
| C4 | `residual_attn` | BF16 `h` + BF16 `attn` | FP32 加法 | 一次 BF16 | BF16 `h_attn` | row 12 |
| C5 | Post-attn RMSNorm | BF16 `h_attn` | 同 C2 | 一次 BF16 | BF16 normed | row 12 |
| C6 | MLP 输出 | BF16 normed | SwiGLU/GEMM（row 23） | MLP 输出一次 BF16（进入 residual 前） | BF16 delta | row 23 实现，row 12 固定边界 |
| C7 | `residual_mlp` | BF16 `h_attn` + BF16 `mlp` | FP32 加法 | 一次 BF16 | BF16 `h_next` | row 12 |
| C8 | Final norm | BF16 hidden | 同 C2（eps 1e-5） | 一次 BF16 | BF16 normed | row 28（复用 row 12 的 eps/cast 口径） |
| C9 | LM head | BF16 normed × BF16 weight | FP32 累加 | 输出 FP32 logits | FP32 `[T,V]` | row 28 |
| C10 | LoRA epilogue | BF16 base + FP32 delta | FP32 加 | 一次 BF16 | BF16 | row 13/27 |
| C11 | Loop damp gate | BF16 cycle input & hidden | weightless RMSNorm（eps=`finfo(dtype).eps`）+ sigmoid + `x + beta*(y-x)` | 按 row 22 契约 | BF16/row 22 定义 | row 22（**不是** row 12） |

7. **Backward 约定**：
   - BF16 cast 的 autograd VJP 是 dtype 转换/恒等（`dL/d(pre-cast) = dL/d(post-cast)` 转回输入 dtype），**不是** STE；本行梯度正确性针对上述 staged forward 计算，不引入量化误差修正项。测试 helper 命名澄清：`_bf16_ste` 默认 `round_grad=True` 仍按上述 cast VJP 建模 BF16 输入边界的上游梯度 cast（仅 `h_ad` 用 `round_grad=False`），不改变“cast VJP 不是 STE”的结论；stage anchoring 的 `candidate.to(ref_dtype) + (ref - ref.detach())` 才是恒等 STE（forward 取候选 BF16 值、backward 直通）。
   - RMSNorm：`dx` 为 FP32 计算后按 `x.dtype` 舍入；`dw` 为 FP32 逐行贡献按 logical 顺序向左折叠后 cast 到 `weight.dtype`。padding 行必须不贡献到 `dw`。
   - Embedding：`dweight` 是稀疏 gather-add；只有被 id 选中且 active 的行贡献；重复 id 按 logical 顺序累加（canonical 路径）；padding 行通过 logical key `-1` 或上游零梯度排除。
   - Residual：`dL/dh = dL/ddelta = dy`（elementwise，无 reduction、无跨 token 混合）。
   - Adapter：`dA/dB` 是跨 token reduction；LoRA/GEMM 链的 per-token `dx`/`d_hidden` 也经过 GEMM，不能承诺跨 M/layout 逐 bit；只有 row 12 自有 row-wise 路径（embedding/RMSNorm/residual/token-wise stub）与 canonical 参数梯度做 layout bitwise（见 §4.3.5）。反向 `dh` 保持 FP32（Option A / `dsv4-lora-v1`）；测试内 LoRA 是 test-only helper 而非生产代码；row 27 拥有最终 GLM LoRA 梯度合约（Native Miles 经 BF16 autograd 舍入 `dh` 为记录差异）。

### 4.2 模块、接口与改动文件

**新增文件（实现阶段）**

1. `rl_engine/models/glm_loop/embedding_norm_residual.py`（GLM 组装边界；遵循 #497 目录约定）：
   - 常量/dataclass：`GLM54_HIDDEN_SIZE=6144`、`GLM54_VOCAB_SIZE=154880`、`GLM54_RMS_NORM_EPS=1e-5`、`GLM54_LORA_RANK=16`、`GLM54_LORA_ALPHA=32`，以及可注入的 `Glm54NormResidualSpec(hidden_size=6144, vocab_size=154880, rms_norm_eps=1e-5)`（供 row 04 tiny fixture 以显式 spec 复用；默认 `GLM54_SPEC` 为 GLM-5.4 正式值）。若 row 04 合入后提供 fixture/config，本模块改为从 row 04 单一来源读取，不保留第二份常量。
   - `glm54_embedding(token_ids, weight, *, spec=GLM54_SPEC, op=None)`：校验 weight 2D `[spec.vocab_size, spec.hidden_size]`、支持 dtype `{bf16, fp32}`（fp16 可选）、`token_ids` 整型/同 device；调用 `SM90EmbeddingOp`（CUDA/SM90 默认）或 `NativeEmbeddingOp`（CPU gold）；返回 `[*token_ids.shape, hidden]` BF16/FP32（按 weight）；非法 id 在调用前/调用时 fail-closed；`T=0` 返回空形状（现有 `embedding_sm90_forward_impl` 在 `num_tokens == 0` 时显式提前返回空输出）。
   - `glm54_canonical_embedding(token_ids, weight, logical_keys, *, spec=GLM54_SPEC, forward_op=None, family="cuda", parameter_id="embed_tokens.weight")`：包装 `canonical_embedding`，校验 keys 形状、行数对齐与**单次调用内 active keys 唯一**（padding 行所有列均为 `-1`；`validate_logical_keys` helper），供 packed/padded/多 chunk 的逐 bit dweight 路径使用。
   - `glm54_rms_norm(x, weight, *, eps=GLM54_RMS_NORM_EPS, spec=GLM54_SPEC, op=None)`：校验 `x.shape[-1]==spec.hidden_size`、`weight.shape==(H,)`、`eps == spec.rms_norm_eps`（拒绝静默使用 1e-6；reference 负例可直接调用底层 `NativeRMSNormOp`）；支持任意 `[..., H]`（2D/3D/4D 等，内部 `.contiguous()` 后展平为 `[T,H]` 再恢复原形状；非连续 strided 输入与 contiguous 拷贝结果逐 bit 相同）；显式 `T>0` 校验（`T==0` 抛清晰错误，见 §6）；CUDA 走 `RMSNormCudaOp`/`RMSNormCuda`，CPU gold 走 `NativeRMSNormOp`；无 CUDA extension 时 fail-closed（不静默切 CPU）。
   - `glm54_canonical_rms_norm(x, weight, logical_keys, *, eps=GLM54_RMS_NORM_EPS, spec=GLM54_SPEC, parameter_id)`：包装 `canonical_cuda_rmsnorm`（x 2D、keys `[rows,2/3]`）；校验 eps/spec、行数对齐与单次调用内 active keys 唯一（padding 行全列为 `-1`）；`keys[:,0] < 0` 排除 padding；支持同一 `parameter_id` 多次 use（共享 core 两 visit 或分块），每次 use 贡献互不重叠的 logical keys（见 §4.3.1）。
   - `glm54_residual_add(hidden, delta, *, spec=GLM54_SPEC)`：生产 wrapper 只接受 `torch.bfloat16`（两者 shape/device 一致）；返回 `hidden + delta`（或经 H20 验证的 `(hidden.float()+delta.float()).to(bfloat16)`，二者取逐 bit 一致者）；不引入额外 cast。FP32/staged reference 测试直接调用公式或 reference，不通过该生产 wrapper（可用显式 `reference=True` 测试 helper，不属于生产接口）。
   - `glm54_layer_shell(hidden, *, input_norm_weight, post_norm_weight, attn_fn, mlp_fn, logical_keys=None, norm_parameter_ids=("input_layernorm", "post_attention_layernorm"), spec=GLM54_SPEC)`：按 §4.1 第 5 条组合；返回最终 BF16 hidden；要求 `attn_fn`/`mlp_fn` 返回 BF16、同 shape、contiguous，否则 `TypeError`/`ValueError`；不包含 attention/MLP 实现、不调用 loop damp gate。`logical_keys=None` 时用 `glm54_rms_norm`（只承诺 forward 与 per-token 梯度）；提供 `logical_keys` 时要求处于活跃 `canonical_backward_session`，shell 将 hidden 展平为 `[T,H]` 供两层 norm 分别调用 `glm54_canonical_rms_norm` 以获得逐 bit layout-invariant 的参数梯度。`norm_parameter_ids` 在 canonical 模式下必须是带 layer/slot scope 的全局唯一 id（共享权重的两 visit 才复用同一 id；默认名仅适用于单层测试，不同层用默认值会在 session 内碰撞，调用方/测试必须显式传入）。
   - 所有接口仅编排现有算子；不修改 `rl_engine/backends/*`、`rl_engine/contracts/*`、`rl_engine/ops/*` 的共享语义。若测试发现共享 kernel 缺陷（例如 H=6144 数值异常或 T=0 崩溃），先按最小改动在 GLM wrapper fail-closed，并把 kernel 修复作为需主人确认的单独变更，不夹带进本行。
2. `tests/models/glm_loop/test_embedding_norm_residual.py`：CPU 逻辑 + CUDA/H20 标记测试（§4.3）；测试文件自包含，不依赖未合并的 row 04 模块；row 04 fixture 合入后追加 fixture 接入测试。
3. `docs/operators/glm54-embedding-norm-residual.md`（可选，若主人要求将 GLM eps/cast 点作为 operator 文档发布；否则模块 docstring + 本设计文档足够）。
4. PR 证据文件：`reports/experiments/glm54-embedding-norm-residual/h20-<date>.md`（实现阶段填写 H20 证据；本轮仅保留设计/审阅目录）。

**明确不改的文件**：`rl_engine/backends/cuda/norm/rmsnorm.py`、`rl_engine/backends/cuda/embedding/embedding.py`、`csrc/cuda/norm/rmsnorm.cu`、`rl_engine/ops/autograd/embedding.py`、`rl_engine/ops/norm/*`、`rl_engine/ops/embedding/*`、`rl_engine/contracts/*`、`rl_engine/validation/operators/*`、row 03/04/13/22/23/27/28 已占用的 `rl_engine/models/glm_loop/*.py`。唯一例外：若 row 03 的 `rl_engine/models/glm_loop/__init__.py` 未合入，本 PR 添加同内容 3 行 `__init__.py`；与各 open PR 内容一致，合并时无实质冲突。

### 4.3 测试设计（正例 / 反例 / 边界）

#### 4.3.1 测试输入与 layout 生成器

- **尺寸**：CPU 逻辑测试用小尺寸（如 `H=64, vocab=128, T∈{1,7,13}`；`T=0` 仅用于 embedding/residual 空输入与 RMSNorm/shell 拒绝测试）测算法/边界/合同；**RMSNorm/residual/cast** 的 GLM 宽度测试在 CPU 上也可用 `H=6144`、少量行（如 `T=2..17`，内存 < 1 MiB）；**Embedding 真实词表** `[154880, 6144]`（BF16 表 1.772 GiB，FP32 表 3.545 GiB）只在 H20 GPU 上分配；准确峰值以运行时 `torch.cuda.max_memory_allocated/reserved` 记录（粗算 BF16 表 1.77 GiB + canonical FP32 dweight 3.55 GiB + FP32 golden 临时量 3.55 GiB + rows，合计可能约 9–12 GiB，H20 96GB 充足但不再写死“<10 GiB”）；GPU 文件对 reduced 与 real 尺寸参数化。
- **确定性输入**：固定 seed 的 `torch.Generator`；嵌入表含小值/边界值；RMSNorm 含随机行、小幅度行（如常数 `1e-3` 行）、零行、大动态范围行；grad 用 random（非 ones）。
- **Layout 矩阵**（同一逻辑 token 集合，logical key = `(sample_id, position)`）：
  1. `canonical`：按逻辑顺序的 active 行 `[N, H]`；
  2. `packed`：把 2 条序列（长度示例 `[7, 13]`，含 prompt/response 分界）扁平化为 `[20, H]`，带 `cu_seqlens=[0,7,20]`；
  3. `padded_right`：`B=2, S=16`，右侧补 pad 行（pad id 来自 row 04 fixture；未合入时测试使用有效 id 并明确占位），padding 行 `mask=0`；
  4. `padded_left`：左侧 padding；
  5. `permuted`：active 行随机置换，同时置乱 logical keys；
  6. `chunked`：按 `[5, 15]` 或 `[2,3,...]` 分块多次调用（RMSNorm/embedding 的 canonical session 多 use）。
- **Padding 行**：上游梯度 `dy=0`；RMSNorm 直接 op 路径可用 `mask=True/False`，canonical 路径用 `keys[:,0]=-1`；embedding 直接路径依赖上游 `dy=0`，canonical 路径用 `-1`。padding 行在 canonical key 中**所有列统一置 `-1`**（宽 2 为 `[-1,-1]`，宽 3 为 `[-1,-1,-1]`），不保留占位值；active 行第 0 列非负。
- **Logical key 契约与多 visit / 共享权重**：
  - 同一个 logical token 集合内，active key 必须唯一；同一 `parameter_id` 的多次 use（分块 chunk 或两次 visit 共享权重）必须把逻辑行**不重叠地划分**到各次 use 的 key 中（每个逻辑行只出现一次），canonical session 把所有 use 的贡献按 logical key 排序合并。
  - 同一 RMSNorm 权重在两次 visit 被调用时，logical key 取 3 列 `(visit_or_slot, sample_id, position)`（排序后主键 visit/slot，再 sample，再 position；主动区分两次 visit，因此满足唯一性）；同一 embedding 表单次/分块调用可用 2 列 `(sample_id, position)`。
  - `CanonicalBackwardSession` 本身不查重（它按物理行收集并对 key 排序）；**GLM wrapper 的 `validate_logical_keys` 在单次调用入口拒绝重复 active key、错位行数与非法的负值混入**；跨 chunk/跨 visit 的重复 key 属于调用方契约错误（会重复计权），由测试输入构造器保证不出现，并在测试中显式断言唯一性。负例测试针对 wrapper 的重复 key 拒绝，不声称 session 自动拒绝。

#### 4.3.2 A1 Embedding 测试

正例：
- `glm54_embedding` 前向：BF16 路径输出与 `weight[ids]` 逐 bit 相同；FP32 路径输出与 `NativeEmbeddingOp.forward_fp32` 及 `weight[ids].float()` 逐 bit 相同；BF16 与 FP32 golden 之间只做数值/容差对照（不跨 dtype 做 `torch.equal`）；输出 shape 对 1D packed `[T]` 与 2D padded `[B,S]` 均正确；dtype 跟随 weight（BF16/FP32）；无输入变异。
- 真实尺寸 H20：`weight [154880,6144]` BF16（synthetic seeded，不下载真实 checkpoint），ids 包含 `0`、`154879`（vocab-1）、config EOS `[154820,154827,154829]`、`pad_token_id=154820`、重复 id、随机 id；前向 vs `F.embedding(ids.long(), weight)` 逐 bit；FP32 golden 先按行采样再上采样 `weight[ids].float()`（**不要** `weight.float()[ids]`，后者会先分配完整 3.545 GiB FP32 表），与 `NativeEmbeddingOp.forward_fp32` 一致；BF16 candidate 与 FP32 golden 的关系按 §4.4 口径（BF16 输出逐 bit 等于 `weight[ids]`；FP32 值用于数值对照，不直接对 BF16 做 `torch.equal`）。
- 输出/packing 不变性：canonical / packed / padded-left/right / permuted 对同一 logical token 的 embedding 行逐 bit 相同；`Sm90` forward batch slice 逐 bit。
- 梯度：`triton` 与 `canonical_embedding`（family `"cuda"`）与稳定 FP32 left-fold 参考逐 bit；重复 id 的 `dweight` 正确；canonical 在 canonical/packed/padded/permuted/chunked 下 `dweight` 逐 bit 相同；inactive keys 不贡献；多 chunk（各 chunk logical keys 互不重叠，并集为逻辑集合）合并逐 bit；`dweight` 仅被索引行非零，其余行 `-0.0/+0.0` 与参考一致（`_deterministic_embedding_grad_weight` 的 padded `+0.0` 语义）。
- 直接 SM90 反向：固定 layout/固定输入下确定性（两次相同）；vs FP32 golden 按 WS1 `elementwise` gradient 容差（`atol=2e-2, rtol=1.6e-2`）或记录实际差异；**明确记录其 BF16 累加 vs canonical/Triton FP32 累加的 bit 差异**（构造一个重复 id 多次且幅值大的用例放大），不把直接路径称为 permutation-invariant。
- `T=0`：输出空形状；`dweight` 空/零处理按现有 op 语义；非法 id 测试单独列。

反例：
- ids 为 `-1`、`154880`、`155647`（LM-head padding 区）、`vocab-1+1`、浮点/`torch.bool`：在 kernel/backend 边界前或处报错；错误信息不静默截断。
- weight 非 2D、非连续、shape 与 spec 不符、dtype 不支持（如 int/FP8）、device 不一致：报错。
- `canonical_embedding`/GLM wrapper：keys 行数与 ids 不匹配、keys 宽度非法、**单次调用内重复 active key**、全 inactive（`keys[:,0] < 0`）时，wrapper 的 `validate_logical_keys` 报错（`ValueError`）；若绕过 wrapper 直接调用 `canonical_embedding`，全 inactive 由 session 抛 `RuntimeError("no active logical rows")`，重复 key 不由 session 自动拒绝（见 §4.3.1 契约）。
- padding 行给非零 `dy` 时，若不用 canonical key `-1` 且不置零上游，`dweight` 必须发生变化（证明测试真的在检查 mask，而不是巧合）；用 canonical `-1` 时即使 padding 行含 `NaN` 上游/dy，active 行 `dweight` 仍有限且与无 padding 相同；直接 SM90/Triton 对含 `NaN` 的 padding 行不做此保证（记录为已知边界）。

#### 4.3.3 A2 RMSNorm epsilon / cast 测试

正例：
- `NativeRMSNormOp.forward_fp32` vs FP64 公式：`x64 * rsqrt(x64.square().mean(-1,keepdim=True)+1e-5) * w64`，BF16 输入/F32 权重；gold 输出 FP32，与 FP64 比较使用 `reduction` 的 **FP32** reference 口径容差（`atol=1e-4, rtol=1e-4`）或记录实际 max_abs，避免用 BF16 容差掩盖 golden 问题；`shape_invariant_rstd` 在 `H=6144` 走 32 宽 chunk 路径。
- `glm54_rms_norm`（CUDA `RMSNormCudaOp` / `RMSNormCuda`，`H=6144`, eps=1e-5）vs FP32 golden：`reduction` `forward_accuracy` 容差（BF16 `atol=5e-2, rtol=2e-2`）；同时记录 max_abs/max_rel；验证输出 dtype BF16、`weight` BF16 与 FP32 两种；验证 `(x*r)*w` 顺序：staged reference 固定为 `BF16((x32*r)*w)`；是否能用一个 crafted 向量区分 `(x32*r)*w` 与 `x32*(r*w)` 取决于是否落在 BF16 rounding boundary，实现阶段用固定 seed 搜索一个能区分的向量并记录（找不到则如实记录为合同/实现审查约束，不虚构可区分性）。
- **eps 敏感正例（具体数值）**：取 `x = full((T, H), 1e-3)`（BF16，`mean(x^2) ≈ 1e-6`）、`weight = ones(H)`（BF16 与 FP32 两种权重各跑一次）：
  - 正确 `eps=1e-5`：`r ≈ 301.51`，`y ≈ 0.30151`；
  - 错误 `eps=1e-6`：`r ≈ 707.11`，`y ≈ 0.70711`，与正确输出 `max_abs ≈ 0.4056`；
  - 错误公式 `1/(sqrt(mean)+eps)`：`r ≈ 990.10`，`y ≈ 0.99010`，与正确输出 `max_abs ≈ 0.6886`；
  - WS1 `reduction` BF16 `forward_accuracy` 容差在参考幅值 `|gold|≈0.3015` 下阈值约为 `atol + rtol*|gold| = 0.05 + 0.02*0.3015 ≈ 0.0560`；两个错误候选的 `max_abs` 均远超该阈值（也远超 BF16 ulp），因此由 `resolve_tolerance`/报告判定必然失败。权重取 `2.0` 可进一步放大差异（若需要覆盖更大 weight 幅值）；断言错误候选 `passed is False`，并记录 `max_abs` 与阈值。
  - 零行输出为 0 且不产生 NaN/Inf；同时覆盖 `weight` BF16 与 FP32、BF16 `x` 的 `1e-3` 小幅值向量。
  - 错误 `eps`/错误公式候选的构造：`glm54_rms_norm` 会对 `eps != 1e-5` fail-closed，因此错误候选必须显式绕过 wrapper 调用底层 `RMSNormCudaOp`/`NativeRMSNormOp`（或独立的错误公式 Python 参考），并单独测试“wrapper 拒绝错误 eps”与“错误候选被容差判失败”两件事；错误候选使用固定 seed（例如 `--seed 123`/Generator seed）与确定性输入。
- **布局/重复**：同一行/同一批在 canonical、packed、padded-left/right、permuted、chunked、3D `[B,S,H]` 展平、非连续 strided 输入下前向逐 bit 相同；精确重复执行 3 次逐 bit 相同；batch slice 逐 bit 相同。
- **梯度**：`dx` dtype BF16（输入 BF16），`dw` dtype 与 weight 相同；`rmsnorm_cuda` mask 路径在有限 padding 行下 `dw` 与 `_native_dw`（`masked_fill`）在各自容差内、且 fill-mask 前后逐 bit 布局不变（现有 `test_cuda_rms_norm_masked_dw_layout_invariance` 模式扩展至 H=6144/eps=1e-5）；`glm54_canonical_rms_norm` 在 canonical/packed/padded/permuted/chunked（含 padding keys=-1）下 `dx` per-token 与 `dw` 逐 bit 相同；同一 `parameter_id` 多次 use（模拟两次 visit 或 chunk）合并后逐 bit 等于单次全量按 logical 顺序折叠；`dw` vs FP64 autograd 参考在 `reduction` `gradient_accuracy` 容差内。
- `masked` 路径：有限 padding 行 + `mask=0`，`dw` 与无 padding 相同（在 active 相对物理顺序与 canonical 相同、且输入为非零随机值避免 signed-zero 歧义的 padded-left/right 布局下要求逐 bit；置换/分块布局由 canonical 路径负责）；直接 op 路径在 `NaN` padding 行时保留 IEEE 传播（`NaN * 0 = NaN`）——测试显式断言现有行为（不是要求改 kernel），并说明 canonical/GLM 路径应使用 keys=-1 规避。
- `T=0`：`glm54_rms_norm` 显式抛清晰错误（**provisional**，待确认是否改为返回空；见 §6 R6），测试固定该 fail-closed 行为；不触发 CUDA grid=0 未定义行为。

反例：
- 对 `glm54_rms_norm` 传 `eps=1e-6`、`eps=0`、`eps=-1`、`NaN`、字符串/None：报错；不得静默替换默认值。
- x dtype 非 BF16（如 FP32/FP16 在 production wrapper；reference 测试显式调用底层 op），weight shape 非 `(6144,)`，weight dtype 不支持，x 最后一维不是 6144 或 `T=0`：报错（任意 `[..., H]` 如 4D 在 wrapper 中是支持的，按展平后恢复形状测试）。
- weight 或 x 非连续：wrapper 与 `RMSNormCudaOp` 一致先 `.contiguous()`，结果与 contiguous 输入逐 bit 相同；device 不一致报错；不静默产生错结果。
- 3D/4D 形状与展平顺序：错误 reshape 顺序的反例（例如 `[B,S,H]` 误按 `[S,B,H]`）在 crafted 输入下必须被逐 bit/容差测试捕获。

#### 4.3.4 A3 Residual add / cast 测试

正例：
- `glm54_residual_add`：随机与 crafted BF16 输入（含 `-0.0`、次正规/小幅值、符号相反接近抵消、需要一次 BF16 舍入的值）与 `(a.float()+b.float()).to(torch.bfloat16)` / `torch.add` 逐 bit 对比；输出 dtype BF16；shape 不变；输入不变异；梯度 `dx=dy, ddelta=dy`（upstream 精确相等）。
- **cast 点反例可检测性（具体序列）**：
  - `hidden = 1.0`（BF16），两次 residual 的 BF16 delta 均为 `2^-8 = 0.00390625`，测试中 norm weight 取全 1（使 `RMSNorm(1.0)` 在 BF16 下回到 `1.0`），或直接在 staged residual 上验证而不经过归一层。逐层 `BF16(1.0 + 0.00390625)` 正好落在 BF16 的 `1.0` 与下一可表示值 `1.0078125` 的中点，ties-to-even 舍入回 `1.0`；第二次 residual 仍得 `1.0`。若错误地把 residual 保持为 FP32 跨层累加再 cast：`1.0 + 2^-8 + 2^-8 = 1.0078125`（BF16 可精确表示），与逐层 BF16 结果 `1.0` 可区分。该两 delta 序列验证 shell 的逐层 BF16 residual 语义，并捕获“隐式 FP32 residual”。
  - 另用随机与边界 BF16 输入对比 `torch.add` 与 `(a.float()+b.float()).to(torch.bfloat16)` 的 raw bits；若 H20 上 PyTorch kernel 行为与期望不一致，按实测冻结并记录，不静默放宽断言。
- **Layer shell**：用确定性的 stub `attn_fn` / `mlp_fn`（返回显式 BF16）跑完整两步 residual；逐阶段（norm 输出、residual_attn、post norm、residual_mlp）与独立 staged FP64/FP32 reference 对比（每阶段报告 max_abs/max_rel，按各 op class 容差）；验证 shell 中 `hidden`、`h_attn`、`out` 始终 BF16；验证两个 norm 使用 `eps=1e-5`；验证同一 `attn_fn`/`mlp_fn` 在 packed/padded/permuted 下的输出逐 bit 一致（stub 为 token-wise，排除 attention/MLP 本身的 layout 依赖）。
- **梯度**：shell 反向的 `d_hidden`、`d_input_norm_weight`、`d_post_norm_weight` 与 FP64 autograd 参考（对 staged BF16 forward 构造）一致；验证 residual 的两条梯度完整相加（`h_attn` 既收到 residual_mlp 的 `dy`，也经 post-norm/MLP 路径收到梯度；构造两分支非零的 upstream，若漏一支则反例失败）；验证 padding 行不污染 active 梯度。参数梯度的 layout 不变性由 `glm54_layer_shell(..., logical_keys=...)` 在活跃 `canonical_backward_session` 下使用 `glm54_canonical_rms_norm` 测试；不带 `logical_keys` 的 shell 仅断言 forward 与 per-token 梯度，不声称参数梯度逐 bit。
- **LoRA/cast 边界**：核心路径用测试内纯 PyTorch **test-only helper**（**非生产代码**）按 §4.3.5 的 pinned 公式实现（rank 16, alpha 32；不依赖 DeepGEMM；反向 `dh` 保持 FP32，Option A）；`LoraAdapter`/`lora_apply`/`lora_backward` 仅作可选 cross-check；验证 `y = BF16(FP32(base)+scale*delta)` 与 FP64/FP32 reference 逐 bit/容差一致；验证 base 冻结时只有 A/B 有 grad；验证输入梯度 `dx` 进入前一层 residual/norm；错误公式（BF16 先加后 scale、漏 scale、alpha/rank 用错）被测试捕获。

反例：
- `attn_fn`/`mlp_fn` 返回 FP32、错误 shape 或非连续输出：shell 报 `TypeError`/`ValueError`（生产契约要求 BF16、同 shape、contiguous），不隐式 cast。
- 把 `hidden` 或 `delta` 设为 FP32 传给 `glm54_residual_add`：报错（生产契约只接受 BF16）。
- 在 padded 布局中把 padding 行 `delta` 设为极大值（有限）并检查 active 输出不受影响；若输出被污染说明 elementwise 被错误跨行操作。
- 错误 cast 顺序（例如 projection 输出不 cast 为 BF16 直接与 BF16 residual 相加、或 residual 用 FP32 保存后再 cast）在 crafted 用例中必须被 staged reference 判失败（测试自身有可区分性）。

#### 4.3.5 A4 Packed / Padded 与 A5 Adapter 梯度测试

**Layout 不变性（A4）**：
- 前向：`glm54_embedding` + `glm54_rms_norm` + `glm54_layer_shell`（stub token-wise attn/mlp；带 `logical_keys` 时走 canonical norm）对同一逻辑 token 集合，在 canonical / packed / padded_right / padded_left / permuted / chunked 下 active 输出逐 bit 相同（`atol=0, rtol=0`），并报告 N active tokens、0/N mismatch；有限 padding 行的输出不参与比较，且要求不跨行污染 active（有限 padding 行本身可计算）；非有限 padding 行只在专门的 canonical/NaN 测试里出现，不在常规有限对照里混合。
- 反向：在 row 12 自有 row-wise 路径（embedding gather、RMSNorm、residual add、token-wise stub）中，canonical session 的 per-token `dx` 按 logical key 比较逐 bit；`embedding.dweight` 与 `rms_norm.dweight` 按 logical key 折叠后逐 bit；chunked/permuted/padded 均等于 canonical；多 use（两次 visit 共享 norm 权重）按 `(visit, sample, pos)` keys 划分并合并逐 bit。经 LoRA/GEMM 的链路不做跨 layout 逐 bit，见 §4.3.5。
- `mask` 路径与 canonical 路径一致性：在 active 相对物理顺序与 canonical 相同（padded-left/right）、padding 有限且 active 为非零随机值（避免 signed-zero 歧义）时，`rmsnorm_cuda(mask=)` 的 `dw` 与 canonical keys=-1 的 `dw` 逐 bit 相同；`permuted`/`chunked` 只由 canonical 路径声明逐 bit；非有限 padding 行下记录差异（canonical 排除，直接 mask 传播 NaN）并写测试断言。
- 全 padding / 空 active：canonical `submit_rows` 抛 `no active logical rows`；GLM wrapper 明确拒绝（不返回全零假成功）。
- 负例：**单次调用内重复 active logical key** 由 GLM wrapper 的 `validate_logical_keys` 拒绝（session 本身不查重）；跨 chunk / 跨 visit 的 keys 必须由输入构造器保证互不重叠并断言唯一（重复即重复计权，测试构造器捕获）；keys 行数不匹配；padding 行 `dy` 非零但不用 mask/keys 时结果变化（测试敏感度）；将 pad token id 设为越界值（`154880` 等）被 embedding 拒绝。

**梯度进入 adapter 路径（A5）**：
1. **C4 / 算子梯度**：调用 `get_adapter("embedding")` 与 `get_adapter("rms_norm")`，按 `gradient_adapters` 的 `GradientTensorSpec` 验证 `embedding: dweight`、`rms_norm: dx, dweight` 存在、dtype/shape 正确；构造带真实 adapter 运行器（`make_gradient_runner` 或等价）或在 GLM 测试中直接构造同规格 op，计算 `gradient_accuracy`（vs FP32/FP64 golden，`resolve_tolerance` 的 reduction/elementwise 容差）与 `gradient_invariance`（canonical/packed/padded/permuted/chunked，bitwise）；`residual_add` 按 `elementwise_inventory` 的 pass-through 语义测 `dx/ddelta` 恒等与逐 bit layout invariance，不新增 adapter。
2. **LoRA adapter 路径**：所有节点显式列出 GLM 形状；rank=16、alpha=32；A/B 为 BF16，base 权重冻结（或按显式 unfrozen 模式测试）。
   - **核心实现与依赖**：核心 LoRA 梯度测试**不依赖 DeepGEMM**：在测试文件内用纯 PyTorch 实现按 §4.1 固定公式的 staged forward/backward（`h = (x.float() @ A.float().T).to(bfloat16)`；`delta = (h.float() @ B.float().T) * (alpha/rank)`；`y = (base.float() + delta).to(bfloat16)`；反向按 `g=dy.float()`、`dd=scale*g`、`dB=dd.T @ h.float()`、`dh=dd @ B.float()`、`dA=dh.T @ x.float()`、`dx=g @ base.float() + dh @ A.float()`），并可与 PyTorch autograd 对 staged 函数的梯度交叉验证；该实现（`_StagedLoraFunction` / `_staged_lora`）是 **test-only helper，不是生产代码**。独立 reference `_ref_lora64` 保持普通 FP32/FP64 归约、不镜像实现的 chunk-32/GEMM 顺序；前向保留 `h` 的 BF16 cast，反向按 **Option A** 只对 `h` 的 `_bf16_ste` 设 `round_grad=False` 让 `dh` 保持 FP32（`y_base` 与最终 `y` 的 `_bf16_ste` 保持默认 `round_grad=True`；候选与 `dsv4-lora-v1` 反向全路径均不对 `dh` 做 BF16 舍入，与 `rl_engine/models/deepseek_v4/lora.py` 的 `dsv4-lora-v1` 现有 CUDA 合约一致）。此外，`_ref_lora64` 与 `_ref_norm64` 在输入入口用 `_bf16_ste` 建模 BF16 张量的 per-edge 梯度边界（反向按每个消费边把上游梯度舍入到 BF16），匹配候选 BF16 输入上 PyTorch 对算子返回 FP32 输入梯度的逐边 cast；该边界不改前向 BF16 存储值，也不改变 `dh` 保持 FP32/FP64 的口径。row 12 只结清本行；**最终 GLM LoRA 梯度合约归 row 27**。Native Miles 似乎通过 BF16 autograd 对 `dh` 舍入，这是已记录的差异，待 row 27 最终定稿处理。该核心路径在 CPU reduced 尺寸和 H20 真实 shape 上都必须运行（纳入核心 0 skipped）。`rl_engine/models/deepseek_v4/lora.py` 的 `LoraAdapter` dataclass 可复用于形状/初始化校验，但调用 `lora_apply`/`lora_backward`（SM90 DeepGEMM）仅作为**可选 cross-check**：DeepGEMM 缺失时 skip 并在证据中单列，不算核心项 skip。`ws1.json` 没有 LoRA 专用 op class；按维护者确认（2026-12-26），LoRA `dx/dA/dB` 与复合链路中经 LoRA GEMM 的 `embedding` 梯度使用 `reduction` 的 `gradient_accuracy` 阈值（BF16 `atol=0.1, rtol=2e-2`），独立 embedding 测试保持 `elementwise`；同时记录实际 `max_abs/max_rel` 与原始数值。
   - **两段 shape-correct 链**（两条链都以 `hidden = glm54_embedding(ids, E)`（`ids` int `[T]`，`E` BF16 `[154880,6144]` 或在 reduced 测试中按 spec 缩小）开始，因此 unfrozen 模式可观察 `dE`）：
   - **(i) Dense / shared MLP 链（输出回到 `H=6144` residual）**：
     `hidden [T,6144]` -> `x = RMSNorm(hidden)` -> `gate = LoRA(gate_proj): 6144→I` 与 `up = LoRA(up_proj): 6144→I`（`I=12288` dense；`I=2048` shared）-> `mid = BF16(elementwise stub(gate, up))`（`[T,I]`；stub 用确定性 `silu(gate)*up` 或 `gate*up`，**真实 SwiGLU 归 row 23**）-> `down = LoRA(down_proj): I→6144` -> `out = residual_add(hidden, down)` -> `x2 = RMSNorm(out)`。此链覆盖 `gate_proj`/`up_proj`/`down_proj` 三个真实 LoRA 目标，且 `down` 输出维度 6144 可直接进 residual，梯度可经 residual → post-RMSNorm →（unfrozen）pre-RMSNorm → embedding。dense `I=12288` 与 shared `I=2048` 分别参数化。
   - **(ii) Attention `q_a_proj` 链（用显式标注的 shape-correct stand-in 回 residual）**：
     `hidden [T,6144]` -> `x = RMSNorm(hidden)` -> `q = LoRA(q_a_proj): 6144→2048` -> `q_up = frozen BF16 stand-in: 2048→16384`（对应 `q_b_proj` 输出 `64×(192+64)=16384`；真实 `q_b_proj` 语义归 row 13/14；注意力 core 在此测试中省略为直连，仅验证梯度形状路径）-> `attn_out = LoRA(o_proj): 16384→6144`（真实 `o_proj` 输入/输出 shape）-> `residual_add(hidden, attn_out)` -> `RMSNorm` -> loss。`q_up` 与 `o_proj` 的 base 权重（若使用）取非零随机值（否则 `q_a_proj` 的 `dA` 经 base 路径可能为零，只剩 adapter 路径）；`q_up` 是固定 BF16 测试 stand-in（不宣称 attention 正确性）；`q_a_proj` 与 `o_proj` 为真实 shape 的 LoRA 目标。`kv_a_proj_with_mqa (6144→576=512+64)` 与 `q_b_proj` 的 LoRA 全量资格归 row 13/27；本链至少保证 `q_a_proj` A/B 能从 residual 路径经 `o_proj`/stand-in 收到梯度，且（unfrozen）梯度能回到 norm/embedding。完整 shape 在 H20 用缩小 T（如 T=32/64）；CPU 逻辑测试用 reduced H（如 64）按相同拓扑缩小。
   - **断言（A/B 梯度）**：
     - 一般模式：A、B 都非零随机（或手动置非零）；断言所有参与链的 A/B 梯度 `finite`、非零，且 vs 独立 FP64/FP32 reference（对同一 staged BF16 forward 构造）在 WS1 gradient 容差内；op class 明确为：RMSNorm `dx`/`dweight` 与 LoRA `dx`/`dA`/`dB` 按 `reduction` 的 `gradient_accuracy` 阈值（BF16 `atol=0.1, rtol=2e-2`），复合链路中经过 LoRA GEMM 的 `embedding` 梯度同样按 `reduction`（`_assert_sparse_embedding_grad_accuracy` 以 `op_class="reduction"` 调用；实测 dense 12288 seed 1700 仍有少量 embedding 值超出 `elementwise`，但在 `reduction` 阈值内），独立 embedding 测试与 residual add 按 `elementwise`（BF16 `atol=2e-2, rtol=1.6e-2`），并记录实际 `max_abs/max_rel` 与所用阈值。
     - **zero-init 数学预期（修正）**：按 `h = BF16(x A^T)`、`delta = FP32(h B^T) * scale`，从 `g = dL/dy` 得 `dB = scale * g^T h`、`dh = scale * g B`、`dA = dh^T x`。因此：
       - `B=0, A≠0`（`LoraAdapter.init(zero_b=True)` 的等价初始化）：`h≠0` → **`dB ≠ 0`、`dA = 0`**（首步 B 有梯度、A 无梯度）；
       - `A=0, B≠0`：`h=0` → **`dB = 0`、`dA ≠ 0`**；
       - `A≠0, B≠0`：两者一般均非零。
       测试用专门的 zero-init 用例断言上述零/非零分布（`dB != 0, dA == 0` for zero-B；`dB == 0, dA != 0` for zero-A），而一般非零断言使用双向非零初始化；不再声称“zero-B 时 B 首步零梯度”。
   - **frozen / unfrozen 的区分**：
     - **frozen 模式**（GLM LoRA 配方）：base 权重、norm weight、embedding table `requires_grad=False`；断言这些参数 `.grad is None` 且执行后值不变；只验证 A/B 的梯度与非零/正确性；此模式下 embedding 输出不携带梯度到达 embedding 参数，不声称“梯度回到 embedding/norm 参数”。
     - **unfrozen 模式**（WS1 C10 / 梯度路径验证）：embedding table、norm 权重 `requires_grad=True`；断言 `dembed`、`dinput_norm`、`dpost_norm` 有限、非零、且 vs FP64/FP32 reference 在容差内，验证梯度确实经 residual → RMSNorm → embedding 反传；embedding `dweight` 的 accuracy 路径使用 `canonical_embedding`（FP32 行折叠，避免 SM90 直接反向 BF16 累加与重复 id 误差，见 R3）；base 仍可单独设为 frozen 以隔离 adapter 路径。
     - **real-shape seed 覆盖**：CUDA 真实 shape 的 dense/shared 与 attention 链各参数化四个 seed（dense 12288/2048 与 attention 均含 `seed=1700`，覆盖 dense 12288 的已知 embedding 容差用例），并保留同输入重复运行的确定性断言。CPU 诊断中 dense 2048 seed 1700 的 `w_in` 有已知单元素边界（chunk-32 与 plain rstd 的 BF16 舍入差），如实保留、不 xfail/skip、不放宽容差，待 H20 复跑如实记录。
     - **real-shape forward stage anchoring（维护者 2026-12-26 要求）**：真实 shape 的 dense/shared（16 个 parametrize case）与 attention（8 个 case）链测试在候选侧记录每个 forward 阶段的 BF16 输出：dense 为 `hidden_bias`、`x`（pre-norm RMSNorm）、`gate`/`up`/`down`（LoRA 输出）、`mid`（SwiGLU stub）、`residual`（residual add）、`x2`（post-norm RMSNorm）；attention 为 `hidden_bias`、`x`、`q`（q LoRA）、`q_up`（linear stand-in）、`attn`（o LoRA）、`residual`、`x2`。Reference 仍用既有普通 FP32/FP64 reductions（`_ref_norm64`/`_ref_lora64`/`_ref_swiglu64`/`_ref_residual64`/`_ref_linear_base64`，不镜像 kernel/chunk-32 顺序）逐阶段计算：先按既有 `forward_accuracy` 容差断言候选阶段 BF16 输出（RMSNorm 阶段 `reduction`，其余链阶段 `elementwise`；阈值/seed 均不改，失败信息含 test id、阶段名、候选/参考最差元素与 `atol`/`rtol`/threshold），再用 STE 恒等替换 `candidate_stage.to(ref_dtype) + (ref_stage - ref_stage.detach())` 把候选 BF16 值作为下一 reference 阶段的输入；替换 forward 值但 backward 恒等穿过，因此参考自己的 backward 与 `_bf16_ste` per-edge 边界、Option A `dh` FP32 语义保持不变。这样 1-ULP `rstd` 只在 RMSNorm 阶段按局部容差判定，不会被下游 LoRA BF16 存储边界放大成 `gate_b` 梯度假失败。断言先于锚定，故不会掩盖真实 forward bug；测试同时断言 `stage_reports` 覆盖全部阶段，并新增负例（漏 LoRA scale 在 `gate` forward 捕获、5% rstd 误差在 `x` reduction forward 捕获、5% dB 误差在 `gate_b` reduction backward 捕获）。
   - **cast 点**：分别验证 `h_ad = BF16(x A^T)`（一次 BF16 round）、`delta = FP32(h_ad B^T) * scale`、`y = BF16(FP32(y_base) + delta)` 三个转换点；对 staged FP64/FP32 reference 逐阶段对比（`resolve_tolerance`），错误公式（BF16 先加后 scale、漏 scale、alpha/rank 用错）判失败。
   - **两 visit 边界（测试专用 unfrozen 设置）**：本测试把共享 norm 权重设为 `requires_grad=True`（仅测试用；与 GLM LoRA 配方冻结 norm 的生产模式区分）并放进活跃 `canonical_backward_session`；同一 `parameter_id` 在两个 slot/visit 下各调用一次 `glm54_canonical_rms_norm`，keys 宽 3 为 `(visit, sample, pos)`，两 visit 的 keys 互不重叠。`canonical_cuda_rmsnorm.backward` 仅在 `needs_input_grad[1]`（weight `requires_grad=True`）时向 session `submit_rows` 提交 FP32 `dy*x*rstd` 行；所有 use 提交后 session 按 key 列排序（最终顺序为 **visit 主序、再 sample、再 pos 升序**）并 `reduce_rows_fp32` 左折叠，返回的 `dw` 经 autograd 落到 `weight.grad`。验证 `weight.grad` 逐 bit 等于按 `(visit, sample, pos)` 升序排列的两次 visit 行做 FP32 左折叠的独立计算，并验证未把两 visit 的 `dw` 覆盖成单次（例如 visit1 的 `dw` 与 visit0 不同且两者都贡献）。adapter 的两次 visit 共享 A/B 的梯度求和（`dA/dB`）由 row 27 负责，本行只验证单次 adapter 梯度正确、共享 norm 的 `dw` 多 use 归并；如果 row 27 模块已合入，可加可选集成测试（`pytest.importorskip` 或显式条件），但不 block 本行。
   - **Layout 边界（修正为可保证的口径）**：
     - **逐 bit layout invariance** 仅适用于 row 12 自有的 row-wise 路径：embedding gather、RMSNorm 前向与 canonical per-token/参数梯度、residual add、token-wise stub（不经过 GEMM）；这些在 canonical/packed/padded/permuted/chunked 下按 §4.3.5 A4 断言逐 bit。
     - **LoRA/GEMM 链**（dense/shared MLP 与 `q_a_proj` 链）的 `d_hidden`/`dx`/`dA`/`dB` 都经过 base+LoRA 的 matmul/GEMM，其行输出可能随 batch 维 M、行序、对齐分块与 kernel 选择变化；因此只断言 **WS1 `gradient_accuracy` 容差 vs FP64/FP32 reference** 以及 **同一输入/同一 shape 重复运行的确定性**，**不承诺** packed/padded/chunked 跨 M 逐 bit。若确需同 M permuted 逐 bit，须在 H20 实测确认后写入风险/证据，不能预先承诺；若 row 27 为 adapter 引入 canonical 行折叠，再升级对应断言。
     - 测试明确把 A4 row-wise 逐 bit 与 A5 GEMM 链容差断言分开，避免数学上不成立的 bitwise 断言。
   - **负例**：padding 行非零 `dy` 且未 mask 时 A/B 梯度变化（证明测试有 gating）；错 rank（如 8）、错 alpha、A/B dtype 非 BF16、base/delta 维度不匹配（包括把 2048 输出直接接 `[T,6144]` residual 的非法接入）：报错；adapter 未参与（A/B 全零）时 base-only 输出与梯度行为符合预期。

#### 4.3.6 操作级 gtest / harness 验证

除自定义测试外，复用仓库入口（不自造阈值，容差自动来自 `ws1.json`）：

```bash
# H20 / SM90，BF16 candidate vs FP32 gold
python tools/validation/operators/check_operator.py \
  --op rms_norm --candidate cuda --device cuda --dtype bf16 \
  --batch 2 --seq 16 --normalized-dim 6144 --eps 1e-5 \
  --check-grad --grad-mode random --seed 123

python tools/validation/operators/check_operator.py \
  --op embedding --candidate cuda-sm90 --device cuda --dtype bf16 \
  --batch 2 --seq 16 --vocab 154880 --normalized-dim 6144 \
  --check-grad --grad-mode random --seed 123
```

说明：`rms_norm` 的 `--candidate cuda` 在当前 `OP_SPECS` 中映射到 `RMSNormCudaOp`（`cuda-sm90` 也映射同一实现）；`embedding` 的 SM90 candidate 为 `--candidate cuda-sm90`（`SM90EmbeddingOp`）；gold 分别为 `NativeRMSNormOp.forward_fp32` / `NativeEmbeddingOp.forward_fp32`。embedding gold 的 FP32 权重为 3.545 GiB、candidate BF16 表 1.772 GiB，H20 96GB 足够；运行后记录 `max_abs/mean_abs/max_rel/tol/passed` 与显存峰值。可加 `--candidate triton` 作为补充对照（`triton_cuda_bf16`），但不作为 CUDA-first 主证据替代。

### 4.4 精度判定与证据口径

- `forward_accuracy`：candidate（BF16）vs FP32 reference；按 `op_class` 取 `ws1.json` 容差（`rms_norm=reduction`，`embedding`/`residual_add`/链式元素=elementwise）；报告 `max_abs`, `mean_abs`, `max_rel`, `atol`, `rtol`, `passed`，不使用私有阈值；`embedding` 期望 bitwise 等于 FP32 golden cast 后值（gather 无算术），若因 dtype 路径出现差异按 elementwise 容差判定并单独记录。
- `gradient_accuracy`：对 `dx`/`dweight` 以及 adapter `dA/dB`/`dx`，与 FP32/FP64 golden 独立比较；复合 LoRA 链中经过 GEMM 的 `embedding` 梯度与 LoRA 梯度按 `reduction` 容差，独立 embedding 测试（直接 gather/reduce，无 GEMM）按 `elementwise`；报告同上；梯度判定与 forward 判定独立，不因 forward 通过而省略梯度。
- `forward_invariance` / `gradient_invariance`：`transformed_config` vs `canonical_config`（packed / padded-left / padded-right / permuted / chunked vs canonical），**bitwise** `atol=0, rtol=0`；报告 `N>0, mismatches=0/N`；不允许用 tolerance 代替。
- 确定性：同一输入重复执行同一 kernel 多次逐 bit 相同（重复次数测试记录）；不把“同一运行内一次通过”当作确定性。
- 负例/敏感度：每个关键 gate 至少一个应有失败的反例（错 eps、错 cast 顺序、忽略 mask、错 logical key/单次重复 key、错 dtype/shape、错 LoRA rank/alpha），并断言失败发生在预期边界；不能只报告 pass 数。
- 报告证据字段参照 RFC §4：model revision/fixture、effective precision、软件/仓库 commit、硬件/driver/CUDA/PyTorch/Triton、命令、token 计数、mismatch 计数、max abs/rel、first failing op、未运行项。row 12 不产生完整 logprob 链，因此不报告 chain 的 `max_abs_dlogp`；只报告本行 op/shell 结果。

### 4.5 与相邻 row 的接口/边界

| Row | 关系 | row 12 的输入/输出与不做的部分 |
| --- | --- | --- |
| 03 `architecture_fingerprint`（PR #1407） | 依赖 | 读取 slot/layer/visit/dense 记录来构造多 visit/共享权重的测试用例与 target 列表；不复制 slot map；容错：本 PR 不依赖 #1407 合并即可独立跑（测试内最小 slot/visit 标注），合并后加一条使用 `build_slot_records` 的接线测试 |
| 04 `capacity_and_fixture` | 依赖（相邻 worktree 已有方案文档 `docs/architecture/glm54-capacity-fixture-design.md`，只读参考；实现未落地） | row 04 方案提案 `rl_engine/models/glm_loop/fixture.py`（`fixture_config` / `write_fixture` / `load_fixture` / `validate_fixture` / `roundtrip_fixture`）与 `tiny_reference.py`（同 15/19 topology、tiny 尺寸如 `H=64`、`n_routed_experts=4`）；15-layer fixture 保持 `H=6144 / vocab=154880`，tensor shapes 与本文一致（`q_a_proj [2048,6144]`、`q_b_proj [16384,2048]`、`kv_a_proj_with_mqa [576,6144]`、`kv_b_proj [28672,512]`、`o_proj [6144,16384]`、dense/shared MLP 等）。本方案不复制 fixture 文件/常量；row 04 实现合入前用测试内小尺寸合成输入，合入后接入其 fixture/tiny_reference 做 topology 接线；真实维度资格仍固定在 `H=6144 / vocab=154880`，不依赖 tiny reference。row 04 方案未定义 padded layout/logical key schema，本文的 packed/padded 测试由 row 12 自行按 §4.3.1 构造（`pad_token_id` 取官方 config 154820 或 row 04 确认值） |
| 13 `projection_gemm` | 相邻（同 owner） | row 13 拥有投影 GEMM 与投影输出 BF16 cast 的精度/分块资格；row 12 固定 residual 前必须为 BF16 的边界并用 stub/现有线性层测 shell；不实现 GEMM；接入 row 13 输出作为后续集成 |
| 22 `loop_damp_gate`（PR #1404） | 相邻 | row 22 拥有 weightless RMSNorm（`eps=finfo(dtype).eps`）、sigmoid gate 与 `cycle_input + beta*(hidden-cycle_input)` 的 dtype/rounding；row 12 **不修改**、不混用其 eps；`glm54_layer_shell` 不包含 damp gate；如两 PR 合并，可加可选集成测试验证 damp gate 边界的梯度传递，但不替代 row 22/27 |
| 23 `dense_and_shared_mlp`（PR #1405） | 相邻 | row 23 拥有 dense/shared MLP 的 SwiGLU/GEMM；row 12 用注入 `mlp_fn`（返回 BF16）与 LoRA 目标形状；不实现 MLP |
| 26 `moe_expert_combine`（PR #1403） | 相邻 | MoE combine 输出进入 `residual_mlp` 前应为 BF16；row 12 只保证 residual/cast 边界，不验证 expert combine |
| 27 `shared_lora_gradients` | 相邻 | row 27 拥有两次 visit 贡献求和到同一 adapter 梯度、recompute/microbatch 累加，以及**最终 GLM LoRA 梯度合约**（row 12 采用 Option A 保持 `dh` FP32，仅结清本行；Native Miles 经 BF16 autograd 舍入 `dh` 的差异待 row 27 定稿）；row 12 用 test-only helper 只测“梯度进入 adapter 路径”、单次卡/单次 visit 的 A/B 梯度与共享 norm 权重多 use 归并；`dA/dB` 的 layout 不变性归 row 27（若 row 27 引入 canonical 行折叠，再升级断言） |
| 28 `vocab_selected_logp`（PR #1406） | 相邻 | row 28 拥有 final RMSNorm（H=6144, eps=1e-5，BF16 weight）→ LM head（padded vocab 155,648）→ selected logp；row 12 不重复其 LM head/logp 资格，只验证 final norm 共享的 eps/cast 语义与 embedding 表 154,880 边界；常量去重待 row 04/28 合并后统一 |
| 32/33 `reduced/full_strict_chain` | 下游 | 全链 logprob parity、106 slot 执行、recompute/sync 属于后续；row 12 的算子/blocks 是其前置 |
| 50 `rocm_baseline_and_strict` | 下游（ROCm next） | ROCm 的 H=6144 RMSNorm/embedding 资格与 baseline 在 row 50 或其独立 PR；本行不声称 ROCm |

### 4.6 PR 计划（实现阶段）

- **认领**：按 issue #1388 约定，实现前在 issue 以 work-item ID（12 `embedding_norm_residual`）、目标硬件（1× H20 96GB / SM90）与 proposed PR scope 评论认领；本轮设计阶段不评论 GitHub，等主人确认方案后执行。
- **分支/底座**：新分支从 `main` @ `8d2aaa3d`（或合并时最新 `main`）切出；**one row one PR**，base `main`。依赖 row 03（#1407）与 row 04：在二者未合并前可按主人既有做法先开 draft/本地候选，PR 描述中链接依赖与范围；不把 row 04/13 的改动夹带进本 PR。（实际 PR #1438 已按依赖 PR 约定 retarget 到 `test-glm-54`。）
- **标题**：沿用 #1388 已合并/在审 PR 风格，例如
  `[WS1][CUDA][GLM-5.4] embedding_norm_residual: qualify embedding, RMSNorm eps 1e-5, residual/cast points and adapter gradients (RFC #1388 row 12)`。
- **PR body 顶部**：按仓库/issue 约定写明 `Refs RL-Align/RL-Kernel#1388 (row 12 embedding_norm_residual)`；参照 GLM PR #1407/#1416 的 `Labels: GLM-5.4, new-model`（是否加 `platform: cuda` 以 issue/维护者约定为准，因为 issue 标签含 `platform: cuda`/`platform: rocm`；本行 CUDA-first，ROCm 未验证，建议在 body 标明 "CUDA/SM90 only; ROCm next" 并在 Labels 行与 owner 确认后填写，不擅自在 GitHub 添加标签）。
- **PR 内容**：新增模块与测试（§4.2）；如 row 03 `__init__.py` 不在 main，补同内容 `__init__.py`；不修改实现基线算子；附 H20 证据报告（设备/driver/PyTorch/CUDA/Triton、构建 flags、命令、test 计数、max abs/rel、bitwise 0/N、跳过/未运行项：ROCm、完整 106-slot 链、跨引擎 parity）。
- **本地测试命令（实现后填写结果）**：
  ```bash
  # CPU（无 GPU 也可收集/运行）
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
    tests/models/glm_loop/test_embedding_norm_residual.py -ra
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
    tests/ops/norm/test_rms_norm.py tests/ops/embedding -ra

  # H20 / SM90：先以 KERNEL_ALIGN_FORCE_SM90=1 重建扩展
  RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_FORCE_SM90=1 \
    python -m pip install --no-build-isolation -e .
  python -c "import rl_engine._C as _C; assert hasattr(_C,'rmsnorm_forward'); assert hasattr(_C,'rmsnorm_backward_dx'); assert hasattr(_C,'embedding_sm90_forward'); assert hasattr(_C,'embedding_sm90_forward_fp32')"

  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
    tests/models/glm_loop/test_embedding_norm_residual.py -ra
  # operator CLI 命令见 §4.3.6；记录命令、结果、显存峰值
  ```
  核心 embedding/RMSNorm/residual 与 LoRA 梯度路径只依赖 PyTorch（+ `_C` extension 的 norm/embedding 核），**不依赖 DeepGEMM**；`deepseek_v4.lora`/DeepGEMM 与 Triton 作为可选 cross-check，缺依赖时可 skip 并在证据中单列，不能伪造 GPU 结果。若核心项因环境缺失无法运行，记录为 blocked，不算 0 skipped 通过。
- **评审/合并**：PR 前按仓库 `black`/`isort`/`flake8`/`ruff` 与 `python ci/run.py layout`（如改 docs/构建相关）检查；实现代码审阅与设计审阅分开进行；不把本设计文档/审阅记录混入未确认的代码提交（由主人决定是否随 PR 提交设计文档）。

---

## 5. H20 验证计划（CUDA first）

### 5.1 环境与构建记录（实现阶段填写真实值）

| 项 | 记录内容 |
| --- | --- |
| GPU | `nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv`（目标 1× NVIDIA H20 96GB，SM90/9.0） |
| Driver / CUDA Toolkit | `nvidia-smi`、`nvcc --version`、`python -c "import torch; print(torch.version.cuda)"` |
| PyTorch / Triton / Python | `torch.__version__`、`triton.__version__`、`python --version` |
| 代码 | git commit（base + 实现 commit）、dirty 状态（应为 clean） |
| 构建 flags | `KERNEL_ALIGN_FORCE_SM90=1`、`RL_KERNEL_REQUIRE_EXT=1`、`TORCH_CUDA_ARCH_LIST`；确认 `_C.rmsnorm_forward`、`_C.rmsnorm_backward_dx`、`_C.embedding_sm90_forward` 存在 |
| 扩展检查 | `python -c "from rl_engine.backends.extension import _C, _EXT_AVAILABLE; ..."`；`torch.cuda.get_device_capability()` 为 `(9, 0)` |
| 容器/镜像 | 若在容器内运行，记录 image digest 与 SHAs（无则写 native） |
| 本机（设计阶段） | 无 GPU、无 `nvidia-smi`、`torch 2.15.0+cpu`、未构建 `_C`；GPU 结果本轮**未运行** |

前置检查（失败即停，不静默跳过）：

1. 确认 `torch.cuda.is_available()`、设备 compute capability `(9,0)`、`_EXT_AVAILABLE` 且 `_C` 有上述三个符号；缺任一则 H20 验收不成立（记录为 blocked，不伪造 pass）。
2. `SM90EmbeddingOp` 的 `_can_use_sm90` 会验证 Hopper/weight 条件；测试前构造一次最小调用确认不抛错。
3. 运行前设置 `torch.backends.cuda.matmul.allow_tf32 = False`（WS1 TF32 disabled；测试 helper/`disable_tf32`）；检查 `torch.backends.cudnn.allow_tf32` 如相关；记录实际设置。

### 5.2 执行矩阵与命令

1. **CPU 逻辑快速门**（本机/任意 CPU）：运行 §4.6 的 CPU pytest；确认 collection 无 CUDA 依赖错误；CPU reduced 尺寸覆盖公式/边界/合同/反例；GLM 宽度 `H=6144` 的小行 CPU RMSNorm/residual/staged reference 也可跑。
2. **H20 扩展 smoke**：`python -c` 检查 `_C` 符号与 `torch.cuda.get_device_capability()==(9,0)`；运行 `ctx`/dtype 小用例确认 `RMSNormCuda`、`SM90EmbeddingOp` 正向/反向不触发 fallback。
3. **H20 新测试**：运行 `tests/models/glm_loop/test_embedding_norm_residual.py` 全量（包含 GPU 标记的 `H=6144`, `vocab=154880`、packed/padded、canonical dweight、adapter path、负例）；要求核心/GPU 项 **0 failed、0 skipped**；仅当可选对照（如 Triton 或 DeepGEMM 依赖缺失）被 skip 时，必须在证据中单列并标记非核心、说明原因，不影响主验收；关键 CPU/GPU 项不得 skip。
4. **H20 operator CLI**：执行 §4.3.6 两条 `check_operator.py` 命令（`rms_norm --candidate cuda`、`embedding --candidate cuda-sm90`）；可加 `--dtype fp32` 参考路径对照（FP32 candidate vs FP32 gold 的严格容差）；保存 stdout/JSON 摘要与显存峰值（`torch.cuda.max_memory_allocated/reserved`）。
5. **确定性与重复**：对同输入重复 3 次比较 raw bits；跨 `batch`/`seq` 切片、packed/padded/permuted/chunked 布局逐 bit 对比；记录 mismatch 计数（期望 0/N）。
6. **敏感度/负例**：运行错 eps、错 cast、忽略 mask、非法 id、重复/错位 keys、错 rank/alpha 等负例，确认失败如预期（不能只报告正例通过）。
7. **回归**：运行 `tests/ops/norm/test_rms_norm.py`、`tests/ops/embedding/`、`tests/ops/norm/test_rmsnorm_residual.py`（若未改 shared code，仍确认无意外破坏）、`tests/validation/operators/test_gradient_invariance.py`；记录 pass/fail。
8. **性能/显存**：row 12 不要求性能指标；记录测试运行的峰值显存与大致耗时供后续容量估算（不作为验收阈值）；不要在测试里引入未校准的 latency 断言。

### 5.3 证据模板（PR body / `reports/experiments/glm54-embedding-norm-residual/h20-<date>.md`）

```text
GPU / driver / CUDA / PyTorch / Triton / Python / commit:
Topology: 1× NVIDIA H20 96GB / SM90 (single GPU; no interconnect)
Fixture / model identity: synthetic seeded tensors (spec/seed=...) or row 04 fixture id; model revision/fixture
Effective precision / policy: BF16 execution, FP32 accumulate, FP32 reference, TF32 off; policy version ws1-c1-v2
Replay settings: N/A (single-op qualification, no routing replay)
Build flags / extension symbols:
Commands:
  - CPU pytest: ...
  - H20 pytest: <passed / failed / skipped / deselected>
  - check_operator rms_norm: candidate=cuda, shape=2x16x6144, eps=1e-5, dtype=bf16, max_abs=..., mean_abs=..., tol=...
  - check_operator embedding: candidate=cuda-sm90, vocab=154880, hidden=6144, max_abs=..., mean_abs=..., tol=...
Layout invariance: N active tokens per config; mismatches: 0/N for forward and gradient
Negative controls: <list/result>
Peak memory: <bytes/ GiB> (per real-vocab test; max_memory_allocated/reserved)
First failing op (if any): <op/stage or none>
Not run / pending: ROCm (row 50 / next), full 106-slot chain (rows 32/33), cross-engine parity (rows 32/43)
```

验收口径：WS1 精度阈值按 §3.4；invariance 必须 bitwise `0/N`；关键正反例均运行；不把未运行项写成通过；H20 与 CPU 数值分别记录。

---

## 6. 风险、未知点与需主人拍板事项

| # | 风险 / 未知点 | 影响 | 当前处理/建议 | 需确认 |
| --- | --- | --- | --- | --- |
| R1 | **row 04 fixture 实现与接口尚未落地**（相邻 worktree 已有设计文档，提案 `fixture_config` / `load_fixture` / `tiny_reference`，实现未开始）：padded layout/logical key schema 未定义；tiny reference 为 `H=64` 缩小尺寸 | 影响 GLM fixture 接线测试与常量单一来源；可能重复定义 | 本方案不复制 row 04 文件；先用测试内小尺寸合成输入 + 固定 GLM 常量；row 04 实现合入后接入其 fixture/spec（15-layer 保持 H=6144/vocab=154880）与 tiny reference 做 topology 接线，并避免保留第二份常量；真实维度资格不依赖 tiny fixture；packed/padded/logical key 由 row 12 测试构造器定义 | 与 row 04 设计对齐：padded layout/logical key schema 是否由 row 04 提供或由 row 12 自持；`pad_token_id` 是否采用官方 config 的 154820；常量单一来源放 row 04 还是各模块去重 |
| R2 | **Residual / projection / LoRA 的 cast 语义需用上游参考确认**：GLM-5.4（Miles/Megatron TE 与 SGLang）在 BF16 下 residual 是 BF16 add 还是 FP32 残差流；投影输出是否先 BF16；`RMSNorm` weight 是 BF16 还是 FP32 | 错误假设会让所有逐 bit 断言/跨引擎 parity 偏差 | 方案按 WS1/Qwen3 约定冻结 `BF16(FP32(a)+FP32(b))` 与 `(x*r)*w` 单次舍入、`eps=1e-5`；实现前在 H20 / 上游参考核对，并以 crafted 用例验证 `torch.add`；证据中记录确认的语义 | 主人/维护者确认 GLM-5.4 的 residual/cast/norm weight dtype 口径；是否以 SGLang 9f36269954fe / Miles 96842d30a508 为参考（RFC §3.1） |
| R3 | **Embedding 梯度累加精度不一致**：`SM90EmbeddingOp` 直接反向按 BF16 逐次累加（重复 id、BF16 dy）；canonical_embedding/Triton 按 FP32 累加后 cast；layout 置换下直接路径还可能因累加顺序改变 | 影响 gradient accuracy、gradient invariance 与训练/rollout 一致性；若 GLM 训练需要 embedding dweight，直接 SM90 路径可能不满足 WS1 bitwise invariance | 测试显式覆盖两种路径并量化差异；**建议**：需要 layout 不变性的梯度路径使用 `canonical_embedding`（FP32 行折叠、logical keys）；直接 SM90 仅在固定 layout 下做 accuracy 资格；是否修复共享 `_deterministic_embedding_grad_weight` 的 BF16 累加（或让 SM90 backward 传 FP32 grad_rows）作为单独最小变更，需主人确认，不在本行悄悄改共享语义 | 确认训练路径是否要求 embedding/lm_head 可训练（WS1 C10 要求 vs GLM LoRA 冻结）；若需要，是否接受 canonical 路径或允许修 SM90 backward 累加 |
| R4 | **“adapter path” 的解释与边界**：是 WS1 C4 gradient adapters，还是 GLM rank-16 LoRA adapters？LoRA 两 visit 共享 adapter 梯度求和归 row 27，`dA/dB` 与 GEMM 链的 `dx`/`d_hidden` 不保证 layout-invariant | 若范围理解错会漏测或与 row 27 重叠/冲突 | 本方案两条都测；row 12 负责 embedding/rms_norm/residual/cast 与梯度进入 adapter、单次 adapter 梯度 accuracy、共享 norm 权重多 use 归并（测试专用 `requires_grad=True`）；row 27 负责两 visit 求和与 recompute/microbatch；核心 LoRA 用测试内 test-only pure-PyTorch helper（非生产代码，无 DeepGEMM；反向 `dh` 保持 FP32，Option A），`lora_apply` 仅可选 cross-check；layout 逐 bit 仅用于 row 12 自有 row-wise 路径与 canonical 参数梯度，不承诺 LoRA/GEMM 链跨 layout 逐 bit | **已确认（2026-12-26，维护者 fusheng-ji，PR #1438）**：row 12 采用 Option A，保持 `dh` FP32（对齐 `dsv4-lora-v1`）；测试内 LoRA 为 test-only helper 而非生产代码；参考保持普通 FP32/FP64 归约、不镜像 chunk-32；LoRA `dx/dA/dB` 与复合链路 embedding 梯度用 `reduction`，独立 embedding 保持 `elementwise`；row 27 拥有最终 GLM LoRA 梯度合约；Native Miles 经 BF16 autograd 舍入 `dh` 为记录差异；LoRA 测试目标为 dense/shared MLP 的 gate/up/down 链与 `q_a_proj`+`o_proj` attention 链 |
| R5 | **Padding 非有限值与 mask 语义**：`RMSNormCuda(mask=)` 的 `rows * mask` 保留 IEEE（`NaN*0=NaN`）；canonical keys=-1 直接排除；embedding 直接路径无 mask、依赖上游 dy=0 | 若 padding 行出现 NaN/Inf，直接路径可能污染 dweight；用户可能误以为 mask 会清除 NaN | GLM 首选 canonical 路径（keys=-1）用于 padded 梯度；直接 op 测试限定有限 padding 行，另加显式测试断言现有 IEEE 行为并写入文档；全 padding 在 canonical session 抛错 | 是否要求 GLM padded 路径对非有限 padding 做硬保证（若是，需 wrapper 预处理/校验，可能增加成本）；确认可接受 canonical keys=-1 路径 |
| R6 | **T=0 / 空 batch 行为**：现有 CUDA `rmsnorm_forward` 未保护 `T=0`（grid=0 未定义）；embedding 显式支持 T=0；canonical session 全 inactive 抛 `no active logical rows` | 空输入或全 padding 时可能触发 CUDA 错误或行为不一致 | `glm54_embedding` 保持 T=0 空输出；`glm54_rms_norm`/shell 对 `T==0` 显式 fail-closed（清晰错误），或经主人确认后返回空输出（需先验证 CUDA 行为）；测试固定选择；canonical 全 padding 拒绝 | 希望 `T==0` 返回空还是报错？是否允许在 `RMSNormCuda`/C++ binding 增加 T=0 guard（共享变更）？ |
| R7 | **ROCm next 现状**：`backends/rocm/norm/rmsnorm.py` 仅 gfx942/PyTorch 2.12/2 的幂宽 ≤8192；`H=6144` 不走快捷路径（退到 `F.rms_norm`）；ROCm embedding 回退 PyTorch native；WS1 profile 当前无 ROCm 项 | 不能在本行声称 ROCm 资格；若误解会漏掉 ROCm 后续工作 | 本行 CUDA-first，PR 明确 "ROCm not validated"；把 ROCm 的 H=6144 RMSNorm/embedding 资格、gfx942/gfx950 测试与 baseline 记入 row 50 / 后续独立 PR，并保留本行测试的 platform 可扩展性（canonical 已有 Triton/ROCM 接口） | 确认 ROCm 是否由 row 50 统一承接，还是需要在 row 12 后开 follow-up PR；目标 AMD GPU 型号/ROCm 版本 |
| R8 | **H20 构建/依赖可用性**：SM90 embedding/lm_head 源仅在 `KERNEL_ALIGN_FORCE_SM90=1` 时编译；H20 需 CUDA toolkit/扩展重建；DeepGEMM 可能未安装；本机无 GPU | 无法在本轮产出 H20 证据；若构建失败/缺符号需记录 blocked | 实现阶段先跑构建与 `_C` 符号检查；核心 embedding/RMSNorm/residual/LoRA 梯度测试只依赖 `_C` 与 PyTorch（LoRA 用测试内 test-only pure-PyTorch helper），DeepGEMM/Triton 仅可选 cross-check（缺则 skip 单列）；绝不把未运行写成通过 | 确认 H20 环境可用时间/镜像；是否已装 DeepGEMM（仅影响 optional cross-check）；若 H20 暂不可用，是否接受先交付 CPU/代码 PR 并挂起 H20 证据 |
| R9 | **共享常量/文件重叠**：row 28 PR #1406 已定义 `GLM54_HIDDEN_SIZE/VOCAB_SIZE/EPS`；row 22/23/28 等都要加 `glm_loop/__init__.py` 与模型模块 | 合并冲突或第二份常量漂移 | row 12 常量放自己模块并注明来源；不改 row 28/22/23 文件；合并后由 row 04/公共模块去重；`__init__.py` 同内容 3 行冲突可忽略；PR 里注明依赖与重叠 | 确认去重归属（row 04？还是各模块继续局部常量）；是否需要本行等 row 04 落地后再写常量 |
| R10 | **跨引擎 strict parity 不在本行**：row 12 只验证 RL-Kernel CUDA 路径 vs FP32/FP64 reference，不保证与 SGLang/Megatron 的 kernel 归约顺序逐 bit 一致；跨引擎逐 bit parity 依赖后续严格链与可能的 kernel 适配 | 若误读 row 12 为跨引擎 parity 证据，会高估资格 | 证据/文档明确限定 SM90 内本仓库路径；跨引擎 parity 归 row 32/33/43；本行用 WS1 容差 vs reference + 内部 bitwise invariance，不报告 cross-engine bitwise | 主人确认 row 12 的“qualify”验收是否仅限 RL-Kernel 内部 WS1 口径（按 issue 文本理解应为是） |
| R11 | **权重/维度来源一致性**：Miles spec 的 `num_attention_heads=64`、`q_lora_rank=2048`、`v_head_dim=256`、`qk_nope_head_dim=192`、`qk_rope_head_dim=64` 等维度在 row 13 验证；本行只固定 H/vocab/eps/LoRA rank-alpha 与测试链的 shape；若 row 04 fixture/config 与 RFC 有差异，需以官方 config 为准 | 测试中选错 projection 输出维度导致 LoRA target 尺寸错误 | 本行 adapter 测试用已确认的 shape：`q_a_proj` 6144→2048，`o_proj` 16384→6144（`64×256`），dense `gate/up` 6144→12288、`down` 12288→6144，shared `gate/up` 6144→2048、`down` 2048→6144；其余目标维度从 row 04/config 读取，不在本行硬编码 | 确认 LoRA 目标的具体模块 shape 来源（row 04/config）；是否需要本行覆盖全部 4 个 attention targets（建议交由 row 13/27 全量覆盖，本行覆盖 `q_a_proj`/`o_proj` 与 dense/shared MLP gate/up/down） |

---

## 7. 参考

- Issue #1388（[RFC][GLM-5.4][CUDA/ROCm] WS1/WS2 kernel roadmap, Miles baseline, ablations and integration）：§2 模型架构、§3 Reuse audit、§4 严格数值证据契约、§5 work item table row 12、§6 delivery gates。
- GLM-5.4 上游：Miles `96842d30a508c2afd5846a1f8bc94f969e3c0eac` 的 `scripts/models/glm5.4-754B.py`、`glm5.4-754B_15layer.py`、`miles_plugins/models/glm_loop/{reference.py,loop_region.py,layers.py,glm_loop.py}`、`miles_plugins/models/glm5/glm5.py`、`scripts/run_glm_loop_754b_lora.py`、`docs/models/glm/glm5-4.md`（经 GitHub API 读取；官方 `zai-org/GLM-5.4-BF16` 的 `config.json` 于 2026-12-24 经 `hf-mirror.com` 读取，字段见 §2.3）。
- 仓库基线（main @ `8d2aaa3d`）：
  - `rl_engine/backends/cuda/norm/rmsnorm.py`、`csrc/cuda/norm/rmsnorm.cu`、`rl_engine/backends/shared/triton/norm/rmsnorm.py`、`rl_engine/backends/rocm/norm/rmsnorm.py`、`rl_engine/ops/norm/canonical_rmsnorm.py`、`rl_engine/reference/norm/rms_norm.py`、`rl_engine/ops/norm/rmsnorm_residual.py`、`rl_engine/contracts/operators/rmsnorm_residual.py`。
  - `rl_engine/backends/cuda/embedding/embedding.py`、`csrc/cuda/embedding/embedding_lm_head_sm90.cu`、`rl_engine/backends/shared/triton/embedding/embedding.py`、`rl_engine/reference/embedding/embedding.py`、`rl_engine/ops/embedding/canonical_embedding.py`、`rl_engine/ops/autograd/embedding.py`。
  - `rl_engine/ops/autograd/canonical_backward.py`、`rl_engine/ops/autograd/vjp_fp32.py`、`rl_engine/models/qwen3/reference.py`、`rl_engine/models/deepseek_v4/lora.py`。
  - `rl_engine/contracts/profiles/precision/ws1.json`、`rl_engine/validation/operators/{gradient_adapters.py,elementwise_inventory.py,operator_specs.py,operator_inputs.py}`、`rl_engine/config/workload.py`。
  - 测试：`tests/ops/norm/test_rms_norm.py`、`tests/ops/norm/test_rmsnorm_residual.py`、`tests/ops/embedding/{test_embedding.py,test_triton_embedding.py,test_canonical_embedding.py}`、`tests/validation/operators/test_gradient_invariance.py`、`tests/backends/rocm/test_rocm_eager_rmsnorm.py`。
  - 文档：`docs/operators/embedding.md`、`docs/operators/dsv4-rmsnorm-residual.md`、`docs/contributing/{contributor-guide.md,testing.md,gtest-usage.md}`、`docs/getting_started/installation.md`。
- 相关 PR（open，仅作参考，不修改）：#1407（row 03）、#1404（row 22）、#1405（row 23）、#1406（row 28）、#1403（row 26）、#1416/#1417（row 24/25）。
- 审阅记录：[`reports/experiments/glm54-embedding-norm-residual/reviews/summary.md`](../../reports/experiments/glm54-embedding-norm-residual/reviews/summary.md)（每轮 `round-0N.md`）。
