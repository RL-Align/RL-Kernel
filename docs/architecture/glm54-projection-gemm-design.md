# GLM-5.4 `projection_gemm` 方案设计（RFC #1388 work item 13）

| 项目 | 内容 |
| --- | --- |
| Work item | RFC #1388 row 13 `projection_gemm`（WS1 P1，Reuse / qualify，deps: 04） |
| 平台 / 硬件 | CUDA first（目标 1× NVIDIA H20 96GB，SM90），ROCm next |
| Owner | CUDA @Xingkai98（issue 已标注 In progress） |
| Base | `origin/main` @ `8d2aaa3d`（2026-12-24） |
| 本轮范围 | **仅方案设计 + 零上下文审阅闭环**；不修改实现代码、不 commit、不 push、不开 PR、不评论 GitHub |
| 关联 work items | 04 `capacity_and_fixture`（前置依赖）；12 embedding/norm/residual、14 MLA/RoPE、23 dense/shared MLP、27 shared LoRA gradients、28 vocab selected logp（下游/边界） |

> 本文档中的 GLM-5.4 维度来自 RFC #1388 §2 与上游 Miles 快照
> `96842d30a508c2afd5846a1f8bc94f969e3c0eac` 的
> `scripts/models/glm5.4-754B.py`（`glm5.4-754B_15layer.py` 只是切片配置）；
> 投影模块语义对照同快照的 `miles_plugins/models/glm5/glm5.py` 与
> `docs/models/glm/glm5-4.md`。依赖 04 的 fixture / architecture fingerprint 落地后，
> 实现必须与该 fixture 对账（见 §3.3、§5 R5）。

---

## 1. 背景（Background）

### 1.1 GLM-5.4 在 RFC 中的位置

GLM-5.4 是 754B 参数模型：文本解码器有 78 个物理层、106 个执行 slot（26 prelude
+ 28 层 core 执行两次 + 24 coda），hidden 6,144、64 个 attention head、vocab
154,880，MLA 使用低秩投影（Q rank 2,048、KV rank 512），QK 维度为 192+64、V
维度 256；FFN 前 3 层 dense，其余 75 层为 256 专家 top-8 MoE 加 1 个 shared
expert；LoRA 配方为 rank 16、alpha 32，attention 的适配目标为 `q_a_proj`、
`q_b_proj`、`kv_a_proj_with_mqa`、`o_proj`，`kv_b_proj`、indexer、router 与 loop
gate 保持冻结（RFC #1388 §2、Miles `glm5-4.md` §4）。RFC 的 WS1 目标是在固定
layout、BF16 执行下端到端复现 SGLang 的 response-token logprob，并要求确定性算子
逐 bit 可复现；WS2 才覆盖 batch / packing / parallel layout 变化。

### 1.2 为什么 row 13 重要

- Transformer 中绝大多数计算是矩阵乘；GLM-5.4 的 MLA 低秩结构把 attention 投影
  拆成 Q-A/Q-B、KV-A/KV-B 四个 GEMM，另有 output projection 与 LM projection。
  一个 token 每层都要经过这些投影（core 层还会经过两次），LM head 再以
  `vocab=154,880` 做一次大投影。
- 现有 `det_gemm`（WS1 #146）虽然声明 batch/chunk/padding 逐 bit 不变，但已有
  验证主要围绕 Qwen3-8B 的 `hidden=4096` / `vocab=151,936` / 投影维度
  `4096×12288` 等；GLM 的 hidden 6,144、MLA 低秩宽度 2,048/512/576/28,672、
  output K=16,384 与 vocab 154,880 都没有被资格化。
- row 13 是 WS1 下游 14（MLA/RoPE）、23（dense/shared MLP）、27（共享 adapter
  梯度）、28（vocab selected logp）的投影基础；如果投影 GEMM 在 GLM 维度上的
  行不变性、tiling / split 行为或输入梯度有缺陷，后续算子与整链结论都不可信。
- row 13 的性质是 **Reuse / qualify**：优先复用 `det_gemm`、`lm_head` 与既有的
  batch-invariance / 精度比较代码，用 GLM 维度补测试与 H20 证据；预期不改 kernel。
  只有资格化暴露出真实缺陷时才做最小修复，并单独记录。

---

## 2. 具体任务与验收点（Task & Acceptance）

### 2.1 Issue row 13 原文与解释

> **13 `projection_gemm`** — Qualify Q-A/B, KV-A/B, output and LM projections at
> GLM dimensions. Vary batch rows, tiling and split policy. Compare intermediate
> outputs and input gradients.
> Track: WS1 P1 / CUDA first, ROCm next · Reuse / qualify · Depends on 04.

本方案把“中间输出”定义为六个投影算子各自的输出张量（`q_a`、`q_b`、`kv_a`、
`kv_b`、`o_proj`、LM logits），不包含其后的 RMSNorm / RoPE / attention /
vocab-parallel logprob；“输入梯度”指每个投影对其输入 `x` 的梯度 `dX`。
`dW`（基座权重梯度）不是本 row 的必过项：GLM 配方冻结基座权重，adapter 的
`dA/dB` 由 row 27 负责；本 row 的精度 gold 与门禁只对输出和 `dX` 判定，`dW`
仅在单元测试中作为 `det_gemm` 既有回归保留（§4.5）。

### 2.2 GLM-5.4 投影维度表（Pinned）

记 `H = 6144`，`A = 64`（heads），`Rq = 2048`，`Rkv = 512`，
`Dn = 192`（QK nope），`Dr = 64`（QK rope），`Dv = 256`（V head dim），
`V = 154,880`（真实 vocab；下文 `V` 仅指 vocab，V head dim 记 `Dv`），
`Vpad = 155,648`（padded vocab，来源见 §5 R5）。
所有权重采用 HF / Megatron native `[N, K]` 布局，无 bias
（Miles `--disable-bias-linear`；HF `attention_bias=False`）。

| # | Projection | Megatron / HF 名称 | 权重 `[N, K]` | 输入 `[M, K]` | 输出 `[M, N]` | `dX` `[M, K]` | 配方状态 | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | Q-A | `linear_q_down_proj` / `q_a_proj` | `[2048, 6144]` | `[M, 6144]` | `[M, 2048]` | `[M, 6144]` | LoRA target | 输出进入 `q_a_layernorm`；本 row 只比较投影输出 |
| P2 | Q-B | `linear_q_up_proj` / `q_b_proj` | `[16384, 2048]` | `[M, 2048]` | `[M, 16384]` | `[M, 2048]` | LoRA target | `16384 = 64 × (192 + 64)`；Megatron 把 Q-A 的 RMSNorm 融进此层，投影边界输入为 norm 后 `[M,2048]` |
| P3 | KV-A | `linear_kv_down_proj` / `kv_a_proj_with_mqa` | `[576, 6144]` | `[M, 6144]` | `[M, 576]` | `[M, 6144]` | LoRA target | `576 = 512 + 64`（kv latent + k_pe）；输出之后 split 512/64 |
| P4 | KV-B | `linear_kv_up_proj` / `kv_b_proj` | `[28672, 512]` | `[M, 512]` | `[M, 28672]` | `[M, 512]` | **frozen**（无 LoRA） | `28672 = 64 × (192 + 256)`；输入为 `kv_a_layernorm` 后 latent `[M,512]` |
| P5 | O | `linear_proj` / `o_proj` | `[6144, 16384]` | `[M, 16384]` | `[M, 6144]` | `[M, 16384]` | LoRA target | `16384 = 64 × 256`（V 维度拼接） |
| P6 | LM | `lm_head` / `output_layer`（strict `_DeterministicTPOutputProjection`） | `[154880, 6144]` | `[M, 6144]` | `[M, 154880]` | `[M, 6144]` | **frozen**（untied） | padded 变体 `[155648, 6144]`，真实词表列 `[0,154880)`，padding 列必须被隔离 |

补充事实：

- `q_lora_rank=2048`、`kv_lora_rank=512`、`qk_head_dim=192`、
  `v_head_dim=256`、`qk_pos_emb_head_dim=64`、`heads=64`、`hidden=6144`、
  `vocab=154880` 全部来自 Miles `glm5.4-754B.py`
  （`96842d30a508c2afd5846a1f8bc94f969e3c0eac` 快照）。
- P2 的 `16384` 与 P5 的 `16384` 是不同来源：前者是 `64×(192+64)`（Q 的
  nope+rope 头维），后者是 `64×256`（V 头维）；两者数值相同但语义不同，测试中
  必须分别使用各自权重形状。
- P4 的 `K=512` 较短、`N=28672` 较宽；其输入梯度 `dX` 的 reduction 维是
  `N=28672`，与 forward 的 reduction 维 `K=512` 不同，因此两者分别走不同的
  GEMM 形状，必须都覆盖（§3.2、§4.3）。
- LM 投影不使用 embedding 权重（`--untie-embeddings-and-output-weights`），
  无 bias；padded vocab 155,648 与真实 154,880 的差值 768 行不在准确率比较
  范围内，由 row 28 的 vocab-parallel/target 逻辑屏蔽。
- GLM 的 attention LoRA 目标为 P1/P2/P3/P5，rank 16、alpha 32（scale=2）；
  P4 与 P6 冻结。LoRA 组合算术与 `dA/dB` 梯度归 row 27；row 13 只资格化
  基座投影 GEMM（以及 `lm_head` 操作），不声称 adapter 数值一致（§5 R6）。

### 2.3 验收点（A1–A9）

| ID | 验收项 | 口径 / 通过条件 |
| --- | --- | --- |
| **A1** | GLM 维度与契约 | 六个投影的 `[N,K]`、输入/输出/`dX` 形状、无 bias、BF16 输入 / FP32 累加（`det_gemm` 实际为 FP32 叶子 + BF16 tree 节点舍入，见 §2.4/R3） / BF16 输出（`TritonLMHeadOp.forward_fp32`/prepared 输出 FP32）、真实/padded vocab 均与 §2.2 一致；Python 常量表与测试/dim fixture 一致；不新增第二份冲突的 GLM 架构定义（优先对账 item 03/04）。 |
| **A2** | 前向输出精度 | 对每条实际执行路径（§2.4 路径表 / §3.2），按输出 dtype 使用对应容差键，禁止私有容差：(a) BF16 输出路径（`C-SM90-TREE`、`T-TREE`、`C-LMHEAD-BLOCK`、`C-CUBLASLT`）与各自 gold 在 `forward_accuracy/reduction/bfloat16`（`atol=5e-2, rtol=2e-2`）下通过；(b) FP32 输出路径 `T-LMHEAD-FP32`（`TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared`，输入为 BF16 hidden/weight）与 `NativeLMHeadOp.forward_fp32` 在 `forward_accuracy/reduction/float32`（`atol=1e-4, rtol=1e-4`）下通过；同时记录相对 FP32 参考的 `max_abs/mean_abs/max_rel` 诊断值。 |
| **A3** | 输入梯度精度 | 对每个投影的 `dX`（路径 `C-SM90-TREE`、`C-NAIVE-TREE`、`T-TREE`、`T-LMHEAD-BWD-FP32`；可选 T7 的 `C-CUBLASLT` 同理；候选输出均为 BF16），使用随机 BF16 上游梯度（非全 1），与该路径的算术 gold（§2.4）在 `gradient_accuracy/reduction/bfloat16` 容差（`atol=1e-1, rtol=2e-2`）下通过；同样记录 FP32 诊断值。`dW` 仅作 `det_gemm` 既有回归，不作为本 row 必过项。 |
| **A4** | Batch rows 不变性 | 输出与 `dX` 的每一行在 `M` 变化（alone vs batch、chunk、reorder、padding、restrided 视图）下 **raw-bit 相同**；用既有 `rl_engine.validation.common.batch_invariance.bits_equal`（区分 `+0/-0` 与 NaN payload，支持 float32/bf16）比较，不用 `torch.allclose`；覆盖 §4.4 的 `M_DECODE_ROWS` / `M_PREFILL_ROWS`（以及 LM FP32/block 路径的小 M 子集）。 |
| **A5** | Tiling 与 split policy | 对同一执行路径的 tiling/leaf 配置/fused 调度变化，输出与 `dX` raw-bit 相同；**tree 路径**（`C-SM90-TREE`、`C-NAIVE-TREE`、`T-TREE`）的 tree-aligned K/N split 正例（TP2；拓扑允许时 TP4/TP8）raw-bit 等于完整 GEMM（每个 partial 必须记录并断言实际 backend/path）；**非 tree 路径**（`C-LMHEAD-BLOCK`、`T-LMHEAD-FP32`、`T-LMHEAD-BWD-FP32`、`C-CUBLASLT`）的 K/reduction split 正例不适用并有明确理由，改由行/输出列/重复运行 raw-bit 不变性覆盖；非 tree-aligned/left-fold split 必须被比较器判为不等（负控制）；未知 backend/split-K 配置必须 fail-closed 拒绝，无静默 fallback。 |
| **A6** | LM projection 专项 | 同时覆盖训练侧 `det_gemm_linear` LM 投影（`C-SM90-TREE`/`C-NAIVE-TREE`/`T-TREE` forward 与 `dX`）与 `lm_head` 操作路径：`SM90LMHeadOp`（`C-LMHEAD-BLOCK` forward、`C-NAIVE-TREE` backward dX）、`TritonLMHeadOp`（`T-TREE` BF16 forward、`T-LMHEAD-FP32` forward_fp32/prepared、`T-LMHEAD-BWD-FP32` backward dX，见 §2.4/§3.2）；真实词表 154,880 与 padded 155,648 两组权重；真实列输出与 `dX` 分别按自身 reduction 维的 gold 通过精度；**forward** 真实列输出对 real vs padded 权重 raw-bit 相同且不受 padding 行取值影响；**`dX`** 在 real 与 padded 权重下分别按 K=V / K=Vpad 的 gold 判定（padded dY 的 padding 列为 0 或由 row 28 屏蔽），不声明 real/padded `dX` 逐 bit 相等（pad 行改变 reduction 长度与树分组）；padding 列不参与精度门禁；不声称 vocab-parallel logprob（row 28）。 |
| **A7** | 反例与 fail-closed | 覆盖：错误 dtype/shape/device 拒绝（含 `TritonLMHeadOp` 的 `forward`/`forward_fp32`/`forward_fp32_prepared` 要求 BF16 输入，输出 dtype 分别为 BF16/FP32）、CUDA `det_gemm` 与 `SM90LMHeadOp` 的空 `M=0` 不启动 kernel 且返回正确空形状（Triton 空形状按实测记录，不新增承诺）、非连续输入按既有契约处理、`det_gemm_linear(out=...)` 在 SM90 拒绝（仅 cublaslt 支持）、缺少编译扩展/SM90 symbol 拒绝、`SM90LMHeadOp` 非 Hopper 拒绝、未知 `RL_KERNEL_DET_GEMM_BACKEND` 拒绝、`cublaslt_nosplitk` 缺启动 env 契约拒绝、raw-bit 比较器与容差比较器的单 bit 扰动负控制。 |
| **A8** | H20 验证计划与证据 | 目标 1× H20 96GB/SM90；执行 §4.6 命令，记录完整设备/driver/CUDA/PyTorch/Triton/Python/扩展编译标志/环境变量/git SHA；输出结构化 JSON 证据；无法执行的项（如 ROCm、缺硬件/缺编译）必须明确列为 pending，不得当作通过。 |
| **A9** | PR 与文档 | base `main`，一 row 一 PR；按 issue #1388 §7 规则链接 issue、说明 work item 13 / 目标硬件 / 范围，并在 PR body 附测试命令、结果、环境与证据；文档更新设计/一页图/验证结果；贡献者 DCO sign-off；不修改 Qwen3 既有 WS1 manifest 或默认维度。 |

### 2.4 WS1 精度口径、算术 gold 与输入分布

**WS1 dtype 与容差（只从 contract 读取，不写私有阈值）：**

- 执行 dtype：BF16；参考/累加：FP32；参考路径关闭 TF32 与 autocast；
  FP8 out of scope；FP16 optional 且本 row 不使用。
- `forward_accuracy` / `reduction` / `bfloat16`：`atol=5e-2, rtol=2e-2`。
- `gradient_accuracy` / `reduction` / `bfloat16`：`atol=1e-1, rtol=2e-2`。
- `forward_accuracy` / `reduction` / `float32`：`atol=1e-4, rtol=1e-4`（仅用于
  `T-LMHEAD-FP32` 的 FP32 输出 vs FP32 gold；输入仍为相同的 BF16 hidden/weight）。
- `forward_invariance` 与 `gradient_invariance`：`mode=bitwise, atol=0, rtol=0`。
- 所有阈值通过 `rl_engine.contracts.numerical.resolve_tolerance` 获取；报告记录
  `judgment`、`comparison_lhs_role`、`comparison_rhs_role` 与实际 resolution 值
  （tree gold 明确标注其算术参考角色）。

**路径 ID、算术拓扑与精度 gold（关键基线事实，见 §3.2）：**

现有 `det_gemm` 不是单次舍入的 FP32 累加：它在 K 方向用树形归约，叶子在 FP32
累加后舍入为 BF16，树节点以 FP32 相加后再舍入 BF16。仓库已有
`rl_engine.reference.gemm.det_gemm.DetGemmTreeReferenceOp`，按 **leaf-space
32-wide 叶子** 的 mid-split tree 计算，与 CUDA SM90 kernel 的拓扑一致；但仓库的
Triton tree 与 CUDA naive fallback 按 **element-midpoint** 递归切分（叶子宽度
≤32 但不固定 32），在 K 不是 2 的幂时（GLM 的 K=6144/576/28672/154880）与
`DetGemmTreeReferenceOp` 拓扑不同。

**权重与参考算子调用约定**：本文档 `W` 始终指 native `[N,K]` 权重；参考算子
接口统一为 `(a [M,K_red], b [K_red,N_out])`。因此 forward 投影
`y = x W^T` 传 `(x, W^T)`（`W^T` 为 `[K,N]`）；`dX = dY W` 传 `(dY, W)`
（native `W [N,K]` 在此正好是 `[K_red=N, N_out=K]`）。`_triton_tree_gemm` 同理：
forward 传 `(x, W.t().contiguous())`，dX 传 `(dY, W)`。

用路径 ID 统一全文门禁：

| Path ID | 入口 / 候选 | 实际算术拓扑 | 精度 gold | 容差键 | T5 tree split 适用性 |
| --- | --- | --- | --- | --- | --- |
| `C-SM90-TREE` | CUDA SM90：`det_gemm_linear` forward P1–P6；`det_gemm_linear_input_gradient` dX P1–P5 | leaf-space 32-wide 叶子 + BF16 mid-tree | 既有 `DetGemmTreeReferenceOp`（forward `(x, W^T)`；dX `(dY, W)`） | forward/gradient `reduction/bfloat16` | 适用（TP2/4/8 按 leaf 对齐；见 §4.3.4 T5） |
| `C-NAIVE-TREE` | CUDA naive fallback：`det_gemm_linear_input_gradient` 的 LM `dX`（`det_gemm_linear` P6 默认投影的 `dX`；`SM90LMHeadOp.backward` 同一底层 `_C.det_gemm_fwd`） | element-midpoint 叶子（≤32）+ BF16 mid-tree；reduction K=V=154,880（padded K=Vpad=155,648） | 新增 `ElementSplitTreeReferenceOp`（按 `(dY, W)`；real/padded 各自计算） | gradient `reduction/bfloat16` | 仅 TP2/TP4；TP8 会切到 SM90 路径，不适用（见 T5） |
| `T-TREE` | Triton：`TritonDetGemmOp`/`_triton_tree_gemm`（forward P1–P6 用 `_triton_tree_gemm(x, W.t().contiguous())`；dX P1–P6 用 `_triton_tree_gemm(dY, W)` 或 `_TritonDetGemmFn.backward`）；`TritonLMHeadOp.forward`（BF16） | element-midpoint 叶子（≤32）+ BF16 mid-tree | `ElementSplitTreeReferenceOp` | forward/gradient `reduction/bfloat16` | 适用（TP2/4/8 按 element 对齐；与 SM90 不假定逐 bit 相等） |
| `C-LMHEAD-BLOCK` | `SM90LMHeadOp.forward` | 每 logit 一个 CTA，256 线程 FP32 block sum，单次 BF16 cast | 既有 `NativeLMHeadOp.forward_fp32` | forward `reduction/bfloat16` | 不适用（非 tree；无 K split 正例） |
| `T-LMHEAD-FP32` | `TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared`（输入 BF16 hidden/weight，输出 FP32） | `_triton_gemm_fp32`（FP32 单次舍入，`allow_tf32=False`，无 BF16 tree） | 既有 `NativeLMHeadOp.forward_fp32` | forward `reduction/float32`（1e-4/1e-4）；另 prepared↔unprepared 同权重 raw-bit 相等 | 不适用（非 tree FP32） |
| `T-LMHEAD-BWD-FP32` | `TritonLMHeadOp.backward` 的 `dX` | `_triton_gemm(..., output_dtype=torch.float32)`（即 `_triton_gemm_fp32`）后 cast 回 BF16 | 既有 `NativeLMHeadOp` FP32 VJP（或 FP32 公式 `dY.float() @ W.float()` 后 BF16 cast） | gradient `reduction/bfloat16` | 不适用（非 tree FP32） |
| `C-CUBLASLT`（可选 T7） | `det_gemm_backend=cublaslt_nosplitk`（显式启动 env 契约） | cuBLASLt no-split-K BF16 GEMM | FP32 参考（TF32 off） | forward/gradient `reduction/bfloat16` | 不适用（非 tree；仅同 backend 行/列/重复不变性） |
| ROCm next | `det_gemm` ROCm `triton_mfma`/`triton_tree`、`TritonLMHeadOp`/native | 见 §4.7；与 CUDA 不同算术 | 各自平台契约/FP32 参考 | ROCm 阶段单独定义 | 按平台定义；不声称跨 vendor 逐 bit |

说明：

- `_C.det_gemm_fwd_fp32` 仍使用 BF16 叶子/树节点，只是最终 store 为 FP32，
  **不能**当作 FP32 参考。FP32 诊断必须使用 `a.float() @ b.float()` 且关闭
  TF32/autocast，并与候选消费相同的 BF16 输入值。
- 对于 tree 路径，精度门禁同时记录“同拓扑 tree gold 误差”和“FP32 参考诊断
  误差”；门禁判定使用同拓扑 gold（仓库既有 `det_gemm` 约定；与
  `docs/contracts/ws1-numerical-precision-standard.md` §9.2/§9.3 的已知差异
  见 §5 R3）。
- `T-LMHEAD-FP32` 与 `T-LMHEAD-BWD-FP32` 是 non-tree FP32 路径：不参与 T5 的
  K/reduction split BF16 部分和正例；它们的 split 覆盖为 M 行/输出列 raw-bit
  不变性与重复运行（§4.3.2/§4.3.4 T4），理由见 T5。
- `TritonLMHeadOp.forward_fp32` / `forward_fp32_prepared` 在 A2/A6/§4.3.1 中均为
  **必覆盖路径**（不是可选诊断）；`SM90LMHeadOp.forward_fp32` 只是可选诊断
  （非 GLM 执行路径）。
- 输入构造：在 GPU 上以固定 seed 生成；`x` ~ N(0, 1)，`weight` ~ N(0, 0.02)
  （GLM 配置 `initializer_range=0.02`），上游 `dY` ~ N(0, 1)，均先 cast 为
  BF16 再同时送入候选与 gold（满足 WS1“same-source inputs”）。seed 默认 123
  覆盖完整矩阵；边界 `M ∈ {1, 8, 129}` 追加 seed 20261224。若 04 fixture
  指定不同的合成权重分布，则以 fixture 为准并在证据中记录（§5 R11）。
- raw-bit 比较严格使用 `bits_equal`/等价 `int` 视图；不使用会忽略 `+0/-0`、
  NaN payload 的 `torch.allclose`（参见 WS1 标准 §9.4）。

---

## 3. 现有代码基线（Baseline on main）

### 3.1 可复用的实现与验证代码

| 路径 | 现有职责 | 本 row 如何复用 |
| --- | --- | --- |
| `rl_engine/backends/cuda/gemm/det_gemm.py` | `DetGemmOp`、`det_gemm_linear`、`det_gemm_linear_input_gradient`、`det_gemm_linear_weight_gradient`、`_DetLinearFn`；`RL_KERNEL_DET_GEMM_BACKEND` 选择 `auto`/`sm90`/`cublaslt_nosplitk`；`det_gemm_backend_id()` 与 route report | 六个投影 forward 与 `dX` 的主调用入口；[N,K] native 权重免物化 transpose；记录实际 backend id |
| `csrc/cuda/gemm/det_gemm_kernel.cu` | CUDA SM90 TMA + `mma.sync` kernel：`BM=128, BN=64, BK=32`，`K_TREE_LEAF=32`，`TREE_DEPTH=10`（K≤32,768 才走 SM90），无 split-K；naive scalar fallback（element-midpoint tree）；`det_gemm_db_small_k`（tokens<32 的 dW 路径） | 不改；资格化其实际路径选择与结果；记录 K 上限导致的 LM `dX` fallback |
| `rl_engine/backends/shared/triton/gemm/det_gemm.py` | `_BLOCK_M/N/K=64/64/32` 固定（禁 autotune/split-K）；`_build_tree_plan` element-midpoint tree；`_TreeLeafConfig` + gfx942 表；`_triton_tree_gemm`（支持 `out`、`transpose_output`、`preserve_a_strides`、`fused`）；`TritonDetGemmOp` | 作为第二个 WS1 profile（`triton_cuda_bf16`）的投影后端；复用 plan/leaf 配置做 tiling 不变性测试 |
| `rl_engine/backends/shared/triton/gemm/det_gemm_fused.py` | CUDA-only fused canonical-leaf schedule：`GROUP∈{4,8}`、`block_m=16/32, block_n=64`；SM12x 才可用 `tl.dot` IEEE leaf，其他 CUDA 用 scalar leaf | 用 `fused=False/True` 作真实 tiling 变体；`fused_dot=True` 在 SM90 作为负例 |
| `rl_engine/reference/gemm/det_gemm.py` | `NativeGemmOp`（非确定性 torch.matmul，仅诊断）与 `DetGemmTreeReferenceOp`（leaf-space 32-wide tree gold，可微） | 作为 SM90 / leaf-space 精度 gold；新增 element-midpoint reference（见 §4.2） |
| `rl_engine/backends/cuda/embedding/lm_head.py` + `csrc/cuda/embedding/embedding_lm_head_sm90.cu` | `SM90LMHeadOp`：每输出 logit 一个 CTA、256 线程 FP32 `block_sum`、无 split-K；支持 bf16/fp16/fp32；backward `dHidden=_C.det_gemm_fwd(dY, weight)`、`dWeight=_C.det_gemm_fwd(dY.T, hidden)` | LM projection 的 CUDA WS1 路径；资格化 H=6144、V=154880/155648 的 forward/dX；记录 grid 限制 `M*V ≤ INT_MAX` |
| `rl_engine/backends/shared/triton/embedding/lm_head.py` | `TritonLMHeadOp`：`forward` 用 BF16 tree `_triton_gemm`；`forward_fp32` / `forward_fp32_prepared` 用 FP32 `_triton_gemm_fp32`；backward `dHidden` 用 FP32 output GEMM | LM projection 的 Triton / rollout 路径；资格化 forward、FP32 rollout 路径、dX 与 prepared 一致性 |
| `rl_engine/reference/embedding/lm_head.py` | `NativeLMHeadOp.forward_fp32`：逐行 fixed-K FP32 参考，TF32/autocast 关闭 | LM head accuracy gold；`forward` 的 FP32 诊断 |
| `rl_engine/validation/operators/operator_specs.py`、`operator_inputs.py`、`op_checks.py` | `OP_SPECS`：`det_gemm` gold=`DetGemmTreeReferenceOp`，candidates=`cuda`/`triton`；`lm_head` gold=`NativeLMHeadOp`，candidates=`cuda-sm90`/`triton`；`run_operator_suite` 自动解析 `forward_accuracy`/`gradient_accuracy` | 复用 op 加载、gold 选择与容差解析；不修改 Qwen3 默认输入（`DEFAULT_HIDDEN=4096`、`DEFAULT_VOCAB=151936`），GLM 维度由新 validation 模块/CLI 显式传入 |
| `rl_engine/contracts/numerical.py`、`profiles/precision/ws1.json`、`validation/operators/accelerator.py` | `load_contract` / `resolve_tolerance` / `BackendProvenance`；设备、TF32、arch key、seed、同步、缓存清理 | 读取容差、构造 provenance、记录 H20 环境 |
| `rl_engine/validation/common/batch_invariance.py` | `bits_equal`、`RowwiseCase`、`differing_in_batch`、`differing_after_chunk_reorder_pad`、`differing_after_restride`、`differing_with_special_values`、`differing_between_runs` | 直接用于投影输出与 `dX` 的 row-wise raw-bit 不变性；`bits_equal` 区分 `+0/-0`/NaN payload |
| `rl_engine/validation/operators/forward_invariance.py`、`gradient_invariance.py`、`gradient_adapters.py`、`four_judgment_matrix.py` | C3/C4/C8 通用 WS1 框架（Qwen3 manifest 驱动，`_compare_logical_tensors` 用 FP32 upcast + `allclose`） | 复用容差/provenance 概念与回归；**不**把其 `allclose` 当 raw-bit 证明（标准 §9.4），GLM raw-bit 用 `bits_equal` |
| `rl_engine/distributed/algorithms/canonical_cp.py`、`rl_engine/integrations/engines/train/megatron/runtime.py`、`rl_engine/integrations/engines/rollout/vllm/{outputs,runtime}.py` | 严格 Megatron attention 投影/LM 输出层用 `det_gemm.linear`/`det_gemm_linear`；vLLM rollout LM head 用 `TritonLMHeadOp`/`det_gemm.linear`（含 prepared weight 路径） | 证明 row 13 需要覆盖的实际调用形状与入口；GLM engine binding 本身归 row 29/30 |
| `rl_engine/backends/rocm/gemm/det_gemm.py`、`mfma_gemm.py` | ROCm `det_gemm`：gfx942 默认 `triton_mfma`（固定 `CHUNK_K=1024`、`BLOCK_K=64`、configs、`force_split=False/True` 逐 bit 相等）；其他 `triton_tree` | ROCm next 阶段复用同一维度表与 harness；H20 阶段不运行 |
| `rl_engine/models/deepseek_v4/lora.py`、`rl_engine/contracts/operators/lora.py` | DSv4 LoRA profile（`dsv4-lora-v1`、rank align 64、`wq_a/wkv/wq_b/wo_b`）与 ROCm FP32 LoRA | 只作参考边界：GLM 的 rank 16/alpha 32 与目标集合不同，adapter 算术/梯度归 row 27 |

### 3.2 实际执行路径与算术拓扑（GLM 形状，SM90 默认）

以下由源码条件推导，必须在 H20 首个实现步骤用实际运行记录核对（§4.6）；
gold 调用约定统一见 §2.4（forward `(x, W^T)`，dX `(dY, W)`）：

| Path ID | 计算 | reduction / 输出维度 | 路径选中条件 | 结果 | 实际拓扑 |
| --- | --- | --- | --- | --- | --- |
| `C-SM90-TREE` | P1 Q-A forward | K=6144, N=2048 | K%32=0, N%64=0, K/32=192≤1024 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P2 Q-B forward | K=2048, N=16384 | 64 leaves；N%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P3 KV-A forward | K=6144, N=576 | 576%64=0；192 leaves | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P4 KV-B forward | K=512, N=28672 | 16 leaves；N%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P5 O forward | K=16384, N=6144 | 512 leaves；N%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P6 LM forward（`det_gemm_linear`） | K=6144, N=154880 | 192 leaves；154880%64=0 | SM90 | leaf-space 32-wide |
| `C-SM90-TREE` | P1–P5 `dX`（`det_gemm_linear_input_gradient`） | reduction K=Nₒᵤₜ ∈ {2048,16384,576,28672,6144}；输出 N=Kᵢₙ ∈ {6144,2048,6144,512,16384} | K/32 ∈ {64,512,18,896,192} 均 ≤1024；K%32=0 且输出 N 均为 64 的倍数 | SM90 | leaf-space 32-wide |
| `C-NAIVE-TREE` | P6 LM `dX`（`det_gemm_linear_input_gradient` 与 `SM90LMHeadOp.backward` 同一底层 `_C.det_gemm_fwd`） | reduction K=V=154880；输出 N=6144（padded K=Vpad=155648 同理） | K/32=4840（padded 4864）> `1<<TREE_DEPTH`=1024 | naive scalar fallback（非 cuBLAS） | element-midpoint leaves 18/19（padded leaves 19） |
| `T-TREE` | Triton `TritonDetGemmOp`/`_triton_tree_gemm`（forward P1–P6 + dX P1–P6；`_TritonDetGemmFn.backward` 等价 `_triton_tree_gemm(dY, W)`）与 `TritonLMHeadOp.forward`（BF16） | K ∈ {512,576,2048,6144,16384,28672,154880} | 始终 Triton tree；`fused` 可用时融合 leaf group | Triton tree | element-midpoint（K=6144→256 leaves of 24；K=576→32 leaves of 18；K=28672→1024 leaves of 28；K=154880→8192 leaves of 18/19；2 的幂 K 与 leaf-space 重合） |
| `C-LMHEAD-BLOCK` | `SM90LMHeadOp.forward` | K=6144, V=154880 | Hopper + `lm_head_sm90_forward` 编译 | SM90 LM head kernel | 每 logit CTA，256 线程 FP32 block sum，单次 BF16 舍入 |
| `T-LMHEAD-FP32` | `TritonLMHeadOp.forward_fp32` / prepared | K=6144, V=154880（输出 FP32） | Triton 可用 | FP32 GEMM | `_triton_gemm_fp32` 单次 FP32 舍入，无 BF16 tree |
| `T-LMHEAD-BWD-FP32` | `TritonLMHeadOp.backward` `dX` | reduction K=154880, N=6144 | Triton 可用 | FP32 GEMM 后 cast BF16 | `_triton_gemm(..., output_dtype=torch.float32)`（`_triton_gemm_fp32`），无 BF16 tree |
| `C-CUBLASLT`（可选 T7） | `cublaslt_nosplitk`（显式启动契约） | 上述各形状 | 进程启动 env 满足 + SM90 | cuBLASLt | `torch.mm` no-split-K；与 SM90 tree 不假定逐 bit 相等 |

要点：

- **对 `det_gemm_linear`（含 LM 训练投影）的所有六个 forward 与五个 `dX`
  在 H20 上走 `C-SM90-TREE` leaf-space tree**，与既有 `DetGemmTreeReferenceOp`
  拓扑一致；只有 **LM `dX`**（`C-NAIVE-TREE`，以及任何 K>32,768 的归约）落到
  naive scalar fallback。naive 路径仍严格确定性、不会回退到 cuBLAS，但速度慢
  且 tree 拓扑与 `DetGemmTreeReferenceOp` 不同，因此需要独立的 element-midpoint
  gold 并单列风险（§5 R2）。`SM90LMHeadOp.forward`（`C-LMHEAD-BLOCK`）走独立
  block-sum kernel，`TritonLMHeadOp.forward_fp32`/backward dX
  （`T-LMHEAD-FP32`/`T-LMHEAD-BWD-FP32`）走 FP32 非 tree 路径；均不属于
  leaf-space tree 路径（§2.4 路径表）。
- **Triton 与 SM90 在非 2 的幂 K 上不逐 bit 一致是基线现状**（不是本 row
  引入的缺陷）：Triton 的 K-tree 在 element 空间二分，SM90 在 leaf 空间二分。
  两者各自都需满足 WS1 精度（对各自拓扑 gold）与自身不变性；不声明跨 backend
  raw-bit 相等。是否统一树拓扑属于后续实现/契约决策（§5 R1）。
- **`det_gemm_fwd_fp32` 不是 FP32 参考**：它仍做 BF16 叶子/树节点舍入，只是
  最终输出存成 FP32；因此不能用来替代 `a.float() @ b.float()`（TF32 off）。
- **grid 限制**：`SM90LMHeadOp` 的 grid 为 `num_tokens * vocab_size` 个 CTA，
  要求 ≤ `INT_MAX=2,147,483,647`；V=154,880 时 M ≤ 13,865（padded V=155,648
  时 M ≤ 13,797）。资格化 M 上限远低于此（§4.4）。
- **Triton workspace/成本**：`_triton_tree_gemm` 的 workspace 为
  `node_count * M * N` BF16，超过 `_MAX_TREE_WORKSPACE_ELEMENTS=128M` 时按行
  切块；LM 投影 `node_count=511, N=154880` 使每行约 158 MB，M 较大时按
  `rows_per_chunk=1` 逐行执行，成本很高；T-TREE 的 LM dX（`det_gemm_linear_input_gradient`
  的 reduction K=154,880）`node_count=16383` 同理；而 `T-LMHEAD-BWD-FP32`
  的 dX 走 FP32 单次 GEMM，不经过 tree workspace。因此 Triton LM head 的
  精度/不变性只取较小的 M 子集，大 M 由 SM90 `det_gemm_linear`
  （tiled kernel，成本 O(M·K·N)）覆盖（§4.4、§5 R9）。

### 3.3 依赖 04 `capacity_and_fixture` 的状态

- 本轮只读检查相邻 worktree `rlk-1388-04-capacity-fixture`：在 2026-12-24
  快照其为 clean，尚无设计文档或 fixture 产物；本轮未修改它。
- row 13 的维度以本文档 §2.2 的 pinned 常量进入实现；实现第一步需与 04 的
  15-layer fixture / tiny CPU reference（以及 03 的 architecture fingerprint）
  对账：若常量/字段名/权重布局不一致，以 03/04 为准修正并记录，不保留两套
  冲突定义。该对账不阻塞本轮方案审阅，但属于实现 PR 的前置检查（§5 R5）。

---

## 4. 方案（Plan）

### 4.1 总体原则

1. **零内核改动优先**：这是 Reuse / qualify；默认只新增验证模块、测试与资格化
   CLI，以及 docs。若资格化发现真实缺陷，先记录最小复现与影响，再决定是否在
   同一 PR 做最小修复（附回归测试）或拆出 blocker；不重构既有 kernel。
2. **不污染既有 Qwen3 WS1**：不修改 `rl_engine/config/workloads/qwen3_8b.json`、
   `operator_inputs.py` 的 Qwen3 默认维度或 `OP_SPECS` 的既有 Qwen3 case。GLM
   维度与 M/tiling 矩阵放在新的 validation 模块与 CLI 中显式传入。
3. **单一维度来源**：GLM 投影维度只在新 validation 模块定义一次（并注明
   Miles 快照与 RFC 来源）；测试、CLI、文档共用；待 03/04 落地后改为对账/引用。
4. **按实际路径定 gold**：不把不可实现的“tree 候选 vs FP32 单次舍入”逐元素
   容差当作门禁；使用同拓扑 gold 作为精度判定，FP32 参考作为诊断字段透明
   报告（§2.4、§5 R3）。
5. **raw-bit 不变性独立门禁**：使用 `bits_equal`/`RowwiseCase`；每个检查都附
   单 bit/左折负控制，证明检查器能发现差异（不是恒真断言）。
6. **ROCm 后置**：先交付 H20 CUDA 资格化 PR；ROCm 使用同一维度表与 harness
   在独立 PR/阶段补跑，按平台各自契约判定，不与 CUDA 做跨平台逐 bit 声明。

### 4.2 新增 / 修改文件与接口

| 文件 | 变更类型 | 内容 / 接口 |
| --- | --- | --- |
| `rl_engine/reference/gemm/det_gemm.py` | 追加（小） | 新增 `ElementSplitTreeReferenceOp`：独立 PyTorch 实现 element-midpoint K-tree（叶子 ≤32，FP32 叶子内累加后 BF16，midpoint 树节点 BF16；叶子内以 FP32 matmul 向量化，不声明叶子内逐元素归约顺序的 bitwise），输入 `a [M,K_red]`、`b [K_red,N_out]`，返回 BF16；调用方按 §2.4 约定传参（forward 用 `(x, W.t())`，dX 用 `(dY, W)`）；复用 tests 中 `_k_tree_gemm_sequential` 的拓扑（叶子边界与 merge 顺序）思路，不做逐元素 Python 循环；docstring 明确“仅用于 Triton / CUDA naive 路径的同拓扑精度参考，不替代 leaf-space `DetGemmTreeReferenceOp`，两者在非 2 的幂 K 上叶子边界不同”。不改 `DetGemmTreeReferenceOp` 与 `NativeGemmOp`。 |
| `rl_engine/validation/operators/glm54_projection.py` | 新增 | 冻结常量与结构：`GLM54_HIDDEN=6144`、`GLM54_HEADS=64`、`GLM54_Q_LORA_RANK=2048`、`GLM54_KV_LORA_RANK=512`、`GLM54_QK_HEAD_DIM=192`、`GLM54_QK_ROPE_DIM=64`、`GLM54_V_HEAD_DIM=256`、`GLM54_VOCAB=154880`、`GLM54_PADDED_VOCAB=155648`、`GLM54_LORA_RANK=16`、`GLM54_LORA_ALPHA=32`；`Glm54Projection` dataclass 与 `GLM54_PROJECTIONS`（§2.2 六项，含 `name`、`k`、`n`、`lora_target`、`frozen`、`padded_vocab` 变体说明）；`M_DECODE_ROWS`、`M_PREFILL_ROWS` 与各测试矩阵常量；`make_glm54_inputs(...)`（固定 seed、scale=0.02、BF16，可选 real/padded vocab、K/N split、上游 dY）；`tree_gold_for_path(...)`（按 §2.4 表返回 gold 或 FP32 诊断函数）；path/backend id 记录辅助。仅依赖 `torch`、既有 reference/validation 模块，可 CPU 导入。 |
| `tools/validation/operators/check_glm54_projection_gemm.py` | 新增 | **唯一必跑 GPU 资格化命令**。参数：`--device cuda`、`--candidate {cuda,triton,both}`（默认 `both`；`cuda` 使用 `DetGemmOp`/`det_gemm_linear` 与 `SM90LMHeadOp`，并在预检记录 `det_gemm_backend_id()`——主证据要求为 `rlkernel.det_gemm.sm90.v1`，可选 cublaslt 子进程为 `rlkernel.det_gemm.cublaslt_nosplitk.v1`；`triton` 使用 Triton tree / `TritonLMHeadOp`）、`--output PATH`（JSON，默认不写文件或写指定路径）、`--seed`（默认 123）、`--quick`（仅用于本地调试，不用于 PR 证据；PR 必须跑完整矩阵）。流程：环境/扩展/Triton 预检（缺项 fail-closed）→ 维度表自检 → A2/A3 精度矩阵 → A4 row-wise 不变性（`batch_invariance` helpers）→ A5 tiling/split 变体 → A6 LM real/padded/prepared → A7 进程内负例与比较器负控制 → 输出 JSON 与摘要，任一失败 exit 1。JSON schema 含 `schema_version`、`git_commit`、`dimension_source`、`environment`（§4.6 字段）、`det_gemm_backend_id`、`accuracy` 行（projection/backend/path/M/seed/output+dX 的 `N`、`max_abs`/`mean_abs`/`max_rel`、`gold`、`judgment`、`comparison_lhs_role`/`comparison_rhs_role`、`tolerance_resolution`、`thresholds`、`passed`）、`invariance` 行（variant/M/`N`、`mismatches`、`mismatch_count`、`mean_abs_diff`、`max_abs_diff`、`first_mismatch_row_col`、`passed`；要求 `N > 0`、`mismatches == 0`、`mean/max_abs_diff == 0`）、`lm_head` 行、`negative_controls`、`failures`、`overall_passed`、`pending`（例如未运行的 ROCm/可选 cublaslt）。 |
| `tests/ops/gemm/test_glm54_projection_gemm.py` | 新增 | CPU 测试（可无 GPU）：维度表算术（`576=512+64`、`16384=64×256`、`28672=64×448` 等）、`ElementSplitTreeReferenceOp` 与 leaf-space gold 在 2 的幂 K 的拓扑/输出一致、在非 2 的幂 K（如 K=6144/576）叶子边界不同（用 tree plan 元数据与固定样本断言，不依赖单个 seed 输出必异）、LM padded 权重真实列隔离的小尺寸合成测试、raw-bit `bits_equal` 正负控制（`+0/-0`、单 bit、NaN payload）、backend env 解析与 fail-closed、fake extension 下 `SM90LMHeadOp` 非 Hopper 拒绝、`det_gemm_linear(out=...)` SM90 拒绝、空形状行为等。GPU 测试（`@pytest.mark.cuda_only`/SM90 条件跳过，聚焦小集）：`det_gemm` 六个投影 M∈{1,8,129} 输出与 `dX` 对 tree gold；`SM90LMHeadOp`/`TritonLMHeadOp` 在 GLM H/V 下 M=1,8 的 forward/dX 与 padded 真实列；使用固定 seed 并打印/断言 provenance。重矩阵只在 CLI 跑，避免拖慢既有 pytest。 |
| `tests/validation/operators/test_glm54_projection_harness.py` | 新增（或并入上文件） | **不加载真实 kernel**，用 fake/CPU 算子测试 CLI/harness 逻辑：矩阵生成、JSON schema、失败传播、比较器负控制、M 阶梯、split 变体组合、`--quick` 标记等；保证 harness 本身可测。 |
| `docs/operators/det-gemm.md`、`docs/operators/lm_head.md` | 实现 PR 时追加 | 增加“GLM-5.4 qualification”小节：指向本设计与验证命令，记录已资格化形状、backend/profile 与已知限制（K>32,768 的 LM dX fallback、跨 backend 拓扑差异）；不复制私有阈值。 |
| `docs/architecture/glm54-projection-gemm-design.md`、`-onepager.md`、`-review-log.md`；`reports/experiments/glm54-projection-gemm/reviews/round-NN.md` | 本轮产出 | 方案、一页图、审阅记录与摘要（本轮不改实现）。 |

接口约定（供实现与测试共用）：

```python
# rl_engine/validation/operators/glm54_projection.py（草案）
@dataclass(frozen=True)
class Glm54Projection:
    name: str                 # "q_a" / "q_b" / "kv_a" / "kv_b" / "o_proj" / "lm_head"
    k: int                    # input width
    n: int                    # output width (real vocab for lm_head)
    lora_target: bool
    frozen: bool
    notes: str

GLM54_PROJECTIONS: tuple[Glm54Projection, ...]
GLM54_PADDED_VOCAB = 155_648
M_DECODE_ROWS = (1, 2, 8, 16, 31, 32, 64, 127, 128, 129)
M_PREFILL_ROWS = (256, 512, 1024, 2048, 4096)
# 其他矩阵常量见 §4.4
```

### 4.3 测试设计

#### 4.3.1 精度矩阵（A2 / A3）

- 统一输入：`x ~ N(0,1)`、`W ~ N(0,0.02)`、`dY ~ N(0,1)`，均 BF16；同 seed
  同 BF16 输入送入候选与 gold；`torch.backends.cuda.matmul.allow_tf32=False`，
  reference 关闭 autocast，`torch.set_float32_matmul_precision` 在支持时设为
  `"highest"` 并在 fixture 结束时恢复。
- 候选路径：CUDA SM90（`det_gemm_backend()` 必须解析为 `sm90`；`cublaslt` 仅
  在显式策略测试中）、Triton CUDA（`TritonDetGemmOp`/`_triton_tree_gemm`：
  forward 用 `(x, W.t().contiguous())`，dX 用 `(dY, W)` 或
  `_TritonDetGemmFn.backward`）、`SM90LMHeadOp`、`TritonLMHeadOp`
  （BF16 / FP32 / prepared）。每个报告行记录 `actual_backend`、`kernel_id`、
  `det_gemm_backend_id()`、candidate op path。
- 精度矩阵：
  - P1–P5（Q-A/Q-B/KV-A/KV-B/O）：forward 与 `dX` 的 `M ∈ {1, 8, 64, 129,
    256, 1024}`；候选为 CUDA SM90 与 Triton；gold 按 §2.4 表；额外对
    `M∈{1,8,129}` 运行第二 seed。
  - P6 LM 训练投影（`det_gemm_linear` / `_DetLinearFn`）：CUDA
    `C-SM90-TREE` forward `M ∈ {1, 8, 64, 256, 512}`、`dX`（`C-NAIVE-TREE`）
    `M ∈ {1, 8, 64, 256}`；Triton `T-TREE` forward/dX 取较小
    `M ∈ {1, 8, 32, 64}`（与 `TritonLMHeadOp.forward` 同口径，避免全词表
    workspace 逐行切块的过高成本）。理由：全词表 gold 成本 ∝ M·V·H，且
    CUDA LM `dX` 走 naive scalar kernel；所有 M 的 raw-bit 不变性仍由 §4.3.2
    覆盖。
  - `SM90LMHeadOp`：forward / `dX` 的 `M ∈ {1, 8, 64, 256}`；forward 比较
    real 与 padded 权重的真实列（`C-LMHEAD-BLOCK`，`forward_accuracy/reduction/bfloat16`
    vs `NativeLMHeadOp.forward_fp32`），`dX` 按 real(V) 与 padded(Vpad) 各自的
    `ElementSplitTreeReferenceOp` gold 判定（`C-NAIVE-TREE`）；padded 列不参与。
    `SM90LMHeadOp.forward_fp32` 仅可选诊断，不是 GLM 必过路径。
  - `TritonLMHeadOp`：BF16 `forward` 在 `M ∈ {1, 8, 32, 64}`（`T-TREE`，
    `forward_accuracy/reduction/bfloat16` vs `ElementSplitTreeReferenceOp`）；
    `forward_fp32` / `forward_fp32_prepared` 在 `M ∈ {1, 8, 64, 256}`（`T-LMHEAD-FP32`，
    输入 BF16 hidden/weight、输出 FP32，与 `NativeLMHeadOp.forward_fp32` 在
    `forward_accuracy/reduction/float32` `atol=1e-4, rtol=1e-4` 下通过；prepared
    与 un-prepared 对相同权重输出 raw-bit 相等）；`dX` 在 `M ∈ {1, 8, 64, 256}`
    （`T-LMHEAD-BWD-FP32`，`gradient_accuracy/reduction/bfloat16` vs `NativeLMHeadOp`
    FP32 VJP / FP32 公式）。
- 诊断字段：每行强制包含 `N`、`max_abs`、`mean_abs`、`max_rel`、`passed`、`gold`、
  `judgment`、`comparison_lhs_role`、`comparison_rhs_role`、`tolerance_resolution`、
  `thresholds`；`N > 0` 才可判 passed；FP32 参考诊断与同拓扑 gold 分列，防止把
  诊断当门禁。invariance 行另需 `mismatches`、`mismatch_count`、
  `mean_abs_diff`、`max_abs_diff`、`first_mismatch_row_col`，并断言
  `N > 0, mismatches == 0, mean/max_abs_diff == 0`。
- 全词表 gold（P6/LM）按行分块计算（例如每次 64 行）以限制峰值显存，并在证据
  记录 gold chunk 大小与 `torch.cuda.max_memory_allocated`；不一次性保留
  `node_count * M * V` 级中间张量（§5 R9）。

#### 4.3.2 Row-wise raw-bit 不变性矩阵（A4）

使用 `rl_engine.validation.common.batch_invariance`：

- `RowwiseCase`：把每个投影的“行输入”定义为 `x` 行（forward）或 `dY` 行
  （`dX`），固定权重与 seed；`run(rows)` 调用对应 backend 得到输出（或 `dX`
  张量）。`dX` 在 CUDA 用 `det_gemm_linear_input_gradient`、在 Triton 用
  `_triton_tree_gemm(dY, W)`（或只对 `x` 求导的 autograd 路径；不让 `dW` 的
  token 归约混入行比较与成本）。对 LM head 输出行还需按
  真实词表列做比较（padded 行/列隔离见 §4.3.3）；`T-LMHEAD-FP32`
  （`forward_fp32` / prepared）的 FP32 输出同样进入 `RowwiseCase`，`bits_equal`
  支持 float32。
- 检查项：
  1. `differing_in_batch(case, M)`：对 `M_DECODE_ROWS ∪ M_PREFILL_ROWS` 中所有适用值
     （P1–P5 forward/`dX` 到 4096；P6 训练 `C-SM90-TREE` forward 到 4096、
     `C-NAIVE-TREE` dX 到 256；Triton `T-TREE` 的 P6 forward/dX（`TritonDetGemmOp`/
  `_triton_tree_gemm`）与 `TritonLMHeadOp` 的 BF16 forward / `forward_fp32` /
  prepared / `dX` 到 64；`SM90LMHeadOp` 到 256）对比 `min(M,8)` 个不同行单独计算与 batch 内位置，
     含首/中/尾行。该 helper 最多 9 次调用（`min(M,8)+1`）。
  2. `differing_after_chunk_reorder_pad`：P1–P5 取 `M ∈ {257, 1024}`；
     CUDA P6 LM forward 取 `{257, 1024}`、CUDA P6 LM `dX` 取 `{64, 257}`；
     LM head 操作取 `{64, 257}`（Triton 全路径含 P6 T-TREE 取 `{32, 64}`）覆盖
     M 二分、行重排、零 padding、随机 padding。边界 chunk/reorder 用例允许略
     超出 `differing_in_batch` 的上限（如 P6 dX 的 257、LM head 的 64/257），
     这是固定 shard 形状的独立重复检查，不是整批精度 gold。
  3. `differing_after_restride`：取 `M=64`，覆盖非连续/跨步输入视图。
  4. `differing_between_runs`：取 `M=64`，同一输入重复运行 raw-bit 一致。
  5. `differing_with_special_values`：在小合成形状（如 `M=5, K=64, N=64`）
     覆盖 NaN/+Inf/-Inf/-0.0 行隔离与 raw-bit payload（不强制在 1.9GB LM 权重上
     跑特殊值）。
- 所有比较用 `bits_equal`；断言 `differing_* == []`；失败时报告第一处差异的
  tensor 名与逻辑行号（helper 已返回名称列表，CLI 再定位首个不等的 `(row,col)`）。
- 负控制：用故意依赖 batch size/行位置/邻居行的 fake `RowwiseCase`（测试文件
  内）验证 helper 确实报告差异。

#### 4.3.3 LM projection 专项（A6）

- **真实 vs padded 权重**：构造 `W_real [154880,6144]` 与
  `W_pad [155648,6144]`，其中 `W_pad[:154880]=W_real`，padding 行先置零；
  对 `det_gemm_linear`、`SM90LMHeadOp`、`TritonLMHeadOp`（`forward` /
  `forward_fp32` 等，forward 路径）比较真实列输出 `y[:, :154880]`：要求与
  `W_real` 的输出 **raw-bit 相等**（逐输出列独立，padding 行不参与真实列点积）。
  随后把 `W_pad[154880:]` 改为随机值，重复比较真实列 raw-bit 不变；padding
  列的结果不进入 accuracy/logprob 契约（row 28 负责 masking/padding 语义）。
  若 padding 行权重为零，额外检查 padding 列输出数值为零（允许 `±0`；
  `bits_equal` 区分符号，因此不声明 raw-bit `+0`）。
  **`dX` 不套用上述 real→padded raw-bit 等式**：`dX` 的 reduction 维是 V，
  real（V=154880）与 padded（V=155648）的树分组与 reduction 长度不同，即使
  padding 行/列贡献为零也不保证逐 bit 相等；`dX` 分别在 real 与 padded 权重下
  对各自 K-reduction gold 做精度检查，并用 row-wise 不变性检查验证各自稳定性。
  padded 情形下 dY 的 padding 列应置零（或由 row 28 屏蔽），并在结果中记录
  `V` 与 `Vpad` 两组独立结果。
- **bias**：GLM 无 bias；`lm_head` 路径以 `bias=None` 资格化；不测试或依赖非零
  bias。
- **prepared 权重**：`TritonLMHeadOp.forward_fp32_prepared(hidden, weight_t)`
  与 `TritonLMHeadOp.forward_fp32(hidden, weight)` 对相同的
  `weight_t = weight.t().contiguous()` 要求 raw-bit 相等（FP32 输出，与
  `T-LMHEAD-FP32` 的 gold 判定并行成立；raw-bit 自一致不替代对
  `NativeLMHeadOp.forward_fp32` 的 `forward_accuracy/reduction/float32` 判定）；
  同时验证非 contiguous 或错误 shape 的 prepared 权重按既有契约报错（A7）。
  记录 `SM90LMHeadOp` 的 grid 限制（`M*V ≤ INT_MAX`；V=154,880 时 M≤13,865，
  padded V=155,648 时 M≤13,797）并在测试/CLI 文档中标注。
- **边界**：不把 `logp`/vocab-parallel max/sum/lse/target gather 纳入本 row；
  只验证 LM 投影输出 logits 与 `dX`；row 28 在其上做 reduction。

#### 4.3.4 Tiling 与 split policy 变体（A5）

**T1 · Triton legacy vs fused leaf-group schedule（仅 `T-TREE`，CUDA/SM90）**

- 只对 `T-TREE` 路径的 BF16 tree 调用比较：Triton profile 的
  `TritonDetGemmOp`/`_triton_tree_gemm`（forward P1–P6 用
  `_triton_tree_gemm(x, W.t().contiguous())`；dX P1–P6 用
  `_triton_tree_gemm(dY, W)` 或 `_TritonDetGemmFn.backward`）与
  `TritonLMHeadOp.forward`（BF16）。**不**包括
  `T-LMHEAD-FP32`（`forward_fp32`/prepared）或 `T-LMHEAD-BWD-FP32`
  （`TritonLMHeadOp.backward` dX），它们不是 BF16 tree 路径。
- 在 `M ∈ {1, 8, 64, 256}`（P1–P5）与 `M ∈ {1, 8, 64}`（P6/LM T-TREE，
  全词表成本受限见 §3.2）上分别调用 `_triton_tree_gemm(..., fused=False)` 与
  `fused=True`（以及 `fused_dot=False`；SM90 下 `fused_dot=True` 预期
  `RuntimeError` 负例），要求输出 raw-bit 相等。fused 在 SM90 使用 scalar leaf
  （`_DOT_CC_MAJOR=12` 才允许 IEEE dot），改变 leaf group（4）与
  `block_m=16/32, block_n=64`，因此是真实的 tiling 调度变体。
- 对 `TritonLMHeadOp.forward`（BF16）同样比较 `fused=False/True`（若其内部路径
  允许显式调用；否则通过 `_triton_tree_gemm` 同形状直接验证并在报告中注明入口）。

**T2 · Triton leaf tile 配置矩阵（CUDA 与 ROCm next）**

- 直接调用既有 `_det_gemm_tree_leaf_kernel`（或参照
  `tests/ops/gemm/test_det_gemm.py` 的 `_leaf_workspace` 写法）在 GLM K 上比较
  不同 `_TreeLeafConfig` 的 leaf workspace 原始比特：
  `(block_m, block_n, num_warps, n_fastest)` 至少包含 `(16, 32, 1, False)`、
  `(32, 128, 2, True)`、`(64, 64, 4, False)`、`(128, 64, 2, True)`；同时包含
  一个 ragged M/N（如 `M=3, N=37`）以验证 mask 不影响算术；workspace 先零初始化
  或只比较有效 `(leaf_id, row, col)` 区域，避免未初始化 padding 影响 raw-bit
  比较。K 取 `{512, 576, 2048, 6144, 16384, 28672, 154880}`。要求所有 config
  的 leaf workspace 与默认 config raw-bit 相等；workspace 索引约定为
  `leaf_node * M * N + row * N + col`，`n_fastest` 只交换 grid 的 pid 维顺序，
  不改变 workspace 逻辑布局（若测试发现布局差异，则按 `(leaf_id, row, col)`
  规范化后再比较并记录）；再跑完整 tree 到 root 的最终输出比较（默认 vs 各
  config）raw-bit 相等。此检查在 CUDA 与 ROCm 机器上分别执行，作为“tiling 不
  改变算术”的直接证据。

**T3 · M 分块 / workspace 分块**

- 对 `_triton_tree_gemm`（`T-TREE`）构造触发 workspace 上限行切块的形状（LM
  forward `K=6144,N=154880` 任选 M≥2；O `K=16384,N=6144` 取 `M=64`
  （node_count=1023，阈值 M≥22 即超 128M，64 已触发切块且成本低）），比较
  默认（内部切块）输出与显式按 `rows_per_chunk` 分块再 `torch.cat` 的输出
  raw-bit 相等；确保内部切块不改变任何一行。

**T4 · 输出列切分（forward 输出列 N + dX 输出列；默认 seed 123）**

- **Forward 输出列切分**：对每个投影把权重按输出维 N 切成 2 片与 4 片，分别
  调用同一 backend 并把输出 `torch.cat(dim=-1)`；要求与完整 N 输出 raw-bit
  相等（逐列独立）。覆盖 `C-SM90-TREE`/`T-TREE` 的 forward、`C-LMHEAD-BLOCK`
  （`SM90LMHeadOp.forward`）、`T-TREE` 的 `TritonLMHeadOp.forward` 以及
  `T-LMHEAD-FP32` 的 `forward_fp32`/prepared（FP32 输出用 `bits_equal`）。
  M 取小集：det_gemm 投影 `M∈{1, 8, 64}`；LM head 操作 `M∈{1, 8}`；Triton LM
  仅 `M∈{1, 8}` 以控制成本。
- **dX 输出列切分**：`dX` 的输出列是投影输入宽度 `K_in`（对 LM 为 hidden
  `6144`）。对 `T-LMHEAD-BWD-FP32`（`TritonLMHeadOp.backward` 的 `dX`），把
  weight `[V,6144]` 的 hidden 列切成 2 片（`3072+3072`）与 4 片
  （`1536×4`，均 64 对齐），对每个 shard 调用同一 FP32 GEMM 路径
  （`_triton_gemm(grad_2d, weight_shard_contiguous, output_dtype=torch.float32)`
  后 BF16 cast，即 `TritonLMHeadOp.backward` 的实际 `dX` 算术），`torch.cat`
  后要求与完整 dX raw-bit 相等。对 `C-NAIVE-TREE` 的 LM `dX` 同样按 hidden
  列切分（|shard| 为 64 倍数，`det_gemm_fwd(dY, weight_shard)`）验证。可选 T7
  的 `C-CUBLASLT` 若启用，也在其子进程内按同样 64 对齐规则做输出列切分（不与
  SM90/tree 跨 backend 比较）；若 cuBLASLt 因 N 变化选择不同算法导致 raw-bit
  不等，则记录为 `C-CUBLASLT` 限制，不默认套用 tree 结论。
- **切片必须保持同一执行路径**：对 `det_gemm` CUDA SM90（`C-SM90-TREE`），
  每个 shard 必须满足 `N_shard % 64 == 0`（SM90 选中条件），例如 P3 `N=576`
  用 `512+64` 或 2 片 `256+320`，4 片用 `128+128+128+192`（**不能**用
  `288+288` 或 `144×4`，否则落到 naive 路径，与完整 N 的 SM90 输出不可比）；
  其余投影 2/4 等分本身满足 64 对齐。LM 真实词表与 padded 切分同样取 64
  对齐边界（如 `77440+77440`；padded `77824+77824`），并在每次 partial 调用
  记录/断言实际 backend/path。若任一 shard 路径改变，则调整切分或明确记录该
  路径变化并改用对应路径 gold，不做跨路径 raw-bit 断言。

**T5 · K / 归约维 split policy（仅 tree 路径；tree-aligned 正例 + 负例；seed 123）**

- **适用范围**：tree-aligned K/reduction split 正例只适用于 `C-SM90-TREE`、
  `C-NAIVE-TREE`（LM dX）、`T-TREE`（`det_gemm` Triton forward/dX 与
  `TritonLMHeadOp.forward` BF16）；**不适用**于 `C-LMHEAD-BLOCK`、
  `T-LMHEAD-FP32`（`forward_fp32`/prepared）、`T-LMHEAD-BWD-FP32`
  （`TritonLMHeadOp.backward` dX，FP32 单次舍入）与 `C-CUBLASLT`——这些非 tree
  路径没有 BF16 树的部分和可组合语义；它们由 A4 行不变性、T4 输出列切分与
  `differing_between_runs` 覆盖，K/reduction split 正例明确排除并记录理由。
- **强制路径断言**：每个 split partial 调用都必须记录并断言实际 backend/path
  （`det_gemm_backend_id()`、K/输出维是否命中 SM90 条件、是否 naive/Triton），
  并验证与完整调用处于同一算术拓扑；若 partial 触发路径切换，则不得做
  raw-bit 相等断言（应调整切分或明确排除，见下）。
- **Forward K split**：对 `C-SM90-TREE` 与 `T-TREE` 的 P1–P6 forward 把输入
  `x` 沿 K 二分、权重沿 K 二分，各自计算 tree 部分输出，再以 BF16 相加
  `left + right`；TP2 对所有 GLM forward K 成立（K=6144/2048/512/16384/6144
  的 SM90 leaf 数 192/64/16/512/192 均为偶数；Triton element leaves 均为 2 的
  幂）。M 取各投影小集（P1–P5 `{1,8,64}`，P6/LM `{1,8}`），每次断言 partial
  路径与完整路径相同（K/2 仍满足 K%32=0、N%64=0、K/32≤1024）。
- **`dX` N split**：对 `C-SM90-TREE` 的 P1–P5 `dX`、`C-NAIVE-TREE` 的 P6 LM
  `dX`（real V=154880 与 padded Vpad=155648 分别）、`T-TREE` 的 P1–P6 `dX`
  把 `dY` 输出列与权重行 N 二分，部分 `dX` BF16 相加；TP2 对所有适用 reduction
  维成立（Nₒᵤₜ ∈ {2048,16384,576,28672,6144,154880} 均为偶数；C-NAIVE 的
  V/2=77440、Vpad/2=77824 仍 >32768，保持 naive 路径）。M 取 `{1,8,32}`（LM
  naive）或 `{1,8,64}`（其余），并记录/断言每次 partial 路径；padded LM `dX`
  的 dY padding 列置零（或按 row 28 屏蔽）并在结果记录 `Vpad` 行。
- **TP4/TP8 平衡切分（按路径与 topology 对齐）**：
  - `C-SM90-TREE` forward：SM90 leaf-space 要求切点落在 leaf 边界；K=2048/
    6144/16384/512 的 leaf 数 64/192/512/16 均可被 4、8 整除，TP4/TP8 适用
    （partial K=K/8 仍满足 SM90 条件）。`C-SM90-TREE` 的 `dX`：reduction N
    的 leaf 数 Q-A 64、Q-B 512、KV-B 896、O 192 可被 4/8 整除，适用 TP4/TP8；
    P3 KV-A N=576 的 SM90 leaf 数 18 只支持 TP2（**不**支持 TP4/TP8）。
  - `T-TREE`（element-midpoint tree）：GLM K/N 的 element leaf 数均为 2 的幂
    （如 K=576→32 leaves、K=6144→256 leaves、K=154880→8192 leaves），且切分
    点 K/4、K/8 落在树节点边界；P1–P6 forward 与 dX 的 TP4/TP8 均适用（如
    K=576 的 element tree 支持 TP4/TP8；这与 SM90 leaf-space 的 P3 限制不同，
    需分别判定并在报告中注明路径）。
  - `C-NAIVE-TREE`（LM `dX`，element-midpoint）：TP2（V/2=77440、Vpad/2=77824）
    与 TP4（V/4=38720、Vpad/4=38912）仍 >32768，保持 naive 路径，适用；**TP8
    不适用**：V/8=19360、Vpad/8=19456 ≤32768 且 32/64 对齐，partial 调用会
    切到 `C-SM90-TREE` leaf-space 路径，与完整 naive element tree 不同拓扑，
    不能做 raw-bit 相等断言。TP8 若要验证需强制 naive 路径（无公开开关，超出
    Reuse/qualify），因此明确排除并记录（本可否定为“不适用”而非通过）。
  - 组合顺序固定为树节点平衡相加（不是 left-fold）。
- **负控制**：使用与正例完全相同的对齐 shard 形状，仅把合并顺序改为 8 路
  left-fold；固定 seed，并可用预构造的 partials（使两两 BF16 加顺序产生不同
  舍入）保证 mismatch 可证伪，而不是靠调参找 seed。若额外做非树边界切分，
  必须断言其 partial 与完整调用路径一致并记录；否则只保留 left-fold。每次
  partial 记录 actual path，确保差异来自合并顺序而非路径切换。未知
  `RL_KERNEL_DET_GEMM_BACKEND`（如 `splitk`）、`cublaslt_nosplitk` 缺启动
  env、`fused_dot=True` 在 SM90 等必须抛错拒绝（A7）。

**T6 · CUDA SM90 固定 tile 与 fallback 路径**

- CUDA SM90 kernel 的 `BM=128, BN=64, BK=32` 是编译期常量，没有运行时 tile
  旋钮；本 row 不修改 kernel。资格化验证：
  - `C-SM90-TREE` 的所有 forward / 五个 `dX` 实际走 SM90（`det_gemm_backend_id()`
    与 `_C.det_gemm_sm90_compiled()` 记录；CLI 用形状/路径核对；通过实际输出
    与 leaf-space gold 误差差异/暴露路径异常）。
  - 非 128 倍数 M（`1,2,31,32,63,64,127,129`）与 128 倍数 M 均满足行不变性
    （kernel 将 M pad 到 128 的倍数，padding 行零填充、写回裁剪）。
  - 非 16B 对齐的连续权重视图（`storage[1:].view(N,K)`）走 clone 路径，输出
    raw-bit 与对齐视图一致（既有回归在 GLM 形状上复测；可复用
    `test_rhs_transposed_materializes_unaligned_contiguous_view_for_tma` 思路）。
  - LM `dX`（K=154880）明确落到 naive scalar fallback：记录实际路径、与
    element-split gold 比较；不把“SM90 fast path 覆盖 LM dX”写成通过。
- **可选 T7 · `cublaslt_nosplitk` 第二 strict backend**：在子进程中以
  `CUBLAS_WORKSPACE_CONFIG=:16:8`、`CUBLASLT_WORKSPACE_SIZE=1` 启动，验证
  `det_gemm_backend_id()` 为 `rlkernel.det_gemm.cublaslt_nosplitk.v1`；按 §2.4
  以 FP32 参考（TF32 off）做精度、以 raw-bit 做同 backend 行/输出列（复用 T4
  的 N 切分，按 backend 对齐规则）/重复运行不变性；不做与 SM90 tree 的跨
  backend bit 比较。若 H20 环境/配置不允许或主人决定
  不启用该策略，JSON 标为 pending/not_run，并记录原因（§5 R7）。

#### 4.3.5 负例与 fail-closed（A7）

| 类别 | 用例 | 预期 |
| --- | --- | --- |
| dtype | `det_gemm`/`TritonDetGemmOp` 输入 fp32/fp16；`TritonLMHeadOp` 的 `forward`/`forward_fp32`/`forward_fp32_prepared` 输入非 BF16（hidden/weight 必须 BF16；输出 dtype 分别为 BF16/FP32） | 抛 `TypeError`/`AssertionError` 等既有契约错误，不静默 cast（注：`SM90LMHeadOp` 源码支持 bf16/fp16/fp32，这是既有契约，不要求它拒绝 fp32；GLM 资格化只走 BF16） |
| shape / device | K 不匹配的权重；`dY` 形状与输出不符；CPU/CUDA 混用；M=0 空形状 | 形状不匹配抛错；CUDA `det_gemm` 与 `SM90LMHeadOp` 空 M 不启动 kernel 并返回正确空形状（既有行为）；Triton 空形状仅记录实测行为，不在本 row 新增承诺；梯度为空/零按既有契约 |
| 非连续输入 | restrided `x` / 非 contiguous 权重 | 既有 `.contiguous()`/布局契约正确，输出与连续输入 raw-bit 相同（A4 restride） |
| 直接 output buffer | SM90 下 `det_gemm_linear(x, W, out=...)` | 抛 `RuntimeError`（既有：仅 cublaslt 支持 direct `out`）；cublaslt 下 inference-only 断言 |
| 扩展 / 硬件 | 无 `_C` / 无 `det_gemm_sm90_compiled()` / 无 `lm_head_sm90_forward` / 非 Hopper 调 `SM90LMHeadOp` | 抛 `RuntimeError`，明确拒绝 naive/cuBLAS fallback（既有消息保持） |
| backend / split | `RL_KERNEL_DET_GEMM_BACKEND` 设为 `splitk`/非法值；`cublaslt_nosplitk` 缺启动 env；SM90 上 `fused_dot=True` | 抛 `RuntimeError`；无静默 fallback |
| prepared 权重 | `TritonLMHeadOp.forward_fp32_prepared` 权重非 contiguous / shape 不匹配 / 带梯度 | 按既有契约抛 `ValueError`/`RuntimeError` |
| 比较器负控制 | `bits_equal` 对单 bit 扰动、`+0/-0`、NaN payload；`_compare_output`/容差对单 ulp/扰动 | 必须判不等；防止恒真门禁 |
| LM padding | 改 padding 行权重后真实列输出不变；padding 列不参与 accuracy | 真实列 raw-bit 不变；padding 列无精度要求 |

#### 4.3.6 既有回归（不得破坏）

- `tests/ops/gemm/test_det_gemm.py`（CUDA/Triton 既有 case、leaf config 表、
  fused/legacy、simulated TP2/8、空 shape、rhs-transposed/db 路径）
- `tests/ops/embedding/test_lm_head.py`、`tests/backends/cuda/test_sm90_linear_wrappers.py`
- `tests/distributed/tp/test_det_gemm_simulated_tp.py`
- `tests/validation/common/test_batch_invariance.py`
- `tests/validation/operators/test_operator_inputs.py`、`test_op_checks.py`、
  `test_forward_invariance.py`、`test_gradient_invariance.py` 中与默认
  维度/OP_SPECS 相关的 CPU 测试
- `python ci/run.py layout -q`（若实现改变 import/路径；本方案默认不改）
- ROCm next：`RLK_REQUIRE_ROCM=1 python -m pytest tests/backends/rocm/test_rocm_mfma_gemm.py -q`
  以及新增/扩展的 GLM shape 参数化

### 4.4 测试矩阵汇总（便于实现与证据核对）

| 矩阵 | 适用对象 | M / variant | 备注 |
| --- | --- | --- | --- |
| 精度 forward+dX | P1–P5 | M ∈ {1, 8, 64, 129, 256, 1024}；seed 123 + 边界第二 seed | `C-SM90-TREE` + `T-TREE`；BF16 输出 `reduction/bfloat16` |
| 精度 forward | P6 CUDA `det_gemm_linear` / Triton `TritonDetGemmOp` | CUDA `C-SM90-TREE` M ∈ {1, 8, 64, 256, 512}；Triton `T-TREE` M ∈ {1, 8, 32, 64} | 全词表 gold 成本受限；Triton 避免逐行 workspace 过重 |
| 精度 dX | P6 CUDA `det_gemm_linear` / Triton `_triton_tree_gemm` | CUDA `C-NAIVE-TREE` M ∈ {1, 8, 64, 256}；Triton `T-TREE` M ∈ {1, 8, 32, 64} | LM dX naive kernel / Triton tree |
| LM head 精度 | `SM90LMHeadOp` | M ∈ {1, 8, 64, 256}；real/padded | forward `C-LMHEAD-BLOCK` + dX `C-NAIVE-TREE` |
| LM head 精度 | `TritonLMHeadOp` | BF16 forward M ∈ {1,8,32,64}；`forward_fp32`/prepared M ∈ {1,8,64,256}；dX M ∈ {1,8,64,256} | BF16 `reduction/bfloat16`；FP32 输出 `forward_accuracy/reduction/float32` (1e-4/1e-4) vs `NativeLMHeadOp.forward_fp32`；dX `gradient_accuracy/reduction/bfloat16` |
| Row invariance | P1–P5 forward+dX | M ∈ M_DECODE_ROWS ∪ M_PREFILL_ROWS（到 4096）；`differing_in_batch` 最多 9 次调用 | `M_DECODE_ROWS=(1,2,8,16,31,32,64,127,128,129)`，`M_PREFILL_ROWS=(256,512,1024,2048,4096)` |
| Row invariance | P6 `det_gemm_linear` | CUDA forward 到 4096、dX 到 256；Triton forward/dX 到 64 | 同上 |
| Row invariance | LM head ops | SM90 M ∈ {1,2,8,16,31,32,64,127,128,129,256}；Triton 全路径（含 P6 T-TREE）M ∈ {1,2,8,16,31,32,64} | 大 M 由 CUDA `det_gemm_linear` 覆盖；Triton 含 BF16 forward、`forward_fp32`/prepared、dX |
| Chunk/reorder/pad | P1–P5 | M ∈ {257, 1024} | helper 内置 chunk/重排/零 pad/随机 pad |
| Chunk/reorder/pad | P6 / LM head | CUDA P6 forward {257,1024}、dX {64,257}；LM head {64,257}（Triton 全路径含 P6 {32,64}） | 边界用例可略超 row-invariance 上限，见 §4.3.2 |
| Restride / repeat | 全部（含 `T-LMHEAD-FP32`） | M=64 | 连续 vs 非连续、repeated run |
| Special values | 小合成形状 | M=5, K=64, N=64 | NaN/±Inf/-0.0 行隔离 |
| Tiling T1 | 仅 `T-TREE`（Triton BF16 tree） | fused False/True；P1–P5 M ∈ {1,8,64,256}；P6/LM M ∈ {1,8,64} | 不含 `T-LMHEAD-FP32`/`T-LMHEAD-BWD-FP32`；`fused_dot=True` 负例 |
| Tiling T2 | Triton leaf kernel | configs 4 种 + ragged 3×37（有效区或零初始化）；K 全 GLM K 集 | CUDA 与 ROCm next；`n_fastest` 布局约定见 T2 |
| Tiling T3 | Triton tree（`T-TREE`） | workspace 超限 M（LM M≥2；O M=64） | 内部切块 vs 显式切块 |
| 列切分 T4 | forward：`C-SM90-TREE`/`T-TREE`/`C-LMHEAD-BLOCK`/`T-LMHEAD-FP32`；dX 输出列：`T-LMHEAD-BWD-FP32`/`C-NAIVE-TREE`（可选 `C-CUBLASLT`） | forward N 2/4 片（SM90 shard N%64=0，P3 用 256+320 或 128+128+128+192）；dX hidden 列 2 片 3072+3072 / 4 片 1536×4；M 小集 {1,8,64}/{1,8}；seed 123 | raw-bit；每次 partial 路径断言 |
| K/N split T5 | tree 路径 `C-SM90-TREE`/`C-NAIVE-TREE`/`T-TREE` | TP2 全部；TP4/TP8 按路径对齐；`C-NAIVE-TREE` LM dX 仅 TP2/TP4（TP8 路径切换排除）；seed 123 | 每次 partial 路径断言；非 tree 路径排除；left-fold/非对齐负控制 |
| Optional T7 | cublaslt_nosplitk（`C-CUBLASLT`） | 精度 + 同 backend 不变性 | 显式启动 env；非 tree，K split 不适用；可标 pending |
| Negative A7 | 全部 | 见 §4.3.5 | 必须 fail-closed |

### 4.5 实现步骤与做/不做

1. **Step 1（实现前置核对）**：确认 `det_gemm_backend()`/SM90 编译标志、
   `_C` 可用 symbol、Triton 版本、GLM 维度与 04 fixture/03 fingerprint 对齐；
   在 H20 上用最小脚本记录 §3.2 的实际路径选择（expected vs actual）。
2. **Step 2（validation 模块与 reference）**：新增
   `ElementSplitTreeReferenceOp`、`glm54_projection.py` 与 CPU 单测；
   `pytest` CPU 部分先绿。
3. **Step 3（harness + CLI + 正负测试）**：实现
   `check_glm54_projection_gemm.py` 与
   `tests/ops/gemm/test_glm54_projection_gemm.py`；用 fake 算子验证失败路径；
   跑 GPU 小集。
4. **Step 4（H20 完整资格化）**：在 1× H20 跑完整矩阵与既有回归，产出
   `reports/experiments/glm54-projection-gemm/h20_qualification.json` 与摘要；
   记录环境、耗时与所有 pending；如发现真实 kernel 缺陷，先最小化复现并
   与 owner 确认是否在本 PR 修复。
5. **Step 5（PR）**：按 §4.6 提交；不把 ROCm、row 14/23/27/28 或整链结论
   写入本 PR 的已完成范围。

**明确不做**：不改 `det_gemm`/`lm_head` kernel；不改 Qwen3 WS1 manifest/默认
维度；不新增 GLM 模型 assembly（归 03/04/29/30）；不实现 LoRA adapter 组合
（归 27）；不实现 vocab-parallel logp（归 28）；不做真实 checkpoint 权重或
整链 parity（归 32/33）；不做性能调优或吞吐宣称（性能记录仅作耗时上下文）。

### 4.6 H20 验证计划（A8）

**目标环境**：1× NVIDIA H20 96GB，SM90；扩展以 SM90/det_gemm 标志编译
（`KERNEL_ALIGN_DET_GEMM_SM90=1`/等价构建开关，具体以仓库 build 文档为准），
Triton 可用。若实际硬件/编译不满足，CLI 必须 fail-closed 并把缺项写入
JSON/PR，不降级到 CPU 或 cuBLAS。

**环境记录字段（JSON `environment` 与 PR body 均包含）：**

- `gpu_name`、`gpu_count`、`compute_capability`（期望 `(9,0)`）、
  `driver_version`（`nvidia-smi`）、`nvcc_version`（`nvcc --version`）、
  `cuda_runtime`（`torch.version.cuda`）、`torch_version`、`triton_version`、
  `python_version`；
- `extension_available`、`det_gemm_sm90_compiled`、`det_gemm_backend_id`、
  `det_gemm_route`（`RL_KERNEL_DET_GEMM_BACKEND` 实际值）、
  `extension_build_flags`（实际生效的 SM90/det_gemm/lm_head 构建开关，如
  `KERNEL_ALIGN_DET_GEMM_SM90`、`KERNEL_ALIGN_FORCE_SM90` 等实际值或构建日志
  摘要）、`TORCH_CUDA_ARCH_LIST` 或编译目标 arch、扩展 build/commit 标识、
  `CUBLAS_WORKSPACE_CONFIG`、`CUBLASLT_WORKSPACE_SIZE`、`RL_KERNEL_MODE`、
  `allow_tf32`（candidate/reference 均 False）、`float32_matmul_precision`、`seed`；
- `git_commit`（完整 SHA）、`work_item=rfc1388-13`、`dimension_source`（Miles
  snapshot 96842d30a508 + RFC #1388 §2）、`hw_role`（1× H20 SM90）；
- 每个测试 batch 的 wall time 与可选 `torch.cuda.max_memory_allocated`（记录
  但不作为通过阈值；避免大张量残留，测量前清缓存）。

**必跑命令（在 PR 与证据中给出实际输出摘要）：**

```bash
# 1) CPU contract / reference / negative tests（可在任意主机）
python -m pytest tests/ops/gemm/test_glm54_projection_gemm.py \
  tests/validation/operators/test_glm54_projection_harness.py -q

# 2) H20 GPU 完整资格化（唯一必跑 GPU 命令，两个 profile 同机运行）
RL_KERNEL_DET_GEMM_BACKEND=sm90 python tools/validation/operators/check_glm54_projection_gemm.py \
  --device cuda --candidate both \
  --output reports/experiments/glm54-projection-gemm/h20_qualification.json

# 3) H20 既有回归（按环境实际执行；记录跳过项）
python -m pytest tests/ops/gemm/test_det_gemm.py \
  tests/ops/embedding/test_lm_head.py \
  tests/backends/cuda/test_sm90_linear_wrappers.py \
  tests/distributed/tp/test_det_gemm_simulated_tp.py \
  tests/validation/common/test_batch_invariance.py -q

# 4) 可选：cublaslt_nosplitk 第二 strict backend（子进程显式启动契约）
CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 \
  RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk \
  python tools/validation/operators/check_glm54_projection_gemm.py \
  --device cuda --candidate cuda \
  --output reports/experiments/glm54-projection-gemm/h20_cublaslt_qualification.json

# 5) 可选：Qwen3 WS1 回归（若环境允许；不满足则如实记录未运行）
python ci/run.py ws1
```

注：命令 4 的 `--candidate cuda` 在 CLI 中按
`RL_KERNEL_DET_GEMM_BACKEND` 解析实际 strict backend，并在 JSON 记录
`det_gemm_backend_id()`；若把 `cublaslt` 作为独立策略，CLI 需在预检中验证
启动 env 契约，不允许未设置时静默回到 SM90。主命令（命令 2）在 H20 上应
以 `RL_KERNEL_DET_GEMM_BACKEND=sm90`（或 `auto` 且实际解析为
`rlkernel.det_gemm.sm90.v1`）运行，不得把 cublaslt 结果混入 SM90 主证据。
命令 5 属于既有 Qwen3 套件，
本 row 不改实现，若时长/硬件不允许记录为 not_run，不替代 H20 证据。

**PR 证据内容（按 issue #1388 §7 与 contributor guide）：**

- PR 标题建议：`[WS1][CUDA][GLM-5.4] projection_gemm: qualify GLM-5.4 projection GEMMs (RFC #1388 row 13)`；
  base `main`；链接 issue #1388；说明 work item 13、目标硬件 1×H20 SM90、
  CUDA first（ROCm pending）。
- 行为变更与层次归属：无 kernel 行为变更（tests/validation/docs）；若发现并
  修复缺陷，单列最小 diff 与原因。
- 环境与版本、命令、结果摘要：
  - 六投影 × M × 路径的 `max_abs/mean_abs/max_rel` 汇总表与通过数；
  - raw-bit 不变性检查项/变体/通过数（mismatches=0/N），含负控制结果；
  - LM real/padded/prepared 结果；
  - 实际 backend/kernel id 与 SM90/naive 路径选择；
  - 未运行/未覆盖项（ROCm、cublaslt 若未跑、full checkpoint/chain、性能）。
- 证据文件路径（例如 `reports/experiments/glm54-projection-gemm/h20_qualification.json`）
  或 PR 附件；注明 commit SHA 与生成命令。
- DCO sign-off（`git commit -s`）；不修改实现代码时仍需 standard PR checklist；
  提交前运行 formatting/pre-commit 与 docs 构建（若新增 docs 页面）。
- 在 PR 中明确：**row 13 的通过不构成整链 WS1 通过**；14/23/27/28/32 仍需各自
  证据。

### 4.7 ROCm next 计划（同一维度表与 harness）

- 目标：ROCm gfx942（MI300X）与 gfx950（MI355X）分别记录；`RLK_REQUIRE_ROCM=1`
  运行，缺硬件时明确 pending，不把 H20 结果当 ROCm 证据。
- 后端：`RL_KERNEL_DET_GEMM_BACKEND=auto` 在 gfx942 默认 `triton_mfma`
  （`CHUNK_K=1024`、`BLOCK_K=64`、`MfmaGemmConfig` 表、`force_split=False/True`
  逐 bit 相等），其他用 `triton_tree`；`det_gemm_linear` 与 input/weight
  gradient 走同一 facade。LM 在 ROCm 的 `lm_head` registry 优先 PyTorch native
  （`NativeLMHeadOp`）与 `TritonLMHeadOp`/`det_gemm` 路径需按实际 dispatch 记录；
  不假设与 CUDA 的 `SM90LMHeadOp` 同实现。
- 复用 `check_glm54_projection_gemm.py` 的维度/M 矩阵与 `batch_invariance` helper；
  精度按 ROCm 已有 MFMA/triton 契约（`tests/backends/rocm/test_rocm_mfma_gemm.py`
  的 FP32 误差口径 + WS1 contract 阈值分别记录），不变性用 raw-bit；覆盖
  `force_split`、config 矩阵、leaf config、行/列/K split、GLM 六个投影与 LM
  投影（`TritonLMHeadOp`/native）。
- 跨平台声明边界：CUDA BF16 tree 与 ROCm MFMA 算术不同，**不声称跨 vendor
  逐 bit 相等**；各自在自己的契约内通过并与各自 FP32 诊断比较。ROCm 证据在
  CUDA PR 合并后另开 PR/阶段提交（或按 owner 排期），不在本 H20 PR 伪造。

---

## 5. 风险、未知点与需确认事项

| ID | 风险 / 未知点 | 当前处理 / 需谁确认 |
| --- | --- | --- |
| **R1** | **K-tree 拓扑不一致**：CUDA SM90 与 `DetGemmTreeReferenceOp` 是 leaf-space 32-wide；Triton `_build_tree_plan` 与 CUDA naive 是 element-midpoint（K=6144→24-wide、K=576→18-wide、K=28672→28-wide、K=154880→18/19-wide）。两者在非 2 的幂 K 上不逐 bit 相等，而 `OP_SPECS` 把 `DetGemmTreeReferenceOp` 统一标为 gold。 | 本方案按实际路径分别使用 leaf-space / element-midpoint gold，不声称跨 backend bit 相等；不修改 kernel。需主人/维护者确认：row 13 是否接受“按实际路径各自资格化”，还是要求先统一 Triton/naive 到 32-wide leaf-space（属后续 kernel 变更，超出 Reuse/qualify）。 |
| **R2** | **LM `dX` 落到 scalar naive fallback**：reduction K=V=154,880 > `TREE_DEPTH=10` 的 32,768 上限，`launch_sm90` 返回 false，`gemm_dispatch` 用 naive scalar kernel（element-midpoint tree、慢）。padded V=155,648 同样 naive。 | row 13 资格化实际 naive 路径（正确性/不变性/gold）并记录实际路径、耗时与拓扑；不把 SM90 fast path 写成覆盖。需确认：接受 naive 路径作为本 row 现状（后续可另开任务扩展 TREE_DEPTH/支持大 K），或要求在实现前修 kernel（则变为非 Reuse 变更）。 |
| **R3** | **WS1 标准已知差异**：`docs/contracts/ws1-numerical-precision-standard.md` §9.2 指出 `det_gemm` 的 BF16 tree merge 未在 `ws1.json` 声明；§9.3 指出 gold 不是 FP32 单次舍入；§9.4 指出 C3/C4 comparator 用 `allclose` 而非 raw-bit。 | row 13 不修改 standard/contract；使用 contract 中的容差数值 + 同拓扑 tree gold + raw-bit `bits_equal`，并在证据里同时报告 FP32 诊断。需主人/维护者确认：是否接受该口径作为 row 13 资格化依据，或先更新契约声明/统一 gold 后再判 row 13 通过。 |
| **R4** | **“LM projection”路径界定**：仓库存在 `SM90LMHeadOp`（WS1 lm_head）、`TritonLMHeadOp`（rollout raw/prepared）、以及 Megatron strict `_DeterministicTPOutputProjection` 用 `det_gemm_linear`；三者算术与用途不同。 | 默认三者都覆盖（A6 + §2.4 各自 gold），并与 row 28 分界：本 row 只到 logits/`dX`，不碰 vocab-parallel reduction。需确认是否全部为 row 13 必须项，还是只要求 `SM90LMHeadOp`/训练路径。 |
| **R5** | **Padded vocab 155,648 的来源/对齐**：真实 vocab 154,880（Miles `glm5.4-754B.py`/RFC），padded 值 155,648 来自 row 28 的现有 PR 描述；具体对齐规则（按 TP/padding 常量）需以 item 01/03/04 的 config/fixture 为准。 | 本方案在维度表与测试中同时保留两值，只对真实列做精度/不变性；padding 行/列单独隔离检查；`dX` 按 real/padded 各自 gold。实现第一步与 03/04 对账；若 padded 值不同，只更新常量与测试矩阵并在证据中记录。 |
| **R6** | **LoRA rank 16 / alpha 32 与 GEMM 叶子宽度**：GLM 适配目标 q_a/q_b/kv_a/o 使用 rank 16；若用 `det_gemm` 计算 LoRA 上投影（K=rank=16），K%32≠0 会落到 naive scalar 路径（非 cuBLAS），与 DSv4 LoRA 的 rank-align 64 策略不同。 | 本 row 只资格化基座投影与 LM 投影；adapter 组合算术、rank 对齐/填充、`dA/dB` 与 `dX` 合并归 row 27。列为需在 row 27 确认的接口风险（若 row 27 复用本 row 的 GEMM 形状/后端，应复用本报告的后端与拓扑结论）。 |
| **R7** | **`cublaslt_nosplitk` 第二 strict backend**：默认 `auto` 在满足启动 env 时会选 cublaslt（cuBLASLt no-split-K）；其算术与 SM90 tree 不同，且要求进程启动前 env。 | 默认 H20 证据用 `RL_KERNEL_DET_GEMM_BACKEND=sm90`（或确认 `det_gemm_backend_id()`），cublaslt 作为可选 T7 子进程资格化并标 pending/not_run。需确认是否需要把 cublaslt 纳入本 row 必过（若需要，PR 需记录启动 env 并接受两种严格算术分别 gold）。 |
| **R8** | **H20 环境与扩展可用性**：需要 H20 SM90、`KERNEL_ALIGN_DET_GEMM_SM90` 编译产物、Triton 版本；当前设计阶段未运行 GPU。 | CLI 预检 fail-closed；记录设备/driver/CUDA/PyTorch/Triton/扩展标志；若硬件/构建不可用，PR 如实标 pending，不把 CPU 测试当 GPU 证据。 |
| **R9** | **LM head 大 M 成本**：`SM90LMHeadOp` 每 logit 一个 CTA（grid=M·V；V=154,880 时 M≤13,865，padded 时 M≤13,797），`TritonLMHeadOp`/`det_gemm` LM 的 workspace 每行 ~158MB/201MB，M 大时逐行切块，全词表 gold 成本 ∝ M·V·H（若一次保留 leaf-tree 中间张量可达数十 GB，需按行分块 gold）。 | 精度矩阵对 LM 取小 M 子集（§4.4），大 M 用 `differing_in_batch`（最多 9 次调用）覆盖不变性；gold 按行分块并记录峰值显存与 wall time；需确认 M 子集与“精度只在小 M”的口径可接受，或提供专用 H20 时间预算做更大 M gold。 |
| **R10** | **SM90 手写 kernel 没有 tile-size 旋钮**：`BM/BN/BK` 编译期固定；Triton leaf config/fused 与 naive/cublaslt 是当前唯一可变的 tiling/split 变体。 | 本方案把“tiling 变化”落实为 T1–T3、T6 的现有可执行变体（Triton leaf config/fused、M/N/K split、naive fallback、可选 cublaslt），不改 kernel。需确认这是否满足 issue “vary tiling” 的预期；若要求显式 sweep SM90 tile 形状，需要新增 test hook/kernel 改动（超出 Reuse/qualify，另议）。 |
| **R11** | **输入分布与 gold 选择**：使用 `x~N(0,1), W~N(0,0.02), dY~N(0,1)` 与同拓扑 tree gold；04 fixture 或真实权重可能不同（例如 scale、冻结/随机权重、是否有 bias）。 | 实现时优先用 04 fixture 的合成权重/分布；否则使用本节分布并在证据记录；FP32 诊断透明报告，若 04 指定不同分布则重跑对应精度矩阵。需主人确认精度输入口径。 |
| **R12** | **PR 流程与范围**：row 13 已是 In progress（CUDA @Xingkai98）；本轮不得改 GitHub。 | 实现 PR base `main`、一 row 一 PR、链接 #1388、附测试命令/环境/证据与 DCO；ROCm 与下游 row 另开/分阶段。需主人确认何时进入实现与是否先合并 04。 |

---

## 6. 审阅闭环与交付

- 本文档与 `docs/architecture/glm54-projection-gemm-onepager.md` 完成后，按
  review-loop 规则发起独立零上下文审阅（模型 `deepseek-flash`、effort `max`；
  每次新建会话，只给任务要求与以上两个文件，不读仓库代码/测试/git/历史记录）。
- 审阅输出固定格式：`阻断问题 / 非阻断建议 / 结论`（`通过` 或 `需要修改`）；
  每轮原始记录保存于 `reports/experiments/glm54-projection-gemm/reviews/round-NN.md`，
  汇总见 `docs/architecture/glm54-projection-gemm-review-log.md`。
- 最多 5 轮；每轮只修阻断/重要问题并自检全文一致性；若某轮结论为**通过
  （0 阻断）立即冻结并停止**，不把非阻断建议继续改入主稿；若 5 轮仍未闭环，
  停止并如实记录最终状态与遗留阻断。
- 本轮交付物：设计文档（本文件）、一页图、审阅记录与摘要；**不进入实现**，
  待主人确认方案及 §5 待确认项后再开实现 PR。
