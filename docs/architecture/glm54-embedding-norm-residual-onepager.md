# RFC #1388 row 12 · `embedding_norm_residual` One-Pager

> GLM-5.4 文本 decoder 的入口与每层骨架：**embedding lookup · RMSNorm（H=6,144, eps=1e-5）· residual add · cast 点 · packed/padded 不变性 · 梯度进入 adapter 路径**。CUDA first（1× H20 96GB / SM90），ROCm next。

```mermaid
flowchart LR
    subgraph BG["1. 背景 Background"]
        G["GLM-5.4 754B<br/>78 物理层 · 106 slots<br/>28 core layers × 2 visits"]
        E["Embedding 入口<br/>vocab 154,880 · hidden 6,144<br/>BF16 · untied LM head"]
        N["RMSNorm 高频 reduction<br/>H=6,144 · eps 1e-5<br/>Qwen3 基线是 4,096 / 1e-6"]
        R["Residual + cast 点<br/>pre-norm decoder layer<br/>LoRA rank 16 / alpha 32"]
        P["Packed / padded RL 布局<br/>同 logical token 必须<br/>逐 bit 一致"]
        G --> E --> N --> R --> P
        P --> GOAL["WS1 严格口径<br/>BF16 执行 · FP32 累加<br/>TF32 off · layout bitwise"]
    end

    subgraph TASK["2. 具体任务 Task（issue row 12）"]
        T1["A1 Embedding lookup<br/>GLM 词表/边界/非法 id<br/>BF16 精确行拷贝 + FP32 golden"]
        T2["A2 RMSNorm epsilon<br/>H=6,144 · eps=1e-5<br/>位置/单次 BF16 cast/权重 dtype"]
        T3["A3 Residual add & cast 点<br/>投影→BF16→residual<br/>LoRA epilogue 单次 cast"]
        T4["A4 Packed vs padded<br/>forward/gradient 逐 bit<br/>padding 不污染 active"]
        T5["A5 梯度进入 adapter 路径<br/>WS1 C4 adapters + LoRA A/B<br/>冻结 base/norm/embedding"]
        T6["A6 H20 证据 + PR<br/>设备/driver/PyTorch/CUDA 记录<br/>ROCm 另列 pending"]
    end

    subgraph PLAN["3. 方案 Plan"]
        REUSE["Reuse / qualify（不新写 kernel）<br/>RMSNormCuda · RMSNormCudaOp<br/>SM90EmbeddingOp · canonical ops<br/>Native gold references"]
        MOD["新增 rl_engine/models/glm_loop/<br/>embedding_norm_residual.py<br/>glm54_embedding / rms_norm /<br/>residual_add / layer_shell"]
        CAST["冻结 cast 表<br/>E[id] → BF16<br/>RMSNorm (x·r)·w → BF16<br/>BF16(FP32(h)+FP32(delta))<br/>LoRA BF16(FP32(base)+scale·delta)"]
        TEST["tests/models/glm_loop/<br/>test_embedding_norm_residual.py<br/>正例 + 负例 + 敏感度<br/>canonical logical keys"]
        H20["H20 资格<br/>KERNEL_ALIGN_FORCE_SM90=1<br/>check_operator rms_norm / embedding<br/>真实 6,144 × 154,880"]
        PR["PR base main · one row one PR<br/>[WS1][CUDA][GLM-5.4]<br/>embedding_norm_residual: ...<br/>(RFC #1388 row 12)"]
        REUSE --> MOD --> CAST --> TEST --> H20 --> PR
    end
```

## 1. 背景 Background

- **RFC #1388** 要在 GLM-5.4 上验证 SGLang 与 Megatron/Miles 的 response logprob 逐 bit 复核；**WS1** 覆盖固定 layout 的确定性算子与 text decoder。row 12 是 **WS1 P1 · Reuse / qualify**，依赖 row 03（106 slot 指纹）与 row 04（15 层 fixture / tiny CPU reference），Owner `CUDA @Xingkai98`，目标硬件 1× H20 96GB / SM90。
- **为什么是入口/骨架**：embedding 是 token 进入隐藏空间的唯一入口（`[154,880, 6,144]` BF16，与 LM head 不共享）；RMSNorm 在每层两次 + final norm，被两次 visit 的核心层共享，**epsilon 是 GLM 特有的 `1e-5`**（现有 Qwen3 基线 4,096 / `1e-6`，DSv4 `rmsnorm_residual` 冻结 `1e-6`，row 22 damp gate 又是 `finfo(dtype).eps`）；residual add 与 cast 点决定 BF16 字节；packed/padded 是 RL 常态；LoRA（rank 16 / alpha 32）只训练 attention 与 dense/shared MLP，冻结 embedding/norm/base，因此必须验证“梯度进入 adapter 路径”。

## 2. 具体任务 Task

| 验收点 | 口径 |
| --- | --- |
| **A1 Embedding lookup** | `glm54_embedding` 复用 `SM90EmbeddingOp` / `NativeEmbeddingOp` / `canonical_embedding`；id ∈ `[0, 154,880)`，`0` / `154,879` / 重复 / 边界；BF16 输出逐 bit 等于表行，FP32 golden 无损耗；非法 id（`-1`, `154,880`, `155,647`）、非整型、错误 shape/dtype 拒绝 |
| **A2 RMSNorm epsilon** | `glm54_rms_norm`（H=6,144, eps=1e-5）复用 `RMSNormCuda` / `RMSNormCudaOp` / `canonical_cuda_rmsnorm`；公式 `y = BF16((FP32(x) * rsqrt(mean(x²)+1e-5)) * FP32(w))`，`(x*r)*w` 单次 BF16 舍入；具体敏感向量 `x=1e-3` 常数行（`mean≈1e-6`，gold `y≈0.3015`，`eps=1e-6` 差 `≈0.4056`，错误公式差 `≈0.6886`，均远超 reduction 阈值 `≈0.056`）；BF16/FP32 权重；`mask` 与 canonical `keys=-1` 的 padding 语义分别测试 |
| **A3 Residual add & cast 点** | `glm54_residual_add`：`BF16(FP32(h) + FP32(delta))` 单次舍入；`glm54_layer_shell` 注入 `attn_fn`/`mlp_fn`（必须是 BF16，FP32 直接拒绝），冻结两层 `norm→projection→residual`；可区分 cast 序列：`hidden=1.0` 两次 delta `2^-8` → 逐层 BF16 得 `1.0`，错误 FP32 residual 累加得 `1.0078125`；cast 表覆盖 embedding、RMSNorm、投影输出、residual、LoRA epilogue、final norm、LM head；row 22 damp gate 单独归 row 22 |
| **A4 Packed vs padded** | canonical / packed / padded_left / padded_right / permuted / chunked 对同一逻辑 token 集合：forward 与 per-token 梯度 **bitwise（atol=0, rtol=0）**；`dweight` 用 `canonical_cuda_rmsnorm` / `canonical_embedding` 的 logical keys（padding 全列 `-1`）折叠后逐 bit；padding 行不污染 active；单次调用内重复 active key 由 wrapper 拒绝，跨 chunk/visit 的 keys 必须不重叠划分（session 本身不查重）；全 padding 拒绝；NaN padding 行在 canonical 路径排除、直接 mask 路径保留 IEEE 语义并写明 |
| **A5 梯度进入 adapter 路径** | (a) WS1 C4：`embedding` (`dweight`)、`rms_norm` (`dx`,`dweight`) 的 accuracy + invariance；`residual_add` 为 `torch.add` pass-through（`elementwise_inventory`）。(b) LoRA（rank 16 / alpha 32）核心用测试内 test-only 纯 PyTorch helper（**非生产代码**；反向 `dh` 保持 FP32（Option A：仅 `h` 的 `_bf16_ste` 关闭 grad 舍入，`y_base`/最终 `y` 保持默认 `round_grad=True`，候选/`dsv4-lora-v1` 全路径不在 `dh` 上再舍入）；**不依赖 DeepGEMM**；`deepseek_v4.lora`/DeepGEMM 仅可选 cross-check）shape-correct 链：(i) dense/shared MLP `gate/up` 6144→12288/2048 + elementwise stub + `down` 12288/2048→6144 回 residual；(ii) `q_a_proj` 6144→2048 + frozen stand-in 2048→16384 + `o_proj` 16384→6144 回 residual。A/B 梯度有限非零（一般用非零 A/B；zero-init 按数学：`B=0` → `dB≠0, dA=0`，`A=0` → `dB=0, dA≠0`）、vs FP64/FP32 reference；frozen 模式 base/embedding/norm 无 grad；unfrozen 模式 embedding/norm 梯度正确；cast 点 `BF16(FP32(base)+scale*delta)`；**layout 逐 bit 仅用于 row 12 自有 row-wise 路径（embedding/RMSNorm/residual/token-wise stub）与 canonical 参数梯度；LoRA/GEMM 链的 `d_hidden`/`dx`/`dA`/`dB` 用 WS1 容差 + 同输入确定性，不承诺跨 layout 逐 bit**；复合链路 embedding 梯度用 `reduction`，独立 embedding 保持 `elementwise`；row 27 拥有最终 GLM LoRA 梯度合约（Native Miles 经 BF16 autograd 舍入 `dh` 为记录差异）；两 visit 求和归 row 27（两 visit dw 测试用测试专用 `requires_grad=True` 的 norm 权重） |
| **A6 H20 + PR** | H20 记录 GPU/driver/CUDA/PyTorch/Triton/commit/构建 flags；`KERNEL_ALIGN_FORCE_SM90=1` 重建 `_C`；`check_operator --op rms_norm --candidate cuda`（`--normalized-dim 6144 --eps 1e-5`）与 `--op embedding --candidate cuda-sm90`（`--vocab 154880 --normalized-dim 6144`）附结果；WS1 容差来自 `ws1.json`；PR base `main`，one row one PR；核心/GPU 项 0 failed / 0 skipped（DeepGEMM/Triton 仅非核心可选 cross-check，skip 单列记录）；**ROCm 未验证，写 pending** |

## 3. 方案 Plan

```text
现有基线（main @ 8d2aaa3d）
  RMSNorm:  RMSNormCuda / RMSNormCudaOp (csrc/cuda/norm/rmsnorm.cu)
            canonical_cuda_rmsnorm + CanonicalBackwardSession
            NativeRMSNormOp / shape_invariant_rstd (gold; 6144 % 32 == 0)
            Triton RMSNorm (Triton candidate); ROCm shortcut 仅 gfx942 + 2 的幂宽 (H=6144 不支持)
  Embedding: SM90EmbeddingOp (Hopper, _C.embedding_sm90_forward; 反向 BF16 累加需注意)
             TritonEmbeddingOp (FP32 累加); canonical_embedding (FP32 行折叠)
             NativeEmbeddingOp (gold, forward_fp32 无损)
  Residual:  torch.add pass-through（elementwise_inventory residual_add pass）
  Cast 约定: Qwen3 reference: hidden + projected.to(hidden.dtype); LoRA lora_apply 同公式
  缺口:      main 没有 glm_loop 包；没有 6144/1e-5、packed/padded、residual shell、adapter 梯度测试
```

**新增与边界**
- 新增 `rl_engine/models/glm_loop/embedding_norm_residual.py`：常量/`Glm54NormResidualSpec`；`glm54_embedding`、`glm54_canonical_embedding`、`glm54_rms_norm`、`glm54_canonical_rms_norm`、`glm54_residual_add`、`glm54_layer_shell`。**只编排现有算子，不改共享 kernel/contracts**；row 04 合入后改用其 config/fixture 单一来源。
- 新增 `tests/models/glm_loop/test_embedding_norm_residual.py`：CPU reduced 逻辑 + `H=6144` 小行 + H20 真实 `[154880, 6144]`；正例/负例/敏感度/layout 矩阵/canonical 多 use。
- **接口边界**：row 03 slot map、row 04 fixture/tiny reference、row 13 GEMM/投影 cast、row 22 damp gate（`finfo(dtype).eps`）、row 23 MLP、row 27 两 visit 共享 adapter 梯度、row 28 final norm/LM head；不越界、不复制既有文件/常量（row 04 合入后以单一来源去重）。
- **H20 证据**：CPU 测试 → 构建 `_C`（`KERNEL_ALIGN_FORCE_SM90=1`）→ 符号检查 → H20 pytest（核心/GPU 项 0 failed / 0 skipped；仅非核心可选依赖 skip 单列）+ 两条 `check_operator` → 重复/布局逐 bit → 负例 → 回归；记录峰值显存（BF16 表 1.772 GiB，FP32 gold 3.545 GiB，实际以 `max_memory_allocated/reserved` 记录，H20 96GB 充裕）。
- **PR**：base `main`；标题 `[WS1][CUDA][GLM-5.4] embedding_norm_residual: ... (RFC #1388 row 12)`；body 顶部 `Refs RL-Align/RL-Kernel#1388 (row 12 embedding_norm_residual)` 与 Labels；附命令、结果、硬件、未运行项（ROCm / 完整 106-slot 链 / 跨引擎 parity）。

**关键风险 / 待主人确认**（详见设计文档 §6）
1. row 04 设计文档已存在（只读参考）但实现未落地：15-layer 保持 `H=6144/vocab=154880`，tiny reference 为 `H=64`；padded layout/logical key schema 与常量单一来源需对齐（官方 config pad id 为 `154820`）。
2. GLM-5.4 的 residual/投影/LoRA cast 与 norm weight dtype 需用上游 Miles/SGLang 参考在 H20 上确认（方案按 WS1/Qwen3 约定暂冻结）。
3. `SM90EmbeddingOp` 直接反向按 BF16 累加 vs canonical/Triton FP32 累加；训练/资格路径选择需确认。
4. “adapter path” 两层含义与 row 27 边界、`dA/dB` 不承诺 layout bitwise；row 12 已确认 Option A（反向 `dh` 保持 FP32，对齐 `dsv4-lora-v1`）与 test-only LoRA helper，最终 GLM LoRA 梯度合约归 row 27（Native Miles 经 BF16 autograd 舍入 `dh` 为记录差异）。
5. Padding 非有限值（`NaN*0=NaN` vs canonical keys=-1）、T=0/全 padding 行为（embedding 支持空；RMSNorm/shell fail-closed）。
6. ROCm 现状（gfx942 + PyTorch 2.12 + H 为 2 的幂）不覆盖 H=6144，本行不声称 ROCm，row 50/后续承接。

**路径**
- 设计文档：`docs/architecture/glm54-embedding-norm-residual-design.md`
- 一页图：`docs/architecture/glm54-embedding-norm-residual-onepager.md`
- 审阅记录与摘要：`reports/experiments/glm54-embedding-norm-residual/reviews/summary.md`
