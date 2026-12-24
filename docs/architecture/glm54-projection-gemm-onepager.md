# RFC #1388 · row 13 `projection_gemm` One-Pager

> GLM-5.4 六个投影（Q-A/B、KV-A/B、O、LM）在 H20 CUDA 上的 **WS1 维度资格化**：
> 复用既有 `det_gemm` / `lm_head`，验证输出、输入梯度、batch rows 不变性、
> tiling / split policy 与 LM padded vocab；**CUDA first，ROCm next**。

```mermaid
flowchart LR
    subgraph BG["1. 背景 Background"]
        G1["GLM-5.4 754B<br/>78 物理层 · 106 slots<br/>hidden 6,144 · 64 heads"]
        G2["MLA 低秩投影<br/>Q rank 2,048 · KV rank 512<br/>QK 192+64 · V 256"]
        G3["vocab 154,880<br/>(padded 155,648)<br/>untied LM head"]
        S["WS1 目标<br/>固定 layout BF16<br/>rollout ↔ trainer 逐 bit"]
        G1 --> S
        G2 --> S
        G3 --> S
        S --> P["projection GEMM 必须<br/>在 GLM 维度上 qualified"]
    end

    subgraph TASK["2. 具体任务 Task（issue row 13）"]
        T1["6 个 projection<br/>Q-A · Q-B · KV-A · KV-B<br/>O · LM"]
        T2["Vary batch rows M<br/>decode / prefill / 边界"]
        T3["Vary tiling & split policy<br/>Triton leaf/fused · K/N split<br/>naive fallback · 负例"]
        T4["Compare intermediate outputs<br/>+ input gradients dX"]
        T5["WS1 精度口径<br/>reduction bf16 容差<br/>invariance raw-bit"]
        T6["H20 96GB SM90<br/>CUDA first · ROCm next"]
    end

    subgraph PLAN["3. 方案 Plan"]
        D["维度表 pinned 来源<br/>Miles 96842d30 + RFC §2<br/>与 04 fixture 对账"]
        R["复用 main 基线<br/>det_gemm / SM90 TMA tree<br/>Triton tree · SM90LMHead<br/>TritonLMHead · Native gold"]
        H["新 validation harness<br/>glm54_projection.py<br/>ElementSplitTreeReferenceOp<br/>check_glm54_projection_gemm.py"]
        V["矩阵<br/>accuracy (output + dX)<br/>row/chunk/pad raw-bit (bits_equal)<br/>tiling/split 正反例<br/>LM real/padded"]
        E["H20 证据 JSON + PR<br/>device/driver/CUDA/PyTorch/Triton<br/>commands · results · pending"]
        D --> R --> H --> V --> E
    end

    BG --> TASK --> PLAN
```

## 1. 背景 Background

- GLM-5.4 是 754B 模型（78 物理层 → 106 execution slots，hidden 6,144、64 heads、
  vocab 154,880），MLA 用低秩投影：**Q-A** `6144→2048`、**Q-B** `2048→16384`
  （`64×(192+64)`）、**KV-A** `6144→576`（`512+64`）、**KV-B** `512→28672`
  （`64×(192+256)`）、**O** `16384→6144`，加 **LM** `6144→154,880`（padded
  `155,648`，untied，无 bias）。LoRA 配方为 rank 16、alpha 32，适配
  q_a/q_b/kv_a/o；`kv_b`、LM、indexer、router、gate 冻结。
- RFC #1388 的 WS1 要求固定 layout 下 rollout 与 trainer 的可复现性；投影 GEMM
  是每层最频繁的算子。现有 `det_gemm` 仅围绕 Qwen3-8B（hidden 4096、vocab
  151,936）资格化，**GLM 的 6,144 hidden、MLA 低秩宽度、154,880 vocab 尚未覆盖**。
- row 13 是 row 14（MLA/RoPE）、23（dense/shared MLP）、27（adapter 梯度）、
  28（vocab selected logp）的前置投影基础；性质为 **Reuse / qualify**，默认不改
  kernel。

## 2. 具体任务 Task

| 验收 | 口径 |
| --- | --- |
| **投影维度** | 6 个 projection 全部按 §2.2 表：`[N,K]` 权重（HF/Megatron native）、`[M,K]→[M,N]` 输出、`dX [M,K]`；无 bias；BF16 输入 / FP32 累加 / BF16 输出 |
| **中间输出 + 输入梯度** | 每个 projection 比较 forward 输出与 `dX`；上游梯度为随机 BF16（非全 1）；`dW` 非本 row 必过项（基座冻结，adapter 梯度归 row 27） |
| **WS1 精度** | 执行 BF16、参考/累加 FP32、TF32/autocast 关闭；阈值只从 `ws1.json` 读取：BF16 输出路径 `forward_accuracy/reduction/bfloat16` (`atol=5e-2, rtol=2e-2`)、`gradient_accuracy/reduction/bfloat16` (`atol=1e-1, rtol=2e-2`)；FP32 输出路径 `TritonLMHeadOp.forward_fp32/prepared` 用 `forward_accuracy/reduction/float32` (`atol=1e-4, rtol=1e-4`) vs `NativeLMHeadOp.forward_fp32`（输入 BF16）；`det_gemm` 实际为 FP32 叶子 + BF16 tree 节点舍入（§2.4/R3） |
| **不变性** | 输出与 `dX` 的每一行在 M / chunk / reorder / padding / restrided 下 **raw-bit 相同**（`bits_equal`，区分 `+0/-0` 与 NaN payload，支持 float32/bf16，不用 `allclose`） |
| **batch rows** | `M_DECODE_ROWS={1,2,8,16,31,32,64,127,128,129}`，`M_PREFILL_ROWS={256,512,1024,2048,4096}`；LM 精度取小 M 子集（全词表 gold 成本 ∝ M·V·H），大 M 用 `differing_in_batch` 覆盖不变性 |
| **tiling / split** | Triton leaf config 与 fused/legacy 调度 raw-bit 相等；N 列切分（SM90 shard `N%64=0`）、tree 路径 K/N split TP2（TP4/8 按 topology；`C-NAIVE-TREE` LM dX 仅 TP2/TP4，TP8 路径切换排除）raw-bit 相等；非 tree FP32/block 路径 K split 不适用；非对齐/left-fold 必须判不等（负控制）；未知 split/backend fail-closed |
| **LM 专项** | `det_gemm_linear` 训练投影 + `SM90LMHeadOp` + `TritonLMHeadOp`（BF16/FP32/prepared）；real 154,880 与 padded 155,648；forward 真实列 real↔padded raw-bit 相等；`dX` 按 real/padded 各自 reduction gold；prepared↔unprepared raw-bit 相等；padding 列不参与精度 |
| **硬件/阶段** | 目标 **1× H20 96GB / SM90**；CUDA first（`cuda` + `triton` profile 同机）；ROCm gfx942/gfx950 next，单独证据，不声称跨 vendor 逐 bit |
| **负例** | dtype/shape/device 拒绝；CUDA 空 M=0 返回空形状不启动；非连续输入；SM90 `det_gemm_linear(out=...)` 拒绝；缺扩展/SM90 symbol/非 Hopper 拒绝；cublaslt 缺启动 env 拒绝；比较器单 bit 扰动负控制 |

## 3. 方案 Plan

- **基线事实（重要）**：`det_gemm` 用 BF16 K-tree（叶子 32 或 element-midpoint
  ≤32，节点 BF16 舍入），不是单次 FP32 舍入；CUDA SM90 与既有
  `DetGemmTreeReferenceOp` 为 **leaf-space 32-wide**；Triton 与 CUDA naive 为
  **element-midpoint**（K=6144→24-wide、K=576→18-wide、K=154880→18/19-wide），
  非 2 的幂 K 上两者不逐 bit 相等。**LM `dX` 的 reduction K=154,880 >
  `TREE_DEPTH=10` 上限 32,768**，在 H20 上自动落到 naive scalar fallback（仍严格
  确定，非 cuBLAS），需要 element-midpoint gold 并单列风险。
- **按路径选 gold**（路径 ID 见设计 §2.4）：`C-SM90-TREE`（SM90 leaf-space）
  用既有 `DetGemmTreeReferenceOp`；`C-NAIVE-TREE`（LM dX）与 `T-TREE`
  （Triton tree）用新增 `ElementSplitTreeReferenceOp`；`C-LMHEAD-BLOCK`
  （`SM90LMHeadOp.forward`）与 `T-LMHEAD-FP32`（`TritonLMHeadOp.forward_fp32`/
  prepared，输出 FP32）用 `NativeLMHeadOp.forward_fp32`（前者 BF16 容差，后者
  FP32 `1e-4/1e-4`）；`T-LMHEAD-BWD-FP32`（`TritonLMHeadOp.backward` dX，
  FP32 单次舍入）用 `NativeLMHeadOp` FP32 VJP；`TritonLMHeadOp` BF16 forward
  用 element tree。各路径同时记录 FP32 参考诊断，门禁使用对应同拓扑 gold +
  WS1 contract 容差；**tree aligned K/N split 正例只适用于 tree 路径**，
  非 tree FP32/block 路径由行/列/重复不变性覆盖。不声称 CUDA vs Triton 跨
  backend 逐 bit 相等。
- **改动（默认无 kernel 改动）**：
  - `rl_engine/reference/gemm/det_gemm.py`：新增独立 `ElementSplitTreeReferenceOp`
    （element-midpoint K-tree reference）；
  - `rl_engine/validation/operators/glm54_projection.py`：GLM 维度常量、投影表、
    M/seed/输入构造与 gold 选择；
  - `tools/validation/operators/check_glm54_projection_gemm.py`：**唯一必跑 GPU
    资格化命令**（输出 JSON 证据：环境、accuracy、invariance、tiling/split、
    LM real/padded、负例、pending）；
  - `tests/ops/gemm/test_glm54_projection_gemm.py` +
    `tests/validation/operators/test_glm54_projection_harness.py`：CPU 合约/参考/
    负例 + GPU 小集 smoke；重矩阵只在 CLI；
  - 实现 PR 时更新 `docs/operators/det-gemm.md`、`lm_head.md` 的 GLM
    qualification 小节。
- **复用既有代码**：`det_gemm_linear` / `det_gemm_linear_input_gradient` /
  `DetGemmOp`；`SM90LMHeadOp`、`TritonLMHeadOp`、`NativeLMHeadOp`；
  `validation/common/batch_invariance.py`（`bits_equal`、`RowwiseCase`、
  `differing_*`）；`contracts/numerical.py`、`ws1.json`、`accelerator.py`。
  不修改 Qwen3 WS1 manifest / 默认维度（不污染既有 Qwen3-8B 资格化）。
- **H20 验证**：`RL_KERNEL_DET_GEMM_BACKEND=sm90 python tools/validation/operators/check_glm54_projection_gemm.py
  --device cuda --candidate both --output reports/experiments/glm54-projection-gemm/h20_qualification.json`
  + 既有 det_gemm/lm_head/SM90/batch_invariance 回归；记录 GPU、driver、CUDA
  runtime、PyTorch、Triton、Python、扩展 SM90 标志、环境变量、git SHA；ROCm/
  未执行项列 pending。PR base `main`，链接 issue #1388，附命令/结果/环境/证据
  与 DCO，明确 row 13 通过不代表整链 WS1 通过。
- **待主人/维护者确认**：R1 按路径分别 gold 还是统一 32-wide tree；R2 接受 LM
  `dX` 的 naive fallback 还是先扩 SM90 K 上限；R3 WS1 标准 §9.2–9.4 的
  det_gemm 例外/comparator 口径；R4 LM projection 必须覆盖哪些实现路径；R5
  padded vocab 155,648 与 04 fixture 对齐；R6 LoRA rank 16 与 row 27 边界；
  R7 `cublaslt_nosplitk` 是否需要纳入必过；R8 H20 环境与扩展可用性；R9 LM
  小 M 精度子集；R10 SM90 tile-size 无运行时旋钮的 tiling 范围；R11 输入分布；
  R12 实现排期与 04 依赖。

---

**审阅状态**：本一页图与
[`glm54-projection-gemm-design.md`](glm54-projection-gemm-design.md) 一起进入
零上下文独立审阅（`deepseek-flash` / effort `max`）；通过后冻结并交主人确认，
确认前不进入实现。审阅记录见
[`glm54-projection-gemm-review-log.md`](glm54-projection-gemm-review-log.md)。
