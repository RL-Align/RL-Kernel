# RFC #1352 row 12 · `attention_fa4` One-Pager

> Wan 2.1/2.2 strict attention on FlashAttention 4 CuTe：**non-causal self / cross attention + deterministic backward + bitwise repeat/batch invariance + H20 timing/peak memory**。

```mermaid
flowchart LR
    subgraph BG["1. 背景 Background"]
        W1["Wan2.1-T2V-1.3B<br/>12 heads · width 1536 · 9,360 / 32,760 video tokens"]
        W2["Wan2.2-TI2V-5B<br/>24 heads · width 3072 · 2,640 video tokens"]
        STRICT["Strict profile 目标<br/>rollout ↔ trainer velocity/logprob<br/>逐 bit 一致"]
        W1 --> STRICT
        W2 --> STRICT
        STRICT --> ATTN["Attention 必须走<br/>RL-Kernel strict operator<br/>不能 silent fallback"]
    end

    subgraph TASK["2. 具体任务 Task（issue row 12）"]
        T1["non-causal self-attention<br/>12 / 24 heads"]
        T2["cross-attention<br/>512 / 1,024 text tokens"]
        T3["strict FA4 core<br/>deterministic backward"]
        T4["校验 out + dQ/dK/dV<br/>exact repeats · alone = in batch"]
        T5["报告 32,760 tokens<br/>time + peak memory"]
        T6["拒绝 split-KV on<br/>拒绝 nondeterministic backward"]
    end

    subgraph PLAN["3. 方案 Plan"]
        WRAP["WanAttentionFA4 wrapper<br/>BSHD BF16 · H∈{12,24} · D=128<br/>causal=False · scale=1/√128"]
        GUARD["fail-closed 守卫<br/>num_splits=1 · deterministic=True<br/>split_kv=disabled · no fallback"]
        CORE["StrictFlashAttention4Core<br/>num_splits=1 · deterministic=True<br/>FP32 accum · final downcast"]
        FA4["FA4 CuTe<br/>flash_attn.cute.interface<br/>或 vllm compat"]
        TESTS["tests/ops/attention/<br/>test_wan_attention_fa4.py"]
        BENCH["benchmarks/operators/attention/<br/>benchmark_wan_attention_fa4.py<br/>H20 96GB SM90"]
        PR["PR: test-wan · [WS1][CUDA][Wan]<br/>attention_fa4: ... (RFC #1352 row 12)<br/>Labels: Wan, multimodal, new-model, WS1, platform: cuda, needs-gpu-ci"]
        WRAP --> GUARD --> CORE --> FA4
        WRAP --> TESTS
        TESTS --> BENCH
        BENCH --> PR
    end
```

## 1. 背景 Background

- Wan 2.1/2.2 DiT block 中 attention 是计算/显存热点：**self-attention** 对视频 tokens（1.3B 9,360 / 32,760；5B 2,640），**cross-attention** 对 text tokens（512 / 1,024）；Wan 使用 **12 / 24 heads、head_dim 128、BF16、MHA（无 GQA）**。
- 语义固定：**non-causal**、无 mask / dropout、`scale = 1/√128`；Q/K 已由 row 06 RMSNorm、self-attn 另由 row 05 RoPE 处理；输出布局 BSHD。
- RFC #1352 的 strict profile 要求同一执行 profile 下 rollout 与 trainer **逐 bit 一致**，不能静默回退到 SDPA/vendor 路径。现有 `StrictFlashAttention4Core` 提供 strict FA4 CuTe 路径，但 H3 wrapper 限制为 H3 heads 且要求 `Sq == Skv`；Wan 的 cross-attention 需要 `Sq != Skv` 与 12/24 heads。

## 2. 具体任务 Task

| 验收项 | 口径 |
| --- | --- |
| self-attention | non-causal，`H ∈ {12, 24}`，`Sq = Skv`，tile 边界 + 真实 token 长度 |
| cross-attention | non-causal，`Skv ∈ {512, 1024}`，`H ∈ {12, 24}`，允许 `Sq > Skv` / `Sq < Skv` |
| strict FA4 core | `StrictFlashAttention4Core`，`num_splits=1`、`deterministic=True`、FP32 accum、无 fallback |
| 数值校验 | `out` + `dQ/dK/dV` vs FP32 reference，WS1 `attention` BF16 tier（`atol=5e-2, rtol=2e-2`），输入/梯度在 BF16 cast 前缩放至 reference RMS≈1；32,760 用 query-chunked FP32 reference（chunk=256） |
| 确定性 | **exact repeats**（forward-only + fwd+bwd，原始比特）；**alone vs in batch**（每样本独立 K/V 行，B=1 vs B>1/重排，样本逐 bit 相同） |
| 性能报告 | H20 96GB（SM90）上 32,760 tokens：self 12/24、cross 12/24 × 512/1024；fwd 与 fwd+bwd 时间 + peak memory；记录完整 device/driver/PyTorch/CUDA/FA4 版本 |
| 拒绝路径 | split-KV on（`fixed`/`auto`）与 nondeterministic backward（`deterministic=False` / provenance 不符）必须报错拒绝，无 fallback |

## 3. 方案 Plan

- **新增模块**：`rl_engine/backends/cuda/model_specific/wan/fa4_attention.py`（`WanAttentionFA4` + lazy `attention` / `forward_with_lse` / `readback`）；只复用 `StrictFlashAttention4Core`，不写新 kernel；共享验证 helper `rl_engine/validation/operators/wan_attention_fa4.py` 提供 chunked reference 与 bitwise 比较。
- **输入契约**：`q [B,Sq,H,128]`, `k/v [B,Skv,H,128]`，BF16 CUDA，`H∈{12,24}`，`D=128`，`Hq=Hkv`；内部 `.contiguous()`；输出 BF16 `[B,Sq,H,128]`，保持 autograd。
- **执行流程**：校验 core 静态 strict 配置 → 校验输入 → `core.forward_bshd_with_lse(q,k,v, causal=False, scale=1/√128)` → 校验返回 provenance（core id/schedule、`num_splits=1`、`deterministic_backward=True`、`split_kv` disabled、无 fallback/reference-only）→ 返回 `out`（不 detach）。
- **最小加固**：在 `StrictFlashAttention4Core` 入口加 `_validate_strict_controls()`，并在 Wan wrapper 再做入口 + provenance 双重校验；拒绝 `SplitKVSpec.fixed/auto`、`deterministic=False`、注入错误 core/结果。
- **测试**：`tests/ops/attention/test_wan_attention_fa4.py`（契约/负例、边界/fixture 精度、exact repeats、batch equality；CPU fake op 校验传参 `num_splits=1/deterministic=True/causal=False/pack_gqa=False/return_lse=True`）；唯一必跑 GPU 资格命令 `benchmarks/operators/attention/benchmark_wan_attention_fa4.py --qualify`（32,760 六形状 accuracy + fwd+bwd exact repeat + alone-vs-batch + 5 warmup / 20 timed / 3 rounds median 时间 + 分别 reset 的 `max_memory_allocated/reserved`）。
- **PR**：base `test-wan`；标题 `[WS1][CUDA][Wan] attention_fa4: ... (RFC #1352 row 12)`；body 第一行 `Labels: Wan, multimodal, new-model, WS1, platform: cuda, needs-gpu-ci`；自附测试命令、完整环境与结果。范围外：ROCm（row 31）、I2V image K/V（row 37）、14B 40 heads、block/full-model gate（row 14/15）。

> **待主人/维护者确认**：nondeterministic backward 与 split-KV 的验收口径（配置拒绝 + provenance + 逐 bit 实测）；query-chunked FP32 reference 作为 32,760 精度口径是否接受；A6 共享 K/V 语义边界（仅独立 K/V 行断言逐 bit，共享 leaf 的 dK/dV 为跨样本求和）；模块位置/共享 core 守卫/初始化时机；benchmark 是否只 `B=1`；H20 环境与 FA4 包版本/可用性。
