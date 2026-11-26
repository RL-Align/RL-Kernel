# Ascend rollout attention：paged/dense 布局与 KV cache 更新缺口

Status: **open**
Date: 2026-11-26
Related: [Qwen3 Ascend verl separate_async 讨论稿](2026-11-02-qwen36-ascend-mindspeed-verl-discussion.md)、RL-Kernel Ascend Dense attention（`DeterministicAttentionAscendOp`）

## 问题

Rollout 侧要用与训练相同的 `DeterministicAttentionAscendOp` 做 `RL_KERNEL_ATTENTION_CASE` 的 `R` 时，有两类缺口：

1. **布局（B4 / B5）**：vLLM-Ascend 是 packed + paged KV，仓内 Ascend op 只要 dense `[B,H,S,D]`。
2. **KV cache 更新（B6）**：Ascend 生产 `forward` 里「写 cache」和「attention 算术」绑在同一次调用；A 钩子在 `R` 时整段替换 `forward`，若只换算术、不做 cache 写入，后续步 KV 会缺当前 token。

布局翻译与「先 cache 再算」都是**过渡方案**；长期可通过**扩展/改造算子**（paged/packed 入口、与框架约定的 cache 合同）收窄或消掉。

| 侧 | 布局 |
| --- | --- |
| vLLM-Ascend | packed token `[T, H, D]` + **paged** KV |
| `DeterministicAttentionAscendOp` | dense **`[B, H, S, D]`**（K/V 为 `[B, Hkv, Skv, D]`） |

训练侧（Megatron）没有布局缺口：Q/K/V 已是 dense，直接 `forward_with_lse`；也没有 vLLM paged cache 写入问题。

## 现状（代码事实）

### vLLM-Ascend

- KV cache 默认：`(2, num_blocks, block_size, num_kv_heads, head_size)`（或 `LBHNC`/`HND` 变体）。见 `vllm_ascend.attention.attention_v1.AscendAttentionBackend.get_kv_cache_shape`。
- 寻址：`AscendMetadata.block_tables`、`slot_mapping`、`seq_lens*`、`query_start_loc*`。
- Attention 入参：`query/key/value` 为 `[num_tokens, num_heads|num_kv_heads, head_size]`；生产路径直接调 FIA / `_npu_paged_attention`，**不**物化整段 dense KV。

### RL-Kernel Ascend op

- `rl_engine.backends.ascend.attention.deterministic_attn.DeterministicAttentionAscendOp`
- 校验要求 4-D `[B, H, S, D]`；无 paged / block_table 入口。
- 训练桥：`MegatronAttentionOperator._npu_attention` 直调该 op。

### Rollout 钩子（已完成的 A）

- 已通过 patch `NPUPlatform.get_attn_backend_cls` 将 dense GQA 导到 `RlKernelAscendAttentionImpl`；`R` 进入 `VllmAttentionOperator`。
- `P` → 整段 `AscendAttentionBackendImpl.forward`（含 cache + FIA）；`R` → operator，**不再自动执行**基类里的 `reshape_and_cache` + `forward_impl`。
- **算子侧仍缺 NPU paged/dense 路径与明确的 R 侧 cache 策略**；在补齐 B4–B6 或算子新接口前，真跑 `*/R` 会在 device/布局/缺 cache 更新处失败。

### Ascend 生产 forward 顺序（B6 相关）

`AscendAttentionBackendImpl.forward`（`vllm_ascend.attention.attention_v1`）大致为：

1. 若本步 `key/value` 非 `None`：`reshape_and_cache`（按 `slot_mapping` 写入 paged KV）
2. `forward_impl`：FIA / `_npu_paged_attention` 算术
3. 写回调用方提供的 `output` buffer

Decode 时本步 `key/value` 常为 `None`，只读已有 cache 做算术。没有步骤 1，后续步的 KV 会缺当前 token。

## 过渡做法（B4 / B5 / B6）

若短期必须复用现有 dense 算子：

1. **B4 — paged → dense K/V**  
   按 `block_tables` + `seq_lens` 从 `key_cache`/`value_cache` gather，pad 成 `[B, Hkv, Skv, D]`。  
   Provenance 应标记 `dense_kv_materialized: true`（对比 ROCm 上部分 `direct paged` 路径）。

2. **B5 — packed → batch dense Q（及写回）**  
   用 `query_start_loc` 把 `[T, Hq, D]` 拆成 per-request，pad 成 `[B, Hq, Sq, D]`；算完再按 loc 写回 packed `output`。  
   注意 `Skv`（`seq_lens`）一般 ≥ `Sq`（本步 query 长）；pad 位需 `key_padding_mask` 或等价处理。

3. **B6 — R 路径完整一步：cache + 算术 + 写回**  
   `R` 必须显式覆盖生产 forward 的三件事，不能只调 dense op：
   - **Cache**：本步有新 K/V 时仍按 Ascend 语义写入 paged cache  
   - **算术**：B4/B5 之后调 `DeterministicAttentionAscendOp`（不算 FIA）  
   - **写回**：结果写入已有 `output`（Ascend 要求 buffer 已存在）

   **推荐拆法**：cache 仍调用 Ascend 的 `reshape_and_cache`（或等价官方工具），算术只用 RL-Kernel——「`R` 零依赖 FA」约束的是 fusion **算术**，不禁止复用 cache 写入。  
   **不推荐**：R 时先跑完整基类 `forward`（含 FIA）再改结果；或在 operator 里自写一套易与 HND/C8 等 layout 漂移的 cache 更新。

   **与 B4 的顺序**：必须先写 cache，再 gather。否则 B4 物化的 K/V 缺本步 token。

```text
reshape_and_cache (B6①)
        │
        v
query [T,Hq,D]  --B5-->  Q [B,Hq,Sq,D]
paged kv_cache  --B4-->  K/V [B,Hkv,Skv,D]
                         |
                         v
              DeterministicAttentionAscendOp (B6②)
                         |
                         v
out [B,Hq,Sq,D] --逆B5--> output [T,Hq*D] (B6③)
```

代价：额外显存与带宽；长序列 / 大 batch 下 gather 可能成为瓶颈；且与生产 FIA 的 paged 路径不对等。B6 若漏做 cache，则是正确性错误而不只是性能问题。

## 目标解法（改算子）

用算子能力消掉 B4/B5（或缩到仅薄包装），并理顺与框架 KV cache 的边界，而不是长期依赖 host/device gather + 手工拆 forward：

| 方向 | 说明 |
| --- | --- |
| **Paged / 间接 KV 入口** | Ascend C（或等价）attention 接受 `block_tables` + paged K/V（或 slot 视图），合同仍保持 deterministic / 可记录 backend，与训练 dense 路径在数值合同上对齐（同 prefix → 同输出）。 |
| **Packed / THD 入口** | 接受 vLLM 的 `[T,H,D]` + `cu_seqlens` / `query_start_loc`，避免强制 `[B,H,S,D]` pad。 |
| **Decode 专用路径** | 单 token query + paged KV 的固定归约顺序，避免每步全量 gather。 |
| **Cache 合同** | 明确「谁写 paged KV」：或算子自带与 `slot_mapping` 兼容的写入；或框架约定 R 路径只替换 `forward_impl`、cache 永远留在 Ascend `reshape_and_cache`。后者若做成钩子级拆分，可从结构上消掉 B6 风险。 |

验收仍要求：

- 与训练重算在同一 parameter version 上可对 logprob（Dense 阶段 bit 合同按既有规格）；
- provenance 能区分 `dense_kv_materialized` vs 真 paged 核；
- 缺能力时 fail-closed，不静默落回 `npu_fusion_attention`；
- `R` 下多步 decode 的 KV 与同 token 的生产 cache 语义一致（不被跳过的 `reshape_and_cache` 腐蚀）。

ROCm 上已有「direct paged、无需 dense 物化」的先例（AITER batch-prefill / fixed-paged）；Ascend 应对齐的是**合同与可观测性**，不必复刻 AITER API。

## 并行约束：训推目前都不能开多 TP

**现状（fail-closed）**：Ascend 上 RL-Kernel 严格路径（`R`）**训练与 rollout 均要求 TP=1、CP=1**。框架层把 `tensor_model_parallel_size` / rollout TP 设成 >1 可以启动，一进 strict Ascend 算子或 projection / logp 接线就会报错。

| 侧 | 约束 | 代码事实（摘） |
| --- | --- | --- |
| **训练**（Megatron / MindSpeed 桥） | Attention、FFN、QKV/O 投影、logp 均强制 TP=1（Attention/FFN 另要求 CP=1） | `MegatronAttentionOperator`：`strict Ascend Attention requires TP=1 and CP=1`；`MegatronFFNOperator`：`strict Ascend FFN requires TP=1 and CP=1`；`runtime.py` 中 NPU projection / logp 同样拒 `TP!=1` |
| **Rollout**（vLLM-Ascend） | Attention / FFN / Logp `R` 均强制 TP=1 | `VllmAttentionOperator` / FFN packed / `LinearLogpWrapper.from_local_logits` NPU 分支：`TP!=1` 即报错 |

根因不是「verl 配不了多卡」，而是 Ascend 侧尚无与 CUDA/ROCm 对等的**确定性 TP collective / canonical shard 树**。多 TP 属于后续并行工作项，**不**随 B4–B6 过渡路径自动放开。

`P/P`（纯原生 MindSpeed / vLLM-Ascend、不经 RL-Kernel `R`）不在本门禁内；与训推 `R` 对齐目标无关。

## Rollout FFN（过渡）

与 Attention 不同，FFN **无 paged 布局缺口**。仓内已有 `DetGemmAscendOp` + 分离 `SwiGLUAscendOp`；过渡路径是拼装 + 接线，**不新增 Ascend C kernel**。

| 项 | 做法 |
| --- | --- |
| 算子 | `rl_engine.backends.ascend.ffn`：`det_gemm.linear(gate/up)` → SwiGLU → down；`ops/ffn/qwen3.py` 在 NPU 上绑定该实现 |
| 钩子 | NPU `install_vllm_integration` 调用 `_patch_qwen_ffn`；`VllmFFNOperator` 放行 npu，TP=1 |
| Observer | `register_packed_inference_observer` 在 NPU 上 **no-op**（尚无 ACL-graph custom op）；图捕获就绪后再补回调 |
| 不做（过渡） | `swiglu_packed`、TP>1 collective、ACL-graph custom op |

## Rollout Logp（过渡）

与 FFN 类似：**算子积木已有，缺的是 rollout 接线**；不新增 Ascend C kernel。训练侧 `_patch_npu_logp` 已接；rollout 侧原先 NPU `install` 提前 return，logp 完全未装。

| 项 | 做法 |
| --- | --- |
| 算子 | `FusedLogpAscendOp`（复用已物化 logits）/ `FusedLinearLogpAscendOp`（训侧重算）；`LinearLogpWrapper.from_local_logits` NPU 分支 entrypoint=`ascend_fused_logp_from_local_logits_tp1` |
| LM-head | `_patch_qwen_lm_head_padding` + `_patch_strict_lm_head_linear(det_gemm=DetGemmAscendOp())` |
| Context | `_patch_qwen_compute_logits` 发布 hidden + LM-head shard |
| Sampler | patch `vllm.v1.sample.sampler.Sampler.forward`（`AscendSampler` 继承该类，覆盖 vLLM-Ascend 热路径）；`VllmLogpOperator` NPU 走 `from_local_logits`，不做 CUDA capture / ROCm sparse-nucleus replay |
| 约束 | TP=1；需 `RL_KERNEL_VLLM_REAL_VOCAB_SIZE` / `PADDED_VOCAB_SIZE`；进程需 `RL_KERNEL_VLLM_INTEGRATION=1` |
| 不做（过渡） | TP>1 vocab-parallel logp、Ascend top-p nucleus replay、CUDA capture 路径 |

## 非目标

- 不把 MindSpeed / 生产 `npu_fusion_attention` 记成 RL-Kernel `R`。
- Launch / `RL_KERNEL_VLLM_INTEGRATION` 属进程接线，不属本缺口的算子解法。

## 状态与后续

| 项 | 状态 |
| --- | --- |
| A：Ascend attention 钩子 | 已接（`runtime.py` `_install_ascend_attention_hooks`） |
| B4/B5：rollout 侧 gather/reshape | **过渡已落地**（`VllmAttentionOperator._npu_attention` 按 request gather）；有算子 paged/packed 入口后应删除或降级 |
| B6：R 路径 cache 写入与算术拆分 | **过渡按改法 B 已落地**（operator 内显式 `impl.reshape_and_cache`，再 dense op）；长期仍可改为只替换 `forward_impl` |
| Rollout FFN `R`（TP=1 拼装） | **过渡已落地**（`backends/ascend/ffn` + NPU `_patch_qwen_ffn`；observer no-op） |
| Rollout Logp `R`（TP=1） | **过渡已落地**（NPU install：lm_head padding/det_gemm + compute_logits + `Sampler.forward`；`from_local_logits` → `FusedLogpAscendOp`） |
| 算子：paged / packed / decode 合同 | **open** — 后续 kernel 工作项 |
| 训推多 TP / CP（确定性 collective） | **blocked** — 训练与 rollout 严格路径均 TP=1、CP=1；见上文「并行约束」 |

实现算子或钩子拆分后更新本文：关闭对应 open、写明 backend_id、支持的 layout，以及废弃 B4/B5/B6 过渡路径的条件。多 TP 放开时须同步更新本节与状态表。

