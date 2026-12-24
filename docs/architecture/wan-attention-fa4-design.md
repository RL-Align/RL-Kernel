# Wan 2.1/2.2 `attention_fa4` 方案设计（RFC #1352 row 12）

| 项目 | 内容 |
| --- | --- |
| Issue / Row | [RL-Align/RL-Kernel#1352](https://github.com/RL-Align/RL-Kernel/issues/1352) row **12** `attention_fa4` |
| 负责 / 目标平台 | CUDA @Xingkai98；目标硬件 1× NVIDIA H20 96GB（SM90） |
| 分支 / base | `feat/rfc1352-row12-attention-fa4`，base `origin/test-wan`（当前基线 `dcfea9a2`；row 06 已合并） |
| 分类 / 依赖 | Extend；无前置依赖（`Depends on: —`） |
| 本轮范围 | 方案设计与零上下文审阅（Round 2/3 通过）；实现阶段见 `feat/rfc1352-row12-attention-fa4` |
| 状态 | 方案定稿并进入实现 |

---

## 1. 背景

### 1.1 row 12 要验证什么

RFC #1352 要求 Wan 2.1/2.2 的 strict profile 做到：同一执行 profile 下，rollout 与 trainer 对每个 velocity 与 log-probability **逐 bit 一致**，同时严格算子调用 RL-Kernel 自有实现，不能静默回退到 vendor/框架路径。attention 是 DiT block 中计算与显存开销最大的算子之一，也是 train / rollout 数值一致性的关键路径；因此 row 12 要在现有 strict FA4 core 上把 Wan 需要的 self-attention 与 cross-attention 形状**实现并 qualify**，并给出可复现的 H20 时间与峰值显存数据。

Wan 中 attention 的具体角色（依据 RFC 锁定的 Diffusers v0.43.0 `WanAttnProcessor` / `WanAttention` 与 vLLM-Omni `6039984e` 的 `WanSelfAttention` / `WanCrossAttention`）：

| 模型 | hidden width | heads | head_dim | self-attention `Sq=Skv` | cross-attention `Sq × Skv` | 备注 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Wan2.1-T2V-1.3B | 1,536 | 12 | 128 | 9,360（`wan13-short`） / 32,760（`wan13-long`） | 视频 token × 512 | `text_len=512`；Phase A |
| Wan2.2-TI2V-5B | 3,072 | 24 | 128 | 2,640（`wan5-recipe`） | 视频 token × 1,024 | 5B recipe 用 1,024 text tokens；Phase A |
| 其他 14B 模型 | 5,120 | 40 | 128 | 独立（row 26/36 等） | 独立 | **不在 row 12 范围** |

Wan attention 的数学语义（self 与 cross 都是）：

- **MHA，无 GQA**：`Hq = Hkv = heads`，`head_dim = 128`，BF16 输入，`softmax_scale = 1 / sqrt(128)`。
- **non-causal**：`causal=False`，无 attention mask，无 dropout；Diffusers 使用 `is_causal=False`，vLLM-Omni 也显式 `causal=False`。
- **Q/K 预处理**：Q/K RMSNorm 在 head split 之前对完整 `heads * 128` 宽度做（row 06）；self-attention 另外对 Q/K 做分裂 3D RoPE（row 05）；cross-attention 没有 RoPE（text 侧与 video Q 都不旋转）。这些预处理不属于 row 12，row 12 只接收已经 normalize / rotate 完成的 Q/K 与原始 V。
- **布局**：Diffusers 内部是 `[B, H, S, D]`，vLLM-Omni / Wan block 的 BSND 是 `[B, S, H, D]`；strict FA4 core 同时支持 `[B, H, S, D]` 和 `[B, S, H, D]`，row 12 采用 BSHD（`[B, S, H, D]`）以避免额外 transpose 并直接对应模型层输出。
- **cross-attention 的 K/V 来自 text tokens**：row 12 只覆盖 text cross-attention 的 512 / 1,024 tokens；Wan2.1 I2V 的 image K/V 分支属于 row 37，不在本 row 范围。

### 1.2 为什么需要 row 12（现有能力的缺口）

- `test-wan` 上已有 strict CUDA attention core：`rl_engine/backends/cuda/attention/flash_attn.py` 中的 `StrictFlashAttention4Core`。它绑定 FlashAttention 4 CuTe 接口（`flash_attn.cute.interface`，或 vLLM 兼容的 `vllm.vllm_flash_attn.cute.interface`），固定 `num_splits=1`、`deterministic=True`、`return_lse=True`，FP32 累加、最终写回时 downcast，并且**构造时拒绝任何非 disabled 的 Split-KV 配置**。
- `origin/test-h3` 上有一个 H3 专用薄 wrapper `rl_engine/backends/cuda/model_specific/minimax_h3/fa4_attention.py`（`fa4_attention`），但它要求 Q/K/V **shape 完全相同**、heads 只能是 H3 的 `(56, 28, 14, 7)`，只覆盖 H3 模型；它不在 `test-wan` 上，也不能用于 Wan 的 cross-attention（`Sq != Skv`）与 12/24 heads。
- `test-wan` 上没有 Wan 专用 attention 入口，也没有面向 Wan 的 strict 配置/结果 provenance 二次校验（例如注入错误 core 或错误 provenance 时的 fail-closed）、没有 Wan 形状的确定性/批不变性测试和 32,760-token 的时间/显存 benchmark。
- row 12 是 row 14（Wan block gate）、row 18/19（rollout / training binding）、row 20（VeRL-Omni recipe）的直接前置；row 31 是同一组用例在 ROCm（AITER/CK）上的重认证。因此 row 12 的交付必须是一个可被上层直接调用的、带 provenance 的 strict attention 入口，而不只是一组一次性测试。

---

## 2. 具体任务与验收点（来自 issue row 12）

> 原文：Non-causal self-attention for 12 and 24 heads, and cross-attention with 512 and 1,024 text tokens, on the strict FA4 core with deterministic backward. Check output and all three gradients, exact repeats, and equality alone and inside a batch. Report time and peak memory at 32,760 tokens. A run with split-KV on or a nondeterministic backward is rejected.

逐项拆解为可验证的验收点：

| # | issue 要求 | 验收口径 |
| --- | --- | --- |
| A1 | non-causal self-attention, 12 and 24 heads | BSHD BF16；`H ∈ {12, 24}`，`D=128`，`Sq=Skv`；`causal=False`；`scale=1/sqrt(128)`；无 mask、无 dropout；覆盖 tile 边界与真实 token 长度。 |
| A2 | cross-attention with 512 and 1,024 text tokens | `Q` 为视频 tokens（`Sq ≥ 1`），`K/V` 为 text tokens（`Skv ∈ {512, 1024}`）；`H ∈ {12, 24}`；允许 `Sq != Skv`（包括 `Sq > Skv` 和 `Sq < Skv`）；`causal=False`；同一 scale。 |
| A3 | on the strict FA4 core with deterministic backward | 走 `StrictFlashAttention4Core`；`num_splits=1`、`deterministic=True`、`return_lse=True`、`pack_gqa=False`（MHA）；core 身份为 `rlkernel.attention.flash_attention4.num_splits1.v1`、schedule 为 `single_batch_flash_attention4_num_splits1`；无 fallback、无 reference-only 路径、无 split-KV。 |
| A4 | check output and all three gradients | 对每个形状分别比较 `out`、`dQ`、`dK`、`dV`（candidate BF16 vs FP32 reference），使用 WS1 `attention` 类别的 `forward_accuracy` / `gradient_accuracy` BF16 阈值；输入与输出梯度缩放使 reference 的 RMS 接近 1；全部 finite。 |
| A5 | exact repeats | 同一输入重复执行（forward-only 与 forward+backward）时，`out`、`dQ`、`dK`、`dV` 的**原始比特**完全相同（按 `uint8/uint16` 视图比较，区分 `+0`/`-0`）；同一实例与新建实例都检查。 |
| A6 | equality alone and inside a batch | 对“batch tensor 中每个样本拥有独立 K/V 行”的输入（`k/v` 形状为 `[B, Skv, H, D]`，可以是不同值，也可以是值相同但独立存储的 `repeat`/`contiguous` 副本），单样本 `B=1` 与包含同一样本的 `B>1` batch（及 batch 顺序打乱）比较，该样本的 `out`、`dQ`、`dK`、`dV` 逐 bit 相同；覆盖 self 与 cross。**不**把“真正共享同一存储/参数的 K/V 经 batch 求和后的 `dK/dV`”当作单样本逐 bit 相等（见 §4.4.4 的语义边界）。 |
| A7 | Report time and peak memory at 32,760 tokens | 在目标 H20 上对 32,760-token 的全部 self/cross 形状报告：forward 与 forward+backward 时间、PyTorch `max_memory_allocated` / `max_memory_reserved`；遵循 §6 默认计时协议（5 warmup、20 timed、3 alternating rounds、median）；记录完整设备/驱动/PyTorch/CUDA/FA4 版本。 |
| A8 | A run with split-KV on or a nondeterministic backward is rejected | fail-closed：core 与 Wan wrapper 都拒绝非 disabled 的 `SplitKVSpec`；拒绝 `deterministic=False` / `deterministic_backward != True`；拒绝结果 provenance 中 `num_splits != 1`、`deterministic_backward != True`、`split_kv.actual_split_kv_policy != "disabled"`、`fallback=True`、`reference_only=True`；无静默 fallback；单元测试覆盖负例。 |
| A9 | 数值与逐 bit 范围声明 | 精度阈值来自 `rl_engine/contracts/profiles/precision/ws1.json` 的 `attention` 类（BF16 `atol=5e-2, rtol=2e-2`，forward 与 gradient 独立判断）；逐 bit 结论仅对测试过的一个 GPU 架构、软件版本（含 FA4 package 版本）、checkpoint/layout 和形状成立；CUDA 与 ROCm 是独立 profile。 |

补充口径：

- **attention 不做 pre-rounding FP32 额外检查**：RFC §3 明确 “except attention”；因此只比较 BF16 candidate 与同 BF16 输入的 FP32 reference，不要求再跑一次“无最终 cast”的 attention 检查。
- **不包含**：QKV / output projection（row 07）、Q/K RMSNorm（row 06）、RoPE（row 05）、I2V image K/V 分支（row 37）、整 block / full model 对比（row 14/15）、速度比 verdict（row 21）、ROCm（row 31）。

---

## 3. 现有代码基线与复用分析

基线：`origin/test-wan` @ `dcfea9a2`（与当前分支 HEAD 一致；包含 row 06 合并提交 `#1356`）。

### 3.1 必须复用的核心文件

| 文件 | 现状（基线） | row 12 的使用/改动 |
| --- | --- | --- |
| `rl_engine/backends/cuda/attention/flash_attn.py` | `StrictFlashAttention4Core`：`core_id = rlkernel.attention.flash_attention4.num_splits1.v1`，`strict_schedule = single_batch_flash_attention4_num_splits1`，`backend_id = "flash_attention_4.cute"`；`num_splits = 1`、`deterministic_backward = True`、`fallback = False`、`reference_only = False`；`__init__` 拒绝非 disabled 的 `SplitKVSpec`；`_validate_api` 检查 FA4 CuTe API 签名包含 `softmax_scale, causal, num_splits, pack_gqa, deterministic, return_lse`；`forward_bshd_with_lse` 以 `causal=...` 透传，`causal=False` 时跳过 position 校验，允许 `Sq != Skv`；provenance 导出 core/schedule/backend/api_source/package_version/num_splits/deterministic_backward/split_kv plan/fallback 等。 | **复用为唯一生产核心**；仅增加一层很小的 fail-closed 静态守卫 `_validate_strict_controls()`（见 §4.1），防止绕过 `__init__` 修改实例属性后把 `deterministic_backward`、`num_splits`、`split_kv` 改成非 strict 配置；不改变现有正常调用行为。 |
| `rl_engine/backends/cuda/attention/deterministic_attn.py` | `RLKernelDeterministicAttentionCore` 是 materializing reference core（`reference_only=True`，`production_ready=False`），也拒绝 split-KV。 | 不作为 row 12 生产路径；仅作为基线理解，不引入 fallback。 |
| `rl_engine/contracts/operators/attention.py` | `STRICT_ATTENTION_PRODUCTION_CORE_ID`、`STRICT_ATTENTION_FA4_SCHEDULE_ID`、`SplitKVSpec` / `SplitKVMode`、`AttentionContract` / `AttentionBackendCapability` 等。 | 复用常量/类型做校验；不修改公开 contract 语义。 |
| `rl_engine/contracts/numerical.py` + `rl_engine/contracts/profiles/precision/ws1.json` | `resolve_tolerance(..., judgment, op_class, dtype)`；`attention` 类 BF16 `atol=5e-2, rtol=2e-2`（forward/gradient 各一行），FP32 `1e-4/1e-4`；`arch_overrides.sm90={}`。 | 测试阈值全部通过 `load_contract()` / `resolve_tolerance()` 解析，不手写容差。 |
| `rl_engine/reference/attention/standard_attn.py` | `NativeAttentionOp.forward_fp32`：`[B, H, S, D]`、FP32 计算并返回 FP32；支持 `causal=False`、`key_padding_mask=None`、`Sq != Skv`；内部在 forward 期间禁用 TF32/autocast；无 GQA 时直接 matmul/softmax；PyTorch autograd 可对 `q/k/v` 求梯度。 | 作为 A4 的 FP32 reference；测试 fixture 需在 reference **forward 和 backward 全程**禁用 TF32 与 autocast（`forward_fp32` 只覆盖 forward 的上下文）。 |
| `tests/ops/norm/test_wan_qk_rmsnorm.py` | row 06 的 Wan 测试范式：`pytest.mark.ws1` / `cuda_only`、输入 RMS 归一、FP32 reference、`uint8` 视图逐 bit 比较、用 `resolve_tolerance` 取阈值、负控制。 | 沿用测试组织与精度/比特比较方式。 |
| `tests/backends/cuda/test_flashinfer_pr7_attention.py` | 已有 fake FA4 op 测试：验证 core 固定传 `num_splits=1`、`deterministic=True`、`pack_gqa`、`return_lse=True`，拒绝缺少 strict controls 的 API。 | 作为 core 守卫/负例测试的最近现有测试；可在其中或新 Wan 测试中补充 `deterministic_backward=False` / `num_splits=2` / `split_kv` 动态改写的拒绝测试。 |
| `tools/validation/distributed/ws2_pr7_flashinfer_attention_check.py` | 已有严格 provenance 验收字段：`strict_core_id`、`strict_schedule`、`actual_backend`、`num_splits == 1`、`deterministic_backward is True`、`split_kv` disabled、`fallback is None/False`、`fa_api_source == "flash_attn.cute.interface"` 等。 | 参考其字段口径设计 Wan wrapper 的 provenance 校验与 `readback()`；不修改该 WS2 工具。 |

### 3.2 不直接复用但需说明的现有代码

- `origin/test-h3:rl_engine/backends/cuda/model_specific/minimax_h3/fa4_attention.py`（`fa4_attention`）：H3 专用 wrapper，要求 `q/k/v` 形状相同且 heads ∈ `(56, 28, 14, 7)`，只覆盖 H3；`test-wan` 上没有此文件。按 RFC porting rule，不整体合并 `test-h3`；row 12 在 `test-wan` 上新建 Wan 入口，借鉴其“薄 wrapper + lazy core + `readback()` + provenance”结构，并在 PR 中致谢/说明 prior art。
- `rl_engine/backends/cuda/model_specific/` 目录在 `test-wan` 当前基线尚未创建，但 contributor guide 明确规定 `backends/<platform>/model_specific/<model>/` 用于真正 model-specific 的实现；Wan row 12 的 shape/head 契约与 Wan 绑定直接相关，建议按此约定新增 `wan/` 包。
- 当前工作区为 CPU-only 容器（无 `nvidia-smi` / CUDA 设备），因此本方案不声称已运行 GPU 验证；GPU 证据按 §4.4 在主人的 H20 上执行并记录。

---

## 4. 方案

### 4.1 模块与公开接口

新增（仅实现阶段创建）：

- `rl_engine/backends/cuda/model_specific/wan/__init__.py`
- `rl_engine/backends/cuda/model_specific/wan/fa4_attention.py`

职责：Wan 2.1/2.2 的 non-causal self/cross attention 薄 wrapper，内部只调用 `StrictFlashAttention4Core`；不实现新的 kernel，不做 fallback。

关键常量：

- `CONTRACT = "wan-attention-fa4-v1"`
- `LEGAL_HEADS = (12, 24)`
- `HEAD_DIM = 128`
- `SCALE = 1.0 / math.sqrt(HEAD_DIM)`（即 `1/sqrt(128)`；不接受调用方自定义 scale，避免 profile 漂移）
- `DEFAULT_BACKEND_ID = "flash_attention_4.cute"`

公开接口（同时覆盖上层 row 14/18/19 与测试注入）：

```python
class WanAttentionFA4:
    def __init__(
        self,
        *,
        core: StrictFlashAttention4Core | None = None,  # test-only hook; see boundary note below
        split_kv: SplitKVSpec | None = None,
        deterministic: bool = True,
    ) -> None: ...

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor: ...
    def forward_with_lse(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> DeterministicAttentionCoreResult: ...
    def readback(self) -> dict[str, object]: ...
    @property
    def last_provenance(self) -> dict[str, object] | None: ...
```

- **构造时机**：`WanAttentionFA4.__init__` 默认立即构造 `StrictFlashAttention4Core(split_kv=split_kv)` 并校验静态 strict 配置；缺 FA4 时在构造处即抛 `StrictFlashAttentionUnavailable`（fail fast，与 H3 的 `core()` eager 错误语义一致）。
- **`core` 参数的边界**：`core` 是测试注入 hook（用于 fake op / 坏 core 负例），不是生产配置入口；生产路径使用默认构造或模块级入口。即使注入 core，wrapper 仍执行完整静态字段与返回 provenance 校验；注入对象不能通过伪造 provenance 绕过检查，且被拒绝时不得调用底层 op。
- **模块级 lazy 入口**（与 H3 `fa4_attention` 的调用方式一致，供 block/binding 直接使用；首次调用 `attention()` / `forward_with_lse()` / `readback()` 时才创建默认实例，缺 FA4 时抛 `StrictFlashAttentionUnavailable`；`readback()` 只构造/校验 core、不执行 attention）：

```python
def attention(q, k, v) -> torch.Tensor: ...
def forward_with_lse(q, k, v) -> DeterministicAttentionCoreResult: ...
def readback() -> dict[str, object]: ...
```

#### Tensor contract

| 参数 | 形状 | dtype / device | 要求 |
| --- | --- | --- | --- |
| `q` | `[B, Sq, H, 128]` | BF16，CUDA，同一 device | `B ≥ 1`，`Sq ≥ 1`，`H ∈ {12, 24}`，4-D BSHD；内部 `.contiguous()` |
| `k` | `[B, Skv, H, 128]` | BF16，CUDA，同一 device | `Skv ≥ 1`；`k.shape == v.shape`；与 q 的 `B/H/D` 相同；`Skv` 可等于或不同于 `Sq` |
| `v` | `[B, Skv, H, 128]` | BF16，CUDA，同一 device | 同 `k` |
| `out` | `[B, Sq, H, 128]` | BF16，CUDA | 与 `q` 同形、同 dtype；保持 autograd 图（不 detach / 不 cast） |
| `lse`（仅 `forward_with_lse`） | `[B, H, Sq]` | FP32，CUDA | core 已校验；non-differentiable；不改变 out 的梯度路径 |
| `dQ/dK/dV` | 同 `q/k/v` | BF16 | 通过 `out.backward(grad_out)` 得到；`grad_out` 为 BF16 同形 |

固定语义：

- `causal=False`；无 mask（拒绝任何 padding mask 输入；wrapper 不接受 mask 参数）；无 dropout。
- `Hq = Hkv = H`（Wan MHA）；拒绝 GQA。
- `scale = 1/sqrt(128)`；`pack_gqa=False`；`return_lse=True`；`num_splits=1`；`deterministic=True`。

#### 拒绝规则（fail-closed）

所有错误信息必须点名 `WanAttentionFA4` / 具体操作，不允许静默回退：

1. 输入校验失败：非 4-D、非 BSHD、`H ∉ {12,24}`、`D != 128`、`Hq != Hkv`、`k/v` 形状不一致、batch mismatch、非 BF16、非 CUDA、device 不一致、空序列 → `ValueError`。
2. `split_kv` 非 `None` 且不是 `SplitKVSpec`，或 `split_kv.mode is not SplitKVMode.DISABLED`（`fixed` / `auto`）→ `ValueError`（core 构造时也会拒绝；wrapper 在入口再拒绝一次）。
3. `deterministic is not True`（例如 `False`、非 bool）→ `ValueError`。
4. core 静态配置不合法（见 §4.2 步骤 1）→ `RuntimeError` / `StrictFlashAttentionUnavailable`。
5. 结果 provenance 不合法（见 §4.2 步骤 4）→ `RuntimeError`，**在返回输出前**抛出，不返回任何结果。
6. 缺少 FA4 CuTe 包/接口 → 由 `StrictFlashAttention4Core` 抛 `StrictFlashAttentionUnavailable`，wrapper 不捕获、不 fallback；不得切换到 materializing reference core 或 SDPA。

#### 对共享 `StrictFlashAttention4Core` 的最小加固

在 `StrictFlashAttention4Core` 内部增加 `_validate_strict_controls()`，在 dense `forward_bshd_with_lse`（以及 paged `forward_paged_bshd_with_lse`，保持路径一致）调用 `_op` / `_paged_op` 之前执行：

- `self.core_id == STRICT_ATTENTION_PRODUCTION_CORE_ID`
- `self.strict_schedule == STRICT_ATTENTION_FA4_SCHEDULE_ID`
- `self.num_splits == 1`
- `self.deterministic_backward is True`
- `self.split_kv` 为 `SplitKVSpec` 且 `mode is SplitKVMode.DISABLED`
- `self.fallback is False`、`self.reference_only is False`

不满足时在 launch 前抛错（`ValueError` / `StrictFlashAttentionUnavailable`）。该守卫只收紧已有 strict 不变量，当前所有合法调用方（`strict_runtime.py`、`flashinfer_paged_attention.py`、测试）都满足，不改变正常计算；它直接覆盖“通过构造后改写实例属性或子类化绕过 strict 配置”的路径。若维护者不希望改动共享 core，可等价地只放在 Wan wrapper 中，但需在 PR 中说明；本方案推荐同时保留两层。

### 4.2 执行流程

1. **构造/校验 core**：
   - `split_kv` 为 `None` 时**显式归一化**为 `SplitKVSpec.disabled()` 再传给 core（基线 `StrictFlashAttention4Core` 也将 `None` 视为 disabled，但 wrapper 统一归一化以消除歧义）；校验 `split_kv` 类型与 disabled 状态；`deterministic` 必须为 `True`（严格 `is True`，`bool` 以外的 truthy/整数均拒绝）。
   - 若 `core is None`，在 `WanAttentionFA4.__init__` 立即构造 `StrictFlashAttention4Core(split_kv=split_kv)`（模块级 `attention()` / `readback()` 在首次调用时创建默认实例）；缺 FA4 时立即抛 `StrictFlashAttentionUnavailable`，不延迟到第一次前向之外再静默处理。
   - 校验 core 静态字段：`core_id`、`strict_schedule`、`backend_id`（`flash_attention_4.cute`）、`num_splits == 1`（严格整数，拒绝 `True` 等 `bool` 伪装）、`deterministic_backward is True`、`split_kv.mode is DISABLED`、`fallback is False`、`reference_only is False`、`production_ready is True`、`native_attention_arithmetic is True`。校验发生在调用 core/底层 op **之前**；非法 core 不得触发 op。
   - **接口字段核对（实现前确认）**：基线 `StrictFlashAttention4Core.forward_bshd_with_lse` 的签名为 `(q, k, v, *, causal=True, scale=None, key_padding_mask=None, query_position_ids=None, key_position_ids=None, output_dtype=None)`，返回 `DeterministicAttentionCoreResult(out, lse, provenance)`；其 `lse` 布局为 `[B, H, Sq]`、FP32，`provenance` 已包含 `strict_core_id`、`strict_schedule`、`attention_backend`、`fa_api_source`、`fa_package_version`、`num_splits`、`deterministic_backward`、`split_kv`（`SplitKVExecutionPlan.to_dict()`）、`merge_order`、`accum_dtype`、`downcast_at`、`fallback`、`fallback_reason`、`native_attention_arithmetic`、`production_ready`、`reference_only`。实现第一步先核对实际签名/字段/lse 布局；若不同则修正方案与校验，不绕过或降级。
2. **输入校验与布局**：按 §4.1 tensor contract 校验；`q, k, v = (t.contiguous() for t in (q, k, v))`（仅在需要时产生拷贝；非连续输入也保持 autograd，测试覆盖）。不拆 head、不 reshape、不做 Q/K norm/rope。
3. **调用 strict FA4 core**：
   ```python
   result = core.forward_bshd_with_lse(
       q, k, v,
       causal=False,
       scale=SCALE,
       output_dtype=q.dtype,
   )
   ```
   core 内部传给 FA4 CuTe `flash_attn_func` 的严格参数为：`softmax_scale=1/sqrt(128)`、`causal=False`、`num_splits=1`、`pack_gqa=False`、`deterministic=True`、`return_lse=True`；`q/k/v` 直接是 BSHD，无 transpose 拷贝；返回的 `out` 是 `q.shape` 的 BF16 tensor，`lse` 是 `(B, H, Sq)` 的 FP32 tensor。
4. **结果 provenance 二次校验**（在返回前）：
   - 必填字段存在且类型正确；缺失/畸形字段同样拒绝（不得 `dict.get` 默认通过）。
   - `strict_core_id == STRICT_ATTENTION_PRODUCTION_CORE_ID`
   - `strict_schedule == STRICT_ATTENTION_FA4_SCHEDULE_ID`
   - `attention_backend == "flash_attention_4.cute"`（paged 变体不适用于本路径）
   - `fa_api_source` 为 `flash_attn.cute.interface` 或 `vllm.vllm_flash_attn.cute.interface`；`fa_package_version` 非空（未知时保留 `"unknown"` 并记录）
   - `num_splits == 1`
   - `deterministic_backward is True`
   - `split_kv` 是 dict，且 `requested_split_kv_policy == "disabled"`、`actual_split_kv_policy == "disabled"`、`actual_split_kv_size is None`、`actual_split_kv_count == 1`、`split_kv_fallback is False`、`split_kv_fallback_reason is None`、boundaries 为 `[[0, Skv]]`（完整 KV、唯一 partition）
   - `merge_order == "global_block_index"`、`accum_dtype == "fp32"`、`downcast_at == "final_write"`
   - `fallback is False`、`fallback_reason is None`、`native_attention_arithmetic is True`、`production_ready is True`、`reference_only is False`
   - 不满足任一项则抛 `RuntimeError` 并点名字段，不返回输出。
5. **返回**：`forward_with_lse` 返回 `DeterministicAttentionCoreResult`，其中 `provenance` 合并 core provenance 与 Wan 包装层字段（`contract="wan-attention-fa4-v1"`、`heads`、`q_tokens`、`kv_tokens`、`causal=False`、`scale`、`dtype="bf16"`、`backend_id` 等）；`__call__` / `attention` 返回 `result.out`（保持 autograd）。`readback()` 不执行 attention，仅返回 core 静态身份与严格配置，供 row 27/40 读取。

### 4.3 与其他 row 的接口

- **上游**：row 05 提供 self-attention 的 RoPE Q/K，row 06 提供全宽 Q/K RMSNorm，row 07 提供 Q/K/V/output projection；row 12 不做这些计算，输入已处理好的 Q/K 与 V。
- **下游**：row 14 block gate 直接调用 `WanAttentionFA4`（self `Sq=Skv`、cross `Skv=512/1024`）；row 18/19 binding 使用同一入口并读取 `readback()`/provenance；row 20 recipe 的 strict profile 依赖此入口；row 31 在 ROCm 上用 AITER/CK 重认证相同用例。
- **边界**：I2V 的 image K/V（row 37）不在本接口内；Wan2.2 CFG batch（例如 `B=2`）通过同一入口，只要 `H` 为 12/24；14B 的 40 heads 由 row 26/37/39 处理，不在 row 12 的 `LEGAL_HEADS` 中。

### 4.4 测试设计

新增测试文件：`tests/ops/attention/test_wan_attention_fa4.py`（`pytest.mark.ws1`、`pytest.mark.cuda_only`、skipif 非 CUDA）。另在现有 `tests/backends/cuda/test_flashinfer_pr7_attention.py` 补充 core 守卫负例（或放在新文件里，保持最小改动；设计建议把动态改写 core 的负例放在现有 core 测试旁）。

#### 4.4.1 参考实现与数值口径

- **输入生成**：固定 `torch.Generator(device="cuda").manual_seed(...)`；**所有缩放与标定都在 FP32 生成后、BF16 cast 之前完成**（记录每个 shape 的缩放常数/标定规则；若采用“先生成、测 reference RMS、再重缩放”的方式，重缩放也在 cast 前完成并重新生成 BF16 输入）：先将 Q/K/V 与 `grad_out` 缩放到使 reference 的 `out`、`dQ`、`dK`、`dV` RMS 接近 1，再 cast 为 BF16，使 candidate 与 reference 看到**同一组已量化 BF16 值**。测试内测量并记录实际 RMS；范围失败则调整生成常数或标定缩放，不放松阈值。对 `H=12/24`、`Skv=512/1024` 分别生成，不要用同一随机张量切片复用。**实现补充**：`Sq=Skv=1` 的 self-attention 只有一个 softmax 元素，`dQ/dK` 恒为 0、无法通过缩放达到 RMS≈1；测试对该退化形状断言 `dQ=dK=0`，仅要求 `out/dV` 落在 RMS 区间。
- **FP32 reference（中小形状）**：`NativeAttentionOp().forward_fp32(q_fp32, k_fp32, v_fp32, causal=False, scale=HEAD_DIM**-0.5)`（BHSD；测试将 candidate 的 BSHD 转为 BHSD 后调用）；其中 `q_fp32 = q_bf16.float().detach().requires_grad_(True)` 等。梯度通过 `torch.autograd.grad(out_fp32, (q_fp32, k_fp32, v_fp32), grad_out_fp32)` 得到，其中 `grad_out_fp32 = grad_out_bf16.float()`。fixture 在**整个 forward/grad 计算期间**设置 `torch.backends.cuda.matmul.allow_tf32 = False`、`torch.backends.cudnn.allow_tf32 = False`、`torch.set_float32_matmul_precision("highest")`（若可用；并在 `finally` 恢复原值），并 `with torch.autocast("cuda", enabled=False):`；恢复原值。chunked reference helper 使用同一套 FP32 精度环境。
- **FP32 reference（32,760 大形状，query-chunked）**：为避免显式 `[B,H,Sq,Skv]` 张量（`Sq=Skv=32,760, H=12` 单个 FP32 scores 约 **48 GiB**，`H=24` 约 **96 GiB**，加 softmax/autograd 会超过 H20 96GB），新增一个仅用于测试/资格脚本的 query-chunked FP32 reference helper（放在共享验证 helper 模块，例如 `rl_engine/validation/operators/wan_attention_fa4.py`，不进入生产路径）：按固定 query 行块大小（建议 `chunk=256`，使单块 scores ≤ `24×256×32760×4 ≈ 0.75 GiB`；可按内存调整但须固定并记录）遍历 query 行，逐块在 FP32 上计算 `scores = q_chunk @ k^T * scale`、`softmax`、`out_chunk = probs @ v`，反向按块计算 `dQ` 并在固定块顺序上 FP32 累积 `dK`/`dV`；全程禁用 TF32 与 autocast，使用与 `NativeAttentionOp` 相同的数学定义和同一组 BF16 输入。该 helper 必须先在可完整 materialize 的中小形状上与 `NativeAttentionOp.forward_fp32` 的 `out/dQ/dK/dV` 对拍（**覆盖 self 与 `Sq != Skv` 的 cross**，例如 `512×512`、`1024×512`、`1024×1024`、`2048×1024` 及非 tile 边界 `129×512`；FP32 attention 级或更严；逐行 out/dQ 预期仅受求和顺序影响极小，dK/dV 受块累积顺序影响但需在 FP32 `1e-4/1e-4` 内且记录差异），再用于 32,760 全形状精度检查；不改变 per-row softmax 语义，也不放松 BF16 attention 阈值。cross 32,760 的 materialized FP32 scores 量级较小（`H=24, Skv=1024` 约 3.2 GiB），可在 `--qualify` 中作为**额外独立交叉校验**（非替代 chunked mandatory 口径）；chunked helper 对拍记录保存到证据 JSON。
- **candidate**：`WanAttentionFA4` 接收 BF16 `q/k/v` leaves，`out = wrapper(q,k,v)`，`out.backward(grad_out_bf16)` 得 `dQ/dK/dV`；另检查 `lse` shape/dtype/finite（仅 `forward_with_lse`）以及它不影响 `out` 的梯度路径。
- **比较**：对 `out` 用 `resolve_tolerance(load_contract(), judgment="forward_accuracy", op_class="attention", dtype=torch.bfloat16)`；对 `dQ/dK/dV` 分别用 `judgment="gradient_accuracy"` 同 op class/dtype；阈值来自 `ws1.json`（BF16 `atol=5e-2, rtol=2e-2`）。每个输出检查 shape/dtype、finite、`torch.testing.assert_close(candidate.float(), reference, atol=limit.atol, rtol=limit.rtol)`，并在报告中记录 `max_abs`、`max_rel`、reference RMS。**不做** attention 的 pre-rounding FP32 额外检查（RFC §3 明确例外）。另加一个测试自身负控制：对 candidate 输出人为加一个超过阈值的扰动，断言 `assert_close` 必须失败（确认阈值检查真的生效）。
- **精度形状策略**：中小形状用 `NativeAttentionOp.forward_fp32`；**32,760 的 self 与 cross 全形状统一使用 query-chunked FP32 reference 做 `out/dQ/dK/dV` 精度检查**；全矩阵与 32,760 精度/重复/批一致性/计时均落到 §4.5.2 的**唯一必跑 GPU 资格命令**（`benchmark_wan_attention_fa4.py --qualify`），不再标记为“可选”。

#### 4.4.2 测试矩阵

| 组 | 形状 | 执行命令 / 归属 | 目的 |
| --- | --- | --- | --- |
| 契约/负例（CPU fake op 与 GPU） | 见 4.4.3；含 `readback()`、`lse`、非连续输入、混合 dtype、空张量等 | `pytest tests/ops/attention/test_wan_attention_fa4.py`（必跑） | fail-closed、kwargs、provenance 校验、无 fallback |
| self 精度（边界/fixture） | `H ∈ {12, 24}`；`Sq=Skv ∈ {1, 127, 128, 129, 512, 1024, 2048}` 必跑；真实 fixture `H=24, T=2,640` 与 `H=12, T=9,360` **必跑** | pytest（必跑） | tile 边界、`Sq=Skv`、12/24 heads、真实 5B/1.3B 短序列长度；`out/dQ/dK/dV` vs WS1 attention tier |
| cross 精度（边界/fixture） | `H ∈ {12, 24}` × `Skv ∈ {512, 1024}` × `Sq ∈ {1, 127, 512, 1024, 2048}`；另加 fixture `H=12, Sq=9,360`、`H=24, Sq=2,640` 分别配 `Skv=512/1024` | pytest（必跑） | 512/1024 text tokens、`Sq != Skv`（含 `Sq < Skv` 与 `Sq > Skv`）、tile 边界与真实长度 |
| self 精度（32,760） | `H ∈ {12, 24}`；`Sq=Skv=32,760`；**query-chunked FP32 reference** | GPU 资格命令 `benchmark_wan_attention_fa4.py --qualify`（必跑） | 32,760 全形状 `out/dQ/dK/dV` 精度 |
| cross 精度（32,760） | `H ∈ {12, 24}` × `Skv ∈ {512, 1024}` × `Sq=32,760`；**统一使用 query-chunked FP32 reference**（可选额外用 materialized reference 独立交叉校验，不替代 chunked） | GPU 资格命令 `--qualify`（必跑） | 32,760 × 512/1024 text tokens 全形状 `out/dQ/dK/dV` 精度 |
| exact repeats（边界/fixture + 32,760） | 边界/fixture：self `H ∈ {12, 24}` `T ∈ {128, 1024, 9360}`，cross `H ∈ {12, 24}` `Skv ∈ {512, 1024}` `Sq ∈ {128, 1024, 9360}`（forward-only 与 forward+backward）；**32,760**：self `H=12/24` `T=32,760`，cross `H=12/24` `Skv=512/1024` `Sq=32,760`（forward-only 与 forward+backward 均必查） | 边界/fixture 在 pytest；**32,760 全部 exact repeat 唯一归属 GPU 资格命令 `--qualify`**（写入 `repeat_equal`） | 参数化重复执行，`out/dQ/dK/dV` 原始比特一致；`forward_with_lse` 路径同时检查 FP32 `lse` 逐 bit 重复与 finite；同一实例 + 新建实例；`no_grad` vs 带 grad forward 的 out 逐 bit 一致也列为必跑断言 |
| alone vs batch（边界/fixture + 32,760） | 边界/fixture：self/cross 各 `Sq/T ∈ {128, 1024, 9360}`（cross 配 `Skv=512/1024`），`B=1` vs `B=2`/`B=3` 与 batch 顺序打乱；**32,760**：self `H=12/24` `T=32,760`、cross `H=12/24` `Skv=512/1024` `Sq=32,760`，`B=1` vs `B=2` | pytest 覆盖边界/fixture；**32,760 唯一归属 GPU 资格命令 `--qualify`**（写入 `batch_equal`） | 每个样本拥有独立 K/V 行时，单样本与 batch 内样本 `out/dQ/dK/dV` 逐 bit 一致（语义边界见 §4.4.4） |
| 32,760 时间/显存 | self `H=12/24, Sq=Skv=32760`；cross `H=12/24, Skv=512/1024, Sq=32760`（`B=1`，BF16） | GPU 资格命令 `--qualify`（必跑） | §4.5.3 benchmark；输出 fwd/fwd+bwd 时间与峰值显存 + `repeat_equal` |

说明：

- **唯一必跑的 GPU 资格命令**：`python benchmarks/operators/attention/benchmark_wan_attention_fa4.py --qualify --json --output artifacts/wan-attention-fa4/h20-results.json`。它必须依次完成：环境预检、32,760 六形状的 accuracy（chunked FP32 reference，`out/dQ/dK/dV`）、32,760 的 forward+backward exact repeat、32,760 的 alone-vs-batch、以及 32,760 的时间/峰值显存；任一项失败即退出非零，并在 JSON 与 PR body 中记录。这样 32,760 的精度、重复、批一致性和计时不会被“pytest 或脚本”二选一遗漏。
- 32,760 形状的 forward+backward 逐 bit 重复需保存/比较 `out/dQ/dK/dV`，内存约数倍于输入（`H=24` 时输入 Q 约 `32760*24*128*2 ≈ 201 MB`，六个张量约 1.2 GB；`B=2` 约 2.4 GB，加上 FA4 workspace 在 96GB 内；资格命令逐形状运行，避免同时保留多个大形状）。
- `tests/ops/attention/test_wan_attention_fa4.py` 的 pytest 覆盖契约/负例、边界与 fixture 形状的精度/重复/批一致性；32,760 的重项唯一由 `--qualify` 执行并写入证据，不依赖 pytest 是否包含 full case。`--qualify` 可复用共享验证 helper（chunked reference、bitwise compare、shape matrix），避免与 pytest 重复实现口径。

#### 4.4.3 负例与拒绝测试（A8）

1. **split-KV 拒绝**：
   - `StrictFlashAttention4Core(split_kv=SplitKVSpec.fixed(128))` → `ValueError`（现有行为回归）。
   - `StrictFlashAttention4Core(split_kv=SplitKVSpec.auto())` → `ValueError`。
   - `WanAttentionFA4(split_kv=SplitKVSpec.fixed(128))`、`WanAttentionFA4(split_kv=SplitKVSpec.auto())` → `ValueError`。
   - 构造后改写 `core.split_kv = SplitKVSpec.fixed(128)` 再调用 forward → 被 core 守卫/wrapper 拒绝（launch 前，fake op 未被调用）。
   - 注入 core 返回的 provenance 中 `split_kv` 字段异常（缺失、非 dict、`requested_split_kv_policy="fixed"`/`actual_split_kv_policy="fixed"`/`actual_split_kv_policy=None`、`actual_split_kv_count != 1`、boundaries 非 `[[0, Skv]]`、`split_kv_fallback=True`、`split_kv_fallback_reason` 非空等）→ wrapper 在返回前抛 `RuntimeError`，fake op 的结果不返回。
2. **nondeterministic backward 拒绝**：
   - `WanAttentionFA4(deterministic=False)`、`WanAttentionFA4(deterministic=0)` / 非 bool → `ValueError`。
   - 注入 `StrictFlashAttention4Core(_op=fake_fa4)` 并把实例 `core.deterministic_backward = False` 或 `core.num_splits = 2` 后调用 → core 守卫/wrapper 拒绝，fake op 不应被调用。
   - 注入 core 缺少属性（如无 `num_splits` / `deterministic_backward` / `split_kv` / `core_id`）或属性类型异常（`num_splits=True`、`num_splits=1.0`、`deterministic_backward=1`、`split_kv` 非 `SplitKVSpec`）→ wrapper 在调用底层 op 前拒绝，fake op 调用计数为 0。
   - 注入核心返回 provenance 中 `deterministic_backward=False`、`num_splits=2`、`num_splits=True`（bool 伪装 int）、`split_kv.actual_split_kv_policy="fixed"`、`fallback=True`、`reference_only=True` → wrapper 在返回前抛 `RuntimeError`，不返回 out。
3. **严格 kwargs 与 provenance 字段负例**（CPU fake FA4 op，monkeypatch `_validate_bshd_inputs` 或使用现有测试模式）：
   - 记录 fake op 收到的参数，断言 `softmax_scale == 1/sqrt(128)`、`causal is False`、`num_splits == 1`、`pack_gqa is False`、`deterministic is True`、`return_lse is True`；分别用 self（`Sq=Skv`）与 cross（`Sq != Skv`）输入，断言传入形状保持 BSHD。
   - 测试 core 的 API 检查：fake op 缺少 `deterministic` 或 `num_splits` 参数 → `StrictFlashAttentionUnavailable`（已有测试扩展/复用）。
   - 逐个破坏 provenance 必填/取值并断言拒绝：`strict_core_id`、`strict_schedule`、`attention_backend`、`fa_api_source`（不在两个允许源内）、`fa_package_version`（缺失/空）、`num_splits`（含 `True`/`1.0` 等非严格 int 伪装）、`deterministic_backward`（含 `1` 伪装）、`split_kv`、`merge_order`、`accum_dtype`、`downcast_at`、`fallback`（True/缺失）、`fallback_reason`（非 None）、`native_attention_arithmetic`、`production_ready`、`reference_only`；并断言拒绝发生在返回前且 fake op 未被第二次调用/不返回输出。
4. **输入/配置拒绝**：错误 heads（如 16/40/56）、head_dim≠128、FP16/FP32、混合 dtype、CPU、3-D/5-D、`k/v` 形状不匹配、batch 不匹配、device 不匹配、空张量/任意零长维度、`Hq != Hkv`（GQA）、多余未知 kwargs 等均抛 `ValueError` 且含 `WanAttentionFA4` 名称。
5. **无 fallback**：模拟 FA4 加载失败（monkeypatch `_load_fa4_cute_op` 抛 `StrictFlashAttentionUnavailable`），断言 `WanAttentionFA4` 构造/调用直接抛 `StrictFlashAttentionUnavailable`，不调用 `NativeAttentionOp` / `RLKernelDeterministicAttentionCore`。
6. **辅助接口与边界行为**：
   - 非连续输入（例如转置/切片产生）直接传给 wrapper：输出与连续输入逐 bit 一致，backward 能得到正确梯度（覆盖 `.contiguous()` 后的 autograd）。
   - `forward_with_lse` 返回的 `lse` shape=`(B, H, Sq)`、dtype=FP32、finite、non-differentiable；`out` 的梯度与只调用 `__call__` 时逐 bit 一致（lse 不改变 out 梯度路径）。
   - `readback()` 不执行 attention（fake op 调用计数为 0），字段包含 contract、core/schedule/backend、`api_source`、`package_version`、`num_splits=1`、`deterministic_backward=True`、`split_kv disabled`、`fallback=False`；在 lazy 模块级入口首次调用缺 FA4 时抛 `StrictFlashAttentionUnavailable`。

#### 4.4.4 逐 bit 比较实现口径

- `_assert_bits(actual, expected)`：先校验 shape/dtype/finite；对 BF16 用 `actual.contiguous().view(torch.int16)`（或 `uint16`）逐元素比较，FP32 用 `int32/uint32` 视图，避免 `torch.equal` 把 `+0` 与 `-0` 视为相同。A5/A6 的全部输出与三个梯度都用该 helper；不允许只做 `allclose`。另以故意扰动 candidate 的负控制验证精度阈值检查会失败。
- `_run(q, k, v, grad_out)`：对 `q/k/v` 做 detached leaf + `requires_grad_(True)`，调用 wrapper，`out.backward(grad_out)`，返回 `out.detach()` 与三个 `.grad`（不修改输入 leaf 之外的全局状态）。
- 重复测试中，每次重复都重新构造 leaf 与 autograd 图；forward-only 重复比较 `no_grad`/普通 forward 的 out；另验证同一输入在 `no_grad` 与带 grad 的 forward 之间 out 逐 bit 一致（若 FA4 对 `requires_grad` 走不同路径，这条会暴露）；此条为必跑断言而非可选。对 `forward_with_lse` 路径，`lse`（FP32）也做逐 bit 重复与 finite 检查（作为附加证据，不替代 issue 要求的 out 与三个梯度）。
- **batch 语义边界（修正后的 A6）**：
  1. **每样本独立 K/V 行（本 row 的验收口径）**：输入是普通 `[B, Skv, H, D]` batch tensor，每个样本拥有独立行（值可以不同，也可以相同但由 `repeat` / `contiguous` 生成独立存储）；batch 重排后每个样本位置变化但行独立。因此单样本 `B=1` 与 batch 内同一样本的 `out/dQ/dK/dV` 逐 bit 比较成立，且 batch 顺序打乱不改变每个样本的字节。cross-attention 中“其他样本共享同一套 text 值”也按此方式构造（复制为独立的 batch 行），验证 `out/dQ/dK/dV` 切片逐 bit 相等。
  2. **真正共享同一存储/参数 leaf 的 K/V（不纳入逐 bit 单样本相等断言）**：若调用方把一个 `[1, Skv, H, D]` 的 K/V base leaf `expand` 到 batch（或让多个样本在 autograd 中归约到同一个 K/V 参数），注意力对共享 K/V 的梯度定义是跨样本求和：`dK_batch_base = Σ_i dK_i`、`dV_batch_base = Σ_i dV_i`；跨样本求和顺序会受 batch 顺序影响，因此 `dK/dV` 不可能与单样本逐 bit 相等，batch 打乱也可能改变累加位模式。该场景不属于本接口的“alone vs in batch”逐 bit 声明；若需要，应单独按固定顺序或 FP32 reference 做数值聚合检查，而不是要求与单样本字节相等。测试中明确不使用这种共享 leaf 来断言单样本 `dK/dV` 逐 bit 相等。
- batch 测试中，`B=1` 基准样本与 batch 内同位置的样本数据逐元素相同；batch 内其他样本使用独立随机值/独立行（cross 可复制相同 text 值到独立行，覆盖共享值场景）。对 batch 内每个样本分别与单独运行结果比较（至少样本 0 与最后一个；若成本允许比较全部）；另测 batch 顺序打乱后的样本级字节不变。
- 重复后检查 provenance 中 `deterministic_backward is True`、`num_splits == 1`、`split_kv.actual_split_kv_policy == "disabled"`；并存档 `fa_api_source` / `fa_package_version`。

### 4.5 GPU 验证计划（H20 96GB / SM90）

#### 4.5.1 目标环境与必须记录的信息

在 1× NVIDIA H20（96GB，SM90，compute capability 9.0）上执行，PR body 与证据目录必须记录：

| 项 | 记录方式 / 命令 |
| --- | --- |
| 完整设备名、GPU 数、拓扑 | `nvidia-smi -L`、`nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv`、`torch.cuda.get_device_name(0)`、`torch.cuda.device_count()`、`torch.cuda.get_device_capability(0)` |
| Driver | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| CUDA toolkit / runtime | `nvcc --version`（若 toolkit 存在）、`torch.version.cuda` |
| PyTorch / Python | `torch.__version__`、`platform.python_version()` |
| FA4 package / API source | `StrictFlashAttention4Core()` 的 `api_source`、`package_version`（provenance 中 `fa_api_source` / `fa_package_version`）；另记 `pip show flash-attn` 或 `vllm` 版本（取决于实际来源） |
| 其他相关库 | Triton（若加载）、vLLM（若走 compat 源）、CUDA/cuDNN（如可用） |
| 时间/显存采集方式 | `torch.cuda.Event(enable_timing=True)`、`torch.cuda.reset_peak_memory_stats()`、`max_memory_allocated()` / `max_memory_reserved()` |

预检（必须在测试前通过，失败即停止并报告，不改走 fallback）：

```bash
nvidia-smi -L
python - <<'PY'
import torch
from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0), torch.cuda.device_count())
c = StrictFlashAttention4Core()
print(c.core_id, c.strict_schedule, c.backend_id, c.api_source, c.package_version)
print(c.num_splits, c.deterministic_backward, c.split_kv.to_dict())
PY
```

注意：环境需具备 `flash_attn.cute.interface.flash_attn_func` 或 `vllm.vllm_flash_attn.cute.interface.flash_attn_func`（由现有 `_load_fa4_cute_op` 决定）；若包缺失或 `_validate_api` 失败，row 12 需先解决依赖，不能退回 SDPA/参考实现。

#### 4.5.2 测试命令

```bash
# focused Wan attention contract/negative/representative tests (H20)
python -m pytest tests/ops/attention/test_wan_attention_fa4.py -q

# existing strict FA4 core tests (CPU fake-op + any GPU-gated cases)
python -m pytest tests/backends/cuda/test_flashinfer_pr7_attention.py -q

# attention contract regression (CPU)
python -m pytest tests/contracts/operators/test_attention_contract.py -q

# 唯一必跑的 GPU 资格命令：32,760 六形状 accuracy + exact repeat + alone-vs-batch
# + fwd/fwd+bwd timing/peak memory，输出 JSON 证据（任一失败退出非零）
python benchmarks/operators/attention/benchmark_wan_attention_fa4.py --qualify --json \
  --output artifacts/wan-attention-fa4/h20-results.json

# optional extra regression, if hardware/time permits
python -m pytest tests/ops/attention/test_deterministic_attention_cuda.py -q

# documentation build if docs page/nav changed
mkdocs build --strict -f mkdocs.yaml
```

证据命令中 **pytest（focused 契约/负例/边界/fixture）+ `--qualify`（唯一必跑的 32,760 正确性/重复/批一致性/时间显存）** 缺一不可；`--qualify` 的 JSON 中必须含各 32,760 项的 `accuracy_pass`、`repeat_equal`、`batch_equal`、`fwd_ms`、`fwd_bwd_ms`、`peak_mem_*`；若任一为 false/失败，资格不通过。

（`check_operator.py` 的当前 `OP_SPECS` 是通用 BHSD operator registry，不直接适配 Wan 的 BSHD wrapper；本 row 按 row 06 方式用专用 pytest + WS1 contract resolver 验证，不新增 generic operator spec，除非维护者要求。）

#### 4.5.3 时间与峰值显存报告（A7）

Benchmark / 资格脚本：`benchmarks/operators/attention/benchmark_wan_attention_fa4.py`（新增）；`--qualify` 模式同时执行 §4.4.2 的 32,760 精度、exact repeat、alone-vs-batch 与本节的计时/显存。

固定形状（`B=1`，BF16，non-causal，`scale=1/sqrt(128)`）：

| 类别 | heads | `Sq` | `Skv` |
| --- | ---: | ---: | ---: |
| self | 12 | 32,760 | 32,760 |
| self | 24 | 32,760 | 32,760 |
| cross | 12 | 32,760 | 512 |
| cross | 12 | 32,760 | 1,024 |
| cross | 24 | 32,760 | 512 |
| cross | 24 | 32,760 | 1,024 |

（另可打印 Phase A fixture 的 `9,360` / `2,640` 作为参考，但不替代 32,760 表格。）

计时协议（遵循 RFC §6 默认，row 03 发布正式协议后保持兼容）：

- 每个形状先做 **5 次 warm-up**（包含首次 FA4 CuTe JIT/编译，不计入 timed），再做 **20 次 timed**；共 **3 个 alternating 轮次**，每个轮次内按 `forward-only` / `forward+backward` 交替顺序各测一次（A/B/A 或 A/B 交替，记录实际顺序；两种模式各累计 3 轮），各自报告 3 轮 median；计时对象是 **`WanAttentionFA4` wrapper 调用**（包含输入校验与 provenance 校验；输入预先生成 contiguous；**不含** `grad_out` 生成/输入分配时间，若另行报告需注明）；计时用 `torch.cuda.Event`，每轮开始/结束及 `elapsed_time` 读取前显式 `torch.cuda.synchronize()`。
- 分别测 **forward-only**（`torch.no_grad()`）与 **forward+backward**（`q/k/v` leaves，`out.backward(grad_out)`；每个 timed iteration 重建 autograd 图/梯度，不重复使用旧图；若需要，单独测 fwd+bwd 包括 `grad_out` 生成时间的说明）。
- **内存峰值按模式独立重置**：先完成该形状的 accuracy / repeat / batch 检查并释放全部临时张量、`torch.cuda.empty_cache()`；再在 forward-only 开始前记录 `baseline_allocated = memory_allocated()` 并执行 `torch.cuda.reset_peak_memory_stats()`，测完取 `max_memory_allocated()` / `max_memory_reserved()`；随后清理、在 forward+backward 开始前再次 `torch.cuda.empty_cache()`、记录 baseline、`reset_peak_memory_stats()`，测完再取峰值；不得让 forward-only 的峰值污染 forward+backward 读数。报告口径明确说明峰值包含该模式仍存活的输入/输出/梯度张量（输入 leaf 在 reset 前分配时，记录 baseline 与 peak-baseline 增量，便于不同实现对齐）；同时记录当前设备总显存与可用显存（`mem_get_info`）以说明 headroom。
- **exact repeat 归属**：`--qualify` 必须对 32,760 六个形状分别执行一次 forward-only 与一次 forward+backward 的**逐 bit 重复检查**（第二次运行与第一次比较 `out/dQ/dK/dV` 原始比特；不是只看 forward），把 `repeat_equal` 写入 JSON；若 false，整个资格失败。pytest 不再承担 32,760 重复（避免“两边都以为对方覆盖”的遗漏）。
- 输出 JSON 字段至少包含：`device`, `driver`, `torch`, `cuda`, `python`, `fa_api_source`, `fa_package_version`, `shape`（kind/heads/Sq/Skv/B/dtype），`accuracy`（每个 out/dQ/dK/dV 的 max_abs/max_rel/reference RMS/limit/passed，32,760 用 chunked reference）、`chunked_reference_parity`（与 `NativeAttentionOp` 在小形状的对拍结果）、`fwd_ms`（median 及三轮值）、`fwd_bwd_ms`、`peak_mem_allocated_bytes`（fwd/fwd_bwd）、`peak_mem_reserved_bytes`、`baseline_allocated_bytes`、`repeat_equal`、`batch_equal`、`warmup`、`timed`、`rounds`、`timestamp`、git commit。结果表格写入 PR body；可另存 `reports/experiments/wan-attention-fa4/` 下的 `env.txt`、`results.json`、`README.md` 作为随 PR 的选定证据（对应 contributor guide 的 reports/experiments 约定）。

#### 4.5.4 验收流程与失败处理

1. 预检环境 + FA4 可用性 → 记录环境。
2. 跑 `test_wan_attention_fa4.py`：契约/负例、边界/fixture 精度、exact repeat、alone-vs-batch 通过。
3. 跑 `benchmark_wan_attention_fa4.py --qualify`：32,760 六形状 accuracy（chunked FP32 reference）、forward+backward exact repeat、alone-vs-batch、时间/峰值显存全部通过并保存 JSON。
4. 汇总 PR body 证据表（环境、测试命令与结果、精度阈值与最大误差、逐 bit 检查、时间/峰值显存）。
5. 任一验收失败：**如实报告失败，不回退、不放松阈值、不删除 shape**；例如 FA4 在 H20 上对某 cross shape 失败/OOM、或 batch 不变性不成立，则记录失败并升级给 owner/维护者决定（可能需要更新 FA4 包版本或重新评估 profile），不静默切换 backend。

当前工作区没有 GPU/FA4，因此上述 H20 执行与证据收集是**实现阶段的前置条件**；在拿到 H20 结果前不能宣称 row 12 qualified。

### 4.6 与 How-to-contribute 规则匹配的 PR 计划

- **base**：`test-wan`（不是 `main`）；一个 row 一个 PR；不合并其他 row 或 `test-h3` 整体；不等待前置 PR（row 12 无依赖）。
- **PR 标题**（row_name 保持表格原值 `attention_fa4`）：

  `[WS1][CUDA][Wan] attention_fa4: Qualify Wan 12/24-head self and 512/1024-token cross attention on strict FA4 (RFC #1352 row 12)`

- **PR body 顶部 Labels 行**（三选一保持一个；本 row CUDA + needs-gpu-ci）：

  `Labels: Wan, multimodal, new-model, WS1, platform: cuda, needs-gpu-ci`

- **PR body 结构**：
  1. Labels 行（第一行）。
  2. 背景/范围（row 12 的 self/cross 形状、strict FA4 core 语义、与 row 05/06/07/14/18/19/31 的边界；一句话说明不包含 ROCm/I2V image branch/整 block）。
  3. 变更文件列表与接口（`WanAttentionFA4`、`readback`、provenance 字段、fail-closed 规则）。
  4. 数值与确定性口径（WS1 attention tier 阈值；输入 RMS 缩放；逐 bit 重复与 batch 不变性；bitwise 仅对测试过的 H20/软件/FA4 版本/形状成立）。
  5. **测试命令与结果**：完整命令、通过数量、任何 skipped/未运行项（例如无 GPU 的间接检查）、负例结果；附完整环境（full device name, driver, PyTorch, CUDA, Python, FA4 api source/package version, GPU count/topology）。
  6. **32,760 tokens 时间与峰值显存表**：6 个形状的 fwd / fwd+bwd 时间与 peak memory（median、协议说明），并附 `--qualify` 的 32,760 `accuracy_pass` / `repeat_equal` / `batch_equal` 结果与 chunked FP32 reference 口径说明。
  7. 无 fallback / split-KV / nondeterministic 拒绝说明与测试证据。
  8. one-pager 嵌入（见 `docs/architecture/wan-attention-fa4-onepager.md` 的 Mermaid 图，PR 描述可直接粘贴/渲染）。
  9. 依赖与后续：row 14/18/19 使用本入口；row 31 负责 ROCm；row 37/26 负责 I2V/14B；无前置依赖；CI/GPU CI 在该分支不运行，因此命令与结果由 PR 自附。
- **预计新增/修改文件**（实现阶段；本轮不创建）：
  - `rl_engine/backends/cuda/model_specific/wan/__init__.py`（新增）
  - `rl_engine/backends/cuda/model_specific/wan/fa4_attention.py`（新增）
  - `rl_engine/backends/cuda/attention/flash_attn.py`（最小 strict guard，若确认）
  - `rl_engine/validation/operators/wan_attention_fa4.py`（新增共享验证 helper：输入构造/RMS 缩放、query-chunked FP32 reference、逐 bit 比较、32,760 资格矩阵；供 pytest 与资格脚本共用）
  - `tests/ops/attention/test_wan_attention_fa4.py`（新增）
  - `tests/backends/cuda/test_flashinfer_pr7_attention.py`（补充 core guard 负例，若确认）
  - `benchmarks/operators/attention/benchmark_wan_attention_fa4.py`（新增；`--qualify` 为唯一必跑 32,760 资格命令）
  - `docs/operators/wan-attention-fa4.md`（新增 operator 页面，按模板；若新增页面则同步 `docs/operators/README.md` 与 `docs/.nav.yml`）
  - `reports/experiments/wan-attention-fa4/`（仅在结果需要随 PR 附带时加入环境与结果文件；大张量不入 Git）
  - `docs/architecture/wan-attention-fa4-onepager.md`（若作为 PR 描述源/文档保留）
  - `docs/architecture/wan-attention-fa4-design.md`、`docs/architecture/wan-attention-fa4-review-log.md`（设计/审阅记录：是否随 PR 提交由主人/维护者决定；若保留在仓库则加入 PR 文件列表并在 PR body 给出路径，否则作为工作区内部记录）
- **先例与致谢**：H3 的 `fa4_attention.py`（`origin/test-h3`）作为 wrapper/readback/provenance 结构先例；row 06 测试作为 Wan 测试风格先例；PR body 中注明 commit/作者与未复制其模型特定限制。

---

## 5. 风险、未知点与需主人/维护者确认的事项

| # | 风险 / 未知点 | 影响 | 当前方案 / 需确认 |
| --- | --- | --- | --- |
| R1 | **FA4 CuTe 依赖与 H20 兼容性**：`test-wan` 未 pin `flash-attn`/vLLM 的具体版本；H20（SM90）上是否有可用的 `flash_attn.cute.interface`（或 `vllm.vllm_flash_attn.cute.interface`）、版本是否实现 `deterministic=True` 与 `num_splits` 控制未知。 | 无 FA4 则 row 12 无法运行/qualify；版本不同会改变逐 bit 结论。 | 预检脚本先验证 `_load_fa4_cute_op` 与 `StrictFlashAttention4Core()`；记录 `fa_api_source`、`fa_package_version`、驱动/CUDA/PyTorch；若缺失/版本不支持，向 owner/维护者确认安装包与版本，不 fallback。需要主人提供或确认 H20 环境中的 FA4 包来源。 |
| R2 | **FA4 deterministic backward 对 Wan cross-attention（`Sq != Skv`）与 12/24 heads 的实际支持**：H3 先例只在 H3 heads / 形状（且主要在 H100 上）验证；`deterministic=True` 下是否所有 Wan 形状都支持、是否真 deterministic（而非接口接受 flag 但行为依赖原子操作）需在 H20 上实测。 | 若不支持或非确定性，cross-attention/12/24 heads 无法通过 A5/A6；可能需升级 FA4 或调整方案。 | 用 fake op 做 kwargs/API 负例；在 H20 上对每个形状做逐 bit 重复（forward 与 backward，含 32,760）作为经验判据；provenance 证明 flag 被传入且 API 声明支持；若 FA4 静默忽略 flag，测试会失败并上报，不静默接受。**需确认**：维护者是否接受“配置拒绝 + provenance 校验 + 逐 bit 实测”作为 nondeterministic backward 的验收口径，而非要求运行时内核级检测。 |
| R2b | **split-KV 运行时校验依赖**：方案依赖 FA4 core 的 provenance 可靠给出 `split_kv` 的 `requested/actual_split_kv_policy`、`boundaries`、`split_kv_fallback`、`merge_order`、`accum_dtype`、`downcast_at` 等字段；实际 FA4/vLLM compat 版本的 `split_kv.resolve` 与 provenance 结构需核对（基线 `SplitKVExecutionPlan.to_dict()` 有这些字段，但需确认实际安装版本与字段值）。 | 若字段缺失/畸形或维护者不接受“构造拒绝 + 静态 guard + provenance 校验 + 负例”的口径，A8 可能需补强。 | 已为缺失/畸形字段、非 disabled、fallback、非 fp32/非 final_write 等逐项列负例并断言 fake op 不被调用；实现前核对实际 provenance。**需确认**：该口径是否满足“split-KV on 的运行必须被拒绝”，以及 H20 环境中实际 FA4 provenance 是否存在/可校验这些字段。 |
| R3 | **H20 上 batch 不变性是否严格成立**：FA4 CuTe 以 (batch, head) 调度，预期每样本独立 K/V 行时单样本与 batch 内样本逐 bit 一致（H3 曾在 H100 上验证过类似断言），但 H20/SM90 与具体 FA4 版本、长序列 32,760 尚未验证。 | 若 batch 改变字节，A6 失败，无法满足 WS1 invariance profile。 | 在 H20 上按 §4.4.2/§4.4.4 对 self/cross、多 batch 组成与顺序（独立 K/V 行语义）做 `uint` 视图逐 bit 比较，含 32,760；若失败，记录失败并升级（不能仅靠容差通过）。 |
| R4 | **32,760 形状的显存/时间**：`H=24, Sq=Skv=32,760` 的 FA4 fwd+bwd 显存与时间未知；H20 96GB 无 materialized scores（FA4 流式），但仍可能有 workspace/编译缓存峰值；cross 24×1024 text 相对小。 | 若 OOM 或耗时过大，A7 无法完成或需要调整 report 范围（但 row 要求 32,760，不能静默删）。 | benchmark 每形状清理 allocator、分别 reset 峰值统计（fwd / fwd+bwd）、记录 `max_memory_allocated/reserved` 与 `mem_get_info`；若 OOM，保留错误并上报 owner/维护者，不改变计算形状/不回退 SDPA。 |
| R5 | **query-chunked FP32 reference 的实现正确性与内存/时间**：`H=12` 全量 scores 约 48 GiB、`H=24` 约 96 GiB，因此 32,760 精度改用按 query 行分块的 FP32 reference（chunk=256；单块 ≤0.75 GiB）；chunked 方式对 `dK/dV` 的跨块 FP32 累加顺序与单次全量 matmul 不同，实现本身需验证。 | 若 helper 有错或总耗时过长，32,760 accuracy 证据可能不可信/难以在 H20 完成。 | 默认方案已给出可执行路径：在 `rl_engine/validation/operators/wan_attention_fa4.py` 实现 helper，先在 512/1024/2048 等可全量 materialize 的形状上与 `NativeAttentionOp.forward_fp32` 的 `out/dQ/dK/dV` 对拍（FP32 attention 级 `1e-4/1e-4` 或更严），再用于 32,760 self/cross；chunk 大小固定并记录；memory 由 chunk 控制。**需确认**：维护者是否接受该 chunked FP32 reference 作为 32,760 的 WS1 精度口径（若不接受，需要另行确定 full-size reference 规格或范围豁免并记录）。 |
| R6 | **模块位置与 API 形态**：放 `backends/cuda/model_specific/wan/fa4_attention.py` 还是共享 `backends/cuda/attention/`；是否接受 `WanAttentionFA4` 的 `split_kv` / `deterministic` 参数（只允许 strict 值）、是否同时暴露模块级 lazy `attention()`；是否接受对共享 `StrictFlashAttention4Core` 加 `_validate_strict_controls()`；类 `__init__` 立即构造 core（缺 FA4 fail-fast）还是 lazy、`readback()` 在 lazy 路径是否构造 core。 | 影响文件归属、上层 row 14/18/19 调用方式与 review 接受度。 | 本方案按 contributor guide + H3 先例选择 `model_specific/wan/`，类 `__init__` 立即构造并校验（缺 FA4 立即抛错），模块级 `attention()`/`readback()` lazy 首次构造；`core` 参数仅为测试注入 hook；保留共享 core 最小守卫。**需维护者/主人确认**这些选择（若不允许改共享 core，则守卫只放 Wan wrapper，功能等价但保护范围较小）。 |
| R7 | **“time and peak memory at 32,760 tokens” 的口径**：是否只要求 `B=1` 的 self-attn，还是还要 cross-attn（512/1024）与 `H=24`；是否要同时报 fwd 与 fwd+bwd；是否要与 SDPA 对比。 | 影响 benchmark 形状表与 PR 报告。 | 本方案按最完整口径报 6 个形状（self 12/24；cross 12/24×512/1024）的 fwd 与 fwd+bwd、peak allocated/reserved，`B=1`；不做 SDPA 速度 verdict（row 21 负责）。**需确认**是否需要 CFG `B=2` 或 native 对比列。 |
| R8 | **H20 硬件可用性与证据留存**：当前工作区/容器无 GPU/`nvidia-smi`；实现后必须在主人的 H20 上跑测试与 benchmark，并记录完整设备/驱动/版本。 | 无 H20 证据则 PR 不能证明验收点 A7/bitwise 结论；只写设计无法进入实现验证。 | 实现阶段先做预检，再跑 §4.5.2 命令；证据写 PR body + 可选 `reports/experiments/wan-attention-fa4/`；**需确认** H20 的访问方式和可运行时间。 |
| R9 | **测试命令分工与时间预算**：32,760 的完整 accuracy/repeat/batch/timing 由 `--qualify` 唯一承担，pytest 负责契约/负例/边界/fixture；若 H20 上 `--qualify` 耗时过长需评估测试预算。 | 影响开发反馈与证据完整性。 | 已明确唯一必跑 GPU 资格命令 `benchmark_wan_attention_fa4.py --qualify`（32,760 精度/重复/批一致/时间显存）与 pytest focused 分工；不再存在“pytest 或脚本”二选一；`--qualify` 逐形状运行并及时释放，结果 JSON 留证。**需确认**维护者对默认测试时长/资格命令耗时的偏好。 |
| R10 | **ROCm / 其他模型边界**：row 31 要在 AITER/CK 上重认证相同用例；row 37 的 I2V image K/V 与 row 26/36 的 14B（40 heads）不在本 row；ROCm 不得复用 CUDA bitwise 结论。 | 避免范围蔓延或跨平台错误声明。 | 本方案仅 CUDA H20；`LEGAL_HEADS=(12,24)` 显式拒绝 40 heads；ROCm 由 row 31 另做；I2V cross 分支由 row 37 处理。 |
| R11 | **A6 “alone vs in batch” 的共享 K/V 语义边界**：本方案只对“每样本拥有独立 K/V 行”的 batch tensor 断言逐 bit 相等；若调用方把单个 `[1, Skv, H, D]` leaf `expand`/共享给 batch（autograd 归约到同一参数），`dK/dV` 是对跨样本贡献求和，不能与单样本逐 bit 相等，且 batch 顺序可能改变 FP32 累加位模式。 | 若验收方/上层 row 14/18/19 期望共享 text K/V 参数场景也逐 bit，需要额外定义聚合口径。 | 方案已在 §4.4.4 明确边界；cross-attention 的 shared text 值场景通过复制为独立 batch 行测试。**需确认**：维护者接受该 A6 语义边界；若上层存在真正共享 leaf 的 K/V 调用，是否要增加固定顺序的 FP32 reference 数值聚合检查（不要求逐 bit）。 |

---

## 6. 审阅闭环与确认门槛

- 本文档与 `docs/architecture/wan-attention-fa4-onepager.md` 完成后，提交给**零上下文独立审阅者**（模型 `deepseek-flash`，reasoning effort `max`），仅基于任务要求与这两份方案文件审阅，按「阻断问题 / 非阻断建议 / 结论」输出；最多 5 轮，阻断/重要问题修复后复审，仍分歧则停止并如实记录。
- 审阅原始记录与摘要保存在 `docs/architecture/wan-attention-fa4-review-log.md`（审阅原始输出另存 `reports/experiments/wan-attention-fa4/reviews/`）；每轮修复内容与结论见该 log。
- **主人确认前不进入实现**：需要确认 §5 中的 R2/R2b/R5/R6/R7/R8/R11（尤其是 nondeterministic backward 与 split-KV 的验收口径、query-chunked FP32 reference 是否接受、模块位置/共享 core 守卫/初始化时机、benchmark 形状、H20 可用性以及 A6 共享 K/V 语义边界）。
