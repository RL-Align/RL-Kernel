# One-pager — Wan `checkpoint_identity`（RFC #1352 row 01）

> 图版：[`docs/assets/rfc/wan/checkpoint-identity-onepager.svg`](../assets/rfc/wan/checkpoint-identity-onepager.svg) · 完整方案：[`wan-checkpoint-identity.md`](wan-checkpoint-identity.md) · 状态：设计稿，待主人确认（实现代码未改动）

## ① 背景 / Why

- RFC #1352 Phase A 要求 rollout 与 training 在同一 profile、同一权重、同一 fixture 下逐 bit 一致；输入资产不一致时，velocity / log-probability / replay 的对比全部失真。
- 上游 Wan2.1-T2V-1.3B 与 Wan2.2-TI2V-5B 的 transformer 权重以 **FP32** 发布，而严格 profile 使用 VeRL-Omni 的**全参数 BF16** precision map。若两侧转换点、舍入或顺序不同，权重本身就会漂移。
- 两个模型的 transformer state dict 都有相同的 **825 个 tensor 名称**、30 个 block，只有 shape/dtype/config 不同；只按 name 检查无法发现 **5B config + 1.3B weights** 混用。
- 权重不能进 Git；需要 pin revision/config/文件大小/SHA-256/licence，并发布 BF16 转换后权重的 digest。三个 Phase A fixtures 的 prompts / seeds / geometry 也必须固定，否则 token 数、latent 形状与噪声轨迹会变化。

## ② 具体任务 / Row 01 acceptance

1. **Pin 1.3B / 5B**：固定 Diffusers checkpoint revision、configs、file sizes、published SHA-256 与 licence（Apache-2.0），共 20/21 个文件。
2. **Safetensors headers**：检查全部 17 个 shard 的 tensor names/shapes/dtypes：transformer 825 tensors/30 blocks 显式 schema；VAE/text_encoder 用 header-only layout/dtypes pin（F32/BF16）。
3. **BF16 digest**：发布全参数 FP32→BF16 转换后 transformer 权重的 canonical digest（CPU RNE；rollout/trainer 两侧可复查）。
4. **Phase A fixtures**：固定 `wan13-short`、`wan13-long`、`wan5-recipe` 的 seeds、prompts 与 geometry。
5. **错配拒绝**：5B config 与 1.3B weights 配对时必须在加载 tensor 前拒绝。

## ③ 方案 / What we will build

- **唯一 SSOT（Wan model package）**：
  - `rl_engine/models/wan/checkpoint.json` — 两个 checkpoint 的 revision/licence/config fingerprint（raw_fields/derived）/文件 pins/全部 17 个 header 录制值/transformer tensor schema/BF16 precision map 与 digest。
  - `rl_engine/models/wan/phase_a_fixtures.json` — 三个 fixtures 的 prompts、seeds、geometry、tokens/text tokens、sampler 与 canonical fingerprint。
  - `rl_engine/models/wan/checkpoint_identity.py`、`fixtures.py`（纯 stdlib 元数据/header/fixture 校验）、`bf16_digest.py`（流式 `Bf16TensorDigest`/转换）。
  - `tools/weights/verify_wan_checkpoint.py` — offline snapshot（单 profile root）/ metadata-only range（17 headers）/ 流式下载计算 digest；`tests/models/wan/` — CPU-only 单测与反例。
- **校验流水线（固定顺序，尽早失败）**：
  1. manifest 自洽；loader 再校验 fixtures/index cross-ref；
  2. revision / config / licence / VAE geometry；
  3. 文件 size（先于 hash）；
  4. safetensors header/index/schema（全部 17 shards；transformer 825-key/offset/index；aux layout/dtypes）+ config↔weights↔profile 绑定（shape 由 config 推导）；
  5. 按需 payload SHA-256（metadata-only/remote 跳过；aux 仅显式 opt-in）；
  6. BF16 digest（transformer）与 fixture geometry/fingerprint。
- **反例测试**：错 revision/config/licence、改 size/SHA、坏 header/offset、改 shape/dtype、tensor 换 shard、aux header 篡改、H/W 互换、5B config × 1.3B weights、BF16 单字节/精度 map 篡改、fixture prompt/seed/geometry 篡改。
- **Prompts（proposed，待主人确认；完整字面量见设计文档 §4.6）**：`wan13-short` = "A red fox running across a snowy field at sunrise, cinematic, high detail."；`wan13-long` = "A steam train crossing a stone bridge through a mountain valley, wide shot, cinematic."；`wan5-recipe` = "A corgi running along a beach at sunset, cinematic, high detail."；negative prompt 均为 `" "`。

### Phase A fixtures（建议冻结值；字面量待主人确认）

| fixture | checkpoint | pixels (H×W×F) | latent [C,F,H,W] | tokens | text | seeds (data/rollout) | sampler |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `wan13-short` | `wan2.1-t2v-1.3b` | 480 × 832 × 21 | 16 × 6 × 60 × 104 | 9,360 | 512 | 135201 / 135201 | 10 steps, shift 5, CFG 5（SDE 细项待确认） |
| `wan13-long` | `wan2.1-t2v-1.3b` | 480 × 832 × 81 | 16 × 21 × 60 × 104 | 32,760 | 512 | 135202 / 135202 | 同上 |
| `wan5-recipe` | `wan2.2-ti2v-5b` | 704 × 1280 × 9 | 48 × 3 × 44 × 80 | 2,640 | 1,024 | 42 / 42 | 10 steps, shift 5, CFG 5, `dance_sde`, noise 1.2, win 2/[0,5]（`sde_window_range` 半开 `[0,5)`） |

### 预算与状态

- 源 transformer FP32 权重：**25.7 GB**（1.3B 5.68 GB + 5B 20.00 GB）；BF16 tensor payload：**12.8 GB**（不存盘/不入库）。
- metadata-only 审计 **< 1 MB**；流式完整校验峰值约 **5.0 GB**（最大单 shard，处理完即删）；若全量 repo 都下载约 63.1 GB。
- **Caveat**：pins 暂定自 HF Hub API 经镜像读取，正式实现前须经官方 Hub/认可 snapshot 复核；完整 transformer 校验需 **25.7 GB 网络**与 **~5 GB 临时盘**（或已有 25.7 GB 本地 snapshot）。
- 状态：**设计稿，待主人确认后进入实现**；不改实现代码、不 commit、不 push、不开 PR。
