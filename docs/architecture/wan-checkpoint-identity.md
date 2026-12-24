# Wan `checkpoint_identity` 与 Phase A fixtures 方案设计

| Field | Value |
| --- | --- |
| Issue | [RL-Kernel #1352](https://github.com/RL-Align/RL-Kernel/issues/1352) row 01 (`checkpoint_identity`) |
| Owner | CPU @Xingkai98 |
| Branch | `feat/rfc1352-row01-checkpoint-identity`，base `origin/test-wan` |
| Status | 方案已通过 Round 06 复审（0 阻断）；实现已提交本地分支，待主人/维护者确认 §8 未决项后推送 PR |
| 相关资产 | 本文：[`docs/architecture/wan-checkpoint-identity.md`](wan-checkpoint-identity.md) · 一页图：[`docs/assets/rfc/wan/checkpoint-identity-onepager.svg`](../assets/rfc/wan/checkpoint-identity-onepager.svg) · 一页图文字版：[`wan-checkpoint-identity-onepager.md`](wan-checkpoint-identity-onepager.md) · 审阅记录：[`wan-checkpoint-identity-review.md`](wan-checkpoint-identity-review.md) |

> 说明：本文中的 pinned 数值是 2026-12-24 通过 Hugging Face Hub API 观察到的**暂定值**（本机 `huggingface.co` 直连不可达，经 `hf-mirror.com` 镜像读取）；正式实现前须由 owner/维护者在官方 Hub 或主人认可的 snapshot 上复核后再写入 manifest。数值来源、可复核命令与风险见 §6 与 §8。

---

## 1. 背景

RFC #1352 的 Phase A 目标是在 **Wan2.1-T2V-1.3B** 与 **Wan2.2-TI2V-5B** 上做到：同一 execution profile、同一 checkpoint、同一 fixture 下，rollout 与 training 的每个 velocity、latent 和 log-probability 逐 bit 一致，并可与 native Diffusers 对比。若输入资产不一致，后续所有数值门禁和 replay 结论都不可信，因此 row 01 是 foundation P0、CPU-only、无前置依赖。

当前风险主要来自四类：

1. **模型身份混淆**：两个 Diffusers transformer checkpoint 的 state dict 都有完全相同的 **825 个 tensor 名称**、30 个 block，且源 dtype 均为 F32；只有 shapes 与配置字段不同。把 `Wan2.2-TI2V-5B` 的 `config.json` 与 `Wan2.1-T2V-1.3B` 的权重配对时，只按 tensor name 或 layer 数检查不会报错，必须在加载前拒绝。
2. **权重精度与转换不一致**：上游 1.3B/5B transformer 权重以 **FP32** 发布，而 RFC §3 规定严格 profile 使用 VeRL-Omni 的 **全参数 BF16** precision map（包括 `time_embedder`、`scale_shift_table`、`norm2`、`norm_q`、`norm_k`；不采用 Diffusers 的 `_keep_in_fp32_modules` 映射）。如果 rollout、trainer、weight sync 三处各自转换、四舍五入点或 dtype 不同，权重本身就会出现 bit 级差异。需要固定“转换后权重”的可复现 digest，并让两侧在加载/同步时检查。
3. **fixture 漂移**：`wan13-short`、`wan13-long`、`wan5-recipe` 的 prompts、seeds、pixels/latent geometry 或 sampler 设置变化，会改变 token 数、latent 形状、噪声和轨迹；replay 及训练对比必须基于同一份固定 fixture。
4. **资产可追溯性不足**：需要固定 revision、configs、文件大小、已发布 SHA-256 与 licence；仓库内不能存放大权重，只能存 metadata 与 digest。

row 01 的产出因此是**资产身份与 fixture 身份的唯一可信来源（SSOT）**：后续 row 02（trajectory adapter）、row 03（evidence format）、row 15（full forward）、row 18/19（rollout/train binding）、row 20/41（recipe）都从这里读取 checkpoint/fixture 身份，而不是各自复制常量。

---

## 2. 任务范围与验收点（对应 issue row 01）

issue row 01 原文验收点与方案对应关系：

| # | 验收点 | 本方案落实 | 验证 |
| --- | --- | --- | --- |
| 1 | Pin revisions, configs, file sizes, published SHA-256 values and licence for 1.3B and 5B | `rl_engine/models/wan/checkpoint.json` 固定两个 Diffusers repo 的 revision、完整文件清单（path/size/SHA-256/来源）、config fingerprint、README licence 证据 | manifest schema 测试 + 文件大小/SHA-256 反例测试 + config/licence 反例测试 |
| 2 | Check tensor names, shapes and dtypes from the safetensors headers | 读取**两个 repo 全部 17 个 safetensors shard**的 header（不加载 tensor payload）：transformer（1.3B 2 shards / 5B 5 shards）做 825-key exact schema（name+shape+dtype F32）与 index/offset/连续性/文件大小校验；VAE（各 1 shard）与 text_encoder（1.3B 5 shards F32 / 5B 3 shards BF16）通过 header-only 记录 `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`（由 sorted {name:[dtype,shape]} canonical JSON 计算）逐 shard 校验 names/shapes/dtypes | header parser 边界测试 + 825-key schema 测试 + 17-shard 真实录制 header 测试 + 1.3B/5B shape 互换反例 |
| 3 | Publish the digest of the weights after the BF16 conversion | 定义规范化 CPU FP32→BF16（round-to-nearest-even）转换、全参数 precision map 和 canonical tensor digest；在 manifest 中发布 `bf16_tensor_digest` 与 spec id | synthetic tensor digest golden 测试 + shard/顺序/精度不变量测试 + 实权重一次性验证命令 |
| 4 | Fix the seeds, prompts and geometry of the three Phase A fixtures | `rl_engine/models/wan/phase_a_fixtures.json` 固定 `wan13-short`、`wan13-long`、`wan5-recipe` 的 prompt/negative prompt、seeds、pixel/latent geometry、tokens、text tokens、sampler 参数，并计算 fixture fingerprint | geometry 推导测试 + prompt/seed/几何篡改反例 + H/W 互换反例 + fingerprint 测试 |
| 5 | A 5B config paired with 1.3B weights is rejected | 在任何 tensor load 之前做 profile/config/weights 三方交叉校验：config 字段、model_index/VAE channels、由 config 推导的 tensor schema、以及 pinned profile 必须同时匹配 | 显式测试 5B config + 1.3B weight layout 被拒绝（及反向），断言错误在加载前抛出 |

### 2.1 范围边界（关键范围决策见 §8）

- **固定两个 Diffusers checkpoint repo**：
  - `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` @ `0fad780a534b6463e45facd96134c9f345acfa5b`（Apache-2.0）
  - `Wan-AI/Wan2.2-TI2V-5B-Diffusers` @ `b8fff7315c768468a5333511427288870b2e9635`（Apache-2.0）
- **完整文件 inventory 均 pin**（排除 `.gitattributes`、`assets/`、`examples/`）：1.3B 共 20 个文件，5B 共 21 个文件，包含 pipeline/model_index、scheduler config、transformer config/index/shards、VAE config/weights、text_encoder config/index/shards、tokenizer 文件、README licence 证据。小文件（非 LFS）记录 `sha256_source: "computed_at_revision"`，LFS 权重 shard 记录 `sha256_source: "hf_lfs_oid"`（即 Hub 发布的 SHA-256）。
- **全部 safetensors headers 均校验，payload 深度校验聚焦 transformer**：两个 repo 共 **17 个 safetensors shard**（1.3B：transformer 2 + VAE 1 + text_encoder 5；5B：transformer 5 + VAE 1 + text_encoder 3）；所有 shard 的 header 都做 names/shapes/dtypes 检查与 `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256` pin（header-only range 或本地读取，无需下载 aux payload）。transformer 另做显式 825-tensor schema 与 index/offset/连续性/文件大小校验，因为 Phase A forward/backward 与 BF16 precision map 只消费 transformer；UMT5 features 按 RFC “recorded once and reused”，VAE/video decode 不在 Phase A，因此 **BF16 digest 只覆盖 transformer**（见 §8 #3）。VAE/text_encoder 权重 payload 默认不做全量 SHA-256 重算（仅 pin 发布的 size/SHA），`--include-auxiliary-weights` 可显式开启全量 hash。
- **本地 snapshot 两种 scope**（规则矩阵见 §4.3）：`transformer`（最小集合：`transformer/config.json`、index、2/5 个 transformer shards；README/model_index/VAE config/aux 文件可选，存在即校验）与 `full-repo`（20/21 个 pin 路径全部**存在**并校验 size；aux LFS 权重默认不读 payload、不计算 SHA-256，`--include-auxiliary-weights` 额外校验其 payload SHA-256；所有 safetensors headers 始终校验）。`--remote-metadata` 只做在线小流量审计（全部 17 个 header + 小 metadata 文件），不下载 payload。`--root` 单个 PATH 只对应**一个** checkpoint repo snapshot，不与 `--profile all` 组合（见 §4.3/§5.2）。
- **不存权重**：仓库只放 metadata/JSON/SVG/代码，不放入 `.safetensors` 权重（也不放 BF16 转换产物）。
- **不改实现**：本轮只产出方案文档、一页图与审阅记录；实现文件、测试、PR 均在主人确认后创建。

### 2.2 暂定 pins（2026-12-24 观察值，正式实现前需官方源复核）

两个 repo 的 licence 均来自 `README.md` YAML frontmatter `license: apache-2.0`；两个 repo 根目录都没有独立 `LICENSE` 文件，因此 licence pin 使用 `README.md` 的 SHA-256 + frontmatter 解析。

| 字段 | Wan2.1-T2V-1.3B-Diffusers | Wan2.2-TI2V-5B-Diffusers |
| --- | --- | --- |
| revision | `0fad780a534b6463e45facd96134c9f345acfa5b` | `b8fff7315c768468a5333511427288870b2e9635` |
| licence (README frontmatter) | `apache-2.0` → SPDX `Apache-2.0` | `apache-2.0` → SPDX `Apache-2.0` |
| README.md | 18,116 B · `816554be63d52aceaf640948c87ae0888887846ee2d2cdcc48231b3322089e37` | 17,633 B · `b7120bb210ab14defe6cabd7ac4bf568d0f5fde42f88ea4ac3cfec9516dc2c0c` |
| model_index.json | 400 B · `b8b28e022329acf975e027579a1d2dc3de44dba28f4c909b98a880fbf5b0de7d` | 499 B · `6a72faeb564b0e894aea8fc4ef27241106eb739e8584e869b61589a65473add7` |
| scheduler/scheduler_config.json | 751 B · `3fed2abbd9bbc301a74db01947198057ec5049808910dccab320925bf27bea6e`（`flow_shift: 3.0`） | 820 B · `571a3eed68bcd943a61b9fea8efa9e141472216ada59f928c8b5128ce24b32e0`（`flow_shift: 5.0`） |
| transformer/config.json | 465 B · `0b093fa072e9ff28763febe9b964ee582f566733a6d6709deb9dfba1bde16b81` | 495 B · `dc00d9866e72cf77db6b531aaa33be4dc7148fef9338442bd0ae9181f7075e9b` |
| transformer index | 73,296 B · `dcbcf3497134a3f50557ff069dd7d2c84b5c4d8c5932472f6bdb780fb4016589` | 73,297 B · `d6c1f72d86fbddef8fb5ef1c03f5b56b2bfdb6ae58032db98c6019fd1dae9021` |
| transformer shards（LFS 发布 SHA-256 + size） | 2 shards：`4,998,781,576 B` `6d011927…3a24`；`677,289,072 B` `b92ec230…f872` | 5 shards：`4,978,254,344 B` `511bec83…82be`；`4,846,784,976 B` `7c427249…c193`；`4,972,658,392 B` `e9c3d0c7…6424`；`4,846,785,080 B` `a3311217…34c5`；`354,751,840 B` `78b65568…e719` |
| transformer payload（index metadata `total_size`） | 5,675,987,200 B | 19,999,150,848 B |
| transformer tensor 数 / 块数 / dtype | 825 / 30 / 全 F32 | 825 / 30 / 全 F32 |
| 全部 safetensors header（17 shards 合计） | 8 shards：transformer 2 + VAE 1（F32,194 tensors）+ text_encoder 5（F32,242 tensors）；header JSON 合计 135,552 B，tensors 1,261 | 9 shards：transformer 5 + VAE 1（F32,196 tensors）+ text_encoder 3（BF16,242 tensors）；header JSON 合计 137,384 B，tensors 1,263 |
| transformer 关键 config | 12 heads × 128 = 1536；FFN 8960；in/out 16；patch (1,2,2)；text 4096；freq 256；layers 30；eps 1e-6；`cross_attn_norm=true`；`qk_norm="rms_norm_across_heads"`；`image_dim=null`；`added_kv_proj_dim=null` | 24 heads × 128 = 3072；FFN 14336；in/out 48；patch (1,2,2)；text 4096；freq 256；layers 30；eps 1e-6；`cross_attn_norm=true`；`qk_norm="rms_norm_across_heads"`；`image_dim=null`；`added_kv_proj_dim=null` |
| model_index 关键项 | `WanPipeline`；transformer `WanTransformer3DModel`；scheduler `UniPCMultistepScheduler`；text_encoder `UMT5EncoderModel`；tokenizer `T5TokenizerFast`；vae `AutoencoderKLWan` | 同左，另有 `expand_timesteps: true`、`boundary_ratio: null`、`transformer_2: [null, null]` |
| VAE config / 几何因子 | `z_dim=16`；`dim_mult=[1,2,4,4]`；`temperal_downsample=[false,true,true]` → spatial stride 8，temporal stride 4 | `z_dim=48`；`scale_factor_spatial=16`，`scale_factor_temporal=4`，`patch_size=2`，`dim_mult=[1,2,4,4]` |
| 文件数 / 总大小（排除 assets/examples/.gitattributes） | 20 files / 28,928,905,975 B（其中 text_encoder 22,723,695,074 B，VAE 507,592,616 B） | 21 files / 34,201,436,033 B（其中 text_encoder 11,361,874,539 B，VAE 2,818,779,509 B） |

完整 20/21 文件清单以 Hub tree API 为准，由 manifest 生成时写入；transformer shard 的完整 SHA-256 见 §9 附录。

---

## 3. 现有代码基线（可复用资产）

在 `test-wan` 上目前**没有** Wan model package 或 checkpoint/fixture 代码，只有 row 06 的 `tests/ops/norm/test_wan_qk_rmsnorm.py`（及 CUDA RMSNorm 资格测试）。可复用的模式与代码基线：

| 现有资产 / 先例 | 可复用内容 | 采用方式 |
| --- | --- | --- |
| `rl_engine/config/workloads/qwen3_8b.json` + `rl_engine/config/workload.py` | `model_identity` 的 revision/config_fingerprint/weight_snapshot 结构；`weight_snapshot_hash`（sorted shard records）；`fixture_hash`/`manifest_identity_hash` 的 canonical JSON（`sort_keys=True, separators=(",", ":")`） | Wan manifest 沿用相同风格：shard 记录含 `filename/size_bytes/sha256`；fixture 使用 canonical JSON fingerprint；不直接复用 Qwen3 专用 schema |
| `rl_engine/models/qwen3/reference.py:verify_hf_weight_snapshot` · `tools/weights/prepare_ws1_weights.py` | revision + index SHA-256 + shard size/SHA-256 + content hash 的校验顺序；`snapshot_download` 按 `allow_patterns` 下载 | Wan 工具沿用“先 size、再 SHA-256、最后内容/结构校验”的顺序；增加 offline/range metadata 模式 |
| `test-wan` 上 `tests/ops/norm/test_wan_qk_rmsnorm.py` | 已固定 Wan 宽度与 token 长度：`(1536, 512/9360/32760)` 与 `(3072, 1024/2640)`，以及 head width 128、eps 1e-6 | 作为 fixture 的 `text_tokens`/`tokens` 交叉校验来源：1.3B 512 text tokens、5B 1024 text tokens；9360/32760/2640 video tokens |
| `test-magi2`（issue 点名的 reuse candidate）：PR #1308 `rl_engine/models/magi2/checkpoint_identity.py` | 纯 stdlib 的 `read_safetensors_header` / `_validate_safetensors_layout`（header 长度上限、offset 越界/重叠/末尾匹配文件大小、dtype/shape 检查）；`published_hashes` 与 `locally_verified_hashes` 分离；README frontmatter licence 解析；严格 config 校验与结构化 `ValidationIssue` | 按 RFC porting rule 适配并注明 prior art，不整包搬 2,334 行；只取 Wan 所需纯函数与接口风格；Wan 特有 config/tensor schema/fixture 在 `rl_engine/models/wan/` 内实现 |
| 其他模型 row 01 先例（跨分支）：SANA #1349、LongCat #1345、Kandinsky #1265 | `checkpoint.json` + tiny verifier（SANA）；每个 safetensors 的 key-sorted layout SHA-256（LongCat）；component/profile/config contract + `pinned_*.json` + 生成器（Kandinsky）；CPU-only 测试和 “How to review pins” 写法 | Wan manifest 采用 component + file + transformer tensor schema；测试规模与 PR 描述风格对齐这些 PR |
| `test-magi2` PR #1305（evidence schema）、#1309（reference capture） | row 02/03 会使用的 evidence/identity 字段命名与 profile id 概念 | row 01 只预留稳定的 `checkpoint_id`、digest、`fixture_fingerprint` 字段；不实现 evidence schema；实现前与 row 02/03 owner 对齐字段名（见 §8） |

> 这些跨分支先例不在 `test-wan` 上，不在本 PR 中 merge 其分支；按 RFC porting rule 只移植必要逻辑并在 PR body 中链接 prior art。

---

## 4. 方案设计

### 4.1 文件布局与数据格式

新增文件（实现阶段才创建；本轮仅设计）：

| 路径 | 职责 |
| --- | --- |
| `rl_engine/models/wan/__init__.py` | 导出 public API（纯 import，不触发重依赖） |
| `rl_engine/models/wan/checkpoint.json` | 两个 checkpoint 的 pinned identity manifest（revision、licence、config fingerprint、文件清单、transformer schema、BF16 digest） |
| `rl_engine/models/wan/checkpoint_identity.py` | 纯 stdlib 的身份/元数据校验核心：profile/manifest 加载、safetensors header parser、config↔weights 绑定、文件 SHA-256、fixtures cross-ref（不 import torch） |
| `rl_engine/models/wan/bf16_digest.py` | torch 依赖的 `Bf16TensorDigest`/转换/整字典封装（延迟 import 或在独立模块中被 CLI/引擎按需导入） |
| `rl_engine/models/wan/phase_a_fixtures.json` | 三个 Phase A fixtures 的 seeds/prompts/geometry/sampler 与 fingerprint |
| `rl_engine/models/wan/fixtures.py` | 纯 stdlib fixture dataclass/loader、geometry 推导与校验、fixture↔checkpoint 绑定、fingerprint |
| `tools/weights/verify_wan_checkpoint.py` | CLI：offline snapshot/metadata 校验；remote metadata 审计；下载并调用 `bf16_digest` 流式计算/校验 digest |
| `tests/models/wan/__init__.py` · `test_checkpoint_identity.py` · `test_bf16_digest.py` · `test_phase_a_fixtures.py` · `tests/data/wan/headers/*.header.bin` | CPU-only 单测与反例测试；17 个 shard 的 header-only 录制原始字节 fixtures（`8B prefix + raw JSON header`，约 273 KB，无 tensor payload） |
| `docs/architecture/wan-checkpoint-identity*.md` · `docs/assets/rfc/wan/checkpoint-identity-onepager.svg` · `reports/experiments/wan-checkpoint-identity/reviews/` | 设计文档、一页图与审阅记录（本方案产出） |

> 目录约定：`pyproject.toml` 的 `setuptools.packages.find.include = ["rl_engine*"]` 与 `package-data = ["**/*.json", ...]` 会自动包含 `rl_engine/models/wan/` 及其 JSON manifest；`tests/models/wan/` 位于 pytest `testpaths` 下；`tests/runtime/test_layout_compatibility.py` 不枚举 model package，因此不需要额外注册，`python ci/run.py layout` 只需通过。`docs/.nav.yml` 的 `architecture/*` 自动收录新增顶层文档，实现 PR 会运行 `mkdocs build --strict -f mkdocs.yaml` 验证链接/导航。

`checkpoint.json` 数据格式（字段设计，实际完整值由生成/实现填入）：

```json
{
  "schema_version": "wan-checkpoint-identity-v1",
  "checkpoints": {
    "wan2.1-t2v-1.3b": {
      "checkpoint_id": "wan2.1-t2v-1.3b",
      "hf_repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
      "revision": "0fad780a534b6463e45facd96134c9f345acfa5b",
      "license": "Apache-2.0",
      "license_source": {"path": "README.md", "size_bytes": 18116, "sha256": "..."},
      "components": {
        "root": ["README.md"],
        "pipeline": ["model_index.json"],
        "transformer": ["transformer/config.json", "transformer/*.safetensors", "transformer/*.index.json"],
        "vae": ["vae/config.json", "vae/*.safetensors"],
        "text_encoder": ["text_encoder/config.json", "text_encoder/*.index.json", "text_encoder/model-*.safetensors"],
        "tokenizer": ["tokenizer/*"],
        "scheduler": ["scheduler/scheduler_config.json"]
      },
      "config_fingerprint": {
        "pipeline": {
          "raw_fields": {"_class_name": "WanPipeline", "_diffusers_version": "0.33.0.dev0", "transformer": ["diffusers", "WanTransformer3DModel"], "scheduler": ["diffusers", "UniPCMultistepScheduler"], "text_encoder": ["transformers", "UMT5EncoderModel"], "tokenizer": ["transformers", "T5TokenizerFast"], "vae": ["diffusers", "AutoencoderKLWan"], "expand_timesteps": false, "boundary_ratio": null, "transformer_2": [null, null]},
          "derived": {}
        },
        "transformer": {"raw_fields": {"_class_name": "WanTransformer3DModel", "_diffusers_version": "0.33.0.dev0", "added_kv_proj_dim": null, "attention_head_dim": 128, "cross_attn_norm": true, "eps": 1e-06, "ffn_dim": 8960, "freq_dim": 256, "image_dim": null, "in_channels": 16, "num_attention_heads": 12, "num_layers": 30, "out_channels": 16, "patch_size": [1, 2, 2], "pos_embed_seq_len": null, "qk_norm": "rms_norm_across_heads", "rope_max_seq_len": 1024, "text_dim": 4096}, "derived": {"inner_dim": 1536}},
        "vae": {"raw_fields": {"_class_name": "AutoencoderKLWan", "_diffusers_version": "0.33.0.dev0", "attn_scales": [], "base_dim": 96, "dim_mult": [1, 2, 4, 4], "dropout": 0.0, "latents_mean": {"type": "float_list", "length": 16}, "latents_std": {"type": "float_list", "length": 16}, "num_res_blocks": 2, "temperal_downsample": [false, true, true], "z_dim": 16}, "derived": {"latent_spatial_stride": 8, "latent_temporal_stride": 4}},
        "scheduler": {"raw_fields": {"_class_name": "UniPCMultistepScheduler", "_diffusers_version": "0.33.0.dev0", "beta_end": 0.02, "beta_schedule": "linear", "beta_start": 0.0001, "disable_corrector": [], "dynamic_thresholding_ratio": 0.995, "final_sigmas_type": "zero", "flow_shift": 3.0, "lower_order_final": true, "num_train_timesteps": 1000, "predict_x0": true, "prediction_type": "flow_prediction", "rescale_betas_zero_snr": false, "sample_max_value": 1.0, "solver_order": 2, "solver_p": null, "solver_type": "bh2", "steps_offset": 0, "thresholding": false, "timestep_spacing": "linspace", "trained_betas": null, "use_beta_sigmas": false, "use_exponential_sigmas": false, "use_flow_sigmas": true, "use_karras_sigmas": false}, "derived": {}}
      },
      "files": {
        "README.md": {"size_bytes": 18116, "sha256": "816554be...9e37", "sha256_source": "computed_at_revision", "role": "license_evidence"},
        "model_index.json": {"size_bytes": 400, "sha256": "...", "sha256_source": "computed_at_revision", "role": "pipeline_config"},
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors": {"size_bytes": 4998781576, "sha256": "6d011927...3a24", "sha256_source": "hf_lfs_oid", "role": "transformer_weight", "header_bytes": 74368, "header_sha256": "b893a672...7c17", "tensor_count": 734, "tensor_layout_sha256": "...", "dtypes": ["F32"]},
        "vae/diffusion_pytorch_model.safetensors": {"size_bytes": 507591892, "sha256": "d6e524b3...e793", "sha256_source": "hf_lfs_oid", "role": "vae_weight", "header_bytes": 21760, "header_sha256": "959622a8...a6b1", "tensor_count": 194, "tensor_layout_sha256": "...", "dtypes": ["F32"]},
        "text_encoder/model-00001-of-00005.safetensors": {"size_bytes": 4972389712, "sha256": "c0ef3a14...9f99", "sha256_source": "hf_lfs_oid", "role": "text_encoder_weight", "header_bytes": 1352, "header_sha256": "3de4d0e9...add1", "tensor_count": 11, "tensor_layout_sha256": "...", "dtypes": ["F32"]}
      },
      "transformer": {
        "config_path": "transformer/config.json",
        "index_path": "transformer/diffusion_pytorch_model.safetensors.index.json",
        "shards": ["transformer/diffusion_pytorch_model-00001-of-00002.safetensors", "transformer/diffusion_pytorch_model-00002-of-00002.safetensors"],
        "tensor_count": 825,
        "tensor_payload_bytes": 5675987200,
        "source_dtype": "F32",
        "tensor_schema_sha256": "...",
        "tensors": {"patch_embedding.weight": ["F32", [1536, 16, 1, 2, 2]], "blocks.0.attn1.to_q.weight": ["F32", [1536, 1536]]}
      },
      "precision_map": {
        "precision_map_id": "verl-omni-wan-all-parameters-bf16-v1",
        "source_dtype": "F32",
        "target_dtype": "BF16",
        "rounding": "round-to-nearest-even",
        "scope": "all 825 transformer tensors, including time_embedder, scale_shift_table, norm2, norm_q, norm_k",
        "tensor_count": 825,
        "bf16_payload_bytes": 2837993600,
        "bf16_digest_spec": "rlk-wan-bf16-tensors-v1",
        "bf16_tensor_digest": "<实现阶段下载完整 transformer 权重后填入>"
      }
    },
    "wan2.2-ti2v-5b": { "...": "同结构，key 对应 5B 配置与 5 shards" }
  }
}
```

设计要点：

- `files` 条目统一含 `size_bytes`、`sha256`、`sha256_source`、`role`；`sha256_source` 只允许 `hf_lfs_oid`（Hub 对 LFS 文件发布的 SHA-256）或 `computed_at_revision`（在 pinned revision 下载该小文件后计算的 SHA-256；生成记录可保留 Hub tree 的 git blob oid 以便审计），其他值在 manifest 自检中拒绝。没有“把本地计算值伪装成 published 值”的字段。
- **全部 17 个 safetensors shard**（transformer 2/5、VAE 1/1、text_encoder 5/3）的 `files` 条目都**必填** `header_bytes`（**不含** 8B length prefix 的 JSON header 长度，与 §9/文件大小等式一致）、`header_sha256`（`8B length prefix + raw JSON header bytes` 的 SHA-256）、`tensor_count`、`tensor_layout_sha256`（该 shard 的 `name -> [dtype, shape]` 映射经 §4.1 canonical JSON 计算的 SHA-256）与 `dtypes` 允许集合（transformer/VAE/1.3B text_encoder 为 F32，5B text_encoder 为 BF16）。transformer 另有显式完整 825 项 `tensors` 映射（用于字段级 shape 诊断与 config 推导比较），并在 header 校验中同时核对 `tensor_layout_sha256`/`dtypes`；aux shard 以 `tensor_layout_sha256` + `tensor_count` + `dtypes` 校验 names/shapes/dtypes，不存 37.5 GB payload。
- **路径规范化**：Diffusers index `weight_map` 的值是相对 `transformer/` 的 shard basename；校验时映射为 `transformer/<basename>`，拒绝绝对路径、`..`、重复 basename 或不在 pinned shard 列表中的值。manifest `files` 的 path 使用 repo 相对 POSIX 路径且唯一；`README.md` 属于 `components.root`（role `license_evidence`），因此 licence 证据链完整。`tests/data/wan/headers/` 录制文件名按 `checkpoint_id/relative/path.replace("/", "__").header.bin` 规则映射并在测试中固定。
- **JSON 解析硬化**：`checkpoint.json`、`phase_a_fixtures.json`、transformer index 与 safetensors header 的 JSON 解析都拒绝重复 key（`object_pairs_hook`）与 `NaN`/`Infinity`（`parse_constant` 抛错）；manifest/fixtures 顶层未知 key 拒绝，`fixtures` 映射的 key 必须等于内部 `fixture_id`。
- **Canonical JSON 字节级规范**（所有 fingerprint/schema hash 共用）：`json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")`，无尾部换行；dict key 必须为字符串；int/float/bool/null 按 JSON 标准表示。`tensor_schema_sha256` = SHA-256(canonical JSON of `tensors` 映射本身，即 `{"<name>": ["F32", [d0, d1, ...]], ...}` 的完整 825 项，不含 `__metadata__` 与非 schema 字段)；`fixture_identity_sha256` = SHA-256(canonical JSON of 包含 `schema_version` 但不含 `fixture_identity_sha256` 自身的整个 fixtures 文档)；`fixture_fingerprint` = SHA-256(canonical JSON of 单个 fixture dict)，是**运行时派生值**（不写入 JSON；若未来要落盘，需定义排除自身字段的规则并升级 schema）。测试必须包含 `fixture_identity_sha256` 与三个 `fixture_fingerprint` 的**硬编码 golden** 字节/hex（不得由实现自动生成 golden，防止改动字面量后顺带重算哈希绕过测试）。
- `tensors` 与 `tensor_schema_sha256`：`tensors` 为 `name -> [dtype, shape]` 的完整 825 项映射；`tensor_schema_sha256` 是上述 canonical JSON 的摘要，方便快速比较与日志。若担心 manifest 体积，可只在 manifest 存 `tensor_schema_sha256` + 每个 shard 的 `tensors` 子映射；两者内容等价。825 项 × 2 模型 + 17 shard header/layout pins + 文件 pins + fixtures 预计约 150–250 KB，低于 pre-commit 500 KB/文件阈值。
- `config_fingerprint` 显式分为 **`raw_fields`（规范化后的原始文件字段视图）与 `derived`（由原始字段推导）两个命名空间**：`raw_fields` 的 key set 对每个 config 文件/每个 profile 固定（见下表）；缺失的已知可选字段在 `raw_fields` 规范化视图中按文档化 Diffusers 默认值补齐（仅 4 项：`model_index` 的 `expand_timesteps=false`/`boundary_ratio=null`/`transformer_2=[null,null]`；`transformer/config` 的 `pos_embed_seq_len=null`），未知/多余原始字段或缺失必需字段拒绝。`_class_name` 与 `_diffusers_version` 都在 `raw_fields` 中按精确值比较（字节身份同时由文件 SHA-256 固定）。`derived` 只存放真正推导值（`transformer.derived.inner_dim`、`vae.derived.latent_spatial_stride`/`latent_temporal_stride`），不冒充文件字段。`text_encoder/config.json` 的 `raw_fields` 包含全部 30 个键（`_name_or_path`, `architectures`, `classifier_dropout`, `d_ff`, `d_kv`, `d_model`, `decoder_start_token_id`, `dense_act_fn`, `dropout_rate`, `eos_token_id`, `feed_forward_proj`, `initializer_factor`, `is_encoder_decoder`, `is_gated_act`, `layer_norm_epsilon`, `model_type`, `num_decoder_layers`, `num_heads`, `num_layers`, `output_past`, `pad_token_id`, `relative_attention_max_distance`, `relative_attention_num_buckets`, `scalable_attention`, `tie_word_embeddings`, `tokenizer_class`, `torch_dtype`, `transformers_version`, `use_cache`, `vocab_size`；**无 `_class_name`**，transformers config 用 `architectures`/`model_type` 判别），语义上至少校验 `architectures == ["UMT5EncoderModel"]`、`model_type == "umt5"`、`d_model=4096`、`num_layers=24`、`vocab_size=256384` 与 `torch_dtype`（1.3B `float32` / 5B `bfloat16`）；tokenizer 文件不解析语义，类名由 `model_index.json` 的 `T5TokenizerFast` 校验，字节由文件 SHA-256 覆盖。VAE 的 `latents_mean`/`latents_std` 在 `raw_fields` 中规范化为 `{"type":"float_list","length":16}` 或 `length:48`（校验实际为 float 数组且长度匹配，由文件 SHA 覆盖原始字节）。需要 VAE channels 时读取 `vae/config.json` 的 `z_dim`。
- `precision_map.bf16_payload_bytes` 必须等于 `tensor_payload_bytes // 2`；`license_source` 的 `size_bytes`/`sha256` 必须与 `files["README.md"]` 完全一致；`tensors` key 集合必须与 index `weight_map` 集合一致；`files` path 唯一且属于定义的 component 清单（`README.md` 在 `components.root`）。

**config `raw_fields` 精确 key set（1.3B / 5B；实现生成器从 pinned config 写入，测试与真实 config 全键集比对）：**

| Config | 1.3B raw_fields key set（完整） | 5B 差异 |
| --- | --- | --- |
| `model_index.json` | `_class_name, _diffusers_version, scheduler, text_encoder, tokenizer, transformer, vae, expand_timesteps(default false), boundary_ratio(default null), transformer_2(default [null,null])`（10） | 使用文件实际 `expand_timesteps: true`、`boundary_ratio: null`、`transformer_2: [null,null]`（同 10 键） |
| `transformer/config.json` | `_class_name, _diffusers_version, added_kv_proj_dim, attention_head_dim, cross_attn_norm, eps, ffn_dim, freq_dim, image_dim, in_channels, num_attention_heads, num_layers, out_channels, patch_size, pos_embed_seq_len(default null), qk_norm, rope_max_seq_len, text_dim`（18） | 同 18 键（`pos_embed_seq_len: null` 来自文件）；值按 5B profile |
| `vae/config.json` | `_class_name, _diffusers_version, attn_scales, base_dim, dim_mult, dropout, latents_mean(summary), latents_std(summary), num_res_blocks, temperal_downsample, z_dim`（11） | 追加 `clip_output, decoder_base_dim, in_channels, is_residual, out_channels, patch_size, scale_factor_spatial, scale_factor_temporal`（19 键）；值按 5B profile |
| `scheduler/scheduler_config.json` | `_class_name, _diffusers_version, beta_end, beta_schedule, beta_start, disable_corrector, dynamic_thresholding_ratio, final_sigmas_type, flow_shift, lower_order_final, num_train_timesteps, predict_x0, prediction_type, rescale_betas_zero_snr, sample_max_value, solver_order, solver_p, solver_type, steps_offset, thresholding, timestep_spacing, trained_betas, use_beta_sigmas, use_exponential_sigmas, use_flow_sigmas, use_karras_sigmas`（26） | 追加 `time_shift_type, use_dynamic_shifting`（28 键）；值按 5B profile |
| `text_encoder/config.json` | 上述完整 30 键（1.3B `torch_dtype: float32`） | 同 30 键（5B `torch_dtype: bfloat16`） |
- `geometry`：建议把 VAE 推导出的 `latent_spatial_stride`/`latent_temporal_stride`/`z_dim` 放入 `config_fingerprint.vae`；fixture 校验只读该 profile 的 geometry，不接受调用方自行提供的 stride。
- `fixtures` 不塞进 `checkpoint.json`，单独放 `phase_a_fixtures.json`，由 loader 做交叉校验（fixture 的 `checkpoint_id` 必须存在且 geometry 匹配）。

`phase_a_fixtures.json` 数据格式：

```json
{
  "schema_version": "wan-phase-a-fixtures-v1",
  "fixture_identity_sha256": "<除本字段外整份 fixtures canonical JSON 的 SHA-256>",
  "fixtures": {
    "wan13-short": {
      "fixture_id": "wan13-short",
      "checkpoint_id": "wan2.1-t2v-1.3b",
      "prompt": "A red fox running across a snowy field at sunrise, cinematic, high detail.",
      "negative_prompt": " ",
      "seeds": {"data": 135201, "rollout": 135201},
      "pixels": {"height": 480, "width": 832, "frames": 21},
      "latent": {"channels": 16, "frames": 6, "height": 60, "width": 104},
      "tokens": 9360,
      "text_tokens": 512,
      "sampler": {
        "num_inference_steps": 10,
        "shift": 5.0,
        "cfg_scale": 5.0
      }
    },
    "wan13-long": { "...": "checkpoint_id wan2.1-t2v-1.3b; seeds 135202; frames 81; latent 16x21x60x104; tokens 32760; text_tokens 512; sampler 同上（SDE 细项待确认，见 §8 #4）" },
    "wan5-recipe": { "...": "checkpoint_id wan2.2-ti2v-5b; seeds data/rollout=42; pixels 704x1280x9; latent 48x3x44x80; tokens 2640; text_tokens 1024; sampler 包含 num_inference_steps=10, shift=5.0, cfg_scale=5.0, sde_type=dance_sde, noise_level=1.2, sde_window_size=2, sde_window_range=[0,5]" }
  }
}
```

> Fixture 字段精确性：顶层与子对象（`seeds`/`pixels`/`latent`/`sampler`）都定义精确 key set，缺键/多键拒绝；所有数值字段必须是 JSON int/float 且拒绝 bool 充当 int；`prompt` 必须非空且非纯空白 UTF-8 字符串；`negative_prompt` 必须精确为 `" "`（单 ASCII 空格）；`latent` 不包含 dtype（latent/noise dtype 属于 row 02/15/16 的数值契约，不纳入 row 01 geometry 身份，见 §8 #7）。**`sampler` 的允许 key set 按 fixture 类型定义**：`wan13-*` 当前精确为 `{num_inference_steps, shift, cfg_scale}`（RFC fixture 表固定的 3 个字段）；`wan5-recipe` 当前精确为 `{num_inference_steps, shift, cfg_scale, sde_type, noise_level, sde_window_size, sde_window_range}`（RFC 明确给出 recipe 设置）。1.3B 的 `sde_type`/`noise_level`/`sde_window_size`/`sde_window_range` 是提案，确认前不写入待冻结 fixture；若确认采用，需升级 `schema_version` 并重算 `fixture_identity_sha256`/golden。

### 4.2 Transformer tensor schema（来自真实 headers 的结构）

两个模型的 index 都是 **825** 项：`30 个 block × 27 + 15 个顶层 tensor`。由 config 推导的 schema 规则：

| 分组 | 数量 | key 模式 | 1.3B shape（`H=1536, F=8960, C=16`） | 5B shape（`H=3072, F=14336, C=48`） |
| --- | ---: | --- | --- | --- |
| patch embedding | 2 | `patch_embedding.weight/bias` | `[1536, 16, 1, 2, 2]` / `[1536]` | `[3072, 48, 1, 2, 2]` / `[3072]` |
| time embedder | 4 | `condition_embedder.time_embedder.linear_1/2.{weight,bias}` | `[1536, 256]`, `[1536]`, `[1536, 1536]`, `[1536]` | `[3072, 256]`, `[3072]`, `[3072, 3072]`, `[3072]` |
| time proj | 2 | `condition_embedder.time_proj.{weight,bias}` | `[9216, 1536]` / `[9216]` | `[18432, 3072]` / `[18432]` |
| text embedder | 4 | `condition_embedder.text_embedder.linear_1/2.{weight,bias}` | `[1536, 4096]`, `[1536]`, `[1536, 1536]`, `[1536]` | `[3072, 4096]`, `[3072]`, `[3072, 3072]`, `[3072]` |
| block self-attn | 10/block | `blocks.i.attn1.{to_q,to_k,to_v,to_out.0}.{weight,bias}` + `norm_q.weight`, `norm_k.weight` | `to_*`/`to_out.0`: `[1536, 1536]`/`[1536]`；norm: `[1536]` | `to_*`/`to_out.0`: `[3072, 3072]`/`[3072]`；norm: `[3072]` |
| block cross-attn | 10/block | `blocks.i.attn2.{to_q,to_k,to_v,to_out.0}.{weight,bias}` + `norm_q/norm_k.weight` | 同上（无 `add_k/v`、无 `norm_added_k`；`image_dim=null`, `added_kv_proj_dim=null`） | 同上 |
| block FFN | 4/block | `blocks.i.ffn.net.0.proj.{weight,bias}`, `blocks.i.ffn.net.2.{weight,bias}` | `[8960, 1536]`/`[8960]`, `[1536, 8960]`/`[1536]` | `[14336, 3072]`/`[14336]`, `[3072, 14336]`/`[3072]` |
| block norm2 | 2/block | `blocks.i.norm2.{weight,bias}` | `[1536]`/`[1536]` | `[3072]`/`[3072]` |
| block modulation | 1/block | `blocks.i.scale_shift_table` | `[1, 6, 1536]` | `[1, 6, 3072]` |
| output proj | 2 | `proj_out.{weight,bias}` | `[64, 1536]` / `[64]` | `[192, 3072]` / `[192]` |
| output modulation | 1 | `scale_shift_table` | `[1, 2, 1536]` | `[1, 2, 3072]` |

**由 config 推导 schema 的显式公式/条件**（`expected_transformer_schema` 实现必须按此推导，不得查 manifest 硬编码 1.3B/5B 数值）：

- `inner_dim = num_attention_heads * attention_head_dim`；`time_proj.weight = [6 * inner_dim, inner_dim]` + bias `[6 * inner_dim]`；`patch_embedding.weight = [inner_dim, in_channels, p_t, p_h, p_w]` + bias `[inner_dim]`；`proj_out.weight = [out_channels * prod(patch_size), inner_dim]` + bias `[out_channels * prod(patch_size)]`；
- 每个 block：`attn1/attn2` 的 `to_q/k/v/out.0.{weight,bias}` 均为 `[inner_dim, inner_dim]`/`[inner_dim]`（cross-attn 的 `kv_inner_dim = head_dim * heads = inner_dim`，Phase A 无 `added_kv_proj_dim`）；`norm_q.weight`/`norm_k.weight` = `[inner_dim]`（RMSNorm affine）；`norm2.{weight,bias}` = `[inner_dim]` 仅当 `cross_attn_norm=true`（false 时无该 key）；`ffn.net.0.proj.{weight,bias}` = `[ffn_dim, inner_dim]`/`[ffn_dim]`；`ffn.net.2.{weight,bias}` = `[inner_dim, ffn_dim]`/`[inner_dim]`；`scale_shift_table` = `[1, 6, inner_dim]`；顶层 `scale_shift_table` = `[1, 2, inner_dim]`；
- `norm1`/`norm3`/`norm_out` 无 affine 参数（不出现 key）；`image_dim`/`added_kv_proj_dim` 对 Phase A 两个 profile 必须为 `null`，非 null 拒绝；`patch_size` 必须为 `[1,2,2]`；任何 config 字段变化导致预期 schema 增减/改形时，用配置推导结果比较并配「篡改 config 字段 → schema 变化/拒绝」单测。

关键事实（以下均为 2026-12-24 经 `hf-mirror.com` 的**观察值，需官方 Hub 复核**；已用两个真实 index 与全部 17 个 shard header 交叉核对）：

- 两模型 transformer 的 **key name 集合完全相同**（均为 825），dtype 均为 F32；只有 shape 与 config 不同。因此仅检查 key set/层数无法发现 5B config + 1.3B weights 混用，**必须按 config 推导 shape 并逐项比较**。
- 每个 shard header 的观测（全部 17 个 shard 均 pin `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes`，见 §9.1/§9.3）：
  - 1.3B transformer：shard 1 header 74,368 B / 734 tensors；shard 2 9,064 B / 91 tensors；合计 825；`__metadata__ = {"format": "pt"}`；全部 `F32`；index `total_size = 5,675,987,200`。
  - 5B transformer：headers 20,992 / 20,936 / 20,176 / 21,040 / 600 B，tensors 207 / 207 / 198 / 207 / 6；合计 825；全部 `F32`；index `total_size = 19,999,150,848`。
  - VAE（各 1 shard，F32）：1.3B header 21,760 B / 194 tensors；5B header 23,128 B / 196 tensors。
  - text_encoder 自身：1.3B 5 shards 合计 **30,360 B / 242 tensors**（全 F32，header 1,352/8,256/7,800/8,184/4,768 B；加 VAE 的 aux 合计 52,120 B）；5B 3 shards 合计 **30,512 B / 242 tensors**（全 BF16，header 9,648/16,080/4,784 B；加 VAE 的 aux 合计 53,640 B）。
- 17 个 shard 的 `data_offsets` 都从 0 开始、连续无洞、最大 offset + `8 + header_len` 恰好等于文件大小；方案要求 parser 校验连续性/无重叠/不越界/末尾精确等于文件大小。**`header_bytes` 口径 = JSON header 字节数（不含 8B length prefix）**；`header_sha256` 口径 = `8B length prefix + raw JSON header bytes`。manifest 中每个 shard 的 `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes` 与测试中的 header-only 录制原始字节 fixtures（17 个 shard，总计约 273 KB，无 tensor payload）用于离线 golden 验证，防止“manifest 仅与自身/config 自洽”的循环证据。

### 4.3 校验 API 与错误模型

建议的公开接口（实现阶段可微调参数名，但语义保持不变）：

```python
# rl_engine/models/wan/checkpoint_identity.py —— 纯 stdlib，不 import torch
class CheckpointIdentityError(ValueError): ...

@dataclass(frozen=True)
class TensorSpec:
    dtype: str
    shape: tuple[int, ...]

@dataclass(frozen=True)
class PinnedFile:
    path: str; size_bytes: int; sha256: str; sha256_source: str; role: str
    header_bytes: int | None = None; header_sha256: str | None = None
    tensor_count: int | None = None; tensor_layout_sha256: str | None = None
    dtypes: tuple[str, ...] = ()

@dataclass(frozen=True)
class CheckpointProfile:
    checkpoint_id: str; hf_repo: str; revision: str; license: str
    config_fingerprint: Mapping[str, Any]
    files: Mapping[str, PinnedFile]
    transformer_tensors: Mapping[str, TensorSpec]
    precision_map: Mapping[str, Any]

@dataclass(frozen=True)
class HeaderInfo:
    shard_path: str; header_bytes: int; header_sha256: str
    tensors: Mapping[str, TensorSpec]; file_size: int  # header_bytes 不含 8B prefix；header_sha256 含 8B prefix

@dataclass(frozen=True)
class CheckResult:
    name: str; status: str; expected: Any; actual: Any; detail: str = ""  # status: passed|failed|skipped

@dataclass(frozen=True)
class VerificationReport:
    checkpoint_id: str; scope: str; mode: str; ok: bool
    checks: tuple[CheckResult, ...]; digests: Mapping[str, str] = field(default_factory=dict)

def load_checkpoint_profile(checkpoint_id: str) -> CheckpointProfile: ...  # 仅读 manifest，无 I/O 其它文件
def expected_transformer_schema(config: Mapping[str, Any], *, model_index: Mapping[str, Any] | None = None) -> dict[str, TensorSpec]: ...
def read_safetensors_header(blob_or_path, *, label: str = ..., expected_file_size: int | None = None) -> HeaderInfo: ...  # 只读 8B prefix + JSON header；remote 传 pinned size
def validate_safetensors_header(header: HeaderInfo, *, expected: Mapping[str, TensorSpec] | None, layout_sha256: str | None, allowed_dtypes: set[str], shard_path: str, file_size: int, expected_shard_keys: set[str] | None) -> None: ...
def verify_config_binding(profile: CheckpointProfile, *, transformer_config: Mapping[str, Any], model_index: Mapping[str, Any] | None = None, vae_config: Mapping[str, Any] | None = None) -> None: ...
def verify_index_and_headers(profile: CheckpointProfile, *, transformer_config: Mapping[str, Any], weight_headers: Mapping[str, HeaderInfo], index: Mapping[str, Any] | None = None) -> None: ...
def verify_config_and_weights(profile: CheckpointProfile, *, transformer_config: Mapping[str, Any], weight_headers: Mapping[str, HeaderInfo], model_index: Mapping[str, Any] | None = None, vae_config: Mapping[str, Any] | None = None, index: Mapping[str, Any] | None = None) -> None: ...
def verify_snapshot(root: Path, *, checkpoint_id: str, scope: str = "transformer", verify_content: bool = True, include_auxiliary_weights: bool = False, verify_digest: bool = False, verify_fixtures: bool = True, raise_on_failure: bool = False) -> VerificationReport: ...
def preload_guard(profile: CheckpointProfile, *, root: Path | None = None, transformer_config: Mapping[str, Any] | None = None, weight_headers: Mapping[str, HeaderInfo] | None = None, model_index: Mapping[str, Any] | None = None, vae_config: Mapping[str, Any] | None = None, index: Mapping[str, Any] | None = None, verify_content: bool = False) -> None: ...  # 加载器 pre-load 边界；无状态 fail-closed，失败必抛

# rl_engine/models/wan/bf16_digest.py —— lazy import torch
class Bf16TensorDigest:
    """Streaming canonical BF16 digest; stores one 32-byte record digest per tensor (~26 KB for 825)."""
    def __init__(self, profile: CheckpointProfile, *, digest_spec: str | None = None) -> None: ...  # default = profile.precision_map.bf16_digest_spec
    def add_source_tensor(self, name: str, tensor: torch.Tensor) -> None: ...  # F32 -> CPU RNE BF16; validate dtype/shape/finite + post-cast finite
    def add_bf16_tensor(self, name: str, tensor: torch.Tensor) -> None: ...    # already BF16; validate dtype/shape/finite, no second rounding
    def hexdigest(self) -> str: ...  # requires expected key set complete; order-independent updates

def bf16_tensor_digest_from_state_dict(profile: CheckpointProfile, tensors: Mapping[str, torch.Tensor], *, input_dtype: str) -> str: ...  # convenience wrapper over Bf16TensorDigest
def convert_transformer_to_bf16(profile: CheckpointProfile, tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]: ...  # convenience only; full 5B dict needs ~30 GB RAM, not used by CLI
```

**接口覆盖范围**：直接 API（`verify_config_binding`/`verify_index_and_headers`/`verify_config_and_weights`/`preload_guard`）覆盖 transformer config、可选 `model_index`/`vae_config`/index/headers；`scheduler/scheduler_config.json` 与 `text_encoder/config.json` 的语义校验由 `verify_snapshot`/CLI 读取本地或远程文件时执行（如需在下游显式传入可新增可选参数，但不属于 row 01 loader pre-load guard 的必要输入）。**接口输入/执行顺序（固定，消除 index/model_index/vae 缺失歧义）**：

- `weight_headers` 的结构 = `Mapping[shard 相对路径, HeaderInfo]`（不是 tensor name 映射）；`HeaderInfo.tensors` = tensor name -> `TensorSpec(dtype, shape)`；`header_bytes` 不含 8B prefix、`header_sha256` 含 8B prefix；`file_size` 是 shard 文件大小。
- `verify_config_binding` 顺序：profile/config 字段 →（若提供 `model_index`）组件类名/tokenizer/`expand_timesteps`/`boundary_ratio`/`transformer_2` →（若提供 `vae_config`）`z_dim`/stride 推导与 `transformer_config.in_channels == z_dim` 交叉校验。
- `verify_index_and_headers` 顺序：（若提供 `index`）`weight_map` key 集合/basename 规范化/`total_size`/shard 分配 → **config 推导 schema vs 每个已提供 header**（shape/dtype/key，先于 profile header pin 给出字段级 shape mismatch）→ profile 的 `tensors`/`tensor_layout_sha256`/`dtypes`/`header_bytes`/`header_sha256`/`tensor_count` pin 校验。config-derived schema 的字段比较顺序固定为：`patch_embedding.weight`、`proj_out.weight`，其余 key 按 UTF-8 字节序排序；因此 1.3B headers vs 5B config 的首个 mismatch 确定是 `patch_embedding.weight`（expected `[3072,48,1,2,2]` vs actual `[1536,16,1,2,2]`）。`verify_config_and_weights` 依次调用 `verify_config_binding` 再 `verify_index_and_headers`；`weight_headers` 非空；`index`/`model_index`/`vae_config` 可选，提供则校验。
- `preload_guard`：**无状态 fail-closed**——必须提供 `root` 或显式 `transformer_config` + 非空 `weight_headers` 之一组，且不能同时提供 `root` 与显式 config/headers（冲突即抛 `CheckpointIdentityError`）。`root` 模式内部调用 `verify_snapshot(root=root, checkpoint_id=profile.checkpoint_id, scope="transformer", verify_content=verify_content, verify_digest=False, verify_fixtures=True, raise_on_failure=True)`；**热路径默认 `verify_content=False`、`verify_digest=False`**（只做 size/header/schema/config/fixture，不读 payload；需要完整性哈希时显式 `verify_content=True`）。显式模式要求 `transformer_config` 与 `weight_headers`，`model_index`/`vae_config`/`index` 可选但提供即校验；若显式参数与 root 同时提供则拒绝。所有缺失/冲突/不匹配都抛 `CheckpointIdentityError`，绝不在参数缺失时返回通过。`preload_guard` 不持有缓存状态、不提供缓存参数或基于 stat 的缓存；是否在 load/weight sync 后缓存验证结果、按 weight version 失效由下游 row 18/19 决定（见 §4.5/§8 #12）。全量 payload SHA-256/digest 是显式 opt-in 或一次性审计。
- `verify_snapshot` 内部按 §4.4 顺序执行全部检查并默认包含 fixture checks（`verify_fixtures=True`；整份 `phase_a_fixtures.json` 的三个 fixture 及与各 profile 的绑定都会被校验，`--scope` 不影响 fixture 校验；report 中 check name 以 `fixtures.` 前缀）；`--scope transformer` 仍执行 fixture geometry（vae_config 缺失时按 §4.6 规则记为 skipped 并校验与 profile pin 一致）；`--print-manifest-summary` 只输出 `fixture_identity_sha256` 与摘要字段，不替代 `verify_snapshot` 的完整 fixture 校验。

`checkpoint_identity.py`/`fixtures.py`/header/manifest/config/文件校验保持**纯 stdlib**，`--remote-metadata` 与 metadata-only 校验在未安装 torch 的环境也可用（测试用 import blocker 断言）；`bf16_digest.py` 与 CLI 的下载/转换路径才导入 torch。`tests/models/wan/` 与 CLI 的流式路径使用 `load_checkpoint_profile` → `verify_snapshot`（或 `preload_guard`）→ 逐 tensor 读取（`safe_open`/mmap）并喂给 `Bf16TensorDigest`（`add_source_tensor` 或 `add_bf16_tensor`）→ `hexdigest()` 与 manifest pin 比较。`bf16_tensor_digest_from_state_dict`/`convert_transformer_to_bf16` 只是同一 hasher 的整字典封装，供单测、小模型或已经持有内存权重的一侧使用；**不得**用于 5B 全量流式校验。

**失败语义（分层，消除 throw vs report 歧义）**：

- **输入/结构错误**（参数非法、manifest/config JSON 无法解析、header 截断/非法 JSON、profile 未知、`--root` 与 `--profile all` 冲突等）：直接抛 `CheckpointIdentityError`（CLI 映射为非零退出）。
- **即时校验 API**（`validate_safetensors_header`、`verify_config_and_weights`、`preload_guard`）：发现 mismatch 立即抛 `CheckpointIdentityError`，异常消息含 checkpoint_id/文件/字段/expected/actual；这是下游 loader 的 pre-load guard 边界（`preload_guard` 必须在下游调用 `load_state_dict`/分配权重前调用）。
- **汇总校验 API**（`verify_snapshot`）：可收集的 mismatch 记录为 `CheckResult(status="failed")` 并返回 `VerificationReport(ok=False)`；因模式而跳过的检查记录 `status="skipped"`（不计入失败，但报告 `mode`/skipped 列表）；`raise_on_failure=True` 时在返回前抛 `CheckpointIdentityError` 并把 `.report` 附在异常上；默认 `False`。CLI 使用 report 展示 checks 并以 `ok` 决定退出码；下游 loader 使用 `raise_on_failure=True` 或 `preload_guard`。
- `verify_content=True` 计算应检查的 payload SHA-256（`--metadata-only` 下为 False）；`verify_digest=True` 要求完整 transformer 源文件并计算 BF16 digest；与 `--metadata-only` 同用时为非法参数。`VerificationReport` 最小稳定字段 = `checkpoint_id/scope/mode/ok/checks(name,status,expected,actual,detail)/digests`；`--print-manifest-summary` 输出同构 JSON 摘要（`checkpoint_id`/`revision`/`license`/`files` 计数/`tensor_count`/`bf16_tensor_digest`/`fixture_identity_sha256`），并有 golden 测试。

`fixtures.py` 接口：

```python
@dataclass(frozen=True)
class VaeGeometry:
    z_dim: int; latent_spatial_stride: int; latent_temporal_stride: int

@dataclass(frozen=True)
class PhaseAFixture:
    fixture_id: str; checkpoint_id: str
    prompt: str; negative_prompt: str
    seeds: Mapping[str, int]                 # data, rollout
    pixels: Mapping[str, int]                # height, width, frames
    latent: Mapping[str, Any]                # channels, frames, height, width（不含 dtype）
    tokens: int; text_tokens: int
    sampler: Mapping[str, Any]

@dataclass(frozen=True)
class PhaseAFixtures:
    fixtures: Mapping[str, PhaseAFixture]   # keyed by fixture_id: wan13-short/wan13-long/wan5-recipe
    identity_sha256: str                    # phase_a_fixtures.json 中存储的 fixture_identity_sha256

def load_phase_a_fixtures() -> PhaseAFixtures: ...
def fixture_fingerprint(fixture: PhaseAFixture) -> str: ...
def derive_vae_geometry(vae_config: Mapping[str, Any]) -> VaeGeometry: ...  # 仅从 vae/config.json 字段推导并自检
def validate_fixture_geometry(fixture: PhaseAFixture, profile: CheckpointProfile, *, vae_config: Mapping[str, Any] | None = None, require_vae_config: bool = False) -> list[CheckResult]: ...
def require_fixture(fixture_id: str, checkpoint_id: str) -> PhaseAFixture: ...
```

`derive_vae_geometry` 规则：`z_dim == vae_config["z_dim"]`；若 config 有 `scale_factor_spatial`/`scale_factor_temporal` 则使用它并校验其等于 `2^(len(dim_mult)-1) * patch_size`（5B: `8*2=16`）与 `2^sum(temperal_downsample)`（=4）；若缺少显式 `scale_factor_*`（1.3B）则从 `dim_mult`/`temperal_downsample` 推导（`2^(len(dim_mult)-1)=8`，`2^sum(...)=4`）；字段缺失/类型错误/两套推导不一致均抛 `CheckpointIdentityError`。`validate_fixture_geometry` 返回 `CheckResult` 列表（含 geometry/config-derived 项），在 `vae_config` 提供时必须调用 `derive_vae_geometry` 并断言结果等于 profile pin 与 fixture 推导；`vae_config=None` 时若 `require_vae_config=True`（`full-repo`、`--remote-metadata` 及用户显式要求）则报错，若为 `False`（`--scope transformer` 的最小 snapshot）则用 profile pin 完成 fixture 几何校验，并把 config 推导项记录为 `skipped`（`verify_snapshot` 合并入 report）。

`tools/weights/verify_wan_checkpoint.py` 计划支持（具体 flag 名实现时可微调）：

- `--profile {wan2.1-t2v-1.3b,wan2.2-ti2v-5b,all}`：`--remote-metadata` 与 `--download-transformer` 接受单 profile 或 `all`；`--print-manifest-summary` 接受单 profile 或 `all`；`--root` 必须指定单个 checkpoint profile，**不允许 `--profile all`**（否则参数错误、非零退出）。
- `--root PATH [--scope transformer|full-repo] [--metadata-only] [--include-auxiliary-weights] [--print-bf16-digest] [--verify-bf16-digest]`：offline 校验**单个** checkpoint repo snapshot（布局同 Hub repo：`README.md`、`model_index.json`、`transformer/...` 等）。默认 `scope=transformer` 只要求 transformer 文件（最小集合）；`full-repo` 要求 20/21 个 pin 路径全部存在并校验 size，且默认校验所有 safetensors headers；`--metadata-only` 跳过 payload SHA-256（仍查 size/header/schema），不可与 `--print-bf16-digest`/`--verify-bf16-digest` 组合；`--include-auxiliary-weights` 仅可与 `--scope full-repo` 组合，额外对 VAE/text_encoder/tokenizer 权重 payload 计算 SHA-256；不访问网络；
- `--remote-metadata`：按 pinned revision 读取 config/index/README 与非 LFS tokenizer 小文件（`special_tokens_map.json`/`tokenizer_config.json`；LFS tokenizer `spiece.model`/`tokenizer.json` 只核对 Hub 发布 size/LFS SHA、不下载）及 selected profile 的**全部 safetensors shard headers**（`--profile all` 时为两个 repo 共 17 个；单 profile 时该 repo 的 8 或 9 个）的 range（先 8B prefix 再 header bytes，最多 2 次 range 请求/shard），核对 Hub 解析出的实际 commit SHA 等于 pinned `revision`、config/header 与 Hub 发布的 size/LFS SHA 是否匹配 pin；**只接受 `206 Partial Content`**，校验 `Content-Range`/`Content-Length` 与请求字节区间一致（总长度须等于 pinned size），并设置单次最大读取字节上限；拒绝 `Content-Encoding` 压缩响应（要求 identity）、HTTP 416/429/5xx，以及重定向到非白名单 host（默认仅允许与 pinned repo 相同的 host；LFS CDN 重定向需通过 `--redirect-host-allowlist` 或环境变量显式白名单，测试覆盖允许/拒绝路径）；若服务端忽略 `Range` 返回 `200 OK` 全文，立即中止并报错，绝不读取 GB 级响应体。不下载 payload，不做 payload SHA-256 重算；
- `--download-transformer [--temp-dir PATH] [--keep-source] [--print-bf16-digest] [--verify-bf16-digest]`：按 shard 顺序下载到临时目录，校验 size/published SHA-256/header，流式逐 tensor `F32 → BF16` 喂给 `Bf16TensorDigest`；默认处理完一个 shard 即删除（峰值约 5 GB 磁盘）；`--keep-source` 保留源 shard（需 25.7 GB 磁盘）；`--profile all` 时按 checkpoint 顺序处理；不写入仓库、不提交权重；
- `--root` 与 `--download-transformer` 均可使用 `--print-bf16-digest`（本地/下载路径打印 canonical digest）与 `--verify-bf16-digest`（与 manifest pin 比较，不匹配非零退出）；`--root` 打印/校验 digest 需要完整 transformer 源 shards；
- `--print-manifest-summary`：输出 pinned 字段摘要供 PR “How to review pins” 使用（单 profile 或 `all`）。

**模式 × 文件类矩阵**（消除 scope 歧义；`--root` 单 checkpoint）：

| 文件类 | manifest pin | `--root --scope transformer` | `--root --scope full-repo` | `--remote-metadata` |
| --- | --- | --- | --- | --- |
| transformer `config.json`、index、2/5 个 shards | size + SHA-256（LFS/computed）+ config fingerprint + header pin | **必需**：size、index/header/schema、config↔weights；默认再查 payload SHA-256；`--metadata-only` 跳过 payload SHA | 同左 | 下载小文件 + header range；核对 revision/config/header 与 Hub 发布的 size/LFS SHA 对应 pin（不重算 payload） |
| `README.md`、`model_index.json`、scheduler/VAE/text_encoder config/index、tokenizer 小文件 | size + SHA-256 | **可选**；存在即校验 size/SHA 与语义（licence/config）；缺失允许，licence 以 manifest pin 为准，不视为本地 licence 失败 | **必需**：全部 pin 路径存在且 size 通过；本行小文件另需 SHA-256/语义通过（aux 权重 payload SHA 默认不读，见下两行） | 下载这些小文件并核对 |
| VAE（1 shard）+ text_encoder（5 或 3 shards）的 safetensors **headers** | size + 发布 SHA-256 + `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes` | 可选（存在即校验 header/schema；缺失不要求） | **必需**：路径存在、size 通过、header/layout/dtypes 校验通过 | **总是**读取 header range 并校验 layout/dtypes/header pin |
| VAE/text_encoder/tokenizer 的 LFS 权重 **payload** | 发布 size + SHA-256 | 不读取 payload | **默认不读取 payload/不计算 SHA-256**（仅前面必需存在 + size + header 校验）；`--include-auxiliary-weights` 时额外计算 payload SHA-256 | 仅比较 Hub 发布 metadata 与 pin，不下载 payload |

### 4.4 校验流程（固定顺序，尽早失败）

1. **Manifest 自身一致性（纯 manifest 校验，无其它文件 I/O）**：`schema_version` 已知；每个 profile 的 `checkpoint_id` 唯一；`sha256_source` 仅允许 `hf_lfs_oid`/`computed_at_revision`；`precision_map` 的 `precision_map_id/source_dtype(F32)/target_dtype(BF16)/rounding(round-to-nearest-even)/scope/tensor_count/bf16_digest_spec` 为允许值且彼此一致；`tensor_count == len(tensors) == 825`；`tensor_payload_bytes == sum(prod(shape)*dtype_bytes)`；`precision_map.bf16_payload_bytes == tensor_payload_bytes // 2`；`tensor_schema_sha256` 与 `tensors` canonical JSON 一致；`license_source` 的 size/sha 与 `files["README.md"]` 一致；`files` path 唯一、相对 POSIX 且属于 component 清单；全部 safetensors shard 的 `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes` 存在且无重复 key；`bf16_tensor_digest` 为 64 位 hex（实现 PR 合入前必须已填写）。跨文件校验（`tensors` key set vs index `weight_map`、fixture `checkpoint_id`/fingerprint）放在第 4/7 步执行，不要求 `load_checkpoint_profile` 读 manifest 之外的文件。
2. **来源、licence 与 config 语义**：`hf_repo`、`revision`、`license` 与 profile 常量一致；`--remote-metadata` 必须把 revision 解析成实际 commit SHA 并断言等于 pinned `revision`（mirror/代理/tag 移动返回其他 sha 时拒绝）。`--scope full-repo` 或 `--remote-metadata` 时 `README.md` 必需：校验 SHA-256 并解析 YAML frontmatter `license`，要求 `apache-2.0`（规范化为 `Apache-2.0`）；`--scope transformer` 时 `README.md` 可选，若存在则校验 SHA-256 与 licence，缺失不报本地 licence 错误（manifest 的 licence pin 始终强制）。config 文件按 `config_fingerprint` 的 `raw_fields` 精确 key set 比较（包含合法 `_class_name`/`_diffusers_version`；缺失的可选字段按上述默认值补齐；未知/多余字段或缺失必需字段拒绝），`derived` 字段独立比较；大数组（`latents_mean`/`latents_std`）仅查类型/长度并由文件 SHA 覆盖；`model_index` 检查组件类名（含 tokenizer `T5TokenizerFast`）、`expand_timesteps`、`boundary_ratio`、`transformer_2`；`text_encoder/config.json` 检查 `architectures=["UMT5EncoderModel"]`/`model_type="umt5"`/`d_model=4096`/`num_layers=24`/`vocab_size=256384`/`torch_dtype` 等记录字段（transformers config 无 `_class_name`）；VAE config 检查 `z_dim` 与推导出的 spatial/temporal stride；scheduler config 检查记录字段（注意：fixture 的 `shift=5.0` 是显式 sampler 参数，允许覆盖 1.3B repo 的 `flow_shift=3.0`，不被当作错误）。在 `--scope transformer` 下 `model_index`/`vae/config.json`/`text_encoder/config.json`/`scheduler_config.json` 是可选文件，存在即做上述语义校验，缺失时使用 profile 中已 pin 的 config fingerprint/geometry。
3. **文件 inventory 与 size**：按 §4.3 模式矩阵确定必需/可选文件；`--root` 单个 checkpoint repo snapshot；`--scope full-repo` 要求 20/21 个 pin 路径全部存在并逐一比对 `stat().st_size`（aux LFS 权重默认只查存在+size，不读 payload）；`--scope transformer` 最小集合为 transformer config/index/shards，optional 文件存在即校验；未 pin 的 transformer 路径或 `transformer/` 下未 pin 的 `*.safetensors`/index 拒绝（防止选到 alternate checkpoint）；`.gitattributes`/`assets/`/`examples/` 等排除文件允许存在但不参与校验；先比 size（比 SHA 快，避免对错误大文件做 5 GB hash），之后进入第 4 步 header/config 校验，再进入第 5 步 payload hash。
4. **Index / 全部 safetensors headers / schema / config↔weights 绑定（有界读取，先于大文件 hash 与 tensor load）**：
   - 读取 pinned transformer index：`weight_map` 的 key 集合 == 期望 825 keys、value basename 经 `transformer/<basename>` 规范化后仅指向 pinned 2/5 shard、每个 shard 至少一个 key、`metadata.total_size` == `tensor_payload_bytes`；
   - 对**每个需检查的 safetensors shard（transformer + full-repo/remote 的 VAE/text_encoder，或 `--scope transformer` 中存在而被选验的可选 aux shard）**读取 `8B <u64 LE header_len>` + header JSON：`header_len` 非 0 且 `<= 64 MiB`；`8 + header_len <= file_size`（remote 用 pinned file size，本地用 `stat` 且要求等于 pinned size）；UTF-8 JSON object；使用 `json.loads(..., object_pairs_hook=...)` 拒绝重复 key；`__metadata__` 仅允许 `{"format": "pt"}`（缺失或额外 key 拒绝）；其余每个 entry 必须是 `{dtype, shape, data_offsets}`，dtype 必须在已知集合，shape 为非负 int 列表；`data_offsets` 两个 int，`end >= begin`，`end <= data_size`，`end - begin == prod(shape) * dtype_bytes`；offsets 不允许重叠且整体必须从 0 连续覆盖到 `data_size`（`8 + header_len + data_size == file_size`）；核对 `header_bytes`（**不含** 8B prefix）、`tensor_count`，并核对 `header_sha256`（`8B prefix + raw header`）；
   - transformer shard：每个 key 的 `dtype == "F32"` 且 `shape == profile.tensors[key]`（按 `patch_embedding.weight`、`proj_out.weight`、其余 UTF-8 key 排序的顺序逐项比较，含决定性 shape），shard key 集合必须恰好等于 index `weight_map` 分给该 shard 的集合；同时重算 `tensor_layout_sha256` 等于 pin、实际 dtypes 集合排序去重后**精确等于** `dtypes` pin（`["F32"]`）、`tensor_count` 等于 pin；VAE/text_encoder shard：重算 sorted `{name:[dtype,shape]}` canonical JSON 的 `tensor_layout_sha256` 必须等于 pin，且 header 内实际 dtypes 集合排序去重后**精确等于** `dtypes` pin（1.3B text_encoder F32、5B text_encoder BF16、VAE F32），tensor 数等于 pin；
   - `expected_transformer_schema(transformer_config)` 从传入 `transformer/config.json` 重新推导 schema 并与 header schema 比较；传入 config 字段与 profile 一致；若 `model_index`/VAE config 存在，要求 `model_index` 指向 `WanTransformer3DModel`、tokenizer 类名正确、`transformer_config.in_channels == VAE.z_dim == patch_embedding.weight.shape[1]`。任意不匹配在加载 tensor 或 hash payload 前抛 `CheckpointIdentityError`（`verify_snapshot` 可记录为 failed check，`preload_guard`/直接 validator 必抛），错误列出首个 mismatch 字段及 expected/actual。
5. **全量 payload SHA-256**：仅对按模式矩阵需要的内容流式计算（1 MiB chunk）：默认 transformer shards（`verify_content=True` 且非 metadata-only/remote）；`full-repo --include-auxiliary-weights` 额外含 VAE/text_encoder/tokenizer 权重；`--metadata-only` 与 `--remote-metadata` 跳过。由于第 4 步已完成 header/config 绑定，错误的 config/shape 会在 25 GB hash 之前被拒绝。
6. **BF16 转换与 digest**：仅 transformer（Phase A precision map scope）；CLI 用 `safe_open`/mmap 逐 tensor 读取完整 transformer shards（825 tensors，源为 F32），通过 `Bf16TensorDigest.add_source_tensor` 校验 source dtype=F32、shape、finite 并按 §4.5 转换/记录；已经持有 BF16 权重的一侧（rollout/trainer weight sync）用 `add_bf16_tensor` 校验 key set、shape、dtype=BF16、finite 后直接哈希，不做第二次舍入；`hexdigest()` 在 825 个 key 齐全后与 manifest pin 比较。`--metadata-only`/仅 header 检查不要求完整权重；需要 digest 时 `verify_digest=True`/CLI digest 标志在缺失完整源 shards 时报错（`--metadata-only` 与 digest 标志互斥）。下游 row 18/19 自行决定是否在 load/weight sync 边界缓存验证结果并按 weight version 失效；row 01 的 `preload_guard` 无状态，每次调用只做加载前检查（默认不读 payload），不每个 step 重复 hash 10 GB 权重。
7. **Fixtures**：加载 `phase_a_fixtures.json`（`load_phase_a_fixtures()` 返回 `PhaseAFixtures(fixtures=<id→PhaseAFixture>, identity_sha256=<stored fixture_identity_sha256>)`），检查精确 key set/类型、canonical fingerprint 与存储的 `identity_sha256` 重算一致；检查每个 fixture 的 prompt 为非空非纯空白 UTF-8 字符串、`negative_prompt` 精确为 `" "`（单空格）、seeds 为非负 int（拒绝 bool）、pixels/latent/tokens/text_tokens 为正 int（拒绝 bool）；按 `validate_fixture_geometry` 规则执行：若提供 `vae/config.json`（`full-repo`/remote/可选提供）必须 `derive_vae_geometry` 并与 profile pin/fixture 比较；`--scope transformer` 缺少该 config 时用 profile pin 完成几何校验并将 config 推导项记 `skipped`（不误报缺文件）；检查 fixture `checkpoint_id` 在 manifest 存在；`tokens`/`text_tokens` 与 Wan 测试内独立常量断言/文档 provenance 一致（不 import row 06 测试模块）；profile 绑定错误（如 5B fixture 配 1.3B checkpoint）拒绝。fixtures 校验由 `verify_snapshot` 默认执行（report check 名 `fixtures.*`），CLI 的 `--print-manifest-summary` 不替代它。

### 4.5 BF16 precision map 与 canonical digest 规范

**Precision map**：`verl-omni-wan-all-parameters-bf16-v1`。依据 RFC §3：VeRL-Omni 的 `Wan22DanceGRPO.preserve_fp32_modules()` 返回 `False`，把每个参数统一 cast 到 BF16；Diffusers 自身 `_keep_in_fp32_modules` 保留 time_embedder/modulation/LayerNorm 权重的映射**不用于**严格 profile。Wan transformer state dict 恰好 825 个参数（无非持久 buffer；`rope` 的 `freqs_cos/freqs_sin` 是 `persistent=False` 不进 checkpoint）。manifest 自检必须校验 `precision_map_id/source_dtype/target_dtype/rounding/scope/tensor_count/bf16_digest_spec` 的允许值；`Bf16TensorDigest` 的 `digest_spec` 必须绑定 profile 中的 `bf16_digest_spec`（默认参数不得覆盖/偏离 manifest），并有篡改测试。转换口径：

- 源路径（`add_source_tensor`）输入必须为 `torch.float32`（F32）；任何其他 dtype、shape 与 profile schema 不符、或非有限值（NaN/Inf）拒绝并报告 tensor name。已经转换好的一侧（`add_bf16_tensor`）输入必须为 `torch.bfloat16`，校验 key set、shape、dtype 与 finite 后直接按原始 BF16 字节记录，不做第二次舍入。
- 转换在 CPU 上执行：`tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()`（PyTorch 的 round-to-nearest-even；关闭 autocast/TF32；不经过任何缩放/反量化；显式 `.contiguous()` 覆盖非连续/转置输入）；`add_source_tensor` 在转换**之后**再次检查 BF16 结果全部 finite，防止极端 F32 值因舍入溢出为 Inf。
- 输出为 C-contiguous、小端字节序的 BF16 tensor；字节提取必须显式保证小端（例如 `int.to_bytes`/按 little-endian 打包，或在仅支持 little-endian 主机时断言 `sys.byteorder == "little"` 并测试）；`add_bf16_tensor` 不能直接假设 native-endian 的 `tobytes()`。转换按 IEEE round-to-nearest-even：保留 `-0.0` 符号，按 PyTorch 默认规则处理 BF16 subnormal/overflow；不得修改 `torch.set_flush_denormal`/FTZ/DAZ 等全局模式，测试记录 PyTorch 版本/CPU 环境并加入纯位运算 RNE 参考实现对拍（含 tie、subnormal、`-0.0`、F32 溢出为 BF16 Inf 被拒绝）。不依赖 safetensors 文件序列化（header 顺序、metadata、shard 切分不影响 digest）。若官方真实权重中出现非有限值，应停止并报告 tensor 名，不得带 NaN/Inf 发布 digest（见 §8）。
- 1.3B 转换后 payload 2,837,993,600 B；5B 为 9,999,575,424 B；合计 12,837,569,024 B。

**Canonical tensor digest（两层、可流式）**（`bf16_digest_spec = "rlk-wan-bf16-tensors-v1"`）：

```text
record_digest(name, shape, raw) = SHA-256(
    u32_le(len(name_utf8)) || name_utf8
    || u8(ndim) || concat(u64_le(dim) for dim in shape)
    || b"BF16"
    || u64_le(len(raw)) || raw                  # raw = C 序、小端 BF16 字节
)

final = SHA-256(
    b"rlk-wan-bf16-tensors-v1\x00"
    || u32_le(len(precision_map_id)) || precision_map_id_utf8
    || u32_le(len(checkpoint_id))    || checkpoint_id_utf8
    || u64_le(tensor_count)
    || concat over name in sorted(all_names, key=utf8_bytes):
         u32_le(len(name_utf8)) || name_utf8 || record_digest(name, shape, raw)   # 32 bytes
)
```

- **流式设计**：CLI 逐 shard、逐 tensor 读取（`safe_open`/mmap），每处理一个 tensor 即计算其 `record_digest` 并只保存 32 字节摘要（825 个共约 26 KB）；全部完成后按 UTF-8 字节序合并为 `final`。因此无需在内存中保留完整 state dict，也不受 shard 读取顺序影响；`Bf16TensorDigest.add_*` 可乱序调用，`hexdigest()` 要求期望的 825 个 key 全部到齐、无重复/多余 key。
- 记录格式带长度前缀与维度数，避免不同 name/shape 拼接歧义；不包含 shard 文件名、文件顺序或 FP32 输入字节（这些已由源文件 SHA-256 固定）。
- 测试必须包含**硬编码** golden digest（小型合成 state dict，golden 字节/hex 人工预先固定，不得由实现自动生成）、单字节篡改、名/形/顺序/重复/缺 key/多 key 反例、不同 shard 切分与乱序 `add_*` 得到同一 digest、非连续输入 `.contiguous()` 后结果一致、F32 与直接 BF16 输入路径一致、`torch.bfloat16` RNE tie 用例、非 F32/NaN/Inf 拒绝；CUDA 可用时额外检查 CPU/CUDA 转换字节一致（无 GPU 时 skip，CPU 为规范定义）。
- **发布流程（实现阶段，两阶段明确分离）**：
  - 阶段 1（生成 digest）：在可访问官方 Hub/认可 snapshot 的机器运行 `verify_wan_checkpoint.py --profile all --download-transformer --print-bf16-digest`：25.675 GB 网络、每 shard 处理后删除、峰值约 5 GB 磁盘；输出两个 digest 并写入 `checkpoint.json`。
  - 阶段 2（复核 pinned digest，三选一）：(a) `--profile all --download-transformer --verify-bf16-digest`（重新下载 25.675 GB，峰值约 5 GB 磁盘，不保留源文件）；(b) 在阶段 1 使用 `--keep-source`（需 25.7 GB 磁盘）或已有完整本地 snapshot，按 checkpoint 分别运行 `--profile wan2.1-t2v-1.3b --root <13b-dir> --scope transformer --verify-bf16-digest` 与 `--profile wan2.2-ti2v-5b --root <5b-dir> ...`（离线，需 25.7 GB 已有磁盘；`--root` 与 `--profile all` 不组合）；(c) 对已转换的 BF16 权重，用 `Bf16TensorDigest.add_bf16_tensor` 逐 tensor 校验并比较 pinned digest（需已有 BF16 权重的内存/存储，不重新转换）。
  - PR body 必须记录使用的阶段、网络/磁盘预算、命令、环境、两个 digest 值、数据来源是否官方 Hub；设计稿不伪造 digest 值。
- **下游消费与检查频率**：row 15/18/19 在 load/weight sync 边界调用同一 `Bf16TensorDigest`/`verify_*`（若某 side 使用 FP32 master weights，按 RFC §3 在 forward/sync 前一次性 round 到 BF16），核对 digest 一致；下游 row 18/19 可在自己的生命周期内按 weight version/digest 缓存结果，不每个 training step 重复 hash 10 GB 权重；row 01 的 `preload_guard` 本身无状态，不提供缓存。row 01 不修改 Diffusers/vLLM 的 model loader；下游 loader 必须显式调用 `verify_config_and_weights`/`verify_snapshot`，并可用 loader spy 测试证明“加载前拒绝”。BF16 digest 的 scope 仅 transformer（不含 UMT5/VAE，见 §8 #3）。

### 4.6 Phase A fixtures 规范与具体值

下表为**建议冻结值**（prompt/seed 的具体字面量需主人确认；一旦写入 manifest 即由 fingerprint 锁定）。字段来源分三类（说明性 provenance，不进入 fingerprint）：(A) RFC fixture 表直接给定：三个 fixture 的 pixels/latent/tokens，以及 1.3B 的 `10 steps, shift 5, CFG 5`；(B) 5B 公开 recipe 给定：9 frames（脚本 8→adapter 9）、1024 text tokens、10 steps、CFG 5、`shift` 默认 5.0/`flow_shift=5.0`、`dance_sde`/noise 1.2/window 2/[0,5]、seeds 42/42、negative `" "`；(C) 本方案提案待确认：1.3B 的 prompt/seed 字面量与 negative prompt、1.3B SDE 细项（若采用）等，见 §8 #4/#7。

| fixture | checkpoint_id | prompt（完整字面量） | negative prompt | seeds (`data`, `rollout`) | pixels (H × W, frames) | latent `[C, F, H, W]` | tokens | text_tokens | sampler |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| `wan13-short` | `wan2.1-t2v-1.3b` | `A red fox running across a snowy field at sunrise, cinematic, high detail.` | `" "`（单空格） | `135201`, `135201` | 480 × 832, 21 | 16 × 6 × 60 × 104 | 9,360 | 512 | 10 steps, shift 5.0, CFG 5.0（RFC fixture 表固定）；SDE 细项为提案，确认前不冻结（§8 #4） |
| `wan13-long` | `wan2.1-t2v-1.3b` | `A steam train crossing a stone bridge through a mountain valley, wide shot, cinematic.` | `" "` | `135202`, `135202` | 480 × 832, 81 | 16 × 21 × 60 × 104 | 32,760 | 512 | 同上 |
| `wan5-recipe` | `wan2.2-ti2v-5b` | `A corgi running along a beach at sunset, cinematic, high detail.` | `" "` | `42`, `42` | 704 × 1280, 9 | 48 × 3 × 44 × 80 | 2,640 | 1,024 | 10 steps, shift 5.0, CFG 5.0, `dance_sde`, noise_level 1.2, sde_window_size 2, sde_window_range [0, 5] |

推导与校验公式（`latent` 使用 PyTorch `(B, C, F, H, W)` 形状，fixture 存 `[C, F, H, W]` + 规范 batch=1）：

```text
temporal:  (frames - 1) % temporal_stride == 0
           latent_frames = (frames - 1) // temporal_stride + 1
spatial:   height % spatial_stride == 0 and width % spatial_stride == 0
           latent_h = height // spatial_stride; latent_w = width // spatial_stride
patch:     latent_frames % p_t == 0; latent_h % p_h == 0; latent_w % p_w == 0
           ppf = latent_frames // p_t; pph = latent_h // p_h; ppw = latent_w // p_w
channels:  latent.channels == transformer.in_channels == vae.z_dim
tokens:    ppf * pph * ppw
axes:      ppf, pph, ppw <= transformer.rope_max_seq_len (1024)
```

- 1.3B：VAE `dim_mult=[1,2,4,4]` 表示 3 次空间下采样 → spatial stride `2^3=8`；`temperal_downsample=[false,true,true]` 两个 true → temporal stride `2^2=4`；`patch_size=[1,2,2]`。short: `6 × (60/2) × (104/2) = 9,360`；long: `21 × 30 × 52 = 32,760`。
- 5B：VAE config 明确 `scale_factor_spatial=16`、`scale_factor_temporal=4`、`z_dim=48`、`patch_size=2`；与 `dim_mult=[1,2,4,4]` 的组合推导一致（`2^(len(dim_mult)-1) * patch_size = 8 * 2 = 16`，temporal `2^2=4`）。当提供 `vae/config.json` 时，`derive_vae_geometry` 必须从 config 推导并校验与 profile pin/fixture 一致，不接受 manifest 硬编码绕过 config；`--scope transformer` 缺少该 optional 文件时按 §4.3 用 profile pin 完成几何校验并记录 config 推导 `skipped`（`full-repo`/remote 必须有 config 并执行推导）。`9` frames 来自 VeRL-Omni 5B recipe（脚本写 8 frames，adapter 改为 9；`(9-1)%4==0`），latent `3 × 44 × 80`，tokens `3 × 22 × 40 = 2,640`。
- **H/W 互换反例**：`480×832` 与 `832×480` 都得到 9,360 tokens（`6×60×104 == 6×104×60`），仅检查 token 数无法发现；因此必须显式校验 `latent_h = height // stride`、`latent_w = width // stride` 与 pixels 映射。
- `text_tokens` 交叉核对：`test_wan_qk_rmsnorm.py` 已使用 `(width=1536, tokens=512)`、`(1536, 9360/32760)`、`(3072, 1024/2640)`；与表中 1.3B text 512、5B text 1024 一致。cross-attention K/V 的文本长度 1.3B=512、5B=1024。
- `wan5-recipe` 与公开 VeRL-Omni recipe（`verl-omni@c5e99261` `examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_v1.sh` + `wan22_hpsv3.py`）映射：
  - `data.seed=42`、`rollout.seed=42` → fixture seeds `data=42`、`rollout=42`；
  - `height=704`、`width=1280`、`num_frames=8`（adapter → 9）→ fixture pixels；
  - `max_sequence_length=1024` → `text_tokens=1024`；
  - `num_inference_steps=10`、`true_cfg_scale=5.0`、`guidance_scale=5.0`、`shift` 默认 5.0 → sampler；
  - `noise_level=1.2`、`sde_type="dance_sde"`、`sde_window_size=2`、`sde_window_range="[0,5]"` → sampler；`sde_window_size/range` 与 “trains a window of 2 steps chosen from the first 5” 是同一概念，只记录一次，不再另设 `recipe.train_window`；原始 recipe 的 `num_frames=8` 与 adapter 改成 9 作为 provenance 说明记录在 PR/文档中，不重复进 fingerprint；
  - negative prompt：`wan22_hpsv3.py` 的 `negative_user_prompt=" "`；fixture 按同字面量固定。
- 1.3B fixture 的 `shift=5.0` 来自 RFC §2 表；1.3B repo scheduler config 是 `flow_shift: 3.0`（VeRL-Omni adapter 默认 shift 5.0 覆盖它）。fixture manifest 记录 checkpoint scheduler pin 与显式 sampler `shift`，两者不要求相等；测试应覆盖该区别，防止误用 repo 的 3.0。
- **1.3B SDE 字段归因**：给定 RFC fixture 表对 `wan13-short`/`wan13-long` 只固定 `10 steps, shift 5, CFG 5`；`sde_type`、`noise_level`、`sde_window_size`、`sde_window_range` 只在 5B recipe 中明确给出。本方案**不会在确认前冻结** 1.3B 的这些 SDE 字段；提案是沿用 5B recipe 的 `dance_sde` / `noise_level=1.2` / `sde_window_size=2` / `sde_window_range=[0,5]`，等待维护者与 row 16 owner 确认（§8 #4）。若确认采用，再把字段写入 fixture 并重算 fingerprint。
- **Seed 语义边界**：row 01 固定 `data`/`rollout` root seed（`rollout` 为 initial noise 及 SDE 噪声（若采用）的根 seed）。噪声流的具体派生与每步种子记录属于 row 16（SDE step）/row 17（replay）契约；row 01 不实现噪声采样，只保证 root seed 被固定与 fingerprint 覆盖。若后续 row 16 需要拆成显式 `initial_noise_seed`/`sde_noise_seed`，应在实现前升级 fixture schema version（见 §8）。
- `fixture_fingerprint` 与 `fixture_identity_sha256` 严格遵循 §4.1 的 canonical JSON 字节级规范（UTF-8、`sort_keys=True, separators=(",", ":"), ensure_ascii=True`，无尾部换行）；fixture 精确 key set/类型检查（拒绝 bool 充当 int、拒绝多键/缺键、prompt 非空白、`negative_prompt` 精确单空格）与几何/语义校验都在 fingerprint 校验前/同时执行。`fixture_fingerprint` 是单 fixture 的派生值（不在 JSON 中存储），`fixture_identity_sha256` 是整份文档的存储值：loader 用不含自身的 canonical JSON 重算后与存储值比较；测试对 `fixture_identity_sha256` 与三个 `fixture_fingerprint` 均使用硬编码 golden，任何 prompt 字符、seed、pixels/潜变量几何、sampler 或 checkpoint_id 改动都会改变 golden 并失败。
- **`sde_window_range` 语义**：JSON 中存 `[0, 5]`（匹配 VeRL-Omni 脚本字面量），解释为半开区间 `[0, 5)`，即 step 索引 0–4 的前 5 步；`sde_window_size=2` 表示从该范围选择 2 步进行训练；具体选择算法属于 row 16/20/41，row 01 只固定范围/size 字面量。JSON 类型固定为 int 数组（非字符串）。
- **Canonical 归一化与冻结门禁**：`PhaseAFixture` → dict 归一化只输出 schema 定义的字段，key 为精确 key set、数值为 JSON int/float（拒绝 bool/NaN/Inf，使用 `allow_nan=False`）、字符串为精确 UTF-8；golden 由该归一化 dict 计算。§8 #4（1.3B SDE 字段）与 #7（prompt/seed/negative prompt 字面量）确认完成前，不冻结 `fixture_identity_sha256`/三个 `fixture_fingerprint` golden，也不进入实现 PR。

### 4.7 “5B config + 1.3B weights” 拒绝机制

三处独立检查，任一处失败都在加载 tensor（以及全量 payload hash）之前拒绝：

1. **Config fingerprint vs profile**：若调用方请求 5B profile 但传入 1.3B `transformer/config.json`，字段比较立即报 `num_attention_heads: expected 24, got 12`、`attention_head_dim` 同为 128 但 `ffn_dim: 14336 vs 8960`、`in_channels: 48 vs 16` 等；若请求 1.3B profile 但传入 5B config 同样拒绝。
2. **Config-derived schema vs weight headers**：即使 profile 选择错误/被伪造，`expected_transformer_schema(config)` 仍从传入 config 推导 shapes；1.3B headers 的 825 个 key 名称虽与 5B 相同，但 `patch_embedding.weight`（`[1536,16,1,2,2]` vs `[3072,48,1,2,2]`）、`blocks.*.attn1.to_q.weight`、`ffn.net.0.proj.weight`、`proj_out.weight` 等 shape 立即不匹配。header 解析只读 header，不触碰 payload。
3. **Model index / VAE geometry 交叉检查**：5B `model_index` 的 `expand_timesteps=true`、VAE `z_dim=48` 与 1.3B weights 的 `in_channels=16`/`patch_embedding.weight.shape[1]=16` 不一致；fixture 绑定也会拒绝（`wan5-recipe` 要求 `wan2.2-ti2v-5b`，`wan13-*` 要求 `wan2.1-t2v-1.3b`）。

测试至少包含：

- **直接 API 路径** `test_rejects_5b_config_with_13b_weights`：`profile = load_checkpoint_profile("wan2.2-ti2v-5b")`，用真实 5B `transformer_config` + `tests/data/wan/headers/` 中真实录制的 **1.3B 的 2 个 transformer shard `HeaderInfo`**（`transformer/diffusion_pytorch_model-00001-of-00002.safetensors` 与 `...-00002-of-00002...`，734+91=825 tensors；断言 shard key 集合/tensor 数匹配 1.3B），显式传 `index=None`、`model_index=None`、`vae_config=None` 调用 `verify_config_and_weights`。由于比较顺序固定（`patch_embedding.weight` 优先，其次 `proj_out.weight`），断言 `CheckpointIdentityError` 的消息确为 `patch_embedding.weight` shape mismatch（expected `[3072,48,1,2,2]` vs actual `[1536,16,1,2,2]`），且 loader spy 未被调用；
- 反向 `test_rejects_13b_config_with_5b_weights`（profile=`wan2.1-t2v-1.3b`，真实 1.3B config + 真实录制 **5B 的 5 个 transformer shard `HeaderInfo`**，同样断言 `patch_embedding.weight` shape mismatch）；
- **index 优先级单测** `test_index_mismatch_precedes_header_payload`：直接调用 `verify_index_and_headers(profile=5B, transformer_config=5B, index=1.3B transformer index, weight_headers=1.3B headers)`，断言 index 检查（`weight_map` shard 名/number of shards/`total_size=5,675,987,200 != 19,999,150,848`）先于 config-derived schema/header/payload 报错，且未读取任何 payload；
- **端到端/loader guard 路径** `test_rejects_5b_config_with_13b_weights_root_loader_guard`：本地 root 放入 5B `model_index.json` + `transformer/config.json` 与 1.3B index/shards（可用临时目录/稀疏文件或真实录制 header+声明大小，测试不读取 payload），分别调用 `verify_snapshot(..., raise_on_failure=True)` 与 `preload_guard`：断言在 payload hash 与 tensor load 前失败（无 payload 读取、loader spy 未调用），并记录实际失败阶段（可能是 inventory/size/config/index，取决于目录构造；测试明确断言其属于加载前阶段，不把错误阶段硬编码为 index；index 优先级由上一项单测固定）；
- `test_rejects_5b_fixture_with_13b_checkpoint` 与 `test_preload_guard_requires_inputs`（`root=None` 且缺 config/headers、或 root 与显式输入同传、或 headers 为空均抛 `CheckpointIdentityError`，不静默通过；无状态、每次调用执行检查；默认 `verify_content=False` 不读取 payload；`verify_content=True` 读取）；
- 真实 config/index 常量与 pinned manifest 一致性测试（确保测试数据不是“玩具 schema”）；row 06 的 `(width, tokens)` 组合只作为文档 provenance 或 Wan 测试内独立常量断言，不在运行时 import row 06 测试模块；
- **加载前拒绝边界**：下游 loader 必须在 `load_state_dict`/分配权重前调用 `preload_guard(profile, root=... 或 transformer_config=... + weight_headers=...)`（或 `verify_config_and_weights`/`verify_snapshot(..., raise_on_failure=True)`）；测试在 loader spy 断言失败时 loader 未被调用。未调用 verifier 的外部 Diffusers/torch loader 明确不在 row 01 保证范围内（row 01 不修改上游 loader）。
- **架构事实覆盖边界**：safetensors headers 可验证 tensor names/shapes/dtypes 以及 bias key 是否存在（例如 `ffn.net.0.proj.bias`、`to_q.bias`）；activation（tanh GELU）、RMSNorm epsilon、attention 语义等不在 headers 中，由 pinned Diffusers class/config、§2 的 architecture 事实与 row 04–12/15 的数值契约/测试负责；config fingerprint 若出现 `activation_fn` 字段则纳入，否则明确由分类与数值测试覆盖。

---

## 5. 测试与验证计划（CPU-only）

### 5.1 单元测试矩阵（offline、CPU、无大文件）

测试目录 `tests/models/wan/`，使用 `tmp_path` 合成小 safetensors header/文件（stdlib `struct+json` 构造或小张量 `save_file`），不下载权重、不依赖 CUDA；默认运行时间目标 < 5 s。`tests/data/wan/headers/` 与 §9 的录制值均来自 2026-12-24 经 `hf-mirror.com` 的观察，正式实现前需经官方 Hub 复核并重新生成/确认。

| 测试模块 / 用例 | 验证内容 |
| --- | --- |
| `test_manifest_pins_and_schema` | manifest schema_version、两个 checkpoint_id、revision、licence、`sha256_source` 枚举、config fingerprint（`raw_fields` 完整 key set/默认补齐/`derived` 仅推导值、`_diffusers_version` 精确比较、VAE 大数组 summary）；825 transformer tensor key 数与 30 blocks；`tensor_schema_sha256` 与 `tensors` canonical JSON 一致；`tensor_payload_bytes` 与 shapes×4B 一致；`precision_map` 允许值绑定且 `bf16_payload_bytes == tensor_payload_bytes // 2`；`license_source` 与 `files["README.md"]` 一致；`README.md` 在 `components.root`；`files` path 唯一、相对 POSIX 且属 component 清单；全部 17 shard 的 `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes`；硬编码 canonical JSON golden 字节/hex；JSON 解析重复 key/NaN/Inf/顶层未知 key 拒绝；各条反例（篡改 bf16_payload_bytes/重复 path/license_source 不一致/越界 files path/precision_map 字段篡改/缺 shard 字段） |
| `test_real_header_recordings` | 从 `tests/data/wan/headers/*.header.bin`（原始 `8B prefix + raw JSON header` 字节，**17 个 shard，共约 273 KB**，无 payload）重算 `header_bytes`（不含 8B prefix）/`header_sha256`（含 8B prefix）/`tensor_count`/`tensor_layout_sha256`，与 manifest pin、transformer 825-key schema、aux layout/dtypes、offsets/连续性/文件大小比较；任意改动 byte/key/shape/重序列化 JSON 被拒绝 |
| `test_safetensors_header_reader_edge_cases` | 文件 <8B、`header_len=0`、`header_len > 64 MiB`、`8+header_len > file_size`、非法 UTF-8/JSON、非 dict JSON、重复 key、`__metadata__` 非 `{"format":"pt"}`、entry 缺字段/错误 dtype/shape/负 dim/非 int/布尔、offsets 负值/倒序/越界/重叠/不连续/末尾不等于 file_size |
| `test_snapshot_scope_and_inventory` | 模式×文件类矩阵：`--scope transformer` 最小集合成功（缺 README/model_index/VAE config 不误报，存在即校验）；`full-repo` 要求 20/21 路径全部存在并校验 size、所有 headers 校验，aux payload 默认不读；`--include-auxiliary-weights` 仅 full-repo 有效且额外校验 aux payload SHA；`--metadata-only` 跳过 payload SHA 但仍查 size/header；`--root` 配 `--profile all` 拒绝；未 pin transformer 文件/路径 traversal/index basename 绝对路径/`..`/重复 basename 拒绝；排除文件（`.gitattributes`/assets/examples）允许存在；size 在 header/hash 之前失败，同 size 不同内容走 SHA 分支；index `weight_map` 指向错误 shard/缺 key/多余 key/`total_size` 不符 |
| `test_tensor_schema_rejects_mutations` | transformer：改变任一 shape、dtype（F16/BF16）、增删 key、换 shard 分配、交换 1.3B/5B header、header pin 篡改均拒绝；aux：篡改 `tensor_layout_sha256`/`dtypes`/`tensor_count`/`header_bytes`/`header_sha256`、改任一 key/shape/dtype 拒绝；校验错误包含首个 mismatch 字段 |
| `test_verify_report_and_preload_guard` | `verify_snapshot` 返回 `VerificationReport` 的 `ok/checks(mode/status passed|failed|skipped)/digests`，默认包含 `fixtures.*` checks；metadata-only 的 payload SHA/digest 与 transformer-scope 缺 vae config 的推导记为 skipped 且不使 `ok=False`；可收集 mismatch 产生 failed check；`raise_on_failure=True` 抛 `CheckpointIdentityError` 且异常带 `.report`；结构/参数错误直接抛（不产生 report）；`preload_guard` 的 root 模式与显式 `transformer_config+weight_headers` 模式均可用，缺输入/冲突/空 headers 必抛；无状态、每次调用执行检查；默认 `verify_content=False` 不读取 payload，`verify_content=True` 读取；在 loader spy 前抛错，loader 未被调用 |
| `test_rejects_5b_config_with_13b_weights`（及反向） | §4.7 的验收点；使用真实 config + 真实录制 1.3B 2-shard / 5B 5-shard headers；显式断言在加载 tensor 与 payload hash 前失败（loader spy）且错误来自预期 shape mismatch |
| `test_license_and_config_fingerprint` | `full-repo`/remote 下缺失/错误 README licence 拒绝；`transformer` scope 下缺失 README 允许、存在即校验；错误 revision、错误 model_index 组件（含 tokenizer 类名）、未知/多余 config key、`expand_timesteps`/`boundary_ratio`/`transformer_2` 改值、scheduler/VAE config 字段不符拒绝；1.3B scheduler `flow_shift=3.0` 与 fixture `shift=5.0` 不被误报 |
| `test_bf16_digest_canonical` | `test_bf16_digest.py`：硬编码 synthetic golden digest；单字节/单 shape/单 name/顺序变化改变 digest；不同 shard 切分与乱序 `add_source_tensor` 得到同一 digest；F32 路径与 `add_bf16_tensor` 直接路径一致且不二次舍入；非连续输入 `.contiguous()` 后一致；重复/缺 key/多 key 拒绝；非 F32/错误 dtype/NaN/Inf 拒绝；F32 极端值舍入成 BF16 Inf 被拒绝；`-0.0`/subnormal 与纯位运算 RNE 参考实现对拍；`digest_spec` 绑定 profile（默认参数篡改被拒）；字节序显式小端；`convert_transformer_to_bf16` 仅作小数据封装；可选 CUDA 一致性（无 GPU skip） |
| `test_metadata_without_torch` | 在阻止 `import torch` 的子进程/import hook 下，profile/manifest/header/config/fixtures/`--remote-metadata` 校验仍可用；证明 `checkpoint_identity.py`/`fixtures.py` 不依赖 torch |
| `test_fixture_geometry` | `derive_vae_geometry`：1.3B 从 `dim_mult`/`temperal_downsample` 推导 8/4、5B 从显式 `scale_factor_*` 得到 16/4 且与组合公式一致，缺字段/不一致/类型错误拒绝；三个 fixture 的 pixels→latent→tokens/text_tokens 推导；提供 vae config 时必须推导并校验等于 profile；`transformer` scope 缺 vae config 用 profile pin 且 config 推导记 skipped；`full-repo`/`require_vae_config=True` 缺 config 拒绝；H/W 互换拒绝；5B 8 frames 拒绝；1.3B stride 套 5B 拒绝；channels 不匹配拒绝；axes > rope_max_seq_len 拒绝 |
| `test_fixture_identity` | 精确 key set/类型检查（多键/缺键、bool 冒充 int、prompt 空白、negative_prompt 非单空格、fixtures map key 必须等于 `fixture_id`、顶层未知 key、按 fixture 类型的 sampler key set 拒绝多余/缺失 SDE 字段、sde_window_range 类型/半开区间语义）；`load_phase_a_fixtures()` 返回 `PhaseAFixtures(fixtures, identity_sha256)`，断言 `identity_sha256` 等于存储值重算、`fixtures` key 集合为三个 id；硬编码 `fixture_identity_sha256` 与三个 `fixture_fingerprint` golden（确认前不冻结的 gate 测试）；改 prompt/negative prompt/seeds/sampler/geometry 任一字段失败；`fixture_identity_sha256` 重算不匹配拒绝；`require_fixture` 拒绝 fixture/checkpoint 错配 |
| `test_cli_offline_modes` | `verify_wan_checkpoint.py --root <synthetic snapshot>` 的 transformer/full-repo/metadata-only 成功与失败路径；`--root --profile all` 拒绝；fixtures 在 CLI 中被校验（prompt/seed/geometry/checkpoint 错配反例，`--print-manifest-summary` 仅打印不替代校验）；`--print-bf16-digest`/`--verify-bf16-digest` 用临时 profile/manifest 副本注入 synthetic pins（不改包内 pinned JSON），覆盖匹配/不匹配、缺完整源 shards 报错、digest 不匹配非零退出；非法 flag 组合（`--metadata-only` + digest、`--include-auxiliary-weights` + transformer scope）拒绝；`--print-manifest-summary` golden；不访问网络（monkeypatch network/socket） |
| `test_cli_streaming_and_remote_modes` | 本地 stub HTTP server/monkeypatch：`--remote-metadata` 对 17 shards 的 range 两次请求/重定向/HTTP 错误、**返回 200 全文/错误 Content-Range/超长 Content-Length/`Content-Encoding` 压缩/HTTP 416、429、5xx/重定向到非白名单 host 必须中止且不拉取大响应**、revision 解析出其他 commit sha、Hub size/LFS SHA 与 pin 不符、README licence 缺失/错误均拒绝；`--download-transformer` 分片流式处理、默认处理完删除、`--keep-source`、下载/校验中断清理、digest 不匹配非零退出；断言不把权重写入仓库 |
| `test_real_pins_optional_integration`（可选，默认 skip） | 若设置 `WAN_WEIGHTS_ROOT`/`WAN_REAL_SNAPSHOT`，对真实本地 snapshot 运行完整 size/SHA/header/BF16 digest 校验并与 pin 比对；PR 中单独记录运行结果 |

### 5.2 验证命令与证据（实现阶段执行并写入 PR body）

```bash
# 1) 聚焦 CPU 单测（offline）
python -m pytest tests/models/wan -q

# 2) 格式/静态检查（按仓库 pre-commit 配置）
pre-commit run --files rl_engine/models/wan/*.py rl_engine/models/wan/*.json \
  tools/weights/verify_wan_checkpoint.py tests/models/wan/*.py \
  tests/data/wan/headers/*.header.bin \
  docs/architecture/wan-checkpoint-identity*.md \
  reports/experiments/wan-checkpoint-identity/reviews/*.md \
  docs/assets/rfc/wan/checkpoint-identity-onepager.svg
# 或等价命令：black --line-length=100, isort --profile black --line-length=100,
# flake8 --max-line-length=100 --extend-ignore=E203,E704, ruff check

# 3) 布局兼容性
python ci/run.py layout -q

# 4) 文档构建（新增 docs 页面）
mkdocs build --strict -f mkdocs.yaml

# 5) CPU-only 远程 metadata 审计（小流量；正式实现前用官方 Hub）
HF_ENDPOINT=https://hf-mirror.com python tools/weights/verify_wan_checkpoint.py \
  --profile all --remote-metadata

# 6a) 阶段 1：下载/转换/打印 BF16 digest（25.675 GB 网络，峰值约 5 GB 临时盘，处理后删除）
python tools/weights/verify_wan_checkpoint.py --profile all \
  --download-transformer --print-bf16-digest

# 6b) 阶段 2：复核 pinned digest（三选一，PR body 记录选用哪项）：
# (a) 重新流式下载（再 25.675 GB 网络，峰值约 5 GB 磁盘）
python tools/weights/verify_wan_checkpoint.py --profile all \
  --download-transformer --verify-bf16-digest
# (b) 保留源 snapshot 或 owner 提供完整本地 snapshot（每个 repo 一个目录，需已有 25.7 GB 磁盘，离线）
python tools/weights/verify_wan_checkpoint.py --profile wan2.1-t2v-1.3b \
  --root <13b-snapshot-dir> --scope transformer --verify-bf16-digest
python tools/weights/verify_wan_checkpoint.py --profile wan2.2-ti2v-5b \
  --root <5b-snapshot-dir> --scope transformer --verify-bf16-digest
# (c) 已转换 BF16 权重：逐 tensor add_bf16_tensor 后 hexdigest 比较（集成/单测路径）
```

`test-wan` 的 CI/GPU CI 目前不运行，因此 PR body 必须自行包含测试命令、CPU 环境（Python/PyTorch 版本）与结果；无 GPU 证据（`needs-gpu-ci` 不加）。

### 5.3 验收追踪

| row 01 验收点 | 直接证据 |
| --- | --- |
| revisions/configs/file sizes/published SHA-256/licence | manifest pins + `test_manifest_pins_and_schema` + `test_license_and_config_fingerprint` + snapshot size/SHA 反例 + PR “How to review pins” |
| safetensors header names/shapes/dtypes | `test_safetensors_header_reader_edge_cases` + `test_tensor_schema_rejects_mutations` + `test_real_header_recordings`（全部 17 个 shard：transformer 825-key schema + VAE/text_encoder layout/dtypes）+ `--remote-metadata` 全 shard 审计 |
| BF16 converted digest | `test_bf16_digest_canonical` + CLI `--print-bf16-digest` 实权重运行结果 + 两侧加载校验约定（§4.5，仅 transformer） |
| three fixtures seeds/prompts/geometry | `phase_a_fixtures.json` + `test_fixture_geometry` + `test_fixture_identity` |
| 5B config + 1.3B weights rejected | `test_rejects_5b_config_with_13b_weights`（及反向）+ fixture 错配测试 |

---

## 6. 数据来源、网络与存储预算

### 6.1 大小与磁盘

| 项目 | 1.3B | 5B | 合计 |
| --- | ---: | ---: | ---: |
| transformer source shards（文件大小，FP32） | 5,676,070,648 B（5.676 GB / 5.286 GiB） | 19,999,234,632 B（19.999 GB / 18.626 GiB） | 25,675,305,280 B（25.675 GB / 23.912 GiB） |
| transformer tensor payload（FP32） | 5,675,987,200 B | 19,999,150,848 B | 25,675,138,048 B |
| BF16 tensor payload（转换后，不入库） | 2,837,993,600 B（2.838 GB / 2.643 GiB） | 9,999,575,424 B（9.9996 GB / 9.313 GiB） | 12,837,569,024 B（12.838 GB / 11.956 GiB） |
| 完整 repo 文件（含 UMT5/VAE/tokenizer，排除 assets/examples/.gitattributes） | 28,928,905,975 B（28.93 GB；text_encoder 22.72 GB + VAE 0.51 GB + transformer 5.68 GB + tokenizer 0.02 GB） | 34,201,436,033 B（34.20 GB；text_encoder 11.36 GB + VAE 2.82 GB + transformer 20.00 GB + tokenizer 0.02 GB） | 63,130,342,008 B（63.13 GB） |

- **流式校验峰值磁盘**：约一个最大 shard（4,998,781,576 B ≈ 4.66 GiB）+ 日志；每个 shard 校验并计算 digest 后删除。若 `--keep-source`/保留完整 snapshot：需 ~25.68 GB（GB 十进制）源权重；若同时写出 BF16 转换文件，再需 ~12.84 GB（合计 ~38.5 GB）。当前 worker 机 `/` 仅约 12 GB 可用且无 GPU，**不能**同时放下完整双模型 snapshot；实现阶段需流式模式或外部磁盘/机器。
- **内存**：CLI 用 `safe_open`/mmap 按 tensor 逐个处理，`Bf16TensorDigest` 只保存 825 × 32 B 的 per-tensor 摘要（约 26 KB）与当前 tensor；最大单 tensor 为 5B `blocks.i.ffn.net.0.proj.weight`（14336×3072×4 = 176.2 MB FP32），加 BF16 副本与 Python 开销峰值 < 1 GB，CPU-only 可行。整字典封装 `bf16_tensor_digest_from_state_dict`/`convert_transformer_to_bf16` 在 5B 上需约 20 GB FP32 + 10 GB BF16 内存，只用于测试/小模型或已持有内存权重的一侧，不用于 CLI 流式校验。
- **manifest 体积**：两个模型约 825×2 项 transformer tensor schema + 17 shard header/layout pins + 文件 pins + fixture，预计约 150–250 KB JSON；header-only 录制 fixtures 约 273 KB（17 个 `.header.bin`，无 payload）；均小于 pre-commit large-file 限制（默认 500 KB/文件），不存任何 tensor payload。

### 6.2 网络预算

| 模式 | 下载量 | 说明 |
| --- | ---: | --- |
| 单元测试 / `--root` offline 校验 | 0 | 完全离线；合成 header + 本地 snapshot（若有）；header-only 录制 fixtures 约 273 KB（17 shard）随测试数据提交 |
| `--remote-metadata` 在线审计 | < 1 MB（两模型非 LFS 小 metadata 合计约 373 KB + 17 shard header 合计 272,936 B + 136 B prefixes；≤ 2 次 range 请求/shard，共 ≤ 34 次） | 只下载非 LFS 的 tokenizer 小文件（`special_tokens_map.json`/`tokenizer_config.json`，两 repo 共 137,674 B）；`spiece.model`/`tokenizer.json` 等 LFS tokenizer 文件只核对 Hub 发布 size/LFS SHA，**不下载**；校验全部 17 个 safetensors headers + 小 config/index/README；不下载 payload；适合 CPU-only CI/审阅；本设计探索时用 1 MiB/shard range 约 17 MB，也远小于权重 |
| 完整 transformer 校验 + BF16 digest（阶段 1 或阶段 2a） | 25.675 GB（**7 个 transformer shard：2 + 5**） | 按 shard 流式，可重试/续传；默认完成后删除源 shard（除非 `--keep-source`）；峰值临时盘约 5.0 GB |
| 阶段 2b：已有完整本地 transformer snapshot | 0（已有 25.7 GB 磁盘） | 每个 checkpoint repo 单独目录，分别运行 `--root <13b-dir>` / `--root <5b-dir> --scope transformer --verify-bf16-digest` |
| `full-repo` 本地 size 检查（不含 aux payload hash） | 0 | 需 20/21 个文件已在本地（完整 repo ~63.1 GB 磁盘） |
| 若还要完整 hash UMT5/VAE/tokenizer 权重（`full-repo --include-auxiliary-weights`，当前不在 row 01 默认范围） | 下载量 0；本地磁盘已需 ~63.13 GB；额外读取/哈希量 37.5 GB | 显式 opt-in，不默认执行；见 §8 #3 |

**数据来源与下载方式**：HTTP 从 `https://huggingface.co/<repo>/resolve/<revision>/<path>`（或 `huggingface_hub.snapshot_download(repo_id=..., revision=..., allow_patterns=["transformer/config.json", "transformer/*.safetensors", "transformer/*.index.json"], local_dir=...)`）获取；工具应支持 `HF_ENDPOINT` 覆写并有 size/SHA-256 连续性检查。本机环境 `huggingface.co` TCP 连接失败，而 `hf-mirror.com` 可达；因此本方案中的暂定数值来自镜像 API/range 读取，正式实现前必须经官方 Hub 或主人提供的可信 snapshot 复核（或由 owner 提供本地 snapshot 路径）。公开 Apache-2.0 权重无需登录 token。

**转换与 digest 计算流程**：见 §4.5；CPU 上逐 tensor `F32 → BF16` + SHA-256 更新，无 GPU 依赖；带宽估算：25.7 GB 在 100 MB/s 下约 4.3 min、20 MB/s 约 21 min、10 MB/s 约 43 min（加上 CPU 转换/哈希时间，预计数分钟量级，取决于 CPU 与磁盘）；不计入镜像限速/重试。

---

## 7. PR 计划（refs How-to-contribute）

- **Base / 数量**：`test-wan`；一行一 PR（仅 row 01），无前置依赖；不混入其他 row 或共享 kernel 改动。
- **PR title**（不加额外 platform label 文本）：
  `[WS1][CPU][Wan] checkpoint_identity: pin 1.3B/5B checkpoints, BF16 digest and Phase A fixtures (RFC #1352 row 01)`
- **PR body 第一行 Labels**（CPU-only，按 How-to-contribute 去掉 `platform:` 且不加 `needs-gpu-ci`）：
  `Labels: Wan, multimodal, new-model, WS1`
- **PR body 结构**：
  1. 顶部 Labels 行；摘要（row 01、无前置、CPU-only、不存入权重、实现复用/prior art 链接 #1308 等）。
  2. One-pager：嵌入/链接 `docs/assets/rfc/wan/checkpoint-identity-onepager.svg`（或上传附件；同时给一页图文字版）。
  3. Pins 表：两 repo revision/licence/config 关键字段/17 个 safetensors header 录制值/transformer shard size+SHA/BF16 digest；**How to review pins**：说明 LFS SHA 来自 Hub、非 LFS 文件在 pinned revision 计算、header+payload 总长等于文件 size、`header_bytes`（不含 8B prefix）/`header_sha256`（含 prefix）录制值、哪些 payload 完整 hash（7 个 transformer shards；阶段 1/2 采用 `--download-transformer` 或 `--root` 的哪种方式）与哪些只做 header/size/metadata pin（VAE/text_encoder payload 默认不 hash，除非显式 `--include-auxiliary-weights`）、BF16 digest 计算命令/来源/环境。
  4. 验收映射表与反例测试清单（含 5B config + 1.3B weights 拒绝、H/W 互换、header 篡改、BF16 篡改、scope/file-class 边界）。
  5. 测试命令与结果（CPU 环境、pytest/format/layout/docs、remote-metadata 审计与阶段 1/2 digest 命令；如实注明未运行/无 GPU/CI 不在 test-wan）。
  6. Scope/限制：不训练、不加载模型 forward、不存权重；下游 row 02/03/15/18/19 的接口约定；未决问题列表。
- **变更文件范围**：§4.1 列出的 `rl_engine/models/wan/*`、`tools/weights/verify_wan_checkpoint.py`、`tests/models/wan/*`、`tests/data/wan/headers/*.header.bin`（header-only 录制原始字节，无 payload）、`docs/architecture/wan-checkpoint-identity*.md`、`reports/experiments/wan-checkpoint-identity/reviews/*.md`、`docs/assets/rfc/wan/checkpoint-identity-onepager.svg`；不修改 qwen3 等现有 model/shared code。
- **提交/证据要求**：实现 PR 合入前 `bf16_tensor_digest` 已填写且经一次完整校验（阶段 1 + 阶段 2 之一）；PR body 附上实权重校验命令、网络/磁盘预算、数据来源与结果；不加 GitHub label（由 RFC owner 加）。

---

## 8. 风险、未知点与需主人/维护者确认事项

| # | 事项 | 现状 / 建议默认 | 需要谁确认 |
| --- | --- | --- | --- |
| 1 | **官方 Hub 访问与镜像数值** | 本 worker 机无法直连 `huggingface.co`，经 `hf-mirror.com` 读取暂定 pins；不能默认镜像值等同于官方值 | 主人/维护者确认可用的官方下载路径或提供可信 snapshot；实现前用官方 Hub 复核（含全部 17 个 header 录制值） |
| 2 | **完整下载的存储/时长** | transformer 完整校验需 25.7 GB 网络与 ~5 GB 流式峰值磁盘；本机仅 ~12 GB 可用、无 GPU | 主人确认是否允许在别的机器/卷上执行一次性下载；或由 owner 提供本地 snapshot + 期望 digest 计算环境 |
| 3 | **BF16 digest scope（transformer only）与 aux payload hash** | 所有 17 个 safetensors shard 的 headers names/shapes/dtypes 已默认 pin + 校验（VAE/text_encoder 用 header-only layout/dtypes/header pin，无需下载 payload）；BF16 digest 只覆盖 transformer（Phase A 前向/训练权重与 §3 precision map；UMT5 features recorded、VAE decode 不在 Phase A）；VAE/text_encoder payload SHA 默认只 pin 发布值，`full-repo --include-auxiliary-weights` 才全量 hash | 维护者确认 BF16 digest 是否只需 transformer；若要求 UMT5/VAE 也发布 BF16 digest，需定义其 precision map 与 +~12.8 GB 额外转换/预算 |
| 4 | **1.3B fixture SDE 字段（归因已修正）** | 给定 RFC fixture 表对 1.3B 只固定 `10 steps, shift 5, CFG 5`；`sde_type`/`noise_level`/`sde_window_*` 只在 5B recipe 明确给出。提案：1.3B 沿用 5B recipe 的 `dance_sde` / `noise_level=1.2` / `sde_window_size=2` / `sde_window_range=[0,5]`；**确认前不冻结** | 维护者/owner 与 row 16 owner 确认是否采用；若 row 16 有不同默认值在冻结前改 |
| 5 | **fixture `shift=5.0` 来源（1.3B 与 5B）** | 1.3B repo scheduler config 是 `flow_shift=3.0`，RFC fixture 表要求 `shift=5.0`（VeRL-Omni adapter 默认覆盖）；5B repo scheduler `flow_shift=5.0` 且 recipe 默认 shift 5.0 与任务给定的 5B 事实一致，但任务给定文本未显式列出 shift 数值；方案分别记录 checkpoint scheduler pin 与显式 sampler shift 并允许覆盖 | 维护者确认 1.3B/5B fixture 都以显式 `shift=5.0` 为准（默认建议），且 5B 的 5.0 来源为 recipe/scheduler |
| 6 | **seeds 粒度** | 方案固定 `data`/`rollout` root seeds；`rollout` 派生 initial/SDE 噪声流由 row 16/17 定义；未拆 `initial_noise_seed`/`sde_noise_seed` | 与 row 16/17 owner 对齐；若要求显式分拆种子，冻结前升级 fixture schema |
| 7 | **fixture prompt/seed/negative prompt 具体字面量与样本数** | 方案给出三条英文 prompt（`wan13-short` / `wan13-long` / `wan5-recipe` 各一条）、`negative_prompt=" "`、1.3B seeds `135201`/`135202`、5B seeds `42`/`42`、每 fixture 单样本 batch=1；row 20/41 的 prompt group/多样本是否需更多 prompt 未定义；latent/noise dtype 不纳入 row 01（归 row 02/15/16） | 主人/维护者确认具体字面量、negative prompt、seeds 与每 fixture 样本数；若后续 row 需多样本，约定扩展方式（version bump） |
| 8 | **text_tokens=512（1.3B）来源** | 由 `test_wan_qk_rmsnorm.py` 的 `(1536, 512)` 推断；5B 1024 来自公开 recipe | 维护者确认 1.3B 固定为 512 |
| 9 | **与 row 02/03/15 的接口字段对齐** | 预留 `checkpoint_id`、`precision_map_id`、`bf16_tensor_digest`、`fixture_fingerprint`；row 02 trajectory/row 03 evidence 可能需要不同字段名 | 与 row 02 owner (guozhihao-224)、row 03/15 后续 owner 对齐字段名，再冻结 manifest schema v1 |
| 10 | **seed/prompt 与 row 44 的 prompt 文件关系** | row 44 pin 公开 prompts/HPSv3；row 01 fixture prompt 是固定字面量，不依赖外部 parquet | 维护者确认 row 01 不要求 pin 外部 prompt dataset（row 44 单独负责） |
| 11 | **licence 证据** | 两 repo 无独立 LICENSE，仅 README frontmatter `apache-2.0`；方案 pin README SHA + 解析 frontmatter；`transformer` scope 缺 README 不报本地 licence 错，`full-repo`/remote 必需 | 维护者确认该证据足够；若需官方 LICENSE 文本，需补充来源但不改变权重 pin |
| 12 | **BF16 digest 接口与下游检查频率** | 纯 stdlib 元数据校验在 `checkpoint_identity.py`/`fixtures.py`；torch 相关的 `Bf16TensorDigest`/转换在独立 `bf16_digest.py`（延迟导入），两侧用 `add_source_tensor`/`add_bf16_tensor` 共享同一算法；在 load/weight sync 边界检查（是否缓存由下游 row 18/19 决定），不每 step hash；row 01 的 `preload_guard` 无状态（不持有缓存）；row 01 不改 Diffusers/vLLM loader，下游必须显式调用 verifier | 与 row 18/19/03 owner 确认调用约定、字段名与缓存策略；若多模型需要再抽公共 helper |
| 13 | **CUDA/CPU 转换差异** | 规范定义为 CPU RNE；CUDA 若可用需字节一致（测试 skip 无 GPU）。若某 GPU 内核/框架转换不一致，应拒绝而非接受 | 维护者确认 CPU 为规范、GPU 一致性仅作测试证据；实现时记录环境 |
| 14 | **文档/审阅记录是否随实现 PR 合入** | 摘要 `docs/architecture/wan-checkpoint-identity-review.md` 已创建（顶层文档，`architecture/*` 自动进 nav）；逐轮原始记录放在 `reports/experiments/wan-checkpoint-identity/reviews/`（不进入 docs 构建，避免嵌套 nav 缺失）；实现 PR 是否同时带 docs/reviews 可再确认；会运行 `mkdocs build --strict -f mkdocs.yaml` 验证链接/导航 | 主人确认 |
| 15 | **真实权重非有限值策略** | 方案要求 F32/BF16 输入所有元素 finite，遇 NaN/Inf 停止并报告 tensor 名、不发布 digest；若官方权重确有非有限值会阻止发布 | 主人/维护者确认是否允许此严格策略；若不允许需定义 NaN payload 的跨平台字节规范 |
| 16 | **tokenizer/config 精确 key set 与未来版本** | 方案对 pinned config/model_index 使用精确 key set + 文档化默认值，未知字段拒绝；Diffusers 未来版本字段变化需升级 manifest schema/pin | 维护者确认严格拒绝未知字段可接受 |

---

## 9. 附录：探索期观测值（2026-12-24，暂定）

以下来自 HF Hub API 经 `hf-mirror.com` 的 tree/raw/range 读取；**正式 manifest 需在官方源复核后生成**。

### 9.1 Transformer shards（LFS 发布的 SHA-256、size 与 header 录制）

| Model | Shard | Size (B) | SHA-256 (hf_lfs_oid) | Header bytes | Tensors | Header SHA-256（`8B prefix + header`） |
| --- | --- | ---: | --- | ---: | ---: | --- |
| 1.3B | `diffusion_pytorch_model-00001-of-00002.safetensors` | 4,998,781,576 | `6d011927dbd2cc8afe53d57abab04a8fd86f615d83324770d985fb058ece3a24` | 74,368 | 734 | `b893a672837d4a4a91a6d5f31b5343ba841728d1655108285f33de7520807c17` |
| 1.3B | `diffusion_pytorch_model-00002-of-00002.safetensors` | 677,289,072 | `b92ec2309b1f239af6f746431815a881afcc938abb26a4f08d9a2fd6c892f872` | 9,064 | 91 | `53015a19d04ee6f7d30666f4aed849433643e670aab57429abce2bde4127cd65` |
| 5B | `diffusion_pytorch_model-00001-of-00005.safetensors` | 4,978,254,344 | `511bec832a201caa410d09c5ce7dbbf8ad2708c345d82038f684fc74cce982be` | 20,992 | 207 | `8be3187bd4d73b3cebcdef8066b4cd617c5681c412a86fa1cde16c4d11e44db1` |
| 5B | `diffusion_pytorch_model-00002-of-00005.safetensors` | 4,846,784,976 | `7c42724912b1911429125dc50c0e9a49ccbada5a601b657d4ed2e15e7597c193` | 20,936 | 207 | `dcfd58e4a7640593aa35eb56563464155a3b454db63cdfae4279ab3c1de381e5` |
| 5B | `diffusion_pytorch_model-00003-of-00005.safetensors` | 4,972,658,392 | `e9c3d0c76de786566382f8258101fea973ae37681c6e9fe0e5fe1fb93b806424` | 20,176 | 198 | `75f457341541b40132ed10713b6aa0b4c83da91b7759d5173d7dc6355648cfc3` |
| 5B | `diffusion_pytorch_model-00004-of-00005.safetensors` | 4,846,785,080 | `a331121771790939678db6f585553fd5184609f7d02593c699a4d241b0d834c5` | 21,040 | 207 | `3a9f5e587a5e3aa82497ca26a46c2e93bca3897cd54a63d2368523518d57ae10` |
| 5B | `diffusion_pytorch_model-00005-of-00005.safetensors` | 354,751,840 | `78b655685c47efdb2349f36826bb101264e9f212a16325d584aeb5f53c88e719` | 600 | 6 | `3eb72ea48aad0be8da3db343abf2cfd28bfc32cea91c92d0cc0216781b1bcdde` |

### 9.2 其他文件（暂定；小文件为 computed_at_revision，LFS 为大权重）

1.3B：`README.md` 18,116 B `816554be…9e37`；`model_index.json` 400 B `b8b28e02…de7d`；`scheduler/scheduler_config.json` 751 B `3fed2abb…a6e`；`transformer/config.json` 465 B `0b093fa0…6b81`；transformer index 73,296 B `dcbcf349…6589`；`vae/config.json` 724 B `f0c1cc1d…d527`；`vae/diffusion_pytorch_model.safetensors` 507,591,892 B LFS `d6e524b3…e793`；`text_encoder/config.json` 854 B `4087b619…967d`；text_encoder index 22,476 B（SHA 待生成时计算）；tokenizer 文件 4 个（`spiece.model`/`tokenizer.json` 为 LFS，`special_tokens_map.json`/`tokenizer_config.json` 小文件）；text_encoder 5 shards 总 22,723,671,744 B（含 config/index 共 22,723,695,074 B）。

5B：`README.md` 17,633 B `b7120bb2…2c0c`；`model_index.json` 499 B `6a72faeb…add7`；`scheduler/scheduler_config.json` 820 B `571a3eed…32e0`；`transformer/config.json` 495 B `dc00d986…5e9b`；transformer index 73,297 B `d6c1f72d…9021`；`vae/config.json` 1,701 B `d996c340…1360`；`vae/diffusion_pytorch_model.safetensors` 2,818,777,808 B LFS `62cd18f1…6d4b`；`text_encoder/config.json` 855 B `a2bcb246…1f07`；text_encoder index 22,476 B；tokenizer 4 个文件；text_encoder 3 shards 总 11,361,851,208 B（含 config/index 共 11,361,874,539 B）。

（完整逐文件 SHA 由实现阶段的 manifest 生成/复核写入，不在本设计稿中展开所有 LFS 值。）

### 9.3 VAE / text_encoder 的 safetensors header 录制（暂定；header-only，无 payload）

| Model | Shard | Size (B) | Header bytes | Tensors | Dtypes | Header SHA-256（`8B prefix + header`） |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1.3B | `vae/diffusion_pytorch_model.safetensors` | 507,591,892 | 21,760 | 194 | F32 | `959622a85cfaa21ba9f47215a2bd6b597ad7b248c1ca19dcf5fc9bd9fa41a6b1` |
| 1.3B | `text_encoder/model-00001-of-00005.safetensors` | 4,972,389,712 | 1,352 | 11 | F32 | `3de4d0e9d8f402927996c498029c1cf32f5b9a411b422da548c4b1feaa7aadd1` |
| 1.3B | `text_encoder/model-00002-of-00005.safetensors` | 4,899,225,672 | 8,256 | 66 | F32 | `51f4185139880b391d1621c42f11ae7d205e0ce1944c1ac7510fe1ce0898351f` |
| 1.3B | `text_encoder/model-00003-of-00005.safetensors` | 4,966,309,504 | 7,800 | 62 | F32 | `57b747af4d9b968d387bda6aef39a60d93630ae77d20ed11021cbd1ad026baca` |
| 1.3B | `text_encoder/model-00004-of-00005.safetensors` | 4,999,880,704 | 8,184 | 65 | F32 | `33a2c5fec7fed58597befce92c00e7f12a413671539a00d008bf250a138e5c07` |
| 1.3B | `text_encoder/model-00005-of-00005.safetensors` | 2,885,866,152 | 4,768 | 38 | F32 | `1edbbc0ef2506066524725de8ce59abbab0686df100d67238eee2e93635034ed` |
| 5B | `vae/diffusion_pytorch_model.safetensors` | 2,818,777,808 | 23,128 | 196 | F32 | `2544b24082566e22a6d0d49fa4023c110fba8c8b8d6662e28e334f2949b0659e` |
| 5B | `text_encoder/model-00001-of-00003.safetensors` | 4,935,812,536 | 9,648 | 77 | BF16 | `c223957d594481a432d7d1ac5f5d9cdb3e8acd85dde450e548f9c98677107b01` |
| 5B | `text_encoder/model-00002-of-00003.safetensors` | 4,983,103,192 | 16,080 | 127 | BF16 | `742093ec629fd817ce8c388dc889203b2d89474b26cf24b8fd27c48441b506cc` |
| 5B | `text_encoder/model-00003-of-00003.safetensors` | 1,442,935,480 | 4,784 | 38 | BF16 | `9eb4d4f12ef2e60960349f7dcb51a0637eb472de702316923f8969244cf0a8c9` |

header JSON 合计：1.3B aux 52,120 B（+ transformer 83,432 B = 135,552 B）；5B aux 53,640 B（+ transformer 83,744 B = 137,384 B）；17 shard 总 272,936 B。`tensor_layout_sha256` 暂不在设计稿展开，由实现阶段生成 manifest 时对每个 shard 的 sorted `{name:[dtype,shape]}` canonical JSON 计算并 pin。

---

## 10. 审阅记录

见 [`docs/architecture/wan-checkpoint-identity-review.md`](wan-checkpoint-identity-review.md)；逐轮原始审阅记录位于 `reports/experiments/wan-checkpoint-identity/reviews/round-NN.md`。

共完成 6 轮零上下文独立审阅（审阅者均为 `deepseek-flash`、`effort=max`）：Round 01 不通过（5 阻断）→ Round 02 通过（0 阻断）→ Round 03 不通过（5 阻断）→ Round 04 不通过（4 阻断）→ Round 05 不通过（3 阻断，11 非阻断）→ Round 06 窄范围复审通过（0 阻断，6 非阻断建议）。Round 05 的 3 个阻断项已按其记录修文；主人已批准增加第 6 轮窄复审。按主人决定，第 6 轮前仅做两项最小文档修复：移除 `preload_guard` 的缓存参数/stat 缓存机制（保持无状态 fail-closed，缓存策略交下游 row 18/19）并定义 `PhaseAFixtures` 类型；其余内容与 Round 05 修复保持一致。第 6 轮窄复审（[`round-06.md`](../../reports/experiments/wan-checkpoint-identity/reviews/round-06.md)）确认 Round 05 的 B1/B2/B3 与两项最小修复均已落实，全文未见明显自相矛盾、未定义类型或不可执行命令，**已复审结论为通过（0 阻断）**；其非阻断建议仅供实现阶段参考。实现阶段仍需主人/维护者确认 §8 中未决项（官方 Hub pins 复核、BF16 digest scope/实权重 digest、fixture 字面量与 1.3B SDE 字段、运行环境等）。
