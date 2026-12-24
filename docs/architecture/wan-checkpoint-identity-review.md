# Wan `checkpoint_identity` 方案审阅记录与摘要（RFC #1352 row 01）

本文件汇总方案设计阶段的零上下文独立审阅闭环。逐轮原始记录保存在
[`reports/experiments/wan-checkpoint-identity/reviews/`](../../reports/experiments/wan-checkpoint-identity/reviews/)。

## 审阅协议

- **审阅者**：独立 worker，`deepseek-flash`（`--model deepseek,deepseek-flash`），reasoning effort `max`（`--effort max`），每次复审均为新建 worker、无历史上下文。
- **输入范围**：仅提供任务原始要求（issue row 01 验收点、RFC #1352 任务事实、How-to-contribute 规则、方案必须覆盖项与产出物要求）以及三份方案文件：
  - `docs/architecture/wan-checkpoint-identity.md`
  - `docs/architecture/wan-checkpoint-identity-onepager.md`
  - `docs/assets/rfc/wan/checkpoint-identity-onepager.svg`
  明确要求不读取仓库实现代码、测试、git 历史或其他文件，不修改方案文件，只写审阅输出文件。
- **输出格式**：`阻断问题 / 非阻断建议 / 结论`；存在阻断即「不通过」，无阻断即「通过」；最多 5 轮；修复阻断或重要问题后再发起下一轮零上下文复审。

## 轮次摘要

| 轮次 | 时间（本地 CST） | 审阅 worker（dispatch / task） | 阻断 | 非阻断 | 结论 | 记录 |
| --- | --- | --- | ---: | ---: | --- | --- |
| Round 01 | 2026-12-24 17:09 | `ctx_5730b1118173` / `task_2014a1191023` | 5 | 10 | 不通过 | [`round-01.md`](../../reports/experiments/wan-checkpoint-identity/reviews/round-01.md) |
| Round 02 | 2026-12-24 17:17 | `ctx_3f21e594c610` / `task_2b1cba671fe1` | 0 | 15 | 通过（附非阻断建议） | [`round-02.md`](../../reports/experiments/wan-checkpoint-identity/reviews/round-02.md) |
| Round 03 | 2026-12-24 17:25 | `ctx_4e23499272ac` / `task_0de608756fa5` | 5 | 12 | 不通过 | [`round-03.md`](../../reports/experiments/wan-checkpoint-identity/reviews/round-03.md) |
| Round 04 | 2026-12-24 17:33 | `ctx_d8462547aad2` / `task_f90f6c230b5a` | 4 | 10 | 不通过 | [`round-04.md`](../../reports/experiments/wan-checkpoint-identity/reviews/round-04.md) |
| Round 05 | 2026-12-24 17:40 | `ctx_d79861074cbe` / `task_be3c611c721b` | 3 | 11 | 不通过 | [`round-05.md`](../../reports/experiments/wan-checkpoint-identity/reviews/round-05.md) |
| Round 06 | 2026-12-24 | 窄范围复审（零上下文独立 worker） | 0 | 6 | 通过（窄复审） | [`round-06.md`](../../reports/experiments/wan-checkpoint-identity/reviews/round-06.md) |

## Round 01 阻断问题与修复摘要

1. **BF16 digest API 与流式内存预算矛盾**：原设计以完整 state dict 为公开 API，5B 全量需数十 GB 内存，与 `<1 GB` 流式预算冲突，且未定义已持有 BF16 权重一侧的校验接口。
   - 修复：新增流式 `Bf16TensorDigest`（逐 tensor 记录 32B `record_digest`，825 个约 26 KB；乱序可加、齐全后按 UTF-8 名称排序合并）；提供 `add_source_tensor`（F32→CPU RNE BF16，校验 shape/dtype/finite + 转换后 finite）与 `add_bf16_tensor`（已 BF16，不二次舍入）；整字典函数降为 convenience。同步更新 §4.3/§4.4/§4.5/§6.1/§5.1。
2. **digest 发布/复现流程与默认删除 shard 不自洽**：原流程生成后删 shard，却用空目录复核。
   - 修复：明确阶段 1（下载/转换/打印 digest，25.675 GB 网络、峰值约 5 GB 临时盘、逐 shard 删除）与阶段 2 三选一：(a) 重新流式下载验证；(b) `--keep-source`/已有完整本地 snapshot 离线验证；(c) 已转换 BF16 权重的 `add_bf16_tensor` 验证；更新 §4.5/§5.2/§6.2，PR 记录所用模式。
3. **`--root` / `verify_snapshot` 文件集合与模式语义矛盾**：原 `readme/config` 与 UMT5/VAE payload 的必需性冲突。
   - 修复：新增 **模式 × 文件类矩阵**（§4.3）：`--scope transformer` 最小文件集、`full-repo` 全量、`--include-auxiliary-weights` 显式 opt-in、`--metadata-only` 跳过 payload SHA、`--remote-metadata` 在线小流量；明确各模式下 README/licence 与 config 的必需/可选/校验深度；同步 §2.1/§4.4/§6.2/§7。
4. **1.3B fixtures 把 `dance_sde` 归因为 RFC 给定**：给定事实中 1.3B fixture 行只固定 `10 steps, shift 5, CFG 5`。
   - 修复：1.3B `sampler` 在确认前只冻结 `num_inference_steps`/`shift`/`cfg_scale`；`sde_type`/`noise_level`/`sde_window_*` 作为提案明确标注、确认前不写入冻结 fixture（§4.1/§4.6/§8 #4）；若确认采用则升级 schema version 并重算 fingerprint。
5. **§6.2 shard 数写错（16 → 7）**：改为 7 个 shard（2 + 5），并复核网络预算表请求数/字节数。

Round 01 非阻断建议中已采纳：canonical JSON 字节级规范与 golden；`sha256_source` 枚举；真实 header 录制 pin（`header_bytes`/`header_sha256`/`tensor_count`）与 header-only 录制 fixtures；`.contiguous()`/小端/转换后 finite；远程/流式 CLI 反例测试；把 header/config↔weights 绑定提前到 payload hash 之前；fixture 字段/来源与 latent dtype 归属明确；tokenizer/config 精确 key set；下游 loader 与缓存频率说明；文档/PR/一页图风险披露与文字修正。

## Round 02 结果与后续处理

Round 02 结论为**通过**（0 阻断）。审阅者列出 15 条非阻断建议，主要涉及：fixture fingerprint 校验措辞与落盘/ golden；按 fixture 的 sampler key set；config `raw_fields`/`derived` 分离；`--remote-metadata` 对服务端忽略 `Range` 返回 200 的防护；header-only fixtures 保存原始字节；小端与转换后 finite；manifest 自检补充；UMT5/VAE header 范围需实现前确认；5B `shift` 来源与 provenance 标注；一页图措辞；torch/stdlib 解耦；revision 解析 commit sha；真实 header 用于反例测试；审阅摘要/nav 路径；`VerificationReport`/summary 输出契约。

Round 02 后按这些建议收紧方案，但 Round 03 又发现 5 个阻断问题（主要来自新引入的 scope/测试/CLI 描述不一致）：

1. **UMT5/VAE header 范围未闭合**：原设计默认仅校验 transformer header，把 aux header 列为待确认。修复：**两个 repo 全部 17 个 safetensors shard** 的 headers 默认 pin + 校验（transformer 显式 825-key schema + index/offsets/文件大小；VAE/text_encoder 用 header-only `header_bytes`/`header_sha256`/`tensor_count`/`tensor_layout_sha256`/`dtypes`，无需下载 37.5 GB payload）；补充 17-shard 录制 headers 实测值（§9.3，约 273 KB）与 remote-metadata 全 shard 审计；BF16 digest scope 仍仅 transformer 并列入 §8 #3 确认。
2. **`full-repo` 对 aux 权重必需性矛盾**：统一为 `full-repo` 要求 20/21 个 pin 路径全部存在并校验 size、所有 headers 始终校验；aux 权重 payload 默认不读取/不 hash，仅 `--include-auxiliary-weights` 额外计算 payload SHA-256；同步 §2.1/§4.3 CLI/矩阵/§4.4/§5.1/§6.2/§7。
3. **核心反例测试 shard 数写错**：改为 1.3B transformer 的 **2 个 shard**（734+91=825 tensors，total_size 5,675,987,200）vs 5B 的 **5 个 shard**（total_size 19,999,150,848），并断言预期 shape mismatch（`[3072,48,1,2,2]` vs `[1536,16,1,2,2]`）。
4. **`--root` 与 `--profile all` 布局未定义**：明确 `--root PATH` 只对应单个 checkpoint repo snapshot，与 `--profile all` 组合为参数错误；阶段 2b 改为分别运行 `--profile wan2.1-t2v-1.3b --root <13b-dir>` 与 `--profile wan2.2-ti2v-5b --root <5b-dir>`；同步 §4.3/§4.5/§5.1/§5.2。
5. **`verify_snapshot` 失败语义未定义**：分层定义——结构/参数/解析错误直接抛 `CheckpointIdentityError`；`validate_safetensors_header`/`verify_config_and_weights`/`preload_guard` 立即抛；`verify_snapshot` 收集 `CheckResult(passed|failed|skipped)` 返回 `VerificationReport`，`raise_on_failure=True` 时抛错并附 `.report`；skipped 不使 `ok=False`；CLI 按 `ok` 退出；下游 loader 必须在 load 前调用 `preload_guard`/`raise_on_failure=True` 的 verifier（loader spy 测试）。

Round 03 的非阻断建议也已尽量采纳：一页图校验顺序/缺项（prompts、`dance_sde`、`bf16_digest.py`）修正；`header_bytes` 不含 8B prefix、`header_sha256` 含 prefix 的明确定义；manifest 自检与跨文件校验拆分；config `raw_fields`/`derived`/默认值/text_encoder 字段边界；路径规范化与排除文件；precision map 允许值绑定与位级 RNE/小端/subnormal/overflow 规则；5B VAE stride 推导；`sde_window_range` 半开语义与 fixture canonical 归一化/冻结门禁；`preload_guard` 边界与架构事实覆盖说明；复杂 flag 组合反例。

随后发起 Round 04 零上下文复审（见上表与 `round-04.md`）。Round 04 结论为**不通过**（4 阻断 / 10 非阻断），4 个阻断项与修复如下：

1. **`config_fingerprint` 的 `raw_fields`/`derived` 示例与规则矛盾**：示例把 `expand_timesteps`/`boundary_ratio`/`transformer_2` 放在 `derived`，与“原始文件字段缺省补齐在 `raw_fields`”矛盾；`vae.raw_fields` 只展示部分 key。修复：示例与规则统一，三项归入 `pipeline.raw_fields`（4 个默认补齐项明确列出）；新增每个 config 的**完整 `raw_fields` 精确 key set 表**（model_index 10 / transformer 18 / vae 11 vs 19 / scheduler 26 vs 28 / text_encoder 30 键）；`derived` 只保留 `inner_dim` 与 VAE strides；VAE `latents_mean/std` 规范化为 `{"type":"float_list","length":N}`；`_class_name`/`_diffusers_version` 精确比较。
2. **manifest `files` 规则与示例/组件不一致**：`README.md` 不属于任何 component，且 transformer shard 是否必填 `tensor_layout_sha256`/`dtypes` 各节不一致。修复：`components` 增加 `root: ["README.md"]` 并在 `files` 示例补 `README.md`（role `license_evidence`）；明确**全部 17 个 shard 必填五项** header 字段，transformer 另有 825 项 `tensors`，§4.2/§4.4/§5.1 同步校验 transformer 的 `tensor_layout_sha256`/`dtypes`。
3. **fixture geometry 要求从 `vae/config.json` 推导，但 API 拿不到且 transformer scope 允许缺失**：修复：新增纯函数 `derive_vae_geometry(vae_config)`（1.3B 由 `dim_mult`/`temperal_downsample` 推导 8/4；5B 由显式 `scale_factor_*` 并与组合公式对账）；`validate_fixture_geometry(..., vae_config=None, require_vae_config=False)` 明确：提供 config 必须推导并校验等于 pin；`--scope transformer` 缺失时用 profile pin 且记录 config 推导 `skipped`；`full-repo`/remote 要求 config 存在且推导。
4. **`verify_config_and_weights`/`preload_guard` 缺 VAE config/model_index/index 输入，测试断言与入口不符**：修复：新增 `HeaderInfo` 数据结构；公开 `verify_config_binding`、`verify_index_and_headers`、`verify_config_and_weights(..., transformer_config, weight_headers, model_index=None, vae_config=None, index=None)` 与 `preload_guard(root=... 或显式输入)`，明确固定检查顺序（config→model_index/VAE→index→config-derived schema vs headers→profile pins）；测试拆为直接 API 路径（5B config + 1.3B 2-shard HeaderInfo，`index=None`，断言 shape mismatch）与端到端 root/preload 路径（含 1.3B index，断言 index/shard/total_size 优先失败于 payload hash/loader 前），并规定 preload_guard 缺输入/冲突/空 headers 必抛。

Round 04 非阻断建议也已尽量处理：§4.2 text_encoder 自身 header 合计标签修正（30,360/30,512 B，aux 含 VAE 52,120/53,640 B）；示例 hash 前后缀与 §9.3 一致；`--profile all` 允许模式表述收敛；manifest 体积统一 150–250 KB；fixture 校验入口/CLI/`fixtures.*` checks 明确；所有 JSON 解析拒绝重复 key/NaN/Inf/未知顶层 key；补充 `Content-Encoding`/HTTP 416/429/5xx/重定向 host 白名单边界；`preload_guard` 输入形态与失败语义明确；§4.2/§5.1 增加镜像观察值 provenance 标注。

随后发起 Round 05 零上下文复审（最后一轮，见上表与 `round-05.md`）。**最终审阅结论为 Round 05「不通过」（3 阻断 / 11 非阻断）；按任务“最多 5 轮，仍有阻断或分歧就停止并如实记录”的要求停止复审**。

Round 05 阻断问题与**审阅后修复（未经第 6 轮复审，仅作记录）**：

1. **B1 `preload_guard` 契约自相矛盾且默认每次做全量 payload hash**：修复为无状态 fail-closed 契约：签名加入 `verify_content: bool = False`（无缓存参数/stat 缓存）；明确热路径默认只做 size/header/schema/config/fixture（不读 payload），全量 SHA-256 为显式 opt-in；内部调用改为 `verify_snapshot(root=root, checkpoint_id=profile.checkpoint_id, scope="transformer", verify_content=verify_content, verify_digest=False, verify_fixtures=True, raise_on_failure=True)`；测试覆盖 payload 未读取/显式开启与无缓存状态。**（Round 06 窄复审前按主人决定，移除了 Round 05 修复中曾引入的 stat 缓存机制，缓存策略改由下游 row 18/19 负责。）**
2. **B2 `text_encoder/config.json` 的 30-key `raw_fields` 与要求 `_class_name` 矛盾**：确认 transformers config 无 `_class_name`；删除该要求，改用 `architectures == ["UMT5EncoderModel"]`、`model_type == "umt5"` 等语义字段；同步 §4.1/§4.4 与测试。
3. **B3 反例测试失败阶段/首错字段与固定顺序冲突**：在 §4.3 明确 config-derived schema 比较顺序（`patch_embedding.weight` → `proj_out.weight` → 其余 UTF-8 排序），直接 API 测试固定 `profile=5B`、`index=None` 且断言 `patch_embedding.weight` shape mismatch；新增 `verify_index_and_headers` 的 index 优先单测；端到端 root/loader guard 测试改为断言“在 payload hash 与 tensor load 前失败”并记录实际失败阶段，不把端到端首错硬编码为 index。

Round 05 部分非阻断建议也做了文档收紧（未经复审）：RoPE 轴检查改为 patch 后网格 `(ppf,pph,ppw)` 且 token 公式含 `p_t`；remote-metadata 明确只下载非 LFS tokenizer 小文件并校准 <1 MB 预算；重定向 host allowlist flag/env 与测试；aux dtypes 精确相等；`read_safetensors_header` 接收 `expected_file_size`；`validate_fixture_geometry` 返回 `list[CheckResult]`；config→schema 显式公式/条件；直接 API 与 snapshot 的 config 覆盖说明；aux 预算行拆分；synthetic manifest/profile 注入测试说明。

**最终状态**：5 轮零上下文审阅已完成（Round 01 不通过 → 02 通过 → 03 不通过 → 04 不通过 → 05 不通过）。主人已批准追加第 6 轮窄复审。按主人决定，第 6 轮前仅做两项最小文档修复，不吸收其他非阻断建议、不改 pins/数值/schema：

1. 移除 `preload_guard` 的缓存参数/stat 缓存机制，保持无状态 fail-closed（默认 `verify_content=False`、`verify_digest=False`；热路径只做 size/header/schema/config/fixture 等不读 payload 的检查；全量 payload hash/digest 为显式 opt-in；缓存策略交由下游 row 18/19），并清理 §4.3/§4.4/§4.5/§5.1/§8/§10 等相关引用与测试描述。
2. 显式定义 `PhaseAFixtures` dataclass（`fixtures: Mapping[str, PhaseAFixture]` + `identity_sha256: str`），并同步 `load_phase_a_fixtures()` 返回类型、§4.4 fixture 校验描述与 §5.1 测试。

随后发起 Round 06 窄范围零上下文复审（见上表与 `round-06.md`）。审阅范围仅确认 Round 05 的 3 个阻断项、第 6 轮前的 2 项最小文档修复，以及三份文档在相关章节的全文一致性；结论为**通过（0 阻断 / 6 非阻断建议）**。其非阻断建议（`preload_guard` 显式模式/`verify_digest` 边界说明、§4.4 条目顺序对齐、`_class_name` 措辞限定、index 优先级单测首错确定性、下游热路径默认参数提示、§10 状态同步）仅供实现/后续文档同步参考，不改变本方案通过判定。

**最终状态**：6 轮零上下文审阅已完成（Round 01 不通过 → Round 02 通过 → Round 03 不通过 → Round 04 不通过 → Round 05 不通过 → Round 06 通过）。最终已复审结论为 **通过（0 阻断）**。

## 当前结论

- 方案已覆盖 row 01 全部验收点与产出物要求；共完成 6 轮零上下文独立审阅（deepseek-flash / effort max）。Round 02 曾通过；Round 03–05 因后续收紧引入的规格矛盾再次判为不通过，均已逐条修复；Round 06 窄范围复审确认 Round 05 阻断项与两项前置最小修复已落实，最终已复审结论为 **通过（0 阻断）**。
- 第 6 轮通过后进入实现阶段。实现代码、测试、录制 headers 与实现报告另见实现提交与 `reports/experiments/wan-checkpoint-identity/`；实现阶段仍待确认事项见设计文档 §8（官方 Hub pins 复核、BF16 digest scope 与实权重 digest、fixture 字面量与 1.3B SDE 字段、下载环境/存储、下游接口对齐等）。
- 设计阶段文档同步仅记录 Round 06 通过结论，不改设计方案内容；未 push、未开 PR、未评论 GitHub。
