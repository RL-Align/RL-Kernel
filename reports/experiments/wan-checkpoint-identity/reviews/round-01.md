# Wan `checkpoint_identity` 方案独立审阅记录（round-01）

审阅对象：`docs/architecture/wan-checkpoint-identity.md`、`docs/architecture/wan-checkpoint-identity-onepager.md`、`docs/assets/rfc/wan/checkpoint-identity-onepager.svg`。

审阅基准：任务给出的 Issue row 01 验收点、RFC #1352 事实、How-to-contribute 规则与产出物要求。本次为零上下文审阅，仅阅读上述三份文件。

## 1. 阻断问题

1. **BF16 digest 公开 API 与 CPU-only 流式内存预算自相矛盾**
   - **位置**：方案 §4.3（`convert_transformer_to_bf16(profile, tensors) -> dict[str, torch.Tensor]`、`bf16_tensor_digest(profile, tensors)`；以及“`tests/models/wan/test_checkpoint_identity.py` 与 CLI 通过以下顺序调用……`convert_transformer_to_bf16` + `bf16_tensor_digest`”）、§4.4 第 6 步（“只有完整 transformer state dict（825 tensors，均可为 F32）可进入 `convert_transformer_to_bf16`/`bf16_tensor_digest`”）、§4.5“下游消费”、§6.1“内存……峰值 < 1 GB”。
   - **问题**：公开 API 以完整 state dict 为输入/输出：5B 的 FP32 payload 为 19,999,150,848 B，仅 BF16 产物就约 10 GB（另需源 FP32 数据），`convert_transformer_to_bf16` 返回的 `dict[str, torch.Tensor]` 与 `bf16_tensor_digest(profile, tensors)` 无法满足 §6.1 声称的“按 tensor 逐个处理、峰值 < 1 GB”的 CPU-only 流式校验。方案同时又说 CLI 按该顺序调用这两个完整 state dict 接口，也没有定义可增量更新 canonical digest 的 streaming API；此外 §4.5 规定输入必须是 F32，但 RFC §3 要求 rollout/training 两侧都检查 digest，已经持有 BF16 权重的一侧没有明确的 BF16 输入校验与哈希接口。
   - **为什么违反任务要求 / 后果**：任务要求 CPU-only 验证方案、存储/网络/内存预算自洽，并发布可被两侧共同检查的 BF16 digest。按当前接口设计，CLI 要么需要数十 GB 内存、无法在声明的环境执行，要么必须绕开公开 API 另写一份 digest 实现，存在两侧 digest 算法分歧的风险；这直接影响核心验收点 3。
   - **建议修复方向**：定义增量式 canonical hasher 公共接口（如 `Bf16TensorDigest`：以 `bf16_digest_spec`、`precision_map_id`、`checkpoint_id`、`tensor_count` 初始化，提供 `update(name, shape, bf16_bytes_or_tensor)` 与 `hexdigest()`），让 CLI 基于 `safe_open`/mmap 逐 tensor 调用；将 `convert_transformer_to_bf16` 与 `bf16_tensor_digest` 实现为基于同一 hasher 的整字典封装（并声明不得用于 5B 全量流式场景）。同时明确 `bf16_tensor_digest` 对 F32 与 BF16 输入的语义：两侧应能直接哈希已转换的 BF16 权重，并校验 key set、shape、dtype=Bf16 与有限性。同步更新 §4.3、§4.4 第 6 步、§4.5、§6.1 与测试矩阵。

2. **BF16 digest 的发布/复现流程与默认 shard 删除行为不自洽**
   - **位置**：方案 §4.5“发布流程”（“默认每 shard 处理后删除，峰值约 5.0 GB；若保留源 snapshot 需 25.7 GB……再运行 `--verify-bf16-digest` 验证可复现”）、§5.2 验证命令 6（`--root <snapshot-or-download-dir> --verify-bf16-digest`）、§4.3 CLI 模式说明。
   - **问题**：按 §4.3，`--download-transformer` 默认“处理完一个 shard 后删除”，因此生成 digest 后下载目录为空；随后 §5.2 用 `--root <snapshot-or-download-dir>` 复核 digest 时没有可读 shard 文件。要复核，要么再次下载 25.675 GB 源权重，要么在首轮使用 `--keep-source` 保留 25.7 GB 源文件（与发布流程声明的 ~5.2 GB 临时空间机器冲突），要么依赖一份已有的完整本地 snapshot。当前文本没有说明 `--verify-bf16-digest` 与 `--download-transformer` 的组合关系或重新下载的预算。
   - **为什么违反任务要求 / 后果**：任务要求方案覆盖“如何下载/转换/计算 digest”，且 PR 必须自附可执行的测试命令与结果。按现文流程，在声明的磁盘条件下无法直接复现已发布 digest 的校验步骤，验证证据无法自洽。
   - **建议修复方向**：给出明确的两阶段命令与预算矩阵：例如阶段 1 `--download-transformer --print-bf16-digest`（25.675 GB 网络、约 5 GB 磁盘、处理后删除）；写入 pin 后，阶段 2 明确选择 `--download-transformer --verify-bf16-digest`（再下载 25.675 GB、约 5 GB 磁盘）或 `--keep-source` / 完整 `--root`（需 25.7 GB 磁盘）。删除含义不明的 `<snapshot-or-download-dir>`，并在 §4.5、§5.2 及 PR 证据要求中说明每轮使用了哪种模式。

3. **`--root` / `verify_snapshot` 的校验文件集合与模式语义未定义且互相矛盾**
   - **位置**：方案 §4.3 `--root PATH`（“默认全量 size+SHA+headers”）、§2.1（UMT5/VAE 权重“仅做 path/size/SHA-256 级 pin，不在 row 01 下载或计算张量 schema/digest”）、§4.4 第 2/3 步（本地 snapshot 存在 `README.md` 时校验；`missing/other licence 直接拒绝`；检查 pipeline model_index、VAE config、scheduler config）、§6.2（“完整 hash UMT5/VAE（当前不在 row 01 范围）……不默认执行”）、§7（“哪些 payload 完整 hash（transformer shards）与哪些只做 metadata pin（UMT5/VAE）”），以及 §4.3 `--download-transformer` 仅下载 transformer shard 的说明。
   - **问题**：方案没有定义每种校验模式下各文件类的必需/可选取舍与校验深度，并且多处表述互相冲突：`--root` 的“全量 size+SHA+headers”是否要求 20/21 个文件全部存在？是否默认对 UMT5/VAE/tokenizer 的 37.5 GB LFS payload 计算 SHA（若会，则与 §6.2/§7“不在 row 01 范围、不默认执行”矛盾）？当本地只有 `--download-transformer` 得到的 transformer shard 时，§4.4 第 2 步所要求的 model_index / VAE config / scheduler config / README 从哪里获取，是否允许缺失？`README.md` 不存在时 licence 检查是跳过还是拒绝，当前“存在时校验”与“missing/other licence 直接拒绝”衔接不清。
   - **为什么违反任务要求 / 后果**：验收点 1 要求固定全部文件大小、已发布 SHA-256 与 licence，验收点 2/3 聚焦 transformer；模式语义不明确会导致实现要么错误地要求/哈希 63 GB 全量文件（超出声明范围、transformer-only snapshot 无法通过），要么漏检已 pin 的 UMT5/VAE 文件或意图外的 licence 缺失；测试矩阵也无法确定 `--root` 的期望行为。
   - **建议修复方向**：增加“模式 × 文件类”矩阵（README/config/index 小文件、transformer shards、UMT5/VAE/tokenizer LFS 文件），逐项明确：是否必须存在、是否检查 size、是否计算 SHA-256、是否解析 header/结构、是否允许缺失；定义最小 transformer-only snapshot 文件集以及 `--root` 指向它时的明确行为；明确 README/licence 缺失的判定；相应统一 §2.1、§4.3、§4.4、§6.2、§7 及 §5.1 的测试期望。

4. **1.3B fixtures 将 `dance_sde` 等 SDE 设置归因于 RFC，与给定 RFC 事实不符**
   - **位置**：方案 §4.6 fixtures 表（1.3B 行 sampler：“10 steps, shift 5.0, CFG 5.0, `dance_sde`（noise_level 1.2、window 2 / [0,5] 为提案，见 §8）”）、§8 风险 #4（“RFC 只给 1.3B `10 steps, shift 5, CFG 5` + `dance_sde`”）、§4.1 `phase_a_fixtures.json` 示例（`wan13-short` 的 `sde_type: "dance_sde"` 等）。
   - **问题**：任务给出的 RFC fixtures 事实中，1.3B 的 `wan13-short`/`wan13-long` 只固定了“sampler 10 steps, shift 5, CFG 5”；`dance_sde`、noise_level 1.2、window 2 与“从 first 5 中选 2 步”明确属于 5B recipe 的说明。方案却声称 RFC 对 1.3B 给出了 `dance_sde`，且表中只把 `noise_level`/`sde_window_*` 标为提案，尚未把 `sde_type` 标为待确认；该字段会进入 `fixture_fingerprint` 被冻结。
   - **为什么违反任务要求 / 后果**：验收点 4 要求按 RFC 固定三个 fixtures 的 seeds、prompts 与 geometry；把未由 RFC 给出的 SDE 参数作为既定字段冻结，可能使 fixture 身份与 RFC 或 row 16 的采样契约不一致，而 §8 #4 的错误归因还会误导确认者认为 `dance_sde` 已由 RFC 背签。
   - **建议修复方向**：将 1.3B fixtures 的所有 SDE 字段（包括 `sde_type`）明确标为“提案/待主人确认”，或若 RFC 其他章节确有规定，补充准确章节引用；将该归因修正写入 §4.6、§8 #4 与 §4.1 示例。确认前不要把未确认的 SDE 字段写入待冻结 fixture。

5. **§6.2 网络预算表的 shard 数量存在事实错误**
   - **位置**：方案 §6.2 表格“完整 transformer 校验 + BF16 digest | 25.675 GB（16 个 shard）”。
   - **问题**：两个模型的 transformer 共 7 个 shard（1.3B 为 2 个，5B 为 5 个），与 §4.2“7 个 shard 的 `data_offsets`……”、§9.1 的 7 行 shard 表以及 §2.2 完全矛盾；“16 个 shard”没有任何对应计数来源。
   - **为什么违反任务要求 / 后果**：数据来源、网络与存储预算是任务明确要求覆盖的内容，且是 PR 复核证据与操作计划的基础；错误数量会误导下载、range header 审计与资源估算，也会降低 pin 文档可信度。
   - **建议修复方向**：改为“7 个 shard（2 + 5）”，并顺带复核全表与 §4.2/§9.1 的所有计数、请求数（如两模型共 7 shard 的 header range 请求数）及估算。

## 2. 非阻断建议

1. **固定 canonical JSON 的字节级定义**：§4.1/§4.6 目前只写 `sort_keys=True, separators=(",", ":")`，未明确 UTF-8 编码、`ensure_ascii` 取值、是否包含尾部换行、`fixture_identity_sha256` 是否覆盖 `schema_version`、以及 `tensor_schema_sha256` 的完整序列化方式。建议在方案中写出唯一规范（含编码与字段范围）并加 golden 字节/hex 测试，确保不同实现与后续 row 生成完全相同的 fingerprint。
2. **补充 `tensor_schema_sha256` 与 `sha256_source` 的精确规则**：说明 `tensor_schema_sha256` 的排序、JSON 结构与 dtype/shape 表示；枚举 `sha256_source` 允许值（如 `hf_lfs_oid`、`computed_at_revision`）并在 manifest 自检与测试中拒绝未知值；统一 §4.1（“100–150 KB”）与 §6.1（“100–200 KB”）的 manifest 体积估算。
3. **把真实 header 观测值进一步 pin 进 manifest**：当前默认测试主要验证 manifest 与 config 推导 schema 的自洽；建议同时 pin 7 个 shard 的 header 字节数、tensor 数和 header bytes SHA-256（或 per-shard 真实 header 摘要），并用录制的真实 header 构造离线 golden 测试，避免“manifest 仅与自身/config 自洽”的循环证据。§9.1 已记录 header 长度与 tensor 数，可直接纳入。
4. **BF16 转换实现的细节约束**：`tensor.detach().to(device="cpu", dtype=torch.bfloat16)` 不保证输出 C-contiguous（非连续转置输入时可能保持原 stride），建议明确调用 `.contiguous()` 或在实现中断言；明确小端字节提取方式并测试非连续输入、字节序假设与 golden digest 预计算值（不要由实现自动生成 golden）。另请确认“所有元素 finite”的拒绝策略对真实官方权重可行，避免遇到非有限值时无法发布 digest。
5. **补充 CLI 流式与远程模式的 CPU-only 测试**：§5.1 已覆盖 offline `--root` 与 synthetic `--print-bf16-digest`，但未覆盖 `--remote-metadata` 的 range 两次请求/重定向/错误处理，以及 `--download-transformer` 的分片流式处理、处理完删除、失败/中断清理和 `--verify-bf16-digest` 不匹配路径。可用本地 stub HTTP server 或 monkeypatch requests 在不联网的情况下覆盖。
6. **校验顺序的“尽早失败”可再优化**：§4.4 当前先做完整文件 size/SHA-256（可能读取 25 GB）再做 index/header schema 与 config↔weights 绑定；若文件大小恰好匹配但 config/header 错误，会在昂贵 hash 后才拒绝。建议明确：在完成受限于 64 MiB header 上限的安全 header 解析后，是否可先做 index/header/config 绑定，再对 payload 做全量 SHA；若坚持当前顺序，请在 §4.4/§4.7 说明理由并确保 `verify_config_and_weights` 独立路径满足“加载前拒绝”。
7. **fixture 字段与来源补充确认**：
   - §4.1 示例中的 `latent.dtype = "float32"` 未在任务要求或 RFC facts 中给出，却会进入 fixture fingerprint；请确认 latent/noise 的 dtype 是否属于 row 01 fixture identity（还是 row 15/16 契约），并在 §8 增列确认项。
   - 1.3B 的 seed 字面量（135201/135202）与 negative prompt `" "` 目前是提案，建议在 §8 明确列入需主人确认，并给出拟议来源；不要只在表头笼统写“prompt/seed 待确认”。
   - 为 `seeds`/`pixels`/`latent`/`sampler` 定义精确 key set（拒绝多键/缺键），并像 header 校验一样拒绝 bool 充当 int；`prompt` 可考虑拒绝纯空白字符串，`negative_prompt` 的单空格规则需在 schema/测试中固定。
   - 澄清 `sde_window_size`/`sde_window_range` 与 RFC“trains a window of 2 steps chosen from the first 5”及 `recipe.train_window` 的关系，避免同一概念重复记录或误记；可考虑记录原始 recipe 值（`num_frames=8` 与 adapter 调整为 9、`train_window`）作为 provenance。
8. **`model_index`/config fingerprint 的细节**：§4.1 的 `config_fingerprint.pipeline` 与 §2.2 的 model_index 关键项均未列出 `tokenizer` 组件（如 `T5TokenizerFast`），而 §4.4 第 2 步要求“检查组件类名”；请补上 tokenizer 类名或明确该组件仅由 model_index 文件 SHA 覆盖。另请定义 config 规范化时未知字段/缺失字段策略，以及 1.3B 缺失 `transformer_2`/`boundary_ratio` 等字段时的默认值；`model_index/VAE channels 匹配` 的措辞可改为明确读取 VAE config 的 `z_dim`。
9. **下游契约与风险披露补全**：建议把“BF16 digest 范围仅 transformer（不含 UMT5/VAE）”列为 §8 的明确确认项（目前 #3 只确认 header schema 范围）；补充 digest 在 load/weight sync 的检查频率、CPU/GPU 一致性与缓存策略，避免下游每步重复 hash 10 GB 权重；明确 row 01 不提供/修改 Diffusers model loader，下游必须调用 `verify_config_and_weights`/`verify_snapshot` 才能满足“加载前拒绝”，并可用 loader spy 测试证明；另确认新增 `rl_engine/models/wan/`、`tests/models/wan/` 是否满足 `tests/build` 与 `ci/run.py layout` 的目录约定。
10. **文档、PR 与一页图细节**：
    - `docs/architecture/wan-checkpoint-identity.md` 头部引用的 `wan-checkpoint-identity-review.md` 与 `reviews/wan-checkpoint-identity/round-NN.md` 尚不存在；最终需创建审阅摘要并确保链接有效，同时确认新 docs 页面已加入或自动进入 mkdocs nav，验证 `mkdocs.yaml` 文件名与命令。
    - §7 变更文件范围中的 `docs/architecture/wan-checkpoint-identity*.md` 不匹配 `docs/architecture/reviews/wan-checkpoint-identity/round-*.md`；若审阅记录随实现 PR 合入（§8 #14），请把 reviews 目录加入文件范围。
    - §5.2 pre-commit 命令的文件列表未包含 `docs/assets/rfc/wan/checkpoint-identity-onepager.svg`，若仓库有 XML/SVG/trailing-whitespace 类 hook 应一并检查。
    - 一页图可补一行关键 caveat（pins 暂定自镜像、需官方 Hub 复核；完整下载需 25.7 GB 网络/~5 GB 临时盘），使其风险披露与正文一致。SVG 中多处 17px 中英混排行文本可能超出卡片宽度，例如 column 1 warn box 的“30 层，只有 shape/config 不同 → 5B config + 1.3B weights 不会自然报错。”以及 column 1 第二行“是前提；否则后续 velocity / log-prob / replay 对比都失真。”（起点 x=84，卡片右边界 x=528），建议实际渲染检查并缩短/换行。
    - 小事实/文字一致性：§1“只有 shapes/dtype 与配置字段不同”与 §2.2/§4.2（两模型均为 F32，§4.2 称“只有 shape 不同”）不一，建议统一；§2.2 中 shard 4 的截断 hash `a3311217…c5` 与 §9.1 完整值末 4 位 `34c5` 不一致；§5.1 中测试名 `test_rejects_5b_config_with_13b_weights` 与 §4.7 `test_rejects_5b_config_with_13b_weight_headers` 名称可统一。

## 3. 结论

不通过
