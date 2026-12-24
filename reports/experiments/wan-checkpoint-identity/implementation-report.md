# Wan `checkpoint_identity` 实现记录（RFC #1352 row 01）

本文件记录 row 01 的实现状态、pins 来源、未决确认项与本地验证证据；设计正文见
[`docs/architecture/wan-checkpoint-identity.md`](../../../docs/architecture/wan-checkpoint-identity.md)。

## 实现范围

- `rl_engine/models/wan/checkpoint.json`：两个 checkpoint 的 pinned identity manifest
  （revision、licence、config fingerprint、20/21 文件 inventory、17 个 safetensors
  header pins、825-key transformer schema、BF16 precision map）。
- `rl_engine/models/wan/checkpoint_identity.py`：纯 stdlib 的 manifest 自检、
  safetensors header parser、config/index/schema/header 绑定、snapshot 校验与
  `preload_guard`。
- `rl_engine/models/wan/bf16_digest.py`：torch 懒导入的流式 `Bf16TensorDigest`
  （CPU RNE、小端、单 tensor 32B record digest）与 convenience wrapper。
- `rl_engine/models/wan/fixtures.py` + `phase_a_fixtures.json`：三个 Phase A fixtures
  的 identity、geometry 推导/校验与 checkpoint 绑定。
- `tools/weights/verify_wan_checkpoint.py`：offline snapshot / remote-metadata /
  streaming download+BF16 digest / manifest summary CLI。
- `tests/models/wan/` 与 `tests/data/wan/`：CPU-only 测试、17 个 shard 的 header-only
  录制原始字节（约 273 KB，无 payload）与真实小 metadata 文件（约 0.5 MB）。
- `rl_engine/__init__.py`：将包级 `import torch` 包在 `try/except ImportError` 中，
  使纯 stdlib 的 metadata/header/fixture 路径在无 torch 环境仍可用；安装 torch 时
  行为不变。

## 数据来源与 pins 状态（需官方 Hub 复核）

- 所有 pinned revisions、文件大小、LFS 发布 SHA-256、小文件 `computed_at_revision`
  SHA-256、17 个 safetensors header 录制值均于 2026-12-24 经 `https://hf-mirror.com`
  读取并交叉核对（与设计文档 §9 一致）；**尚未经官方 `huggingface.co` 或主人认可的
  snapshot 复核**。manifest 与录制 headers 是暂定 pins，正式 PR 前须复核。
- 本机到 `huggingface.co` 不可达；`hf-mirror.com` 的 LFS 下载实测约 1 MB/s，
  25.7 GB transformer 权重下载约需 7 小时，当前环境不具备该下载预算，故**未下载
  完整权重**，也未伪造任何权重 SHA/digest 结果。
- 已实际执行的 metadata 审计：`HF_ENDPOINT=https://hf-mirror.com
  --redirect-host-allowlist cas-bridge.xethub.hf.co` 下
  `--profile wan2.1-t2v-1.3b --remote-metadata` 与 `--profile wan2.2-ti2v-5b
  --remote-metadata` 分别通过（均 `ok=True`，全部 17 个 shard headers range + 小文件
  校验）。一次 `--profile all` 合并运行在 1.3B 完成后对 5B 的 Hub revision 请求遇到
  镜像瞬时 HTTP 429 限流，单独重试 5B 通过；本地 stub 测试覆盖两个 profile 全部
  17 shards 与协议/重定向反例。

## 门禁与未决事项（需主人/维护者确认）

1. **BF16 digest pin（阻塞最终合入验收）**：manifest `bf16_tensor_digest` 为 `null`
   显式未解析门禁（无编造值）；`verify_snapshot` 记录 `manifest.bf16_digest_pin`
   `skipped`（附说明），`--verify-bf16-digest` / `verify_digest=True` 会失败并报
   unresolved。需在可下载完整 transformer 权重的环境执行设计 §4.5 阶段 1
   `--download-transformer --print-bf16-digest` 写入 digest，并按阶段 2 复核。
2. **Phase A fixture 字面量（proposed，未冻结 golden）**：
   `phase_a_fixtures.json` 中的 prompts / negative prompt / 1.3B seeds 采用设计 §4.6
   提议字面量；1.3B SDE 字段按设计未写入（sampler 仅 3 键，额外 SDE 字段拒绝）。
   硬编码 `fixture_identity_sha256` / 三个 `fixture_fingerprint` golden 测试由
   `WAN_FIXTURE_LITERALS_CONFIRMED=1` 门禁，默认跳过；其余测试只验证“由当前文档重算
   完整性/类型/几何/篡改检测”。确认前不应把 proposed 值视为已冻结契约；确认后
   更新 JSON 字面量、identity 与 golden（若采用 1.3B SDE 字段需按设计升级 schema
   version 并重算）。
3. **BF16 digest scope（transformer only）**：按设计与当前任务默认实现仅覆盖
   transformer 825 tensors；VAE/text_encoder 只做 17-shard header pins 与 size/SHA
   metadata 校验（`full-repo --include-auxiliary-weights` 可显式 hash aux payload）。
   若维护者要求 aux（UMT5/VAE）BF16 digest，需要另行定义 precision map 与预算。
4. **aux header 范围**：两个 repo 全部 17 个 safetensors shard 的 headers 已全部 pin
   并校验（符合 Round 03 后设计）；无未决项。
5. **official Hub pins 复核**：见上节；manifest 中 pins 为 2026-12-24 镜像观察值，
   正式 PR 前须由 owner/维护者用官方 Hub 或认可 snapshot 复核。
6. **下载/运行环境**：完整 transformer 校验需 25.7 GB 网络与约 5 GB 流式峰值临时盘
   （`--download-transformer`），或已有 25.7 GB 本地 snapshot（`--root`）；本机磁盘
   与带宽不适合执行该一次性审计。
7. **下游接口**：row 02/03/15/18/19 的字段对齐与缓存策略（`preload_guard` 无状态、
   不缓存；缓存由下游按 weight version 决定）仍待与对应 owner 确认。
8. **设计 §8 其余待确认项**：sampler `shift=5.0` 来源（§8 #5）、seed 粒度
   `data`/`rollout` 是否需拆分（§8 #6）、1.3B `text_tokens=512` 来源（§8 #8）、
   README frontmatter licence 证据是否足够（§8 #11）、真实权重非有限值严格拒绝策略
   （§8 #15）、严格拒绝未知 config 字段（§8 #16）等仍按设计待主人/维护者确认。

## 本地验证命令与结果（2026-12-24，CPU-only）

- 环境：Python 3.12.3，torch 2.15.0+cpu，pytest 9.2.0（CPU-only，无 GPU）。
- `python3 -m pytest tests/models/wan -q`
  → 66 passed, 3 skipped（跳过项：proposed fixture golden 门禁、CUDA 可选一致性、可选真实
  snapshot 集成）。
- `WAN_FIXTURE_LITERALS_CONFIRMED=1 python3 -m pytest
  tests/models/wan/test_phase_a_fixtures.py -q` → 确认门禁开启后 golden 测试通过。
- `python3 -m ruff check rl_engine/models/wan tools/weights/verify_wan_checkpoint.py
  tests/models/wan rl_engine/__init__.py` → All checks passed。
- `python3 ci/run.py layout -q` → 40 passed, 1 skipped。
- `mkdocs build --strict -f mkdocs.yaml` 未运行：当前环境未安装 `mkdocs`。
- Remote metadata（镜像实际运行）：
  - `--profile wan2.1-t2v-1.3b` → `ok=True`；
  - `--profile wan2.2-ti2v-5b` → `ok=True`（重试后完成）；
  - `--profile all` 单次合并运行曾在 5B revision 请求遇到镜像瞬时 HTTP 429（限流）。
- 完整 25.7 GB 权重下载与实权重 BF16 digest：未运行（带宽/磁盘预算不足），见上。

## 代码审阅闭环

逐轮记录与摘要见
[`code-reviews/README.md`](code-reviews/README.md)。每轮由独立零上下文 worker
（`deepseek,deepseek-flash`，effort `max`）仅依据任务要求、设计文档与代码 diff/改动文件，
按「阻断问题 / 非阻断建议 / 结论」审阅；最多 5 轮，0 阻断即冻结。

- Round 01（`e46cc656`）：不通过（3 阻断 / 7 非阻断）；3 个阻断项均已修复并补测
  （manifest VAE/scheduler 精确 key set、`cross_attn_norm=false` schema、proposed fixture
  golden 门禁统一），提交为 `a23a7852`。
- Round 02（`a23a7852`）：**通过（0 阻断 / 6 非阻断）**；按任务规则冻结并停止，不再为
  非阻断建议修改代码；非阻断项记录在 [`code-reviews/round-02.md`](code-reviews/round-02.md)，
  其中未决确认项见本文件“门禁与未决事项”。
