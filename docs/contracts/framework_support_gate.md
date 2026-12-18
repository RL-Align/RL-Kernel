# Kimi-K3.1 Framework Support Gate (RFC #924 Item 02)

## Audited Revision Snapshot (2026-12-07)

| Framework | Repository | Role | `main` HEAD | Pinned K3.1 Revision | Merged to `main`? |
| --- | --- | --- | --- | --- | --- |
| **Miles** | `radixark/miles` | **Primary CUDA** | `1cc8b8818a` (2026-12-06) | PR #4667 (`e48b55133a`, stacked on PR #4666 `164fafb77c`) | No (open, non-draft) |
| **verl** | `verl-project/verl` | Secondary ROCm comparator | `acaee214fc` (2026-12-04) | Draft PR #8574 (`d070603b11`) + custom MI355X ROCm image | No (open, **draft**) |
| **Vime** | `RL-Align/vime` | Future gate (G5 / item 45) | N/A | None (missing K3.1 provider/converter) | No |

## Support Matrix (by Source Tier)

| Framework | Model | Training | Rollout | Weight Sync | Multi-Node | LoRA |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Miles** (`#4666`+`#4667`) | `pr` | `pr` | `pr` | `pr` | `pr` | `pr` |
| **verl** (`#8574` MI355X) | `draft_pr` | `draft_pr` | `custom_image` | `draft_pr` | `draft_pr` | `draft_pr` |
| **Vime** | `unsupported` | `unsupported` | `unsupported` | `unsupported` | `unsupported` | `unsupported` |

## Primary Revision Selection Policy

- **Primary CUDA target**: `radixark/miles` PR #4667 (`e48b55133a96758c4c3de47a21c4aa14882faa47`,
  stacked on PR #4666 `164fafb77cf76d0d1fb7b4c370a3f6728e9f39a5`). Covers Kimi-K3.1 DSA indexer,
  mbridge conversion, W4A16 MXFP4 experts, routed-expert LoRA, adapter-only weight sync, and
  32xH200 / 16xB300 recipes.
- **Secondary ROCm comparator**: `verl-project/verl` draft PR #8574 (`d070603b11e0727603707571ef021ffdb40c1277`),
  explicitly labeled unmerged draft + custom ROCm container.
- **Vime**: Remains gated (`unsupported`) with no baseline claim until full train+rollout smoke (G5 / item 45).
