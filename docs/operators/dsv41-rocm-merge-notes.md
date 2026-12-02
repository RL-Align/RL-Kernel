# dsv4.1-rocm 合入 main 前的冲突清单

dsv4.1-rocm 以后要合入 main。决定（2026-12-03）：冲突在真正合并时由负责合并的人统一处理，现在不改分支上已有的代码，只记录清单。

合并时的硬约束：**不能影响 main 上已有的 CUDA 版 DeepSeek V4 flash 和 DeepSeek V4.1 flash-1017**。

清单基于 merge-base `e9d52e95`、upstream/main `93384d0f`、dsv4.1-rocm `939384f4`。合并前请按文末命令重新生成，main 和分支都会继续变化。

## 1. 合并时直接冲突的文件（12 个）

`git merge-tree` 实测。"差异"一列是分支版本相对 main 版本的增删行数。

| 文件 | 差异 | 性质 |
| :--- | :--- | :--- |
| `rl_engine/models/deepseek_v41/__init__.py` | +12 / -13 | 两边各自新增，同路径。分支上是 ROCm 版 V4.1 模型，main 上是 CUDA 版 |
| `rl_engine/models/deepseek_v41/attention.py` | +263 / -552 | 同上 |
| `rl_engine/models/deepseek_v41/config.py` | +184 / -402 | 同上 |
| `rl_engine/models/deepseek_v41/engram.py` | +59 / -165 | 同上 |
| `rl_engine/models/deepseek_v41/model.py` | +287 / -312 | 同上 |
| `rl_engine/models/deepseek_v4/__init__.py` | +6 / -5 | 两边都修改，涉及 CUDA 版 V4 |
| `rl_engine/models/deepseek_v4/lora.py` | +37 / -196 | 两边各自新增。main 上是 CUDA 版 V4 的 LoRA |
| `rl_engine/moe/__init__.py` | -5 | 两边各自新增。main 多出 5 行，CUDA 版 MoE 依赖它 |
| `rl_engine/moe/oracle.py` | -5 | 同上 |
| `.github/workflows/ci.yml` | +34 / -5 | 两边都修改 |
| `docs/operators/dsv4-mhc.md` | +173 / -169 | 两边各自新增 |
| `docs/operators/dsv4-moe.md` | +159 / -413 | 两边各自新增 |

两边各自新增、但内容完全相同、能自动合并的文件：`rl_engine/moe/contract.py`、`mx_format.py`、`trace.py`。

**建议的处理方式**（供合并时参考，现在不执行）：

- 把 ROCm 版模型整体改名为 `rl_engine/models/deepseek_v41_rocm/`，测试目录同步改为 `tests/models/deepseek_v41_rocm/`。改名后 CUDA 版的 `deepseek_v41/` 原样保留 main 的内容。分支上约有 197 处引用要一起改，分布在 27 个 examples、10 个测试文件和 5 个源码文件里。
- 分支在 `deepseek_v41/` 目录下新增的文件（`bitwise.py`、`checkpoint.py`、`compressor.py`、`expert.py`、`loading.py`、`parallel.py`、`reference.py`、`moe_rocm.py`、`lora_rocm.py`）和 main 没有冲突。但合并后它们会和 CUDA 版文件混在同一个包里，所以应该随改名一起移走。
- `deepseek_v4/lora.py`、`deepseek_v4/__init__.py`、`rl_engine/moe/__init__.py`、`rl_engine/moe/oracle.py` 一律取 main 的版本。ROCm 需要的差异放进 ROCm 专用文件。
- 合并后用 `git diff upstream/main <合并结果> -- rl_engine/models/deepseek_v4 rl_engine/models/deepseek_v41 rl_engine/kernels/ops/cuda rl_engine/moe` 确认 CUDA 路径的 diff 为空。

## 2. 能自动合并、但改到了 CUDA 也在用的共享代码

这些文件 main 自 merge-base 以来没有改过，合并时会**静默**采用分支的版本，需要逐个确认对 CUDA 没有影响。

| 文件 | 分支改了什么 | 对 CUDA 的风险 |
| :--- | :--- | :--- |
| `rl_engine/backends/shared/triton/gemm/det_gemm.py` | 行、列索引改为 int64（修 ROCm 上 M*N 超过 2^31 时地址溢出）；两级 fusion 只在 gfx942 且树平衡时启用 | 这是 CUDA 和 ROCm 共用的 Triton kernel。注释说只改地址、不改数值，但需要在 CUDA 上验证逐字节一致 |
| `rl_engine/ops/autograd/canonical_backward.py` | 新增 `expect_uses()`（PP 1F1B）；重复提交同一 slot 时改为报错 | 原来静默覆盖的路径现在会抛异常 |
| `rl_engine/distributed/transports/rccl.py` | 构造时出错的处理改为各 rank 先同步状态再报错 | 错误路径的行为变了，正常路径不变 |
| `rl_engine/runtime/registry.py` | 只新增 ROCm 条目（mHC、batch-invariant linear、router gate 等描述符） | 没有改动 CUDA 的优先级表，风险低 |
| `rl_engine/validation/cross_config/*`、`rl_engine/integrations/orchestrators/{verl,vime}/*` | 新增功能 | 需要确认 CUDA 侧调用方行为不变 |
| `.gitattributes`、`ci/scripts/run_gpu_ci.sh`、`.opencodereview/rule.json` | 配置 | 合并时人工核对 |

## 3. dsv4.1-rocm 上 M3（`939384f4`）的情况

M3 的 18 个文件和 main 都不冲突：

- 新文件放在 ROCm 路径下：`rl_engine/backends/rocm/...`、`*_rocm.py`、`dsv41_*` 前缀的 golden；
- main 没有引用它们；
- 没有注册任何 registry 条目。

唯一修改的已有文件是分支自己的 ROCm 版 `rl_engine/models/deepseek_v41/model.py`，属于第 1 节改名时一起处理的范围。

## 重新生成清单

```bash
git fetch upstream main
B=$(git merge-base HEAD upstream/main)
# 合并时会冲突的文件
git merge-tree --write-tree --name-only --no-messages HEAD upstream/main | tail -n +2
# 两边都改过的文件
comm -12 <(git diff --name-only $B HEAD | sort) <(git diff --name-only $B upstream/main | sort)
# 分支改过的已有文件（合并时会静默生效）
git diff --name-status --diff-filter=MDR $B HEAD
```
