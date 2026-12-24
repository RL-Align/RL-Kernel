# 零上下文代码审阅 · Round 2

审阅对象：修复 commit `8ce51e51`（diff 基线 `aa734b0d`），改动文件同上轮：
`rl_engine/reference/gemm/det_gemm.py`、`rl_engine/validation/operators/glm54_projection.py`、
`tools/validation/operators/check_glm54_projection_gemm.py`、
`tests/ops/gemm/test_glm54_projection_gemm.py`、
`tests/validation/operators/test_glm54_projection_harness.py`、
`docs/operators/det-gemm.md`、`docs/operators/lm_head.md`。

审阅依据：任务要求 + `docs/architecture/glm54-projection-gemm-design.md` +
`docs/architecture/glm54-projection-gemm-onepager.md` + 代码 diff 与上述改动文件
（独立 worker `deepseek,deepseek-flash` / effort `max`，dispatch `ctx_3924aa6f359b` /
task `task_9cedd0e50317`；该 worker 末轮未发 worker_done，审阅结果取自其完整最终输出；
未读取历史审阅记录，未修改文件）。

## 阻断问题

1. **`tests/validation/operators/test_glm54_projection_harness.py:1941-1964` `test_preflight_failure_writes_json_before_exit_on_cpu` 未隔离真实 GPU 主机，目标 H20 上会失败并意外触发整套 GPU 资格化**
   - 设计依据：§4.6 必跑命令 1 明确将该命令定义为“CPU contract / reference / negative tests（可在任意主机）”；§4.2 要求 `test_glm54_projection_harness.py` “不加载真实 kernel，用 fake/CPU 算子测试 CLI/harness 逻辑”；A8 要求在目标 H20 主机执行命令 1。
   - 问题后果：该测试直接调用 `harness.main(["--device", "cuda", "--candidate", "both", ...])`，没有 monkeypatch `collect_device_probe` / `glm.det_gemm_backend_record` / `collect_extension_info` / `collect_triton_info`（或 `torch.cuda.is_available`）。在任何 GPU 主机上（包括编译了 SM90 扩展与 Triton 的目标 H20，也含 ROCm 主机），`device_probe.available=True` 且 capability major 为 9（或 ROCm 分支），`validate_preflight` **不会**产生 `"CUDA is unavailable"`：
     - 若 H20 扩展/Triton 齐备，preflight 直接通过，`harness.main` 会真实构建 CUDA/Triton runtime 并执行完整 plan（262 accuracy + 553 invariance + 344 tiling，含 M=4096 全词表与 LM dX naive 等重型项），随后在 `assert exit_code == 1` / `assert loaded["accuracy"] == []` / `assert any("CUDA is unavailable" ...)` 失败；
     - 即使缺扩展或 Triton，失败文本也不含 `"CUDA is unavailable"`，`line 1960` 断言仍失败；
     - 仅在无 GPU 主机上该测试才按预期通过。
   - 最小修复方向：在该测试内 monkeypatch `harness.collect_device_probe` 返回 `DeviceProbe("cuda", False, False, None, None, 0)`（并对 backend/extension/triton collector 或 `torch.cuda.is_available` 做同等隔离），使 preflight 失败路径与主机无关。

2. **`tests/ops/gemm/test_glm54_projection_gemm.py:842-866` `test_sm90_lm_head_rejects_missing_symbol_and_non_hopper` 的非 Hopper 负控制失效（未真正验证 `_is_hopper`）**
   - 设计依据：§4.2 `tests/ops/gemm/test_glm54_projection_gemm.py` 明确要求“fake extension 下 `SM90LMHeadOp` 非 Hopper 拒绝”；§4.3.5 负例表要求“非 Hopper 调 `SM90LMHeadOp` → 抛 RuntimeError”；审阅要求明确检查“测试恒真或负控制失效”。
   - 问题后果：`SM90LMHeadOp._can_use_sm90`（`rl_engine/backends/cuda/embedding/lm_head.py:142-170`，仅核对被调用接口）按 `hidden.is_cuda and weight.is_cuda and hidden.device == weight.device and _is_hopper(hidden.device) and ...` 短路求值。测试中 `hidden`/`weight` 为 CPU tensor（861-862 行默认 `device=cpu`），`hidden.is_cuda` 为 False，导致第 859 行 monkeypatch 的 `_is_hopper=lambda device: False` **从未被调用**；即使把 `_is_hopper` 判断从 `_can_use_sm90` 删除，该测试仍会因 CPU tensor 抛出同一 `RuntimeError("... fallback is forbidden")` 而通过。因此“非 Hopper 拒绝”这一设计验收负控制实际上没有被验证。
   - 最小修复方向：用带 `is_cuda=True`、相同 `device`、满足 `dim()/size()/dtype` 的 fake tensor-like 对象（或 spy/断言 `_is_hopper` 被调用且返回 False）驱动 `_can_use_sm90`，保证异常只能由 Hopper gate 触发；或仅在 CUDA 主机上使用真实 CUDA tensor + monkeypatch `_is_hopper`。

## 非阻断建议

1. **Triton GPU smoke 的 skip/门控不一致**（`tests/ops/gemm/test_glm54_projection_gemm.py:1186-1189`、`1300-1304`）：
   - `test_glm54_det_gemm_triton_smoke_matches_element_gold` 缺少 `@pytest.mark.skipif(not _triton_cuda_ready(), ...)`（LM head Triton smoke 在 1302 行有）；在“SM90 扩展已编译但 Triton 不可用”的主机上会报错而非跳过（`triton` 未在 `pyproject.toml` 依赖中；既有 `tests/ops/gemm/test_det_gemm.py` 统一使用 `skipif(not _HAS_TRITON)`）。
   - 两个纯 Triton smoke 用例被 `@cuda_smoke`（要求 SM90 扩展/LM head 符号）门控，在“有 CUDA/Triton 但无 SM90 扩展”的主机会被错误跳过。建议改用 `@pytest.mark.skipif(not _triton_cuda_ready(), ...)` 替代该门控。

2. **GPU smoke 的 provenance 与参考精度环境保护**（`tests/ops/gemm/test_glm54_projection_gemm.py:1115-1237, 1300-1370`）：
   - `test_glm54_det_gemm_cuda_smoke_matches_tree_gold` 直接断言 `det_gemm_backend_id() == SM90_BACKEND_ID` 但未显式设置 `RL_KERNEL_DET_GEMM_BACKEND=sm90`；在 `auto` 且 shell 残留 cublaslt 启动 env 时会失败。
   - GPU smoke 中的 `_chunked_gold`（`DetGemmTreeReferenceOp` / `ElementSplitTreeReferenceOp`）未包在 `glm.strict_fp32_context("cuda")` 中，若宿主环境开启 TF32 或降低 `float32_matmul_precision`，参考不再满足设计 §2.4“参考路径关闭 TF32 与 autocast”。建议在测试 fixture 中显式关闭 TF32/autocast 并固定 backend env（或按 backend skip）。

3. **T2 的 `legacy_equal` 记录了但未纳入通过条件**（`tools/validation/operators/check_glm54_projection_gemm.py:2951-3012`，`passed` 在 2978 行、`legacy_equal` 在 2995 行）：若 harness 手工组装的默认 config reduce 与 `_triton_tree_gemm(..., fused=False)` 不一致，T2 仍会通过，存在假信心。建议将 `legacy_equal` 纳入 `passed`/failure。

4. **LM head 路径断言是自证式，且 padded LM forward 未做路径断言**（`tools/validation/operators/check_glm54_projection_gemm.py:3709-3826`）：
   - `lm_head_op` 行的 `expected` 与运行时 `lm_head_path` 使用同一个 `glm.lm_head_op_path_id` 辅助函数（3786-3792 行），与 det_gemm 使用硬编码 `_design_expected_det_gemm_path` 不同，映射写错时 expected/actual 会一起偏移。
   - `padded_values = (False, True)` 只对 LM `dx` 生效（3721-3723 行），padded LM forward（accuracy/T4 中实际执行）未列入路径断言。建议按设计路径表硬编码 LM head 期望路径，并纳入 padded LM forward。

5. **CLI 的 LM head backward dX 直接驱动底层 kernel，而非 op.backward**（`tools/validation/operators/check_glm54_projection_gemm.py:182-189`、`269-280`、`2250-2273`）：数值上与设计 §2.4“同一底层 `_C.det_gemm_fwd` / `_triton_gemm(output_dtype=float32)` 后 cast”一致，GPU smoke 也通过 autograd 覆盖了 `SM90LMHeadOp.backward`/`TritonLMHeadOp.backward`，但 CLI 证据本身未走包装层；建议 CLI 也驱动 autograd 路径或在报告中显式记录等价性检查。

6. **证据 JSON 字段与设计 §4.6/§4.3.3 的几处缺口**（`tools/validation/operators/check_glm54_projection_gemm.py:1748-1815`、`2277-2279`、`2350/2519/2811`）：
   - `git_commit` 仅在报告顶层，`environment` 内没有（§4.6 要求 environment 与 PR body 均包含）；扩展 build/commit 标识仅有 `extension_module_path`，无实际 build 标识。
   - `float32_matmul_precision` 在进入 `strict_fp32_context`（强制 `highest`）之前采样，记录的可能不是实际生效值。
   - 仅 accuracy 行有 `wall_seconds`；invariance/tiling 行无 wall time；`memory_peaks` 只是各阶段累计峰值，未按 batch 重置峰值或清理缓存（§4.6“每个测试 batch 的 wall time 与可选 `torch.cuda.max_memory_allocated`……测量前清缓存”）。
   - `SM90LMHeadOp` grid 限制（`M*V <= INT_MAX`，M≤13865 / M≤13797）只出现在 `docs/operators/lm_head.md:165-166`，未在 JSON 或测试里记录（§4.3.3“记录……并在测试/CLI 文档中标注”）。

7. **cublaslt 预检符号集合与负例不一致；重复的负例名**（`tools/validation/operators/check_glm54_projection_gemm.py:1583-1594` vs `4266-4290`）：预检只要求 `det_gemm_fwd`、`lm_head_sm90_forward`，但 cublaslt 分支会构造 `DetGemmOp()`，而 `DetGemmOp`（`rl_engine/backends/cuda/gemm/det_gemm.py:304-318`，仅核对被调用接口）还要求 `det_gemm_fwd_rhs_transposed`、`det_gemm_db_transposed`；符号不全时预检通过但负例会失败。另 `det_gemm_dtype_rejected` 在 4122 与 4161 行重复记录同名负例。

8. **文档 M 子集描述与实现/设计不一致**（`docs/operators/lm_head.md:176-180`）：文档称 `TritonLMHeadOp` / Triton tree 的 accuracy 与 invariance 使用 `M ≤ 64`，但 `forward_fp32`/prepared 与 dX accuracy 按 `glm54_projection.py:192-193`（及设计 §4.3.1/§4.4）使用 `M ∈ {1,8,64,256}`；`M ≤ 64` 仅适用于 Triton tree BF16 与 row-invariance。建议修正文档措辞。

9. **若干负例/测试细节**：
   - `_execute_t6`（`check_glm54_projection_gemm.py:3648-3661`）未断言 `unaligned_data_ptr_mod16 != 0`（测试在 CPU 上断言了，但 CLI 若构造出 16B 对齐视图会静默退化为对齐路径）。
   - `prepared requires_grad` 负例只覆盖 `hidden.requires_grad`（`check_glm54_projection_gemm.py:4438-4446`），未覆盖 `weight_t.requires_grad`；代码本身同时检查两者，建议补齐（设计 §4.3.5 写的是 prepared“权重……带梯度”）。
   - `test_element_split_reference_differs_from_leaf_space_on_non_power_of_two_k`（`tests/ops/gemm/test_glm54_projection_gemm.py:206-224`）固定样本只对 K=576 断言输出不等，受不同 CPU/BLAS 下 BF16 舍入影响，建议对 576/6144 使用多组固定样本或仅作元数据断言。
   - 轻微：`run_qualification` 顶部设置的全局 `torch.backends.cuda.matmul.allow_tf32=False`/cudnn 未恢复（`check_glm54_projection_gemm.py:4591-4593`）；`ruff format --check`（0.17.6）会重排 `test_glm54_projection_harness.py:1811` 一处断言（是否阻断取决于 pre-commit 固定的 black 24.4.2）。
   - `glm54_projection.py:261` 将 row 04 只读设计核对结果命名为 `confirmed_shapes` 而整体状态为 `pending_confirmation`（R5/fixture 仍缺），建议改为 `observed_shapes` 以免被误读为已确认。

**审阅说明（非修改建议）**：只读运行 CPU 测试 `tests/ops/gemm/test_glm54_projection_gemm.py` 与 `tests/validation/operators/test_glm54_projection_harness.py`（`-p no:cacheprovider`、`PYTHONDONTWRITEBYTECODE=1`，工作区保持 clean）结果为 71 passed / 24 skipped；`ruff check` 通过。为核对被调用接口签名，仅最小片段阅读了：`rl_engine/reference/gemm/det_gemm.py`、`rl_engine/backends/cuda/gemm/det_gemm.py` 及 `csrc/cuda/gemm/det_gemm_kernel.cu`（dispatch/naive 树/SM90 选择条件）、`rl_engine/backends/shared/triton/gemm/{det_gemm,det_gemm_fused}.py`（plan/kernel 签名、fused 资格）、`rl_engine/backends/{cuda,shared/triton}/embedding/lm_head.py` 与 `rl_engine/reference/embedding/lm_head.py`、`csrc/cuda/embedding/embedding_lm_head_sm90.cu` 绑定、`rl_engine/validation/common/batch_invariance.py`、`rl_engine/contracts/numerical.py` 与 `rl_engine/contracts/profiles/precision/ws1.json`、`tests/conftest.py`；未阅读审阅记录、git 历史或 GitHub 内容。

## 结论

需要修改
