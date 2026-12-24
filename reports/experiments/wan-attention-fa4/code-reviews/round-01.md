# 代码零上下文审阅 · Round 1

| 项目 | 内容 |
| --- | --- |
| 审阅对象 | commit `64d3e810`（base `dcfea9a2` / `origin/test-wan`）实现、测试、benchmark 与文档 |
| 审阅方式 | 独立零上下文 worker；仅提供任务要求、已定稿方案设计文档与本轮代码 diff/文件 |
| 审阅模型 / effort | `deepseek-flash` / `max`（Orca worker `claude` + `--model deepseek,deepseek-flash --effort max`） |
| 审阅任务 | task `task_92ad36059156` / dispatch `ctx_c15792be3568` |
| 审阅输出格式 | `## 阻断问题` / `## 非阻断建议` / `## 结论` |
| 结论 | **通过**（无阻断问题；8 项非阻断建议） |

## 原始输出

## 阻断问题

无

## 非阻断建议

1. **资格脚本在输入生成/对拍阶段失败时不会写出 JSON 证据**
   - 位置：`benchmarks/operators/attention/benchmark_wan_attention_fa4.py:502`（`make_wan_inputs` 位于 `_qualify_shape` 的 `try` 之外）、`:701-707`（`chunked_reference_parity` 无异常保护）、`:710-721`（逐形状循环无 catch）、`:754`（`_benchmark` 模式同样）。
   - 失败场景：在 H20 上若 `make_wan_inputs` 标定不收敛/OOM，或 `chunked_reference_parity` 抛出异常，脚本会以未捕获的 traceback 退出（退出码虽为 1），但不会写出 `--output` JSON，也没有 `status`/`errors` 字段记录失败原因，与设计 §4.5.2/§4.5.4 “任一项失败即退出非零，并在 JSON 中记录/保留错误”的口径不完全一致。
   - 非阻断：退出码仍非零；正常通过与 accuracy/repeat/batch/timing 内部异常均会被 `_qualify_shape` 的 try 捕获写入 JSON；实际标定与 parity 形状的显存/收敛风险很低。

2. **32,760 `lse` 逐 bit 重复未纳入 `repeat_equal`，且只比较新建实例**
   - 位置：`benchmarks/operators/attention/benchmark_wan_attention_fa4.py:359-362`、`:385-391`。
   - 失败场景：若 FA4 的 FP32 LSE 在重复调用间出现位模式抖动而 `out/dQ/dK/dV` 仍逐 bit 稳定，`--qualify` 会写出 `repeat_equal: true` 且 `qualification_passed: true`；而 pytest 的 `test_wan_exact_repeats_gpu` 对 `lse` 做了 `assert_bits_equal`，两者口径不一致。同时 32,760 路径只比较了 `wrapper` 与 `fresh_wrapper` 的 lse，未比较同一实例重复。
   - 非阻断：issue A5 只要求 `out` 与三个梯度；设计 §4.4.4 将 lse 逐 bit 视为附加证据；`lse_repeat_equal` 仍写入 JSON 供人工审阅。

3. **split-KV provenance 仍有少量字段未严格校验**
   - 位置：`rl_engine/backends/cuda/model_specific/wan/fa4_attention.py:286-351`（尤其 `:339-341`）；`tests/ops/attention/test_wan_attention_fa4.py:617-629` 的 `_SPLIT_KV_PROVENANCE_FIELDS` 也未覆盖。
   - 失败场景：损坏或伪造的 provenance 中 `requested_split_kv_size=128`、`split_kv_plan_source="runtime_required"` 或 `split_kv_backend="reference"` 仍可通过 wrapper 校验；真实 `SplitKVSpec.disabled().resolve()` 只会产出 `None`、`"contract_exact"` 与 `backend_id`（`flash_attention_4.cute`）。
   - 非阻断：双方 policy、actual size、count、boundaries、fallback、merge/accum/downcast 已严格校验，真实 core 无法产出上述不一致；建议补 `requested_split_kv_size is None`、`split_kv_plan_source == "contract_exact"`、`split_kv_backend == DEFAULT_BACKEND_ID` 及对应负例。

4. **构造后 `_core` 替换未复查 `isinstance`，注入子类的边界仍可被绕过**
   - 位置：`rl_engine/backends/cuda/model_specific/wan/fa4_attention.py:75-81`（仅构造时检查 `isinstance`）与 `:91-174`（forward/readback 校验只读属性）。
   - 失败场景：构造后把私有 `wrapper._core` 替换为带同名属性且实现 `forward_bshd_with_lse` 的 duck-typed 对象，或在测试注入的 `StrictFlashAttention4Core` 子类中直接伪造全部静态属性与返回值字段，`_validate_core_controls`/`_validate_result_provenance` 无法区分。设计 §4.1 “注入对象不能通过伪造 provenance 绕过检查”的措辞强于字段校验实际能力。
   - 非阻断：`core` 被限定为 test-only hook，生产默认路径为 `core=None`/模块级入口；同进程私有属性改写与恶意子类不属正常调用面。建议在 `_validate_core_controls` 增加 `isinstance(self._core, StrictFlashAttention4Core)`，并参考 Round 3 建议 6 修正文档措辞。

5. **RMS 标定使数值用例的 softmax 接近均匀分布，对 softmax 形状/温度灵敏度低**
   - 位置：`rl_engine/validation/operators/wan_attention_fa4.py:370-442`、`:445-516`；`tests/ops/attention/test_wan_attention_fa4.py:1034-1054`。
   - 失败场景：标定把 q/k 压得很小（CPU 复算：self 512×512 logits 标准差约 2e-3、self 2048×2048 约 5e-4、self 32760 约 3e-5，cross 32760×512 约 1.6e-2），softmax 近似退化为均匀平均。若 FA4 存在只影响 peaked softmax/温度的缺陷（非 layout、mask、梯度公式错误），BF16 容差检查可能仍通过。`softmax_scale` 本身由 fake-op kwargs 断言固定，但 softmax 非线性本身缺乏高灵敏度数值用例。
   - 非阻断：这是设计 §4.4.1 指定“RMS≈1 标定”口径的直接结果，且 layout/因果/mask/梯度错误仍可被检出；建议额外补一个不压低 q/k 的小形状 peaked-logit 数值用例作为补充。

6. **`Sq=Skv=1` 退化形状只约束 reference 的 `dQ/dK≈0`，未断言 candidate 为零**
   - 位置：`rl_engine/validation/operators/wan_attention_fa4.py:298-328`；`tests/ops/attention/test_wan_attention_fa4.py:997-1021`、`:1034-1054`。
   - 失败场景：候选 FA4 对该退化形状返回如 0.04 的非零 `dQ/dK`，仍在 BF16 `atol=5e-2` 内，`test_wan_accuracy_gpu` 仍通过；设计 §4.4.1 补充写明“测试对该退化形状断言 dQ=dK=0”。
   - 非阻断：reference RMS 检查已把 reference 的 `dq/dk` 严格限制到 ≤1e-12（恒为 0），`out/dV` 仍受 RMS 区间约束；补 `assert_bits_equal` 或精确 0 断言即可（CPU 单测已覆盖 reference 侧）。

7. **资格 JSON 的环境/内存证据有少量缺口，失败路径可能写出 `NaN` 非严格 JSON**
   - 位置：`benchmarks/operators/attention/benchmark_wan_attention_fa4.py:141-180`（未记录 `nvcc --version`、cuDNN/Triton/vLLM 包版本，设计 §4.5.1 表列有“其他相关库”）；`:214-266`、`:323-342`（记录了 baseline 与 peak，但无显式 peak−baseline 增量，`mem_get_info` 仅进程启动时记录一次）；`rl_engine/validation/operators/wan_attention_fa4.py:542-543`（失败时 `max_abs/max_rel` 为 `nan`，`json.dumps` 默认输出非标准 `NaN`）。
   - 失败场景：审阅者无法从 JSON 核对 peak 相对 baseline 的增量与各计时块 headroom；某形状失败时生成的 JSON 可能被严格 JSON 解析器拒绝。
   - 非阻断：A7 必需字段（device/driver/torch/cuda/FA4 版本，fwd/fwd_bwd 时间及 allocated/reserved 峰值、baseline）已齐全；正常通过路径数值有限。

8. **pytest 精度/重复用例不记录实测 RMS 与缩放常数；`last_provenance` 失败后可能保留旧值**
   - 位置：`tests/ops/attention/test_wan_attention_fa4.py:1051-1052`、`:1147-1158`（仅 assert `rms_report["passed"]`，未输出 RMS/缩放）；`rl_engine/backends/cuda/model_specific/wan/fa4_attention.py:85-89`、`:443`（`_last_provenance` 仅成功时更新）。
   - 失败场景：pytest 运行日志中无实际 reference RMS 证据（设计 §4.4.1 要求测量并记录）；若某次前向通过后下一次因损坏 provenance 抛错，捕获异常后读取 `last_provenance` 会看到上一次成功的 provenance。
   - 非阻断：benchmark JSON 已记录 `input.scales`、`calibration_estimated_rms` 与每个形状的 `reference_rms`；`last_provenance` 无必须清空的设计契约，异常路径本身已 fail-closed。

## 结论

通过
