# 两次 BF16 舍入的 SwiGLU

[Qwen-Image 2.1 Row 10](https://github.com/RL-Align/RL-Kernel/issues/1475)、
[Cosmos3 Row 26](https://github.com/RL-Align/RL-Kernel/issues/1476) 和
[Qwen3-TTS Row 09](https://github.com/RL-Align/RL-Kernel/issues/1478) 共用这一激活定义。
本次只覆盖 Qwen-Image 2.1 的 FFN。

```python
from rl_engine.backends.cuda.activation.swiglu_two_round import swiglu_two_round
from rl_engine.models.qwen_image21.swiglu_ffn import swiglu_ffn

h = swiglu_two_round(gate, up, width=12288)
y = swiglu_ffn(x, gate_weight, proj_weight, out_weight, backend="triton")
```

激活接受同一 NVIDIA GPU 上形状相同的非空 BF16 张量 `[..., width]`。
默认从末维读取宽度。传入 `width` 时会校验末维。非连续输入会复制为连续张量。
一个 Triton kernel 计算 `a = BF16(SiLU(gate))` 和 `h = BF16(a * up)`。
反向重新计算 `a`，用它计算 `dup`。传给 SiLU 反向的梯度为 `BF16(dh * up)`。
现有 [SwiGLU](activation.md) 只在乘积后舍入，保持原行为。

前向每个程序处理 2,048 个元素，反向处理 512 个元素。两者均保留尾块掩码。
输入按 16 字节对齐且以 eager 执行时，按设备、kernel、元素数和分块复用编译后的
launcher。缓存不持有输入张量或 CUDA stream。非对齐视图和编译路径使用 Triton
常规分发。无需梯度时直接调用前向。

## FFN 和严格模式

FFN 输入和输出均为 BF16 `[..., 4096]`，至少二维。三个无偏置的
[token_linear](token-linear.md) 使用同一后端。两条分支的输入梯度各自舍入，再相加。
可选 `backend="quack"` 只改变线性层。缺少所选实现时直接报错。

[Row 03](https://github.com/RL-Align/RL-Kernel/pull/1650) 的前向记录省略 batch 和 token 数。
每次 FFN 有四次调用，工作类型均为 `bfloat16`。

| 顺序 | Operator | Shape | 权重形状 |
| --- | --- | --- | --- |
| 1、2 · gate、proj | `token_linear` | `(4096, 12288)` | 各 `[12288, 4096]` |
| 3 · 激活 | `swiglu` | `(12288,)` | 无 |
| 4 · out | `token_linear` | `(12288, 4096)` | `[4096, 12288]` |

激活的前向 kernel 路径为 `rl_engine.backends.cuda.activation.swiglu_two_round_kernels._forward`。
线性层沿用 Row 09 的 `TRITON_GEMM` 或 `QUACK_GEMM`。独立测试用 `swiglu_two_round`
区分两种舍入规则。运行时由绑定层采集实际调用。

## 验证

| WS1 BF16 | 前向 atol / rtol | 反向 atol / rtol |
| --- | --- | --- |
| 激活 · elementwise | 0.02 / 0.016 | 0.02 / 0.016 |
| FFN · reduction | 0.05 / 0.02 | 0.1 / 0.02 |

单舍入也可能通过 WS1。[RFC §3](https://github.com/RL-Align/RL-Kernel/issues/1475)
还要求激活输出与同舍入点的 FP64 参考比较，至少 10,000 个元素，差异比例最多 1%。
测试同时检查 out 投影的输入，并将这项检查扩展到激活的两个梯度。单舍入负对照必须超限。
FFN 检查输出、输入梯度和三个权重梯度。参考计算保留内部 BF16 舍入点，最终比较前保留 FP64。

```bash
python -m pytest -q tests/ops/activation/test_swiglu_two_round.py tests/models/qwen_image21/test_swiglu_ffn.py
python tools/validation/operators/check_operator.py --op swiglu_two_round --candidate cuda --device cuda --dtype bf16 --batch 1 --seq 1024 --check-grad
python -m benchmarks.operators.activation.benchmark_qwen_image21_swiglu_ffn
```

CPU 上的 pytest 验证参考计算、FFN 连接和输入检查。CUDA 测试还检查重复运行的逐位复现，
以及单行和跨行取样时输出和输入梯度的逐位一致性。另一次测试在非默认 stream 上
用同一形状的新输入复用 launcher，比较对齐和非对齐视图的输出及两个梯度。

benchmark 对比 eager PyTorch，在 1024 和 4096 行分别测激活和完整 FFN 的前向及前向加反向。
每轮预热 5 次，取 20 次 CUDA Event 计时的中位数，再取 3 轮中位数。
`speedup_vs_native` 为原生耗时除以当前耗时。`peak_MiB` 是 PyTorch 分配峰值，
`extra_peak_MiB` 扣除调用结束后仍驻留的输入、权重和上游梯度等。SM90 或 SM100 可加 `--quack`。
