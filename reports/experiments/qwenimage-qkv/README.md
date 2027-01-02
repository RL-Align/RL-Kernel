# Qwen-Image packed QKV · H100 measurements

[WS1 task in RFC #386](https://github.com/RL-Align/RL-Kernel/issues/386). These are operator measurements with generated tensors on one H100 SXM 80 GB. All runs used SM90, PyTorch 2.8.0+cu128, CUDA 12.8.93, FP32 accumulation, TF32 disabled and the strict extension probe. No model checkpoint or distributed process group was needed.

## Which results apply?

The code was tested as local patches on `95a81a80357605564d01c155e4dec8e3d799cc90` and committed afterward. Both diffs were compared byte for byte with the tested patches. The final commit adds measurements only.

| Run | Version | Driver | Focused tests | Memcheck |
|---|---|---|---|---|
| control | Original strict WS1 implementation, 0d4cd6bd168a8c7ad387d6f1a1eef17b8ffea8d0 | 595.112.07 | 33 passed | 7 passed |
| repeat | Same implementation on a second H100 | 595.112.13 | 33 passed | — |
| paired-parameters | Exploratory shared row ordering for dW and db, excluded from the submitted code | 595.112.13 | 36 passed | 7 passed |
| native | SM90 gradient changes, 7a75589ee07d1ffa5161f801efb3515a30ac0c23 | 595.112.07 | 36 passed | 9 passed |

Each memcheck run had zero errors. The focused suites had zero skips. The native suite includes 23 GPU cases. A further 24 selected tests covered cancellation, frozen parameters, two streams and simulated TP2/4/8 at 129 rows. These counts overlap in coverage. [Test identities and sanitizer summaries](tests.json) list the cases. The earlier ordering experiment saved only 0.43–0.60% at image lengths and required consistent trainability flags across microbatches. The submitted implementation retains the original per-parameter handling.

## Native results

[Paired comparisons](paired.csv) use the same inputs and CUDA process for both versions. Original and optimized forward and backward calls used four warmups and 20 timed pairs per shape, reversing the call order every other pair. Each measurement includes a new canonical session, forward and torch.autograd.grad with all three gradients. The speedup is the ratio of latency medians. Peak allocated memory was unchanged at all eight points.

![Median H100 training step latency in milliseconds at three image lengths](latency.png)

Blue shows the strict control. Orange shows the SM90 specialization. The 128-row case is in the CSV. The two panels share a zero baseline.

[Native gradient timings](direct.csv) measure the input-gradient kernel plus fold on one **128-row chunk** regardless of M, and the full M-row weight gradient without bias, using an already promoted upstream gradient. Four warmups and 20 alternating event pairs, seed 388. Direct calls for output widths 1152, 2304, 4608, 6144 and 18432 also matched the original bytes at M=1025 for dW and M=128 for dX.

[Accuracy](accuracy.csv) covers all 80 output comparisons. Seed 387 generated CPU normal tensors scaled by 0.02 and rounded to the target dtype, including upstream gradients. The CPU oracle promoted those representable values to FP32. The native comparison used same-width integer views and checked 1,012,961,280 elements with zero mismatches. No CPU reference tolerance violation occurred. Relative errors use all nonzero references, so very small denominators can produce large ratios. [Profiler traces](trace.json) show the actual forward, partial, fold, weight and bias kernels at M=128.

## Raw measurements

- [Standalone samples](standalone.jsonl) include all four runs and the control run's TP1 comparison. For each row count and dtype there are separate inference and training measurements against packed F.linear. Five warmups and 20 synchronized CUDA event samples per measurement, seed 386. The training benchmark uses backward and resets leaf gradients. Compare times within each protocol. PyTorch reported a cuBLAS context initialization warning during warmup.
- [Additional samples](comparison.jsonl) contain paired whole-step comparisons, isolated phase measurements, direct native timings and the initial tile screen. Each line carries a run and measurement name. The isolated operations overlap and should not be summed. The tile screen used seven samples of isolated templates per configuration and rejected byte differences before timing. Only the full extension results support the performance claim.
- Both complete step comparisons used CUDA-generated normal data scaled by 0.02, seed 386, sorted logical keys, one stream per call and no padding. The native run used two separately compiled extensions. To avoid a duplicate PyTorch registration when loading both, the control build used a different registration namespace for the unrelated RoPE operator. The control det_linear.o SHA-256 remained `f70056a61a9ea4b3f8d4fc1e91ded427eeb05b07a72ebd6b3fabe6379f1ab156` across the relink. Neither the candidate nor its RoPE registration was edited for the comparison.

## Reproduce the focused validation and standalone benchmarks

Run from the repository root on a CUDA 12.8 development image with PyTorch 2.8 and Python 3.12. The two commits above can also be built in separate checkouts and run separately.

```bash
export MAX_JOBS=10 RL_KERNEL_REQUIRE_EXT=1 KERNEL_ALIGN_USE_FAST_MATH=0
export TORCH_CUDA_ARCH_LIST=9.0 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=8
python setup.py build_ext --inplace
python -m pytest -q -rs tests/models/qwenimage/test_qkv_bias_gemm.py
python -m pytest -q -rs tests/distributed/tp/test_qwenimage_tp_qkv_bias_gemm.py \
  -k 'cancellation_parameter_gradients or (simulated_tp_matches_original_native_all_gradients and 129) or two_stream_parameters or frozen_parameters_and_noncontiguous_upstream'
compute-sanitizer --tool memcheck --error-exitcode 95 python -m pytest -q \
  tests/models/qwenimage/test_qkv_bias_gemm.py \
  -k 'native_cancellation or native_padding or native_paired_streams or native_dispatch or (native_accuracy_and_replay and 129)'
for dtype in bfloat16 float32; do
  python -m benchmarks.models.qwenimage.benchmark_qkv_bias_gemm --dtype "$dtype" --rows 128 4096 6032 6889 --iters 20
done
```

## Regenerate the figure

Run the following Python in this directory with Matplotlib installed.

```python
import csv
from pathlib import Path

import matplotlib.pyplot as plt

rows = list(csv.DictReader(Path("paired.csv").read_text().splitlines()))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
for ax, dtype in zip(axes, ["bfloat16", "float32"]):
    data = [r for r in rows if r["dtype"] == dtype and int(r["M"]) > 128]
    for col, shift, color, name in [
        ("old_ms", -0.19, "#285796", "Strict control"),
        ("new_ms", 0.19, "#bf510e", "SM90 specialization"),
    ]:
        bars = ax.bar([i + shift for i in range(3)], [float(r[col]) for r in data],
                      0.36, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(range(3), [r["M"] for r in data])
    ax.set_title("BF16" if dtype == "bfloat16" else "FP32", fontweight="bold")
    ax.set_ylim(0, 285)
    ax.set_xlabel("Rows per stream")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Forward + backward (ms)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig("latency.png", dpi=150)
```
