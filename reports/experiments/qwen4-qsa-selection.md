# QW4-42 · QSA selection drift demonstrator and row-permutation invariance

On one RTX 5080 (SM120, WSL2, PyTorch 2.9.1+cu128, Triton 3.5.1), replaying
the recorded block IDs in reversed query order recovered every FP32 attention
output bit after restoring row order (demonstrating **row-permutation
invariance** within the same attention implementation rather than two-engine
train↔rollout replay). Recomputing with unit-scale E4M3 indexer keys changed
the selected set at position 2054.

| Change from BF16 indexer keys, larger ID first, 512 blocks | First order change | First set change | Removed / added block | Max absolute output difference |
| --- | ---: | ---: | --- | ---: |
| Unit-scale E4M3 cast (not scaled vLLM FP8 cache) | 2046 | 2054 | 511 / 512 | 0.018366 |
| Smaller ID first on ties | 2046 | 2052 | 512 / 511 | 0.018541 |
| Budget 511 | 2052 | 2052 | 512 / none | 0.015616 |

**Scope & simplifications:** the four query positions (2046, 2052, 2054, 2178)
form a **constructed demonstrator** that deliberately plants a zero tie and a
BF16 gap of `2^-7` (`1/128`) at the cutoff, so the drift positions illustrate
sensitivity rather than measuring real-data drift frequency. `index_scores`
scores compressed keys with four 128-wide query heads summing positive dot
products (omitting the real Qwen4 indexer's per-head weights and softmax
scale). The JSON key `recomputed.e4m3_unit_scale_indexer_k` identifies the
unit-scale E4M3 cast. This probe omits vLLM's FP8 indexer cache scaling.
Attention uses the same BF16 Q/K/V in every run, widened to FP32
for grouped SDPA (16/2 heads, D256). The maximum spans all four rows, isolating
selection before output gating with no model weights or engine replay transport.

```sh
python -m pytest -q tests/validation/ablation/test_qwen4_qsa.py
python -m rl_engine.validation.ablation.qwen4_qsa --device cuda
```

CUDA requires the RL-Kernel extension with stable top-k. Use `--device cpu`
for the PyTorch golden. The CUDA selector matched the golden exactly for the
larger-ID runs. The smaller-ID probe uses PyTorch stable `argsort` on both devices.
With [QW4-23](https://github.com/RL-Align/RL-Kernel/pull/948) at `ec36e51c`,
an additional local comparison matched its request-local IDs for all three
larger-ID runs and token expansion for all runs, including partial blocks.
