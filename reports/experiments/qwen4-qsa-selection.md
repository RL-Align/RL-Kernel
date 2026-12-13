# QW4-42 · QSA selection and replay

On one RTX 5080 (SM120, WSL2, PyTorch 2.9.1+cu128, Triton 3.5.1), replaying
the recorded block IDs in reversed query order recovered every FP32 attention
output bit after restoring row order. Recomputing with E4M3 indexer keys changed
the selected set at position 2054.

| Change from BF16 indexer keys, larger ID first, 512 blocks | First order change | First set change | Removed / added block | Max absolute output difference |
| --- | ---: | ---: | --- | ---: |
| E4M3 keys, unit scale | 2046 | 2054 | 511 / 512 | 0.018366 |
| Smaller ID first on ties | 2046 | 2052 | 512 / 511 | 0.018541 |
| Budget 511 | 2052 | 2052 | 512 / none | 0.015616 |

The four query positions are 2046, 2052, 2054 and 2178. The probe plants a
zero tie and a BF16 gap of 1/128 at the cutoff. It scores compressed keys with
four 128-wide query heads, summing positive dot products. Attention uses the
same BF16 Q/K/V in every run, widened to FP32 for grouped SDPA (16/2 heads,
D256). The maximum spans all four rows. This isolates selection before output
gating, with no model weights or engine replay transport.

```sh
python -m pytest -q tests/validation/ablation/test_qwen4_qsa.py
python -m rl_engine.validation.ablation.qwen4_qsa --device cuda
```

CUDA requires the RL-Kernel extension with stable top-k. Use `--device cpu`
for the PyTorch golden. The CUDA selector matched the golden exactly.
With [QW4-23](https://github.com/RL-Align/RL-Kernel/pull/948) at `ec36e51c`,
an additional local comparison matched its request-local IDs for all three
larger-ID runs and token expansion for all runs, including partial blocks.
