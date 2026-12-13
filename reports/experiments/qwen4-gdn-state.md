# QW4-43 · GDN state across prefill and decode

Within each backend and state dtype, all output, convolution-history and
recurrent-state bytes matched across chunk sizes 1, 4 and 17. The same held
for packed versus isolated requests and a 9-token prefill followed by 8
single-token decode steps. Dropping either bank first changed output at
zero-based token 9 in both profiles.

| RTX 5080 (SM120) | First BF16 vs FP32 output drift (sample, token) | Changed BF16 output elements | Max absolute final state difference |
| --- | --- | ---: | ---: |
| PyTorch steps on CUDA | (0, 1) | 37,176 / 139,264 | 0.00692722 |
| QW4-14/17 Triton | (0, 1) | 37,176 / 139,264 | 0.00692728 |

The seed-43 fixture packs two independent 17-token requests into reversed
slots. It uses 16 Q/K heads, 32 value heads, D128, and a width-4 BF16 causal
convolution. Only the recurrent bank changes dtype. The current output reads
the updated state before the cache store rounds it. Comparisons are local to
one backend. A separate Triton check requires identical convolution history
and relative L2 error below 0.001 for output and recurrent state against the
PyTorch steps on this fixture. For FP32 state the errors were 5.43e-5 and
6.61e-6. For BF16 state they were 7.20e-5 and 3.23e-5. This local tolerance
does not establish cross-backend bitwise equality.

```sh
python -m pytest -q tests/validation/ablation/test_qwen4_gdn.py
python -m rl_engine.validation.ablation.qwen4_gdn --device cuda
python -m rl_engine.validation.ablation.qwen4_gdn --device cuda --triton
```

The default path reuses the existing token-step references and also runs with
`--device cpu`. The last command requires the operators from
[QW4-17](https://github.com/RL-Align/RL-Kernel/pull/1023) at `190fbb99`,
including QW4-14. It exercises packed prefill and in-place decode.
Measured on WSL2 with PyTorch 2.9.1+cu128 and Triton 3.5.1. The experiment
covers synthetic operator inputs, without a checkpoint or serving engine.
