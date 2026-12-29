### Kimi-K3.1 selected-token logp (NVIDIA H200)

Checkpoint `moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16` shape [163840, 7168]; values: randn * 0.02 (BF16), hidden randn (BF16); 512 tokens, decode = 32 tokens one at a time. Cells: `token mismatch / max |diff|`.

| arm | max err vs FP64 (TP1 or TP2) | decode vs prefill | TP2 / TP4 / TP8 vs own base |
|---|---|---|---|
| sglang | 6.5e-05 | 0.0% / 0.0e+00 | 0.0% / 0.0e+00 ; 0.0% / 0.0e+00 ; 0.0% / 0.0e+00 |
| megatron | 1.4e-02 | 3.1% / 9.5e-07 | 1.8% / 9.5e-07 ; 1.6% / 9.5e-07 ; 2.5% / 9.5e-07 |
| strict-tp | 2.9e-02 | 0.0% / 0.0e+00 | 30.1% / 1.9e-06 ; 25.8% / 1.9e-06 |
| k31 | 6.5e-05 | 0.0% / 0.0e+00 | 0.0% / 0.0e+00 ; 0.0% / 0.0e+00 ; 0.0% / 0.0e+00 |

| train vs rollout | mismatch / max |diff| |
|---|---|
| native train TP1 vs rollout TP1 (megatron vs sglang) | 100.0% / 1.4e-02 |
| native train TP4 vs rollout TP8 | 100.0% / 1.4e-02 |
| strict-tp train TP4 vs rollout TP8 | 17.6% / 1.9e-06 |
| strict-tp TP2 vs fused strict TP1 | 100.0% / 2.9e-02 |
| k31 train TP4 vs rollout TP8 | 0.0% / 0.0e+00 |
| k31 train TP1 vs rollout TP8 | 0.0% / 0.0e+00 |

Input gradient (dL/dhidden):

| arm | decode vs prefill (rows) | rel. max err vs FP64 |
|---|---|---|
| k31 | 0% | 2.9e-03 |
| megatron | 100% | 2.9e-03 |
