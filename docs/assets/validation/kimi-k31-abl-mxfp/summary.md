### Kimi-K3.1 MXFP4/MXFP8 ablation (RFC #924 item 49), NVIDIA H20

Strict contract: MXFP8 (E4M3, block 32, OCP floor E8M0) activations x dequantized MXFP4 (E2M1, block 32) weights in a batch-invariant FP32 GEMM, FP32 epilogue with FP32 LoRA delta and ONE BF16 rounding (`k31_mx_epilogue`). Rows A1-A6 change one choice; they are different contracts, so drift is reported and never claimed equal. Weights are synthetic heavy-tailed; MXFP4 weight dequant (item 10) and the grouped expert GEMM (item 22) are stand-ins. first divergent = (token, element) of the first differing BF16 output; ULP is the BF16 ordered-integer distance (sign flips near zero make it large, hence the median); logp = max change of the selected-token log-prob on a tiny LM-head stand-in; requant = share of the output's MXFP8 bytes the next layer would see differently.

**expert_mlp**: 96 tokens over 4 expert(s) [32, 14, 26, 24], layers gate_up 6144x7168, down 7168x3072, LoRA r=16 scale 2.0; BF16 dequant of the weights exact: True; activation saturation under the floor rule: 0.81% of elements, 19.1% of blocks.

| row | factor | bitwise | % elems differ | first divergent (token, elem) | max_abs | max ULP | median ULP | logp max abs | requant code diff | required |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Strict contract on both sides | yes | 0 | - | 0 | 0 | 0 | 0 | 0% | ok |
| A1 | Weight path | no | 0.0657 | (0, 1623) | 8 | 202 | 1 | 0.00143 | 0.00407% | ok |
| A2 | Activation precision | no | 96.8 | (0, 0) | 2.82e+03 | 33980 | 10 | 3.62 | 62.2% | ok |
| A3 | Epilogue precision | no | 79.2 | (0, 0) | 368 | 33653 | 2 | 0.354 | 22.5% | ok |
| A4a | E8M0 rule: floor vs ceil | no | 94.9 | (0, 0) | 1.66e+03 | 34013 | 8 | 1.5 | 52.6% | ok |
| A4b | E8M0 rule: floor vs round-to-nearest | no | 94.9 | (0, 0) | 1.66e+03 | 34013 | 8 | 1.5 | 52.6% | ok |
| A4c | E8M0 rule on the MXFP4 weights | no | 99.1 | (0, 0) | 1.11e+04 | 35396 | 35 | 5.79 | 87.1% | ok |
| A5 | LoRA placement | no | 64.4 | (0, 0) | 256 | 33151 | 2 | 0.0741 | 14.3% | ok |
| A6 | Activation-quant backward | no | 100 | (0, 0) | 272 | 2228541957 | 466751 | - | - | ok |
| C0 | Batch / row-position invariance | yes | 0 | - | 0 | 0 | 0 | - | - | ok |
| C1 | Row reorder | yes | 0 | - | 0 | 0 | 0 | - | - | ok |
| C2 | Run-to-run | yes | 0 | - | 0 | 0 | 0 | - | - | ok |

A0 also covers the gradients (dX): 688128 elements, 0 differ; and the MXFP8 bytes of the output: 0 code / 0 scale bytes differ.

**dense_proj**: 96 tokens over 1 expert(s) [96], layers dense 2048x7168, LoRA r=16 scale 2.0; BF16 dequant of the weights exact: True; activation saturation under the floor rule: 0.75% of elements, 18.0% of blocks.

| row | factor | bitwise | % elems differ | first divergent (token, elem) | max_abs | max ULP | median ULP | logp max abs | requant code diff | required |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Strict contract on both sides | yes | 0 | - | 0 | 0 | 0 | 0 | 0% | ok |
| A1 | Weight path | no | 0.0163 | (0, 723) | 0.125 | 3 | 1 | 0.000633 | 0% | ok |
| A2 | Activation precision | no | 93.5 | (0, 0) | 32 | 32637 | 5 | 1.27 | 43.7% | ok |
| A3 | Epilogue precision | no | 28.9 | (0, 2) | 8 | 30917 | 1 | 0.157 | 3.01% | ok |
| A4a | E8M0 rule: floor vs ceil | no | 79.2 | (0, 0) | 16 | 32305 | 2 | 0.264 | 23.7% | ok |
| A4b | E8M0 rule: floor vs round-to-nearest | no | 79.2 | (0, 0) | 16 | 32305 | 2 | 0.264 | 23.7% | ok |
| A4c | E8M0 rule on the MXFP4 weights | no | 97.1 | (0, 0) | 93.5 | 33799 | 14 | 1.23 | 68.5% | ok |
| A5 | LoRA placement | no | 18.5 | (0, 11) | 0.25 | 30678 | 1 | 0.015 | 2.17% | ok |
| A6 | Activation-quant backward | yes | 0 | - | 0 | 0 | 0 | - | - | ok |
| C0 | Batch / row-position invariance | yes | 0 | - | 0 | 0 | 0 | - | - | ok |
| C1 | Row reorder | yes | 0 | - | 0 | 0 | 0 | - | - | ok |
| C2 | Run-to-run | yes | 0 | - | 0 | 0 | 0 | - | - | ok |

A0 also covers the gradients (dX): 688128 elements, 0 differ; and the MXFP8 bytes of the output: 0 code / 0 scale bytes differ.

**k31_mx_epilogue (ms, median)**

| case | fused CUDA k31_mx_epilogue | fused CUDA, no re-quant | CUDA chain (lora_epilogue_add + mxfp8_act_quant) | torch golden (unfused) | byte-equal torch golden | byte-equal CUDA chain |
|---|---|---|---|---|---|---|
| M=64 N=7168 | 0.0090 | 0.0086 | 0.0105 | 0.4674 | True | True |
| M=512 N=7168 | 0.0210 | 0.0191 | 0.0243 | 0.5770 | True | True |
| M=4096 N=4096 | 0.0670 | 0.0571 | 0.0787 | 1.2992 | True | True |
| M=4096 N=7168 | 0.1097 | 0.0906 | 0.1270 | 1.9973 | True | True |
| M=16384 N=7168 | 0.4169 | 0.3273 | 0.4680 | 6.8948 | True | True |

**Roofline** (compulsory HBM traffic = FP32 acc + FP32 delta in, BF16 + MXFP8 codes + scales out; ~12 FLOP per element; every implementation is charged the same compulsory bytes)

| kernel | FLOP/byte | GFLOP/s | GB/s | bound | % of roof | % of measured copy roof |
|---|---|---|---|---|---|---|
| fused k31_mx_epilogue 4096x4096 | 1.09 | 3006.0 | 2763.3 | memory | 69.1% | 82.5% |
| CUDA chain (2 kernels) 4096x4096 | 1.09 | 2559.6 | 2353.0 | memory | 58.8% | 70.2% |
| torch golden 4096x4096 | 1.09 | 155.0 | 142.4 | memory | 3.6% | 4.3% |
| fused k31_mx_epilogue 4096x7168 | 1.09 | 3210.9 | 2951.7 | memory | 73.8% | 88.1% |
| CUDA chain (2 kernels) 4096x7168 | 1.09 | 2773.3 | 2549.4 | memory | 63.7% | 76.1% |
| torch golden 4096x7168 | 1.09 | 176.4 | 162.2 | memory | 4.1% | 4.8% |
| fused k31_mx_epilogue 16384x7168 | 1.09 | 3380.0 | 3107.2 | memory | 77.7% | 92.7% |
| CUDA chain (2 kernels) 16384x7168 | 1.09 | 3011.1 | 2768.0 | memory | 69.2% | 82.6% |
| torch golden 16384x7168 | 1.09 | 204.4 | 187.9 | memory | 4.7% | 5.6% |
