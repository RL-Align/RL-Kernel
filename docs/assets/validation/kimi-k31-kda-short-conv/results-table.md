# results.json

Data table for the charts `kda-short-conv-consistency.png`, `kda-short-conv-perf.png`, `kda-short-conv-roofline.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| consistency.lengths | [37, 700, 1, 129, 256, 513] |
| perf.prefill.cuda.2048 | 0.139168 |
| perf.prefill.cuda.8192 | 0.320704 |
| perf.prefill.cuda.32768 | 1.14502 |
| perf.prefill.cuda.65536 | 2.23683 |
| perf.prefill.cuda.131072 | 4.40714 |
| perf.prefill.torch-golden.2048 | 1.37907 |
| perf.prefill.torch-golden.8192 | 5.37885 |
| perf.prefill.torch-golden.32768 | 20.6903 |
| perf.prefill.torch-golden.65536 | 41.1166 |
| perf.prefill.torch-cudnn.2048 | 0.878688 |
| perf.prefill.torch-cudnn.8192 | 3.46461 |
| perf.prefill.torch-cudnn.32768 | 13.8517 |
| perf.prefill.torch-cudnn.65536 | 27.7214 |
| perf.prefill.torch-cudnn.131072 | 55.5027 |
| perf.fwd_bwd.cuda.2048 | 0.446656 |
| perf.fwd_bwd.cuda.8192 | 1.43472 |
| perf.fwd_bwd.cuda.32768 | 5.07574 |
| perf.fwd_bwd.cuda.65536 | 9.89613 |
| perf.fwd_bwd.cuda.131072 | 19.6868 |
| perf.fwd_bwd.torch-golden.2048 | 78.8868 |
| perf.fwd_bwd.torch-golden.8192 | 74.2609 |
| perf.fwd_bwd.torch-golden.32768 | 111.293 |
| perf.fwd_bwd.torch-golden.65536 | 205.441 |
| perf.fwd_bwd.torch-cudnn.2048 | 2.2799 |
| perf.fwd_bwd.torch-cudnn.8192 | 8.73469 |
| perf.fwd_bwd.torch-cudnn.32768 | 34.6703 |
| perf.fwd_bwd.torch-cudnn.65536 | 69.2993 |
| perf.fwd_bwd.torch-cudnn.131072 | 138.678 |
| perf.decode.cuda.1 | 0.016448 |
| perf.decode.cuda.4 | 0.016256 |
| perf.decode.cuda.16 | 0.0176 |
| perf.decode.cuda.64 | 0.019392 |
| perf.decode.cuda.256 | 0.053152 |
| perf.decode.cuda.1024 | 0.19152 |
| perf.decode.torch-golden.1 | 0.183392 |
| perf.decode.torch-golden.4 | 0.183616 |
| perf.decode.torch-golden.16 | 0.181376 |
| perf.decode.torch-golden.64 | 0.185536 |
| perf.decode.torch-golden.256 | 0.398432 |
| perf.decode.torch-golden.1024 | 1.50614 |
| perf.decode.torch-cudnn.1 | 0.039456 |
| perf.decode.torch-cudnn.4 | 0.039072 |
| perf.decode.torch-cudnn.16 | 0.039712 |
| perf.decode.torch-cudnn.64 | 0.069664 |
| perf.decode.torch-cudnn.256 | 0.245856 |
| perf.decode.torch-cudnn.1024 | 0.990624 |
| perf.prefill_fused.cuda.4096 | 0.474464 |
| perf.prefill_fused.cuda.16384 | 1.69555 |
| perf.prefill_fused.cuda.32768 | 3.31536 |
| perf.prefill_fused.torch-cudnn.4096 | 5.1696 |
| perf.prefill_fused.torch-cudnn.16384 | 20.5804 |
| perf.prefill_fused.torch-cudnn.32768 | 41.3191 |
| weights | real Kimi-K3.1 layer-0 q/k/v conv weights |
| device | NVIDIA H20 |
| measured_copy_bw_Bps | 3.35048e+12 |

## consistency.rows (24 rows)

| check | group | mismatched | elements |
|---|---|---|---|
| q: prefill y vs golden | golden | 0 | 20103168 |
| q: final state vs golden | golden | 0 | 221184 |
| q: dX vs golden | golden | 0 | 20103168 |
| q: dW vs golden | golden | 0 | 49152 |
| q: decode y + state vs golden | golden | 0 | 344064 |
| chunked prefill, chunk=1 vs one-shot | parity | 0 | 20140032 |
| chunked prefill, chunk=7 vs one-shot | parity | 0 | 20140032 |
| chunked prefill, chunk=64 vs one-shot | parity | 0 | 20140032 |
| chunked prefill, chunk=100 vs one-shot | parity | 0 | 20140032 |
| prefill half + token-by-token decode vs one-shot | parity | 0 | 10088448 |
| batch invariance: sequence alone vs packed (y, dX) | invariance | 0 | 40206336 |
| run-to-run x5 (y, dX, dW) | invariance | 0 | 201277440 |
| k: prefill y vs golden | golden | 0 | 20103168 |
| k: final state vs golden | golden | 0 | 221184 |
| k: dX vs golden | golden | 0 | 20103168 |
| k: dW vs golden | golden | 0 | 49152 |
| k: decode y + state vs golden | golden | 0 | 344064 |
| v: prefill y vs golden | golden | 0 | 20103168 |
| v: final state vs golden | golden | 0 | 221184 |
| v: dX vs golden | golden | 0 | 20103168 |
| v: dW vs golden | golden | 0 | 49152 |
| v: decode y + state vs golden | golden | 0 | 344064 |
| fused q\|k\|v launch vs 3 separate launches | invariance | 0 | 60973056 |
| CONTRAST torch F.conv1d+silu vs golden | contrast | 3084022 | 12582912 |
