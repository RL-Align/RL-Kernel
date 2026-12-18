# perf.json

Data table for the charts `kda-accuracy.png`, `kda-consistency.png`, `kda-perf.png`, `kda-roofline.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| prefill.strict-cuda.2048 | 0.58512 |
| prefill.strict-cuda.8192 | 2.19139 |
| prefill.strict-cuda.32768 | 8.57222 |
| prefill.strict-triton.2048 | 1.48504 |
| prefill.strict-triton.8192 | 5.66006 |
| prefill.strict-triton.32768 | 22.349 |
| prefill.fla-chunk.2048 | 1.05149 |
| prefill.fla-chunk.8192 | 1.20976 |
| prefill.fla-chunk.32768 | 2.1904 |
| prefill.fla-fused-recurrent.2048 | 0.591808 |
| prefill.fla-fused-recurrent.8192 | 2.08584 |
| prefill.fla-fused-recurrent.32768 | 8.07843 |
| fwd_bwd.strict-cuda.2048 | 3.52877 |
| fwd_bwd.strict-cuda.8192 | 13.3341 |
| fwd_bwd.strict-cuda.32768 | 51.8595 |
| fwd_bwd.strict-triton.2048 | 6.05898 |
| fwd_bwd.strict-triton.8192 | 23.4326 |
| fwd_bwd.strict-triton.32768 | 92.9254 |
| fwd_bwd.fla-chunk.2048 | 2.53261 |
| fwd_bwd.fla-chunk.8192 | 2.80936 |
| fwd_bwd.fla-chunk.32768 | 6.92051 |
| fwd_bwd_peak_mem_mb.strict-cuda.2048 | 318.235 |
| fwd_bwd_peak_mem_mb.strict-cuda.8192 | 889.695 |
| fwd_bwd_peak_mem_mb.strict-cuda.32768 | 3558.76 |
| fwd_bwd_peak_mem_mb.strict-triton.2048 | 394.423 |
| fwd_bwd_peak_mem_mb.strict-triton.8192 | 988.689 |
| fwd_bwd_peak_mem_mb.strict-triton.32768 | 3558.76 |
| fwd_bwd_peak_mem_mb.fla-chunk.2048 | 134.328 |
| fwd_bwd_peak_mem_mb.fla-chunk.8192 | 529.312 |
| fwd_bwd_peak_mem_mb.fla-chunk.32768 | 2117.25 |
| decode.strict-cuda.1 | 0.01216 |
| decode.strict-cuda.8 | 0.016192 |
| decode.strict-cuda.32 | 0.030432 |
| decode.strict-cuda.128 | 0.083712 |
| decode.strict-cuda.256 | 0.155712 |
| decode.strict-triton.1 | 0.01008 |
| decode.strict-triton.8 | 0.01264 |
| decode.strict-triton.32 | 0.030272 |
| decode.strict-triton.128 | 0.094816 |
| decode.strict-triton.256 | 0.180224 |
| decode.fla-fused-recurrent.1 | 0.045984 |
| decode.fla-fused-recurrent.8 | 0.046592 |
| decode.fla-fused-recurrent.32 | 0.04752 |
| decode.fla-fused-recurrent.128 | 0.0824 |
| decode.fla-fused-recurrent.256 | 0.150304 |
