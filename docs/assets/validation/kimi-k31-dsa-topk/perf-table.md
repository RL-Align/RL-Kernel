# perf.json

Data table for the charts `dsa-topk-consistency.png`, `dsa-topk-perf.png`, `dsa-topk-roofline.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| decode.N=1 W=8192.torch.topk | 0.07456 |
| decode.N=1 W=8192.stable_topk | 0.031744 |
| decode.N=8 W=8192.torch.topk | 0.069504 |
| decode.N=8 W=8192.stable_topk | 0.032224 |
| decode.N=32 W=8192.torch.topk | 0.077984 |
| decode.N=32 W=8192.stable_topk | 0.033504 |
| decode.N=128 W=8192.torch.topk | 0.102944 |
| decode.N=128 W=8192.stable_topk | 0.033824 |
| decode.N=1 W=32768.torch.topk | 0.085312 |
| decode.N=1 W=32768.stable_topk | 0.05248 |
| decode.N=8 W=32768.torch.topk | 0.089088 |
| decode.N=8 W=32768.stable_topk | 0.05456 |
| decode.N=32 W=32768.torch.topk | 0.10576 |
| decode.N=32 W=32768.stable_topk | 0.055168 |
| decode.N=128 W=32768.torch.topk | 0.146368 |
| decode.N=128 W=32768.stable_topk | 0.057696 |
| decode.N=1 W=65536.torch.topk | 0.08944 |
| decode.N=1 W=65536.stable_topk | 0.07232 |
| decode.N=8 W=65536.torch.topk | 0.102272 |
| decode.N=8 W=65536.stable_topk | 0.07472 |
| decode.N=32 W=65536.torch.topk | 0.117088 |
| decode.N=32 W=65536.stable_topk | 0.0752 |
| decode.N=128 W=65536.torch.topk | 0.228192 |
| decode.N=128 W=65536.stable_topk | 0.084448 |
| decode.N=1 W=131072.torch.topk | 0.098704 |
| decode.N=1 W=131072.stable_topk | 0.120032 |
| decode.N=8 W=131072.torch.topk | 0.120896 |
| decode.N=8 W=131072.stable_topk | 0.122336 |
| decode.N=32 W=131072.torch.topk | 0.144672 |
| decode.N=32 W=131072.stable_topk | 0.124704 |
| decode.N=128 W=131072.torch.topk | 0.3192 |
| decode.N=128 W=131072.stable_topk | 0.14976 |
| prefill.T=4096.torch.topk (2048-query chunks) | 0.306352 |
| prefill.T=4096.stable_topk | 0.325376 |
| prefill.T=8192.torch.topk (2048-query chunks) | 3.61638 |
| prefill.T=8192.stable_topk | 0.828576 |
| prefill.T=16384.torch.topk (2048-query chunks) | 8.69704 |
| prefill.T=16384.stable_topk | 2.03306 |
| threads.N=1 W=8192.auto | 0.03168 |
| threads.N=1 W=8192.256 | 0.03408 |
| threads.N=1 W=8192.512 | 0.031584 |
| threads.N=1 W=8192.1024 | 0.036256 |
| threads.N=1 W=8192.hbm_floor_1pass | 9.78149e-06 |
| threads.N=8 W=8192.auto | 0.032416 |
| threads.N=8 W=8192.256 | 0.034592 |
| threads.N=8 W=8192.512 | 0.032256 |
| threads.N=8 W=8192.1024 | 0.036384 |
| threads.N=8 W=8192.hbm_floor_1pass | 7.82519e-05 |
| threads.N=32 W=8192.auto | 0.033344 |
| threads.N=32 W=8192.256 | 0.035584 |
| threads.N=32 W=8192.512 | 0.03328 |
| threads.N=32 W=8192.1024 | 0.037376 |
| threads.N=32 W=8192.hbm_floor_1pass | 0.000313008 |
| threads.N=128 W=8192.auto | 0.033984 |
| threads.N=128 W=8192.256 | 0.036192 |
| threads.N=128 W=8192.512 | 0.033856 |
| threads.N=128 W=8192.1024 | 0.03856 |
| threads.N=128 W=8192.hbm_floor_1pass | 0.00125203 |
| threads.N=1 W=32768.auto | 0.052608 |
| threads.N=1 W=32768.256 | 0.0752 |
| threads.N=1 W=32768.512 | 0.06112 |
| threads.N=1 W=32768.1024 | 0.052608 |
| threads.N=1 W=32768.hbm_floor_1pass | 3.9126e-05 |
| threads.N=8 W=32768.auto | 0.054624 |
| threads.N=8 W=32768.256 | 0.078304 |
| threads.N=8 W=32768.512 | 0.062688 |
| threads.N=8 W=32768.1024 | 0.054528 |
| threads.N=8 W=32768.hbm_floor_1pass | 0.000313008 |
| threads.N=32 W=32768.auto | 0.055168 |
| threads.N=32 W=32768.256 | 0.078528 |
| threads.N=32 W=32768.512 | 0.063648 |
| threads.N=32 W=32768.1024 | 0.055072 |
| threads.N=32 W=32768.hbm_floor_1pass | 0.00125203 |
| threads.N=128 W=32768.auto | 0.0576 |
| threads.N=128 W=32768.256 | 0.080928 |
| threads.N=128 W=32768.512 | 0.065792 |
| threads.N=128 W=32768.1024 | 0.057568 |
| threads.N=128 W=32768.hbm_floor_1pass | 0.00500812 |
| threads.N=1 W=65536.auto | 0.072288 |
| threads.N=1 W=65536.256 | 0.123072 |
| threads.N=1 W=65536.512 | 0.094352 |
| threads.N=1 W=65536.1024 | 0.0724 |
| threads.N=1 W=65536.hbm_floor_1pass | 7.82519e-05 |
| threads.N=8 W=65536.auto | 0.074624 |
| threads.N=8 W=65536.256 | 0.124896 |
| threads.N=8 W=65536.512 | 0.09616 |
| threads.N=8 W=65536.1024 | 0.074528 |
| threads.N=8 W=65536.hbm_floor_1pass | 0.000626016 |
| threads.N=32 W=65536.auto | 0.075136 |
| threads.N=32 W=65536.256 | 0.126592 |
| threads.N=32 W=65536.512 | 0.097376 |
| threads.N=32 W=65536.1024 | 0.075264 |
| threads.N=32 W=65536.hbm_floor_1pass | 0.00250406 |
| threads.N=128 W=65536.auto | 0.08448 |
| threads.N=128 W=65536.256 | 0.147776 |
| threads.N=128 W=65536.512 | 0.111664 |
| threads.N=128 W=65536.1024 | 0.084704 |
| threads.N=128 W=65536.hbm_floor_1pass | 0.0100162 |
| threads.N=1 W=131072.auto | 0.119936 |
| threads.N=1 W=131072.256 | 0.241952 |
| threads.N=1 W=131072.512 | 0.167712 |
| threads.N=1 W=131072.1024 | 0.119968 |
| threads.N=1 W=131072.hbm_floor_1pass | 0.000156504 |
| threads.N=8 W=131072.auto | 0.122304 |
| threads.N=8 W=131072.256 | 0.244608 |
| threads.N=8 W=131072.512 | 0.170528 |
| threads.N=8 W=131072.1024 | 0.122304 |
| threads.N=8 W=131072.hbm_floor_1pass | 0.00125203 |
| threads.N=32 W=131072.auto | 0.124672 |
| threads.N=32 W=131072.256 | 0.248928 |
| threads.N=32 W=131072.512 | 0.173664 |
| threads.N=32 W=131072.1024 | 0.124544 |
| threads.N=32 W=131072.hbm_floor_1pass | 0.00500812 |
| threads.N=128 W=131072.auto | 0.149504 |
| threads.N=128 W=131072.256 | 0.320544 |
| threads.N=128 W=131072.512 | 0.216768 |
| threads.N=128 W=131072.1024 | 0.149632 |
| threads.N=128 W=131072.hbm_floor_1pass | 0.0200325 |
| roofline.measured_copy_bw | 3.03371e+12 |

## roofline.rows (18 rows)

Same in every row: bound=memory

| label | flop_per_byte | gflop_per_s | gb_per_s | pct_of_roof | pct_of_measured_roof |
|---|---|---|---|---|---|
| torch.topk decode N=1 W=8K | 0.199961 | 0.109871 | 0.549464 | 0.0164019 | 0.0181119 |
| stable_topk decode N=1 W=8K | 0.199961 | 0.258065 | 1.29057 | 0.0385246 | 0.0425411 |
| torch.topk decode N=128 W=8K | 0.199961 | 10.1859 | 50.9394 | 1.52058 | 1.67911 |
| stable_topk decode N=128 W=8K | 0.199961 | 31.0009 | 155.035 | 4.62791 | 5.11041 |
| torch.topk decode N=1 W=64K | 0.242417 | 0.732737 | 3.02263 | 0.0902277 | 0.0996347 |
| stable_topk decode N=1 W=64K | 0.242417 | 0.906195 | 3.73816 | 0.111587 | 0.123221 |
| torch.topk decode N=128 W=64K | 0.242417 | 36.7612 | 151.644 | 4.5267 | 4.99864 |
| stable_topk decode N=128 W=64K | 0.242417 | 99.3346 | 409.767 | 12.2319 | 13.5071 |
| torch.topk decode N=1 W=128K | 0.24615 | 1.32793 | 5.3948 | 0.161039 | 0.177828 |
| stable_topk decode N=1 W=128K | 0.24615 | 1.09198 | 4.43622 | 0.132424 | 0.146231 |
| torch.topk decode N=128 W=128K | 0.24615 | 52.5602 | 213.529 | 6.374 | 7.03854 |
| stable_topk decode N=128 W=128K | 0.24615 | 112.027 | 455.118 | 13.5856 | 15.002 |
| torch.topk prefill T=4096 | 0.124954 | 27.3889 | 219.192 | 6.54304 | 7.2252 |
| stable_topk prefill T=4096 | 0.124954 | 25.7876 | 206.376 | 6.16048 | 6.80276 |
| torch.topk prefill T=8192 | 0.166619 | 9.27958 | 55.6933 | 1.66249 | 1.83582 |
| stable_topk prefill T=8192 | 0.166619 | 40.5014 | 243.078 | 7.25606 | 8.01256 |
| torch.topk prefill T=16384 | 0.199963 | 15.4335 | 77.1817 | 2.30393 | 2.54414 |
| stable_topk prefill T=16384 | 0.199963 | 66.0218 | 330.169 | 9.8558 | 10.8833 |
