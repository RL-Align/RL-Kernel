# H100 projection comparison: native vs deterministic Triton

Generated mechanically from the probe log; the raw log is not committed.

| key | value |
|---|---|
| gpu | NVIDIA H100 80GB HBM3 |
| torch | 2.8.0+cu129 |
| cuda | 12.9 |
| reference op | NativeLinearLogpOp |
| strict op | triton_deterministic_linear_logp |
| shape | (7, 128, 4096) |
| max_abs_diff | 0.0030755996704101562 |
| pytest | 1 passed, 10 deselected, 2.22 s |
