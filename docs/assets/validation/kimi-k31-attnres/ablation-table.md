# ablation.json

Data table for the charts `attnres-accuracy.png`, `attnres-consistency.png`, `attnres-perf.png`, `attnres-roofline-fwdbwd.png`, `attnres-roofline.png`. Generated mechanically from the measurement json; the raw file is not committed.

## Values

| key | value |
|---|---|
| device | NVIDIA H100 80GB HBM3 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-eager.out | 0.000522513 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-eager.d_prefix | 0.00162965 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-eager.d_block | 0.00163681 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-eager.d_norm | 1.10473e-05 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-eager.d_proj | 1.09326e-05 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-compiled.out | 0.000522512 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-compiled.d_prefix | 0.00162964 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-compiled.d_block | 0.00163678 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-compiled.d_norm | 6.25333e-06 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-compiled.d_proj | 6.17624e-06 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-triton.out | 0.000522512 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-triton.d_prefix | 0.00162965 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-triton.d_block | 0.00163679 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-triton.d_norm | 7.93472e-06 |
| accuracy_rel_l2_vs_fp64.bfloat16.native-triton.d_proj | 7.78781e-06 |
| accuracy_rel_l2_vs_fp64.bfloat16.strict-cuda.out | 0.000522512 |
| accuracy_rel_l2_vs_fp64.bfloat16.strict-cuda.d_prefix | 0.00162965 |
| accuracy_rel_l2_vs_fp64.bfloat16.strict-cuda.d_block | 0.00163679 |
| accuracy_rel_l2_vs_fp64.bfloat16.strict-cuda.d_norm | 7.71808e-06 |
| accuracy_rel_l2_vs_fp64.bfloat16.strict-cuda.d_proj | 7.80318e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-eager.out | 1.0899e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-eager.d_prefix | 1.02831e-05 |
| accuracy_rel_l2_vs_fp64.float32.native-eager.d_block | 1.12071e-05 |
| accuracy_rel_l2_vs_fp64.float32.native-eager.d_norm | 1.09298e-05 |
| accuracy_rel_l2_vs_fp64.float32.native-eager.d_proj | 1.11276e-05 |
| accuracy_rel_l2_vs_fp64.float32.native-compiled.out | 8.53329e-07 |
| accuracy_rel_l2_vs_fp64.float32.native-compiled.d_prefix | 5.81581e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-compiled.d_block | 6.81992e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-compiled.d_norm | 6.58826e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-compiled.d_proj | 6.76658e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-triton.out | 7.9582e-07 |
| accuracy_rel_l2_vs_fp64.float32.native-triton.d_prefix | 5.45105e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-triton.d_block | 6.98121e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-triton.d_norm | 7.03392e-06 |
| accuracy_rel_l2_vs_fp64.float32.native-triton.d_proj | 6.98326e-06 |
| accuracy_rel_l2_vs_fp64.float32.strict-cuda.out | 8.25825e-07 |
| accuracy_rel_l2_vs_fp64.float32.strict-cuda.d_prefix | 5.18389e-06 |
| accuracy_rel_l2_vs_fp64.float32.strict-cuda.d_block | 8.28452e-06 |
| accuracy_rel_l2_vs_fp64.float32.strict-cuda.d_norm | 8.1283e-06 |
| accuracy_rel_l2_vs_fp64.float32.strict-cuda.d_proj | 8.24166e-06 |
| consistency.tokens | 4096 |
| consistency.k | 8 |
| consistency.rollout_chunks | [1, 7, 64, 256] |
| consistency.micro_chunks | [7, 64, 256, 1] |
| consistency.train_vs_rollout.native (compiled train vs eager rollout).max_abs | 0.015625 |
| consistency.train_vs_rollout.native (compiled train vs eager rollout).mismatch | 0.000248909 |
| consistency.train_vs_rollout.native-eager (train vs rollout).max_abs | 0 |
| consistency.train_vs_rollout.native-eager (train vs rollout).mismatch | 0 |
| consistency.train_vs_rollout.strict-cuda.max_abs | 0 |
| consistency.train_vs_rollout.strict-cuda.mismatch | 0 |
| consistency.batch_invariance.native-eager.out.max_abs | 0 |
| consistency.batch_invariance.native-eager.out.mismatch | 0 |
| consistency.batch_invariance.native-eager.d_prefix.max_abs | 1.2326e-32 |
| consistency.batch_invariance.native-eager.d_prefix.mismatch | 0.000697545 |
| consistency.batch_invariance.native-eager.d_block.max_abs | 1.88079e-37 |
| consistency.batch_invariance.native-eager.d_block.mismatch | 0.000401088 |
| consistency.batch_invariance.native-eager.d_param.max_abs | 0.000610352 |
| consistency.batch_invariance.native-eager.d_param.mismatch | 0.854771 |
| consistency.batch_invariance.native-compiled.out.max_abs | 0.015625 |
| consistency.batch_invariance.native-compiled.out.mismatch | 0.000346592 |
| consistency.batch_invariance.native-compiled.d_prefix.max_abs | 0.5 |
| consistency.batch_invariance.native-compiled.d_prefix.mismatch | 0.00141471 |
| consistency.batch_invariance.native-compiled.d_block.max_abs | 0.5 |
| consistency.batch_invariance.native-compiled.d_block.mismatch | 0.00103133 |
| consistency.batch_invariance.native-compiled.d_param.max_abs | 0.0242615 |
| consistency.batch_invariance.native-compiled.d_param.mismatch | 0.996861 |
| consistency.batch_invariance.native-triton.out.max_abs | 0.015625 |
| consistency.batch_invariance.native-triton.out.mismatch | 0.000250408 |
| consistency.batch_invariance.native-triton.d_prefix.max_abs | 0.25 |
| consistency.batch_invariance.native-triton.d_prefix.mismatch | 0.000955854 |
| consistency.batch_invariance.native-triton.d_block.max_abs | 0.5 |
| consistency.batch_invariance.native-triton.d_block.mismatch | 0.000894717 |
| consistency.batch_invariance.native-triton.d_param.max_abs | 0.000488281 |
| consistency.batch_invariance.native-triton.d_param.mismatch | 0.862165 |
| consistency.batch_invariance.strict-cuda.out.max_abs | 0 |
| consistency.batch_invariance.strict-cuda.out.mismatch | 0 |
| consistency.batch_invariance.strict-cuda.d_prefix.max_abs | 0 |
| consistency.batch_invariance.strict-cuda.d_prefix.mismatch | 0 |
| consistency.batch_invariance.strict-cuda.d_block.max_abs | 0 |
| consistency.batch_invariance.strict-cuda.d_block.mismatch | 0 |
| consistency.batch_invariance.strict-cuda.d_param.max_abs | 0.00219727 |
| consistency.batch_invariance.strict-cuda.d_param.mismatch | 0.949847 |
| consistency.batch_invariance.strict-rows.d_param.max_abs | 0 |
| consistency.batch_invariance.strict-rows.d_param.mismatch | 0 |
| consistency.param_grad_determinism.native-eager.runs | 10 |
| consistency.param_grad_determinism.native-eager.not_bitwise_equal_to_first | 0 |
| consistency.param_grad_determinism.native-eager.max_abs | 0 |
| consistency.param_grad_determinism.native-eager.max_mismatch | 0 |
| consistency.param_grad_determinism.native-compiled.runs | 10 |
| consistency.param_grad_determinism.native-compiled.not_bitwise_equal_to_first | 0 |
| consistency.param_grad_determinism.native-compiled.max_abs | 0 |
| consistency.param_grad_determinism.native-compiled.max_mismatch | 0 |
| consistency.param_grad_determinism.native-triton.runs | 10 |
| consistency.param_grad_determinism.native-triton.not_bitwise_equal_to_first | 0 |
| consistency.param_grad_determinism.native-triton.max_abs | 0 |
| consistency.param_grad_determinism.native-triton.max_mismatch | 0 |
| consistency.param_grad_determinism.strict-cuda.runs | 10 |
| consistency.param_grad_determinism.strict-cuda.not_bitwise_equal_to_first | 0 |
| consistency.param_grad_determinism.strict-cuda.max_abs | 0 |
| consistency.param_grad_determinism.strict-cuda.max_mismatch | 0 |
