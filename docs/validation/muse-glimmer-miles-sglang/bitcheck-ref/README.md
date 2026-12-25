# Bit-check reference (preflight check P14)

`m10-L4.json`, `m15-L4.json`: `probes/gen2all/g2_gate.py --sections E,B,C --fp64 0` on the 4-layer cuts
`probes/phaseB/bcuts/{m10,m15}-L4` (tool provenance), gen 2 on (`RL_KERNEL_MUSE_OVERLAY=1 RL_KERNEL_MUSE_GEN2=1`,
`CUBLASLT_WORKSPACE_SIZE=1 CUBLAS_WORKSPACE_CONFIG=:16:8`), miles-env (torch 2.15.0+cu134, nvcc 13.4), tree gen2/all
`20751cf1e` (worktree `b0/g2-all-miles`, `_C` sha256 84d3ac73...), one NVIDIA H100 80GB HBM3 (132 SMs, driver 580.105.08),
2026-12-24 19:40Z (`~/rlk-muse/out-gen2/all/miles/gate/`, logs in `~/rlk-muse/out-gen2/all/logs`). Status PASS, 61 digests
each (train fwd+bwd hidden / logprobs / all LoRA grads, recompute, M2 B=64 rows, decode-64 hidden).

`scripts/miles_e2e_lora/preflight.py` (P14) reruns the same sections on the box and requires status PASS and every digest
equal to these. The integration head changed no kernel bytes after 20751cf1e (`a38d78a46` keeps already-consecutive packed
rows in place, bytes unchanged; the graph-safe decode work must keep graph == eager bitwise). If the release regression
regenerates the reference at the release tree, it replaces these two files (same command, `--out` here) and notes the tree.
