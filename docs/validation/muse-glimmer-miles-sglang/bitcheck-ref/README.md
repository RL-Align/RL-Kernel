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

## Regenerated at the release tree (2026-12-25 03:48Z)

The files above were replaced by the release regression (`~/rlk-muse/out-release/final/bitcheck.sh`, same command and
env, both cuts, miles-env, `_C` sha256 4de8500c..., tree `12f668a1c`, the same H100 80GB HBM3 box). Reason: the 61
digests of the 20751cf1e reference are all EQUAL at the release tree, but `probes/gen2all/g2_gate.py` gained 60 more
digests after the reference was written (19:58Z: `input.ids8`, `input.lora`, `gen1.train8.*`), and P14 compares the
union of keys, so the old files made P14 fail on every box. The new files hold all 121 digests; the 61 old ones are
unchanged byte for byte. The rehearsal `run_8x.sh --rehearsal-2x` re-ran P14 against them on this box.
