# [DSV4][ROCm] Enable guarded M2F-1 through the native verl Plugin

Adds original sharded-checkpoint loading, EP8 ownership, actual rank/communicator
attestation and packed-buffer phase offload to the ROCm Engine Plugin. M2F-1
launches the pinned official verl Trainer, with strict raw FP32 parity,
effective-update and both-engine weight-readback receipts. Other profiles stay
blocked. ROCm implementation remains in RL-Kernel; CUDA code is unchanged.

Validation: 114 focused CPU checks passed (2 Megatron-Core dependency skips);
218 existing portable CPU checks passed (27 skipped, 4 deselected). Real pinned
Hydra/registry, CPU Gloo and official ZMQ/SHM are covered. Package inclusion,
format/lint and shell checks passed. GPU regression is NOT_RUN.

AMD's historical M2F-1–3 success is owner-reported; actual source/image/optimizer
receipts are unavailable. Candidate runtime pins are not an assertion that those
historical binaries/configurations have been reproduced. AMD must qualify
three effective updates and the measured window before merge acceptance.

Prepared with Codex assistance; local signed-off commits are ready for human
line-by-line review. No automatic merge.
