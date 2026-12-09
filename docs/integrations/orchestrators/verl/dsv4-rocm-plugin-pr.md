# [DSV4][ROCm] Add verl Plugin integration

Base: `RL-Align/RL-Kernel:dsv4-rocm`
Head: `Flink-ddd/RL-Kernel:dsv4-rocm-verl-plugin-local`

Move the DSV4 ROCm engine and rollout integration boundaries out of the community
verl Fork into an opt-in RL-Kernel Engine Plugin. Official verl imports
`model.external_lib`, selects the registered backend and retains its native V1
synchronous Trainer/TrainingWorker schedule. RLK reuses the existing native
Megatron engine, raw-score/padding logic and original ROCm operators.

The rollout worker retains original quantized model loading and deterministic
operator bindings. Its extension uses the pinned official bucketed IPC sender/
receiver, with original-dtype tensors, version/checkpoint identity, complete
manifests, duplicate/missing tensor rejection and real parameter readback.
Export distinguishes dense-DP replicas from PP/EP-owned names and checks actual
rank coordinates before streaming each tensor. Version zero verifies the
independently loaded checkpoint without overwriting it.

Provide installable Hydra groups, all ten exact Recipe topology snapshots, a
launcher that reports implementation blockers, a Linux CPU contract workflow,
and the complete Fork PR/file migration audit. The launcher refuses unsupported
43-layer execution; it does not silently reduce model depth, precision, EP/PP/TP
or GPU count.

This PR targets **dsv4-rocm only**, does not merge to main, and does not modify
AMD's current test branch, Recipe or original diagnostic paths. It changes no
official verl or vLLM core files. No remote operation is required for this change.

Validation: **49 new CPU tests passed**; real official Registry/Hydra contracts,
four-process CPU/Gloo ownership transfer, upstream two-process CPU ZMQ/SHM bucket
lifecycle, Ruff/Black/isort/Flake8, shell syntax, YAML/JSON, wheel/sdist resource
inclusion and installed-wheel Hydra composition passed. The portable existing
CPU CI subset reports **218 passed, 27 skipped, 4 deselected**. The full existing
CI attempt is environment-blocked by two Triton collection errors and four
Linux KFD test failures on macOS; these limitations are retained in the report.

**GPU NOT RUN. E2E NOT RUN. All ten 43-layer M2F/M4 profiles remain BLOCKED.**
Full sharded checkpoint import, EP8 or expert-DP2/PP4 execution, packed-buffer
residency and actual ordered rank/communicator attestation remain unresolved.
AMD must resolve those items and complete a 20-step GPU regression with zero
raw-logprob bit mismatches, zero mean absolute difference, effective GRPO
updates, complete versioned Actor/Rollout readback and HIP IPC evidence, followed
by matched-environment throughput, timing, peak-HBM and RCCL comparison.

This PR does not claim LoRA, full-parameter RL, GPU compatibility qualification,
full-model support or performance improvements.

Review material:

- [Architecture, weight flow and remaining scope](dsv4-rocm-plugin.md)
- [Complete Fork PR/file audit](dsv4-rocm-plugin-audit.md)
- [Actual local test results](dsv4-rocm-plugin-validation.md)
