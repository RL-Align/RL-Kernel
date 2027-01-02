# CI entry points

Run `python ci/run.py layout -q` for CPU packaging and compatibility checks.
`ws1`, `ws1-chain`, and `ws1-ascend` invoke the existing device acceptance
scripts under `ci/scripts`. Their environment variables and fail-closed gates
are unchanged. Historical `ci/run_*.sh` paths remain forwarding wrappers.

GitHub triggers, fork restrictions, secrets handling and GPU provisioning remain
in `.github/workflows`. `ci/jobs`, `runners`, and `providers` reserve future
provider-independent configuration; they do not provision infrastructure.

When setting `TARGET_SM` for `ci/scripts/run_gpu_ci.sh`, set
`FALLBACK_GPU_ID` to a GPU with the same compute capability if the run should
retry on a different GPU type. If the requested GPU is sold out and neither
attempt can provision a pod, rerun CI once capacity returns. Runs without
`TARGET_SM` default to an A40 fallback.

Run the provisioning regression locally with
`python -m pytest -q tests/entrypoints/test_run_gpu_ci.py`. It stubs RunPod and SSH.

Use the Dense CUDA/ROCm acceptance guide in `docs/validation/refactor-acceptance.md`
for this PR. Performance differences are reported for human review; no percentage
regression threshold has been agreed. This CPU suite does not certify GPU parity.
