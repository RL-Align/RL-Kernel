# CI entry points

Run `python ci/run.py layout -q` for CPU packaging and compatibility checks.
Run `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python ci/run.py areal -q` for the CPU-only
AReaL adapter, strict readiness, canonical layout, and Megatron runtime-state
contracts. The suite uses PyTorch on CPU and skips the live upstream check when AReaL is absent.
On Python 3.10, install `tomli` for the packaging check.

On a configured single-GPU worker, run `bash ci/scripts/run_areal_gpu_smoke.sh`
with `AREAL_DIR`, `MODEL_PATH`, `DATASET_PATH`, and `OUTPUT_DIR` set. The
[AReaL smoke guide](../docs/integrations/orchestrators/areal/README.md#two-step-gpu-smoke)
describes runtime dependencies, device profiles, and output files.

`ws1`, `ws1-chain`, and `ws1-ascend` invoke the existing device acceptance
scripts under `ci/scripts`. Their environment variables and fail-closed gates
are unchanged. Historical `ci/run_*.sh` paths remain forwarding wrappers.

GitHub triggers, fork restrictions, secrets handling and GPU provisioning remain
in `.github/workflows`. `ci/jobs`, `runners`, and `providers` reserve future
provider-independent configuration; they do not provision infrastructure.

Use the Dense CUDA/ROCm acceptance guide in `docs/validation/refactor-acceptance.md`
for this PR. Performance differences are reported for human review; no percentage
regression threshold has been agreed. This CPU suite does not certify GPU parity.
