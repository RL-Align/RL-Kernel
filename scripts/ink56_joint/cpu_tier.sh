#!/bin/bash
# INK-56 joint regression, CPU tier: no GPU, no Miles, no SGLang. About 15 s on a laptop-class CPU.
# Run it after ANY change to the strict model, kernels, Miles binding or SGLang binding.
#   bash scripts/ink56_joint/cpu_tier.sh            # prints one JOINT_CPU_PASS / JOINT_CPU_FAIL line
# Extra pytest arguments are passed through (e.g. -k sglang, -x).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset RL_KERNEL_INKLING2_STRICT RL_KERNEL_INKLING2_ARITH RL_KERNEL_INKLING2_GEMM_BACKEND \
      RL_KERNEL_INKLING2_ATTENTION_BACKEND RL_KERNEL_INKLING2_MOE_BACKEND RL_KERNEL_INKLING2_READBACK_DIR
SUITES=$(python -c "from rl_engine.validation.models.inkling2.joint_regression import CPU_SUITES; print(*CPU_SUITES)") || exit 2
# shellcheck disable=SC2086
python -m pytest -q -p no:cacheprovider -W ignore::DeprecationWarning $SUITES "$@"
rc=$?
if [ $rc -eq 0 ]; then echo JOINT_CPU_PASS; else echo "JOINT_CPU_FAIL rc=$rc"; fi
exit $rc
