#!/usr/bin/env bash
# Run from the checkout root with CUDA PyTorch, Triton and pytest installed.
set -euo pipefail
PYTHON="${PYTHON:-python}"
EVIDENCE="${EVIDENCE:-artifacts/qw4-11-cuda}"
mkdir -p "$EVIDENCE"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH=".:${PYTHONPATH:-}"
"$PYTHON" -c 'import importlib.metadata as m
for d in sorted(m.distributions(), key=lambda d: d.name.lower()):
    print(f"{d.name}=={d.version}")' > "$EVIDENCE/packages.txt"
if ! nvidia-smi > "$EVIDENCE/nvidia-smi.txt" 2>&1; then
  echo "NVIDIA driver probe failed. See $EVIDENCE/nvidia-smi.txt. Running CPU checks only." >&2
  "$PYTHON" -m pytest tests/ops/engram/test_qwen4_ple_reference.py -q 2>&1 | tee "$EVIDENCE/cpu.txt"
  exit 1
fi
"$PYTHON" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() and not torch.version.hip else "NVIDIA CUDA unavailable in PyTorch")'
tests=(
  tests/ops/engram/test_qwen4_ple_reference.py
  tests/ops/engram/test_qwen4_ple_accuracy.py
  tests/ops/engram/test_qwen4_ple_lookup_cuda.py
  tests/ops/engram/test_qwen4_ple_gate.py
  tests/ops/engram/test_qwen4_ple_conv.py
  tests/ops/engram/test_qwen4_ple_pipeline_cuda.py
)
if [[ "${QW4_10_HANDOFF:-0}" == 1 ]]; then
  "$PYTHON" -c 'import rl_engine.models.qwen4.ple'
  tests+=(tests/ops/engram/test_qwen4_ple_handoff.py)
fi
"$PYTHON" -m pytest "${tests[@]}" -q 2>&1 | tee "$EVIDENCE/tests.txt"
compute-sanitizer --tool memcheck --error-exitcode 99 \
  "$PYTHON" -m pytest "${tests[@]:1}" -q 2>&1 | tee "$EVIDENCE/memcheck.txt"
"$PYTHON" -m benchmarks.operators.embedding.benchmark_qwen4_ple_pipeline \
  --tokens 1 > "$EVIDENCE/benchmark-t1.json"
"$PYTHON" -m benchmarks.operators.embedding.benchmark_qwen4_ple_pipeline \
  --tokens 16 > "$EVIDENCE/benchmark-t16.json"
if [[ "${PLE_PROFILE:-0}" == 1 ]]; then
  "$PYTHON" -m benchmarks.operators.embedding.profile_qwen4_ple --directory "$EVIDENCE"
fi
accuracy_args=(--output "$EVIDENCE/accuracy.json")
if [[ -n "${PLE_COMPARE:-}" ]]; then
  accuracy_args+=(--compare "$PLE_COMPARE")
fi
"$PYTHON" -m benchmarks.operators.embedding.qualify_qwen4_ple "${accuracy_args[@]}"
if [[ "${PLE_SWEEP:-0}" == 1 ]]; then
  "$PYTHON" -m benchmarks.operators.embedding.profile_qwen4_ple \
    --sweep --directory "$EVIDENCE/sweep" --warmup 4 --samples 24
fi
