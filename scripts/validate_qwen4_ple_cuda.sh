#!/usr/bin/env bash
# Run from the checkout root with CUDA PyTorch, Triton and pytest installed.
set -euo pipefail
PYTHON="${PYTHON:-python}"
EVIDENCE="${EVIDENCE:-artifacts/qw4-11-cuda}"
mkdir -p "$EVIDENCE"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONPATH=".:${PYTHONPATH:-}"
nvidia-smi > "$EVIDENCE/nvidia-smi.txt"
"$PYTHON" -m pip freeze > "$EVIDENCE/packages.txt"
tests=(
  tests/ops/engram/test_qwen4_ple_reference.py
  tests/ops/engram/test_qwen4_ple_lookup_cuda.py
  tests/ops/engram/test_qwen4_ple_gate.py
  tests/ops/engram/test_qwen4_ple_conv.py
  tests/ops/engram/test_qwen4_ple_pipeline_cuda.py
)
"$PYTHON" -m pytest "${tests[@]}" -q 2>&1 | tee "$EVIDENCE/tests.txt"
compute-sanitizer --tool memcheck --error-exitcode 99 \
  "$PYTHON" -m pytest "${tests[@]:1}" -q 2>&1 | tee "$EVIDENCE/memcheck.txt"
"$PYTHON" -m benchmarks.operators.embedding.benchmark_qwen4_ple_pipeline \
  --tokens 1 > "$EVIDENCE/benchmark-t1.json"
"$PYTHON" -m benchmarks.operators.embedding.benchmark_qwen4_ple_pipeline \
  --tokens 16 > "$EVIDENCE/benchmark-t16.json"
