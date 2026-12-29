#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'Usage: bash scripts/validate_qwen4_ple_hash.sh {cpu|RTX 3050 Ti|H100|MI350X|MI355X} ABS_OUT' >&2
    exit 2
fi
sku=$1
out=$2
case "$sku" in
    cpu|'RTX 3050 Ti'|H100|MI350X|MI355X) ;;
    *) echo "Unsupported qualification target: $sku" >&2; exit 2 ;;
esac
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
tests=tests/models/qwen4/test_ple_ngram_hash.py
git rev-parse HEAD > "$out/head.txt"

if [[ "$sku" == cpu ]]; then
    python -m pytest -p no:cacheprovider -q -ra "$tests" -k 'not cuda' \
        --junitxml="$out/pytest.xml" 2>&1 | tee "$out/pytest.log"
    exit
fi

tools_dir=tools/validation/models
: > "$out/device-nodes.txt"
python - "$tests" "$out/device-nodes.txt" <<'PY' 2>&1 | tee "$out/collection.log"
import sys
from pathlib import Path

import pytest


class GPUCollection:
    nodes = ()
    deselected = False

    def pytest_deselected(self, items):
        self.deselected = True

    def pytest_collection_finish(self, session):
        self.nodes = [
            item.nodeid
            for item in session.items
            if hasattr(item, "callspec") and item.callspec.params.get("device") == "cuda"
        ]


collection = GPUCollection()
status = pytest.main(
    ["-p", "no:cacheprovider", "-q", "--collect-only", sys.argv[1]], plugins=[collection]
)
if status != pytest.ExitCode.OK:
    raise SystemExit(f"GPU pytest collection failed (pytest exit code {status})")
if collection.deselected:
    raise SystemExit("GPU qualification requires the full test module; pytest deselected cases")
if not collection.nodes:
    raise SystemExit("No GPU pytest nodes collected")
Path(sys.argv[2]).write_text("\n".join(collection.nodes) + "\n")
PY
mapfile -t nodes < "$out/device-nodes.txt"
case "$sku" in
    MI350X|MI355X) { amd-smi version && amd-smi list && rocminfo; } > "$out/hardware.txt" 2>&1 ;;
    *) nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader > "$out/hardware.txt" ;;
esac
python "$tools_dir/qwen4_ple_hash_witness.py" "$sku" "$out" 2>&1 | tee "$out/witness.log"
: > "$out/pytest.xml"
# Execute the snapshot with the runner's options, including pytest assertion rewriting.
PYTEST_ADDOPTS= python -m pytest -o addopts= -p no:cacheprovider -q -ra "${nodes[@]}" \
    --junitxml="$out/pytest.xml" 2>&1 | tee "$out/pytest.log"
python - "$out" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

out = Path(sys.argv[1])
expected = [node.split("::", 1)[1] for node in (out / "device-nodes.txt").read_text().splitlines()]
cases = list(ET.parse(out / "pytest.xml").iter("testcase"))
if not expected or [case.get("name") for case in cases] != expected:
    raise SystemExit("JUnit test cases differ from the GPU collection snapshot")
if any(child.tag in {"skipped", "failure", "error"} for case in cases for child in case):
    raise SystemExit("GPU qualification contains skipped, failed, or errored tests")
PY
