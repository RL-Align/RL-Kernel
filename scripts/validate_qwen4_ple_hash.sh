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
cp "$tools_dir/qwen4_ple_hash_device_nodes.txt" "$out/device-nodes.txt"
mapfile -t nodes < "$out/device-nodes.txt"
test "${#nodes[@]}" -eq 10
python -m pytest -p no:cacheprovider -q --collect-only "${nodes[@]}" | tee "$out/collection.log"
diff -u "$out/device-nodes.txt" <(sed -n '/^tests\/.*\[cuda\]$/p' "$out/collection.log")
case "$sku" in
    MI350X|MI355X) { amd-smi version && amd-smi list && rocminfo; } > "$out/hardware.txt" 2>&1 ;;
    *) nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader > "$out/hardware.txt" ;;
esac
python "$tools_dir/qwen4_ple_hash_witness.py" "$sku" "$out" 2>&1 | tee "$out/witness.log"
python -m pytest -p no:cacheprovider -q -ra "${nodes[@]}" \
    --junitxml="$out/pytest.xml" 2>&1 | tee "$out/pytest.log"
python - "$out" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

out = Path(sys.argv[1])
expected = [node.split("::", 1)[1] for node in (out / "device-nodes.txt").read_text().splitlines()]
cases = list(ET.parse(out / "pytest.xml").iter("testcase"))
assert [case.get("name") for case in cases] == expected
assert not any(child.tag in {"skipped", "failure", "error"} for case in cases for child in case)
PY
