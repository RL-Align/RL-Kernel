# SPDX-License-Identifier: Apache-2.0
"""Compare two ``run_engine.py --record`` directories call by call, byte for byte.

Both runs must make the same indexer calls in the same order; every tensor must
have the same dtype, shape and bytes and every other field must be equal.
"""

import argparse
import json
from pathlib import Path

import torch


def same(a, b):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if a.dtype == torch.bool:
            return torch.equal(a, b)
        return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    return a == b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args()
    files_a, files_b = sorted(args.a.glob("*.pt")), sorted(args.b.glob("*.pt"))
    if not files_a or [p.name for p in files_a] != [p.name for p in files_b]:
        raise SystemExit("empty records or different indexer call sequences")
    kinds, mismatches = {}, []
    for pa, pb in zip(files_a, files_b, strict=True):
        ra, rb = torch.load(pa, weights_only=False), torch.load(pb, weights_only=False)
        kinds[ra["kind"]] = kinds.get(ra["kind"], 0) + 1
        if ra.keys() != rb.keys():
            mismatches.append([pa.name, "fields"])
            continue
        mismatches += [[pa.name, k] for k in ra if not same(ra[k], rb[k])]
    summary = {
        "status": "PASS" if not mismatches else "FAIL",
        "files": len(files_a),
        "kinds": kinds,
        "byte_mismatches": len(mismatches),
        "first": mismatches[:5],
    }
    print(json.dumps(summary))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
