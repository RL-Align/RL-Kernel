#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Replay one real MiniMax-H3 block forward and backward and write JSON evidence (RFC #420).

See ``rl_engine/validation/models/h3_block.py`` for what is compared.

    python tools/weights/prepare_h3_weights.py --out <dir> --block
    export RL_KERNEL_H3_WEIGHTS=<dir>
    python tools/validation/models/h3_block_replay.py --out block_replay.json

Several ``--seeds`` with ``--layouts tiny,small --timing-repeats 0`` measure the ulp allowance of
``tests/models/minimax_h3/test_h3_one_block.py``: ``excess_ulps`` of a leaf gradient is the
candidate's error minus diffusers' error, both against the FP32 golden in ulps of the leaf's
storage dtype at ``max|golden|``.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch  # noqa: E402

from rl_engine.models.minimax_h3.full_chain import finite  # noqa: E402
from rl_engine.validation.models import h3_block, h3_chain  # noqa: E402
from rl_engine.validation.models.h3_cases import H3_BLOCK_LAYOUTS  # noqa: E402
from rl_engine.validation.models.h3_weights import (  # noqa: E402
    load_h3_block_weights,
    load_h3_manifest,
)


def main() -> None:
    """Run the forward (and optionally backward) block replay per layout and save the report."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layouts",
        default="tiny,small,medium",
        help=f"comma list of packed FL2VA layouts: {', '.join(H3_BLOCK_LAYOUTS)}",
    )
    parser.add_argument("--seed", "--seeds", dest="seeds", default="0", help="comma list")
    parser.add_argument("--no-backward", action="store_true", help="forward replay only")
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    layouts = args.layouts.split(",")
    unknown = sorted(set(layouts) - set(H3_BLOCK_LAYOUTS))
    if unknown:
        parser.error(f"unknown layouts: {unknown}")
    if not torch.cuda.is_available():
        raise SystemExit("the block replay needs a CUDA device")

    weights = load_h3_block_weights("cuda")
    manifest = load_h3_manifest()
    ops = h3_block.CandidateOps()

    forward, backward = [], []
    for layout, seed in product(layouts, map(int, args.seeds.split(","))):
        case = h3_block.run_block_case(
            weights, layout=layout, seed=seed, ops=ops, timing_repeats=args.timing_repeats
        )
        forward.append(case)
        print(
            f"{layout} S={case['seq_len']} seed={seed}: first_drift={case['first_drift']} "
            f"first_isolated_drift={case['first_isolated_drift']} "
            f"first_rope_acceptance_failure={case['first_rope_acceptance_failure']} "
            f"repeat_drift={case['first_repeat_drift']} batch_drift={case['first_batch_drift']} "
            f"out err cand {case['output']['candidate_rel_err_vs_golden']:.2e} "
            f"prov {case['output']['provider_rel_err_vs_golden']:.2e}"
        )
        if not args.no_backward:
            case = h3_block.run_block_backward(
                weights, layout=layout, seed=seed, ops=ops, timing_repeats=args.timing_repeats
            )
            backward.append(case)
            leaves = case["leaves"]
            for leaf in leaves.values():
                leaf["excess_ulps"] = (
                    leaf["candidate_ulps_vs_golden"] - leaf["provider_ulps_vs_golden"]
                )
            worst = max(leaves, key=lambda n: leaves[n]["excess_ulps"])
            det = all(v["repeat_bitwise_equal"] for v in leaves.values())
            print(
                f"{layout} seed={seed} backward: leaves {'det' if det else 'NONDET'}, "
                f"grad_repeat_drift={case['first_grad_repeat_drift']} "
                f"grad_batch_drift={case['first_grad_batch_drift']} "
                f"dX batch-row {leaves['hidden']['batch_row_bitwise_equal']} "
                f"worst excess {leaves[worst]['excess_ulps']:+.2f} ulp ({worst})"
            )
        torch.cuda.empty_cache()

    bound = h3_block.bindings(ops)
    evidence = {
        "kind": "h3_one_block_replay",
        "rfc": manifest["rfc"],
        "model_revision": manifest["model_identity"]["revision"],
        "weights_sha256": manifest["weight_shards"],
        "reference_commit": manifest["reference_implementation"]["commit"],
        **h3_chain.git_state(),
        "environment": h3_chain.environment(),
        "nodes": [
            {
                "node": n.name,
                "inputs": list(n.inputs),
                "rfc_row": bound[n.name].rfc_row,
                "status": bound[n.name].status,
                "backend": bound[n.name].backend,
            }
            for n in h3_block.NODES
        ],
        "forward_cases": forward,
        "backward_cases": backward,
    }
    if backward:
        evidence["max_bf16_excess_ulps"] = max(
            leaf["excess_ulps"]
            for case in backward
            for leaf in case["leaves"].values()
            if leaf["storage_dtype"] == "bfloat16"
        )
        print(f"max BF16 excess: {evidence['max_bf16_excess_ulps']:+.2f} ulp")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        # A failing numerical comparison can produce NaN. Preserve the failure
        # counters and encode its non-finite metrics as JSON null for readers.
        args.out.write_text(json.dumps(finite(evidence), indent=2, allow_nan=False) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
