# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compare two complete QW4-29 VeOmni dispatch captures offline."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path


def _check_capture(trace, depth, backend):
    """Require the extra observations emitted with route_digest enabled."""
    if getattr(trace.header, "num_layers", None) != depth:
        raise ValueError(f"expected a versioned QW4-02 trace with num_layers={depth}")
    rows = trace.records
    if backend is not None:
        if trace.header.actual_backend != backend:
            raise ValueError(f"expected backend {backend}, got {trace.header.actual_backend}")
        for i, row in enumerate(rows):
            if row.actual_backend != backend:
                raise ValueError(f"row {i} expected backend {backend}, got {row.actual_backend}")

    if rows[0].key != (0, "embedding", "token_embedding", None, "input"):
        raise ValueError("missing initial prompt IDs")
    if rows[-1].key != (depth - 1, "output", "selected_token_logprob", None, "output"):
        raise ValueError("missing final selected_token_logprob")

    # One prompt, three dispatch rows per layer and one final score vector
    # supplement the combined boundaries checked by compare_forward_chains.
    from rl_engine.validation.models.qwen4_ws1_forward_chain import forward_boundaries

    expected_count = len(forward_boundaries(depth)) + 3 * depth + 2
    if len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} records, got {len(rows)}")

    # Each MoE must also have exactly three observations before its output.
    required = {
        "ple_conv": ("ple_conv_state_hash",),
        "gdn_out_proj": ("gdn_state_hash",),
        "qsa_out_proj": ("qsa_selected_block_hash", "kv_fp4_scale_hash"),
    }
    for i, row in enumerate(rows):
        for field in required.get(row.sublayer, ()):
            if getattr(row, field) is None:
                raise ValueError(f"record[{i}] missing {field}")
        if row.sublayer != "moe_combine" or row.tensor_role != "output":
            continue
        layer = row.key[:2]
        expected = [
            (*layer, "moe_router", None, "routed"),
            (*layer, "moe_router", None, "weights"),
            (*layer, "moe_routed_experts", None, "output"),
        ]
        dispatch = rows[i - 3 : i]
        if [r.key for r in dispatch] != expected:
            raise ValueError(f"missing or reordered dispatch at layer {row.layer_id}")
        hashes = {r.route_replay_hash for r in dispatch}
        if None in hashes or len(hashes) != 1:
            raise ValueError(f"inconsistent route digest at layer {row.layer_id}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--depth", type=int, choices=(4, 40), required=True)
    parser.add_argument("--reference-sha256", help="independently saved QW4-02 payload digest")
    parser.add_argument("--backend", help="require this backend on both headers and all rows")
    args = parser.parse_args(argv)

    # Keep the report on stdout even when the runtime logs device discovery.
    with redirect_stdout(sys.stderr):
        try:
            from rl_engine.runtime.provenance import qwen4_trace as api
            from rl_engine.validation.models.qwen4_ws1_forward_chain import compare_forward_chains
        except ImportError as exc:
            parser.error(f"requires matching QW4-02 and QW4-29 modules: {exc}")

    traces = []
    for side in ("reference", "candidate"):
        try:
            data = getattr(args, side).read_text(encoding="utf-8")
            pin = args.reference_sha256 if side == "reference" else None
            trace = api.OperatorTrace.from_json(data, expected_sha256=pin)
            api.assert_strict_provenance(trace)
            _check_capture(trace, args.depth, args.backend)
        except (OSError, ValueError) as exc:
            parser.error(f"{side}: {exc}")
        traces.append(trace)

    diff = compare_forward_chains(*traces, depth=args.depth, api=api)
    report = {
        "depth": args.depth,
        "records": [len(t.records) for t in traces],
        "selected_token_logprob_equal": traces[0].records[-1].tensor_hash
        == traces[1].records[-1].tensor_hash,
        "first_difference": asdict(diff) if diff else None,
    }
    print(json.dumps(report, sort_keys=True))
    return int(diff is not None)


if __name__ == "__main__":
    raise SystemExit(main())
