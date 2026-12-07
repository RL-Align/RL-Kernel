# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 53 on B200 reduced fixtures: #992's checker, unchanged, in a labelled scope mode.

``tools.validation.kimi_k31_comparison`` (#992) is scoped to the full-model 32xH200 cell: it pins
``model_revision`` to the Kimi-K3.1 Hub revision, ``topology.gpu/nodes/gpus_per_node`` to
``H200 / 4 / 8`` and the actor / rollout layouts to TP4 PP4 CP2 EP8 / TP32 EP32 ADP4. A B200 run on
a reduced fixture cannot meet those pins by construction. This wrapper does not modify #992:

1. ``upstream``: #992's ``compare`` on the manifests as written; its verdict (here always the
   32xH200 scope rejection) is recorded verbatim.
2. ``scope_substituted``: it first requires the native and strict manifests to carry *identical*
   values for every scope-pinned field, then replaces only those fields, in copies, by the
   constants #992 expects, and runs #992's ``compare`` again. Every other check of #992 applies
   unchanged: Miles revision pin, pinned Megatron / SGLang / image / dataset, resolved workload and
   sampling, ``W4A16``, ``score_centering``, at least two steps, strict backend provenance with zero
   fallbacks and independent logp, two run IDs, one RL-Kernel revision, every match key equal.

Image compatibility: the B200 image (``miles-kimi-k31.sqsh``) ships the SGLang of Miles 921999cc,
which has no flat base64 *output* top-logprobs on native ``/generate``; Miles e48b551 requires
them. Both arms therefore run e48b551 plus one recorded patch (the 921999cc list-form top-k path).
When, and only when, both manifests carry ``miles_base_revision`` equal to #992's pin and the same
``miles_compat_patch_sha256``, ``miles_revision`` is substituted as well and listed as such.

The report keeps #992's schema and fields (so #994's report and #995's bundle accept it) with the
*real* match block, and adds ``checker_mode``, ``substituted_fields``, ``substituted_values`` and
``upstream_checker``. It is a B200 cell, never a 32xH200 result.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

from tools.validation import kimi_k31_comparison as upstream

MODE = "b200-reduced-fixture-scope-substituted"
SCOPE_TOPOLOGY = {
    "gpu": "H200",
    "nodes": 4,
    "gpus_per_node": 8,
    "actor": {"tp": 4, "pp": 4, "cp": 2, "ep": 8},
    "rollout": {"tp": 32, "ep": 32, "attention_dp": 4},
}
SCOPE_FIELDS = (
    "model_revision",
    "topology.gpu",
    "topology.nodes",
    "topology.gpus_per_node",
    "topology.actor",
    "topology.rollout",
)


def _get(match: dict[str, Any], dotted: str) -> Any:
    node: Any = match
    for part in dotted.split("."):
        node = node[part]
    return node


def _set(match: dict[str, Any], dotted: str, value: Any) -> None:
    *parents, leaf = dotted.split(".")
    node = match
    for part in parents:
        node = node[part]
    node[leaf] = value


def _scope_value(dotted: str) -> Any:
    if dotted == "model_revision":
        return upstream.MODEL_REV
    return copy.deepcopy(_get({"topology": SCOPE_TOPOLOGY}, dotted))


def _miles_compat(native: dict[str, Any], strict: dict[str, Any]) -> dict[str, Any] | None:
    """The recorded Miles compat patch shared by both arms, or None when both run the pin itself."""
    revisions = {run["match"].get("miles_revision") for run in (native, strict)}
    if revisions == {upstream.MILES_REV}:
        return None
    keys = ("miles_revision", "miles_base_revision", "miles_compat_patch_sha256")
    values = [tuple(run["match"].get(k) for k in keys) for run in (native, strict)]
    if values[0] != values[1]:
        raise ValueError("Unmatched Miles revision or compat patch between arms")
    _, base, patch = values[0]
    if base != upstream.MILES_REV or not re.fullmatch(r"[0-9a-f]{64}", str(patch)):
        raise ValueError("Miles revision is neither #992's pin nor a recorded patch over it")
    return {"miles_revision": values[0][0], "miles_base_revision": base, "patch_sha256": patch}


def compare(native: dict[str, Any], strict: dict[str, Any]) -> dict[str, Any]:
    try:
        verdict = upstream.compare(copy.deepcopy(native), copy.deepcopy(strict))
        upstream_result = {"result": "accepted", "report": verdict}
    except (ValueError, KeyError, TypeError) as exc:
        upstream_result = {"result": "rejected", "reason": f"{type(exc).__name__}: {exc}"}

    substituted: dict[str, Any] = {}
    for dotted in SCOPE_FIELDS:
        a, b = _get(native["match"], dotted), _get(strict["match"], dotted)
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            raise ValueError(f"Unmatched scope field between arms: {dotted}")
        substituted[dotted] = a
    compat = _miles_compat(native, strict)
    native_s, strict_s = copy.deepcopy(native), copy.deepcopy(strict)
    for run in (native_s, strict_s):
        for dotted in SCOPE_FIELDS:
            _set(run["match"], dotted, _scope_value(dotted))
        if compat is not None:
            run["match"]["miles_revision"] = upstream.MILES_REV
    report = upstream.compare(native_s, strict_s)  # raises on any non-scope condition
    report["match"] = copy.deepcopy(native["match"])
    report["checker_mode"] = MODE
    report["substituted_fields"] = list(SCOPE_FIELDS) + (["miles_revision"] if compat else [])
    report["miles_compat_patch"] = compat
    report["substituted_values"] = substituted
    report["upstream_checker"] = upstream_result
    report["acceptance"] = (
        upstream.compare.__module__ + ": conditions only, B200 reduced-fixture cell; "
        "numerical and performance evidence separate"
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--strict", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    native, strict = json.loads(args.native.read_text()), json.loads(args.strict.read_text())
    try:
        report = compare(native, strict)
        rc = 0
    except (ValueError, KeyError, TypeError) as exc:
        # a labelled rejection record, not a comparison-check: #994 / #995 must not accept it
        report = {
            "schema": "kimi-k31.comparison-rejection.v1",
            "checker_mode": MODE,
            "native_run_id": native.get("run_id"),
            "strict_run_id": strict.get("run_id"),
            "conditions_match": False,
            "reason": f"{type(exc).__name__}: {exc}",
        }
        rc = 1
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
