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

Device identity: #992 also requires ``topology.gpu_actual`` and a ``gpu_nodes`` inventory of four
nodes with eight named devices. Both are replaced by placeholders in the copies, because a one-node
or H100 cell cannot meet them. If a manifest records them, they must be identical in both arms;
``device_identity`` in the report says ``matched`` or ``not recorded``.

Strict provenance: when #992 rejects *only* the strict arm's provenance (strict mode, zero
fallbacks, train / rollout backend IDs, independent logp), the CLI writes a
``kimi-k31.comparison-conditions-only.v1`` record instead of a comparison check: every other #992
condition verified (with a passing provenance stub in a copy), plus the list of provenance checks
that failed and the observed provenance. #994 and #995 do not accept that schema; row 55's cell
report does, labelled.

Loss substitution (``--substitute-loss``): #992 also pins ``algorithm == score_centering``.
Item 39 does not bind that loss's selected logprob, so a strict arm cannot show independent logp
with it. A cell that runs Miles' GRPO ``policy_loss`` instead (both arms identical) is checked with
``algorithm`` substituted too, under ``checker_mode`` ``b200-reduced-fixture-scope-and-loss-
substituted``. Its result is always a conditions-only record, never a comparison check, and
``strict_provenance.accepted`` reports whether the real strict provenance passes.

The report keeps #992's schema and fields (so #994's report and #995's bundle accept it) with the
*real* match block, and adds ``checker_mode``, ``substituted_fields``, ``substituted_values``,
``substituted_diffs`` (each leaf that differs from #992's pin, e.g. ``topology.actor.cp`` 1 vs 2 for
row 53's CP1 cell) and ``upstream_checker``. It is a reduced-fixture cell on the GPU it ran on
(``checker_mode`` starts with that GPU, e.g. ``b200-`` or ``h100-``), never a 32xH200 result.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from tools.validation import kimi_k31_comparison as upstream

MODE = "b200-reduced-fixture-scope-substituted"
# Separate label: #992 also pins algorithm == score_centering ("Do not substitute a different
# native workload"). A loss-substituted cell is never written as a comparison check.
LOSS_MODE = "b200-reduced-fixture-scope-and-loss-substituted"


def cell_kind(native: dict[str, Any]) -> str:
    """``full-checkpoint`` when the cell ran #992's pinned Hub revision (row 53's 4 x 8 cell),
    else ``reduced-fixture``."""
    revision = native.get("match", {}).get("model_revision")
    return "full-checkpoint" if revision == upstream.MODEL_REV else "reduced-fixture"


def modes(native: dict[str, Any]) -> tuple[str, str]:
    """(scope mode, loss mode) labelled with the cell's real GPU (``topology.gpu``) and kind
    (:func:`cell_kind`); B200 reduced-fixture cells keep :data:`MODE` / :data:`LOSS_MODE`."""
    gpu = str(native.get("match", {}).get("topology", {}).get("gpu", "B200")).lower()
    kind = cell_kind(native)
    return (
        f"{gpu}-{kind}-scope-substituted",
        f"{gpu}-{kind}-scope-and-loss-substituted",
    )


PINNED_ALGORITHM = "score_centering"
SCOPE_TOPOLOGY = {
    "gpu": "H200",
    "nodes": 4,
    "gpus_per_node": 8,
    "actor": {"tp": 4, "pp": 4, "cp": 2, "ep": 8},
    "rollout": {"tp": 32, "ep": 32, "attention_dp": 4},
}
# placeholders for #992's inventory check; never copied into a report
IDENTITY_TOPOLOGY = {
    "gpu_actual": "H200",
    "gpu_nodes": [
        {
            "node_id": f"placeholder-{n}",
            "devices": [{"uuid": f"placeholder-{n}-{d}", "name": "H200"} for d in range(8)],
        }
        for n in range(4)
    ],
}
IDENTITY_FIELDS = ("topology.gpu_actual", "topology.gpu_nodes")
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
    if dotted == "algorithm":
        return PINNED_ALGORITHM
    return copy.deepcopy(_get({"topology": {**SCOPE_TOPOLOGY, **IDENTITY_TOPOLOGY}}, dotted))


def device_identity(native: dict[str, Any], strict: dict[str, Any]) -> str:
    """``matched`` or ``not recorded``; raises when the arms ran on different devices."""
    recorded = []
    for dotted in IDENTITY_FIELDS:
        key = dotted.split(".")[1]
        a, b = (run["match"]["topology"].get(key) for run in (native, strict))
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            raise ValueError(f"Unmatched scope field between arms: {dotted}")
        recorded.append(bool(a))
    return "matched" if all(recorded) else "not recorded"


def scope_diffs(match: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    """Every leaf of the substituted fields where the run differs from #992's pin, as
    ``{dotted: {"run": ..., "pinned": ...}}`` (e.g. ``topology.actor.cp``: 1 vs 2)."""
    diffs: dict[str, Any] = {}

    def walk(dotted: str, run: Any, pinned: Any) -> None:
        if isinstance(run, dict) and isinstance(pinned, dict):
            for key in sorted(set(run) | set(pinned)):
                walk(f"{dotted}.{key}", run.get(key), pinned.get(key))
        elif json.dumps(run, sort_keys=True) != json.dumps(pinned, sort_keys=True):
            diffs[dotted] = {"run": copy.deepcopy(run), "pinned": copy.deepcopy(pinned)}

    for dotted in fields:
        walk(dotted, _get(match, dotted), _scope_value(dotted))
    return diffs


CONDITIONS_ONLY = "kimi-k31.comparison-conditions-only.v1"
_PASSING_STRICT_PROVENANCE = {
    "actual_mode": "strict",
    "fallback_count": 0,
    "train_backend_ids": ["stub"],
    "rollout_backend_ids": ["stub"],
    "independent_logp": True,
}


def strict_provenance_failures(strict: dict[str, Any]) -> list[str]:
    """Every #992 strict-provenance check the strict manifest fails (#992 stops at the first)."""
    p = strict.get("provenance") or {}
    failures = []
    if p.get("actual_mode") != "strict":
        failures.append(f"actual_mode={p.get('actual_mode')!r}")
    if type(p.get("fallback_count")) is not int or p.get("fallback_count") != 0:
        failures.append(f"fallback_count={p.get('fallback_count')!r}")
    for key in ("train_backend_ids", "rollout_backend_ids"):
        ids = p.get(key)
        if (
            not isinstance(ids, list)
            or not ids
            or any(not isinstance(x, str) or not x for x in ids)
        ):
            failures.append(f"{key} empty")
    if p.get("independent_logp") is not True:
        failures.append("independent_logp is not true")
    return failures


def conditions_only(
    native: dict[str, Any], strict: dict[str, Any], substitute_loss: bool = False
) -> dict[str, Any]:
    """#992 with the strict provenance stubbed in a copy.

    Without ``substitute_loss``: only when provenance alone fails. With it, always (a
    loss-substituted cell is never a comparison check); ``strict_provenance.accepted`` then says
    whether the real strict provenance passes #992's checks.
    """
    failures = strict_provenance_failures(strict)
    if not failures and not substitute_loss:
        raise ValueError("strict provenance passes; use compare()")
    stubbed = copy.deepcopy(strict)
    stubbed["provenance"] = {**stubbed.get("provenance", {}), **_PASSING_STRICT_PROVENANCE}
    report = compare(native, stubbed, substitute_loss)  # raises on any other condition
    report["schema"] = CONDITIONS_ONLY
    report["strict_provenance"] = {
        "accepted": not failures,
        "failures": failures,
        "observed": copy.deepcopy(strict.get("provenance")),
    }
    if substitute_loss:
        report["acceptance"] = (
            f"conditions only (every #992 check, with algorithm {native['match']['algorithm']!r} "
            f"substituted for the pinned {PINNED_ALGORITHM!r}); NOT a #992 comparison check"
        )
    else:
        report["acceptance"] = (
            "conditions only (every #992 check except strict provenance); "
            "NOT a #992 comparison check"
        )
    return report


def compare(
    native: dict[str, Any], strict: dict[str, Any], substitute_loss: bool = False
) -> dict[str, Any]:
    fields = SCOPE_FIELDS + (("algorithm",) if substitute_loss else ())
    if substitute_loss and native["match"].get("algorithm") == PINNED_ALGORITHM:
        raise ValueError(f"--substitute-loss on a {PINNED_ALGORITHM} cell")
    try:
        verdict = upstream.compare(copy.deepcopy(native), copy.deepcopy(strict))
        upstream_result = {"result": "accepted", "report": verdict}
    except (ValueError, KeyError, TypeError) as exc:
        upstream_result = {"result": "rejected", "reason": f"{type(exc).__name__}: {exc}"}

    substituted: dict[str, Any] = {}
    for dotted in fields:
        a, b = _get(native["match"], dotted), _get(strict["match"], dotted)
        if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
            raise ValueError(f"Unmatched scope field between arms: {dotted}")
        substituted[dotted] = a
    identity = device_identity(native, strict)
    native_s, strict_s = copy.deepcopy(native), copy.deepcopy(strict)
    for run in (native_s, strict_s):
        for dotted in fields + IDENTITY_FIELDS:
            _set(run["match"], dotted, _scope_value(dotted))
    report = upstream.compare(native_s, strict_s)  # raises on any non-substituted condition
    report["match"] = copy.deepcopy(native["match"])
    report["checker_mode"] = modes(native)[1 if substitute_loss else 0]
    report["substituted_fields"] = list(fields)
    report["substituted_values"] = substituted
    report["device_identity"] = identity
    report["substituted_diffs"] = scope_diffs(native["match"], fields)
    report["upstream_checker"] = upstream_result
    report["acceptance"] = (
        upstream.compare.__module__ + f": conditions only, {native['match']['topology']['gpu']} "
        f"{cell_kind(native)} cell; "
        "numerical and performance evidence separate"
    )
    return report


def check(
    native: dict[str, Any], strict: dict[str, Any], substitute_loss: bool = False
) -> tuple[dict[str, Any], int]:
    """(record, exit code): 0 comparison check, 2 conditions-only, 1 labelled rejection.

    With ``substitute_loss`` the result is never a comparison check (exit 2 or 1).
    """
    if substitute_loss:
        try:
            return conditions_only(native, strict, substitute_loss=True), 2
        except (ValueError, KeyError, TypeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
        return _rejection(native, strict, reason, modes(native)[1]), 1
    try:
        return compare(native, strict), 0
    except (ValueError, KeyError, TypeError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
    if strict_provenance_failures(strict):
        try:
            record = conditions_only(native, strict)
            record["upstream_rejection"] = reason
            return record, 2
        except (ValueError, KeyError, TypeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
    return _rejection(native, strict, reason, modes(native)[0]), 1


def _rejection(
    native: dict[str, Any], strict: dict[str, Any], reason: str, mode: str
) -> dict[str, Any]:
    # a labelled rejection record, not a comparison-check: #994 / #995 must not accept it
    return {
        "schema": "kimi-k31.comparison-rejection.v1",
        "checker_mode": mode,
        "native_run_id": native.get("run_id"),
        "strict_run_id": strict.get("run_id"),
        "conditions_match": False,
        "reason": reason,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--native", type=Path, required=True)
    p.add_argument("--strict", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--substitute-loss",
        action="store_true",
        help=f"cell runs a loss other than the pinned {PINNED_ALGORITHM}: also substitute "
        f"'algorithm' ({LOSS_MODE}); always a conditions-only record, never a comparison check",
    )
    args = p.parse_args()
    native, strict = json.loads(args.native.read_text()), json.loads(args.strict.read_text())
    report, rc = check(native, strict, args.substitute_loss)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
