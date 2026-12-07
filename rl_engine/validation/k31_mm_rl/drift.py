# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stage-aware first-drift localisation of the item-60 chain: (stage, layer, op, token, element).

Stages in program order: ``vision`` (per-image ViT stage records of #973: patch_embed, layer0..26,
final_norm, projector), ``merge`` (merged embedding rows, position ids, labels / loss mask),
``chain`` (every op boundary of the 4-layer chain, item 27 / #966 fingerprints) and ``logp`` (the
selected-token logp). The first stage with any difference gives the reported drift; later stages
are listed so the growth down the pipeline is visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import torch
from torch import Tensor

from rl_engine.validation.k31_chain.boundaries import BoundaryStore, compare_stores, locate_row
from rl_engine.validation.k31_mm_rl.vision import Records
from rl_engine.validation.k31_vision.moonvit_trace import compare_records


@dataclass
class Artifacts:
    """Everything one side (rollout or trainer) produced for a set of canonical rows."""

    store: Optional[BoundaryStore] = None
    logp: Optional[Tensor] = None  # [total] fp32 canonical (0 where not computed)
    logp_rows: Optional[Tensor] = None  # bool [total] rows with a logp
    emb: Optional[Tensor] = None  # [total, H] merged embeddings (canonical rows)
    filled: Optional[Tensor] = None  # bool [total]
    pos: Optional[Tensor] = None  # int32 [total] position ids
    labels: Optional[Tensor] = None  # int64 [total] RL labels
    feats: Dict[int, Tensor] = field(default_factory=dict)
    records: Records = field(default_factory=dict)


def _bits(t: Tensor) -> Tensor:
    dt = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()]
    return t.contiguous().view(dt)


def _first_row_diff(a: Tensor, b: Tensor, valid: Tensor) -> Optional[dict]:
    ne = _bits(a) != _bits(b)
    if ne.dim() > 1:
        ne = ne.reshape(ne.shape[0], -1).any(1)
    bad = ne & valid
    n = int(bad.sum())
    if n == 0:
        return None
    row = int(torch.nonzero(bad)[0])
    ra, rb = a[row], b[row]
    flat = int(torch.nonzero((_bits(ra) != _bits(rb)).reshape(-1))[0])
    elem = (
        tuple(int(i) for i in torch.unravel_index(torch.tensor(flat), ra.shape)) if ra.dim() else ()
    )
    return {
        "row": row, "element": elem, "value_a": float(ra.reshape(-1)[flat].float()),
        "value_b": float(rb.reshape(-1)[flat].float()), "mismatch_rows": n,
        "valid_rows": int(valid.sum()),
    }  # fmt: skip


def compare_artifacts(
    a: Artifacts, b: Artifacts, cu: Sequence[int], image_names: Optional[Dict[int, str]] = None
) -> dict:
    """Compare two sides; ``bitwise_zero`` iff every stage is identical."""
    out: dict = {"stages": {}, "first_drift": None}

    def note(stage: str, info: dict) -> None:
        out["stages"][stage] = info
        if out["first_drift"] is None and not info["bitwise_zero"]:
            name = "merge" if stage.startswith("merge") else stage
            out["first_drift"] = {"stage": name, **info["first"]}

    # ---- vision -------------------------------------------------------------------------
    if a.records and b.records:
        keys = sorted(set(a.records) & set(b.records))
        cmp = compare_records(a.records, b.records, keys)
        first = None
        for k in keys:
            e = cmp["per_image"][k]
            if e["divergent_stages"]:
                fd = e["first_divergence"]
                first = {
                    "layer": e["first_divergent_stage"], "op": "vit", "image": k,
                    "image_name": (image_names or {}).get(k), "token": None,
                    "element": fd.get("element"), "detail": fd,
                }  # fmt: skip
                break
        note("vision", {
            "bitwise_zero": first is None, "images": len(keys),
            "divergent_stage_images": cmp["divergent_stage_images"], "first": first,
        })  # fmt: skip
    if a.feats and b.feats:
        keys = sorted(set(a.feats) & set(b.feats))
        bad = [k for k in keys if not _eq(a.feats[k], b.feats[k])]
        out["stages"]["vision_features"] = {"bitwise_zero": not bad, "images": len(keys),
                                            "differing_images": bad}  # fmt: skip
        if bad and out["first_drift"] is None:
            k = bad[0]
            fa, fb = a.feats[k], b.feats[k]
            d = _first_row_diff(fa, fb, torch.ones(fa.shape[0], dtype=torch.bool, device=fa.device))
            out["first_drift"] = {"stage": "vision", "layer": "features", "op": "projector",
                                  "image": k, "token": d["row"], "element": d["element"],
                                  "detail": d}  # fmt: skip
    # ---- merge --------------------------------------------------------------------------
    if a.emb is not None and b.emb is not None:
        valid = a.filled & b.filled
        d = _first_row_diff(a.emb, b.emb, valid)
        first = None
        if d is not None:
            req, pos = locate_row(cu, d["row"])
            first = {"layer": -1, "op": "merged_embedding", "token": d["row"], "request": req,
                     "pos_in_request": pos, "element": d["element"], "detail": d}  # fmt: skip
        note("merge", {"bitwise_zero": first is None, "rows": int(valid.sum()), "first": first})
    for nm, ta, tb in (("positions", a.pos, b.pos), ("labels", a.labels, b.labels)):
        if ta is None or tb is None:
            continue
        valid = a.filled & b.filled
        d = _first_row_diff(ta, tb, valid)
        first = None
        if d is not None:
            req, pos = locate_row(cu, d["row"])
            first = {"layer": -1, "op": nm, "token": d["row"], "request": req,
                     "pos_in_request": pos, "element": d["element"], "detail": d}  # fmt: skip
        note("merge_" + nm, {"bitwise_zero": first is None, "rows": int(valid.sum()),
                             "first": first})  # fmt: skip
    # ---- chain + logp ---------------------------------------------------------------------
    if a.store is not None and b.store is not None:
        rep = compare_stores(a.store, b.store, cu)
        chain_first = None
        logp_first = None
        if rep.first is not None:
            f = rep.first
            rec = {
                "layer": f.layer, "op": f.name, "group": f.group, "token": f.row,
                "request": f.request, "pos_in_request": f.pos_in_request,
                "element": f.element, "value_a": f.value_a, "value_b": f.value_b,
                "mismatch_rows": f.mismatch_rows,
            }  # fmt: skip
            if f.name == "logp":
                logp_first = rec
            else:
                chain_first = rec
        note("chain", {"bitwise_zero": chain_first is None, "first": chain_first,
                       "compared": rep.compared, "identical": rep.identical,
                       "growth": rep.growth[:12]})  # fmt: skip
        logp_bad = any(g["name"] == "logp" for g in rep.growth)
        note("logp", {"bitwise_zero": not logp_bad,
                      "first": logp_first if logp_first is not None else (
                          {"layer": -1, "op": "logp", "token": None, "element": None}
                          if logp_bad else None)})  # fmt: skip
    if a.logp is not None and b.logp is not None:
        valid = a.logp_rows & b.logp_rows
        d = _first_row_diff(a.logp.reshape(-1, 1), b.logp.reshape(-1, 1), valid)
        out["stages"]["logp_selected"] = {"bitwise_zero": d is None, "rows": int(valid.sum()),
                                          "max_abs_diff": float(
                                              (a.logp - b.logp).abs()[valid].max()
                                          )
                                          if int(valid.sum()) else 0.0}  # fmt: skip
        if d is not None and out["first_drift"] is None:
            req, pos = locate_row(cu, d["row"])
            out["first_drift"] = {"stage": "logp", "layer": -1, "op": "logp", "token": d["row"],
                                  "request": req, "pos_in_request": pos, "element": d["element"],
                                  "detail": d}  # fmt: skip
    out["bitwise_zero"] = out["first_drift"] is None
    return out


def _eq(a: Tensor, b: Tensor) -> bool:
    return a.shape == b.shape and bool(torch.equal(_bits(a), _bits(b)))


def stage_cell(report: dict) -> Optional[tuple]:
    """(stage, layer, op) of the first drift, or None."""
    f = report.get("first_drift")
    return None if f is None else (f["stage"], f["layer"], f["op"])
