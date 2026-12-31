# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU-safe checks for the DSv4.1-1214 vision, routing and Engram ablation (#1125 row 19)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch
from torch import Tensor

IMAGE_ID = 129264
STAGES = ("patch_embed", *(f"block_{i:02d}" for i in range(32)), "vision_norm", "aligner")

# SHA-256 of the sorted JSON {tensor name: SHA-256 of raw tensor bytes} from
# the 1214 range reads. Independent of local safetensors header serialization.
PINS = {
    1: "3cfd4f247f05d76367c5e49eb9e953d6d9da8cf564c8c8e57b0cc7989ce01a86",
    7: "23de6f7b1366c46ca42ea42b6cad68c9e808b2b71bcb37cf80fcf804ff222920",
}


def require(ok, message: str) -> None:
    if not ok:
        raise ValueError(message)


def verify_subset(
    data: dict[str, Tensor], gates: int, manifest: dict | None, identity: dict
) -> str:
    require(gates in PINS, "expected one or seven released gates")
    if manifest is not None:
        require(manifest["revision"] == identity["hf_revision"], "wrong manifest revision")
        index = identity["verified_files"]["model.safetensors.index.json"]
        require(manifest["source_index_sha256"] == index["sha256"], "wrong source index")
    for i in range(gates):
        for name in ("weight", "bias", "bias_vl"):
            key = f"layers.{i}.ffn.gate.{name}"
            shape, dtype = (
                ((384, 5120), torch.bfloat16) if name == "weight" else ((384,), torch.float32)
            )
            require(key in data, f"missing {key}")
            require(data[key].shape == shape and data[key].dtype == dtype, f"invalid {key}")
    records = {}
    for key, x in data.items():
        raw = x.contiguous().view(torch.uint8).cpu().numpy()
        records[key] = hashlib.sha256(raw).hexdigest()
    if manifest is not None:
        expected = {k: v["sha256"] for s in manifest["shards"] for k, v in s["tensors"].items()}
        require(records == expected, "compact tensor manifest mismatch")
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    require(digest == PINS[gates], "unexpected 1214 tensor bytes")
    return digest


def check_layout(ids, types, images, count: int, device: torch.device) -> None:
    """Reconstruct every slot, including start, newline and end delimiters, before merge."""
    require(len(ids) == len(types) and len(ids) > 0, "bad token count")
    require(len(images) == count, "wrong image count")
    expected = [-1] * len(ids)
    end = 0
    for im in images:
        h, w = im.n_vit_h, im.n_vit_w
        require(h > 0 and w > 0 and im.sample_index == 0, "invalid grid or sample")
        p = im.patches
        require(p.device == device and p.dtype == torch.bfloat16, "wrong patch device or dtype")
        require(p.shape == (h * w, 3, 14, 14) and torch.isfinite(p).all(), "invalid patches")
        slots = [0] + ([1] * ((w + 2) // 3) + [2]) * ((h + 2) // 3) + [3]
        require(im.types.dtype == torch.long and im.types.tolist() == slots, "invalid slot types")
        require(end <= im.start <= len(ids) - len(slots), "unordered or invalid image span")
        end = im.start + len(slots)
        expected[im.start : end] = slots
    require(list(types) == expected, "token types disagree with spans")
    require([x == IMAGE_ID for x in ids] == [s >= 0 for s in types], "raw ID mask mismatch")


def bits(a: Tensor, b: Tensor, dtype=torch.bfloat16) -> Tensor:
    require(a.shape == b.shape and a.numel() > 0, "empty or unequal shapes")
    require(a.dtype == b.dtype == dtype and a.device == b.device, "dtype or device mismatch")
    require(torch.isfinite(a).all() and torch.isfinite(b).all(), "nonfinite observation")
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[dtype]
    return a.contiguous().view(view) != b.contiguous().view(view)


def compare_image(ref, other, h: int, w: int) -> dict:
    """Compare one logical image after undoing the physical packing order."""
    require(tuple(ref) == tuple(other) == (*STAGES, "merged"), "missing or reordered stage")
    rows, cols = (h + 2) // 3, (w + 2) // 3
    result = {}
    for name, a in ref.items():
        shape = (h * w, 1024)
        if name == "aligner":
            shape = (rows * cols, 5120)
        elif name == "merged":
            shape = (2 + rows * (cols + 1), 5120)
        require(a.shape == shape, f"invalid shape at {name}")
        delta = bits(a, other[name])
        result[name] = {"cells": a.numel(), "differing_cells": int(delta.sum())}
    return result


def first(mask: Tensor) -> int | None:
    pos = mask.nonzero()
    return int(pos[0, 0]) if pos.numel() else None


def drift(delta: Tensor) -> dict:
    rows = delta.reshape(len(delta), -1).any(1)
    return {
        "shape": list(delta.shape),
        "cells_changed": int(delta.sum()),
        "rows_changed": int(rows.sum()),
        "first_position": first(rows),
    }


@dataclass
class Route:
    logits: Tensor
    ids: Tensor
    weights: Tensor

    def check(self, n: int):
        require(self.logits.shape == (n, 384), "missing gate logits")
        require(self.ids.shape == self.weights.shape == (n, 6), "expected top six")
        require(self.ids.dtype == torch.int32, "wrong expert dtype")
        require(self.logits.dtype == self.weights.dtype == torch.float32, "route dtype")
        require(self.ids.device == self.weights.device == self.logits.device, "route device")
        require(((self.ids >= 0) & (self.ids < 384)).all(), "invalid expert")
        require((self.ids.sort(1).values.diff(dim=1) != 0).all(), "duplicate expert")


def compare_routes(a: Route, b: Route, image: Tensor) -> dict:
    require(image.ndim == 1 and image.dtype == torch.bool and image.numel(), "bad image mask")
    for r in (a, b):
        r.check(len(image))
    logits = bits(a.logits, b.logits, torch.float32)
    weights = bits(a.weights, b.weights, torch.float32)
    slots = a.ids != b.ids
    ordered = slots.any(1)
    members = (a.ids.sort(1).values != b.ids.sort(1).values).any(1)
    weighted = weights.any(1)
    result = {"logits": drift(logits)}
    for group, mask in (("image", image), ("text", ~image)):
        pos = first((ordered | weighted) & mask)
        result[group] = {
            "rows": int(mask.sum()),
            "ordered_rows": int((ordered & mask).sum()),
            "changed_slots": int(slots[mask].sum()),
            "membership_rows": int((members & mask).sum()),
            "order_only_rows": int((ordered & ~members & mask).sum()),
            "weight_rows": int((weighted & mask).sum()),
            "weight_slots": int(weights[mask].sum()),
            "weight_only_rows": int((weighted & ~ordered & mask).sum()),
            "first_position": pos,
        }
        if pos is not None:
            result[group]["first_top6"] = [
                {"ids": r.ids[pos].tolist(), "weights": r.weights[pos].tolist()} for r in (a, b)
            ]
    return result


@dataclass
class Scores:
    ids: Tensor
    positions: Tensor
    targets: Tensor
    logp: Tensor

    def check(self):
        require(self.ids.ndim == 1 and self.ids.dtype == torch.long, "invalid raw IDs")
        require(((self.ids >= 0) & (self.ids < 129280)).all(), "ID outside the vocabulary")
        text = self.ids != IMAGE_ID
        pos = (text[:-1] & text[1:]).nonzero().flatten()
        require(
            self.positions.dtype == torch.long and torch.equal(pos, self.positions), "target mask"
        )
        require(
            self.targets.dtype == torch.long and torch.equal(self.targets, self.ids[pos + 1]),
            "target mismatch",
        )
        require(len(pos) and pos.shape == self.logp.shape, "empty or incomplete logprobs")


def compare_scores(a: Scores, b: Scores) -> dict:
    a.check()
    b.check()
    require(torch.equal(a.ids, b.ids), "different raw IDs")
    delta = bits(a.logp, b.logp, torch.float32)
    error = (a.logp.double() - b.logp.double()).abs()
    return {
        "rows": len(delta),
        "mismatch": int(delta.sum()),
        "first_position": int(a.positions[delta][0]) if delta.any() else None,
        "mean_abs": float(error.mean()),
        "max_abs": float(error.max()),
    }


@dataclass
class Trace:
    scores: Scores
    routes: list[Route]
    streams: list[Tensor]
    hidden: Tensor
    hashes: Tensor
    gate_in: Tensor
    gate_out: Tensor


def compare(a: Trace, b: Trace) -> dict:
    """Compare actual execution order. Keep logprob denominators separate from route rows."""
    logp = compare_scores(a.scores, b.scores)
    image = a.scores.ids == IMAGE_ID
    n = len(image)
    for t in (a, b):
        require(len(t.routes) == len(t.streams) == 7, "missing layer observations")
        require(t.hidden.shape == (n, 5120), "invalid hidden")
        require(all(x.shape == (n, 4, 5120) for x in t.streams), "invalid streams")
        require(t.hashes.shape == (n, 1, 24) and t.hashes.dtype == torch.long, "invalid hashes")
        require(not bits(t.streams[0], t.gate_in).any(), "unexpected L1 gate input")
        require(t.gate_out.shape == t.gate_in.shape, "invalid L1 gate output")
    layers = []
    first_stream = None
    for layer in range(7):
        routes = compare_routes(a.routes[layer], b.routes[layer], image)
        streams = drift(bits(a.streams[layer], b.streams[layer]))
        if first_stream is None and streams["rows_changed"]:
            first_stream = {"layer": layer, "position": streams["first_position"]}
        layers.append({"layer": layer, "route": routes, "streams": streams})

    hashes = a.hashes != b.hashes
    output = bits(a.gate_out, b.gate_out)
    post = []
    for end in (image[:-1] & ~image[1:]).nonzero().flatten().tolist():
        for p in range(end + 1, min(n, end + 4)):
            if image[p]:
                break
            post.append(
                {
                    "position": p,
                    "changed_hashes": int(hashes[p].sum()),
                    "changed_gate_cells": int(output[p].sum()),
                }
            )
    return {
        "layers": layers,
        "first_stream": first_stream,
        "engram_l1": {
            "hashes": drift(hashes),
            "input": drift(bits(a.gate_in, b.gate_in)),
            "output": drift(output),
            "post_image": post,
            "image_rows_modified": int(
                (bits(b.gate_in, b.gate_out).flatten(1).any(1) & image).sum()
            ),
            "image_rows_changed": int((output.flatten(1).any(1) & image).sum()),
            "text_rows_changed": int((output.flatten(1).any(1) & ~image).sum()),
        },
        "hidden": drift(bits(a.hidden, b.hidden)),
        "logp": logp,
    }


def verify(row: dict, control: str, layer: int | None = None) -> None:
    """Check causality at the intervention. Downstream score drift is measured independently."""
    require(
        control
        in (
            "repeat",
            "restored",
            "text_only",
            "chunked",
            "text_bias",
            "gate_on_images",
            "allow_history",
        ),
        "unknown control",
    )
    bias = control == "text_bias"
    gate = control == "gate_on_images"
    history = control == "allow_history"
    require((layer in range(7)) if bias else layer is None, "wrong intervention layer")
    strict = not (bias or gate or history)
    start = layer if layer is not None else (7 if strict else 1)
    require(len(row["layers"]) == 7, "missing route evidence")
    for i, data in enumerate(row["layers"]):
        route = data["route"]
        require(data["layer"] == i, "layer order")
        if i < start or (bias and i == start):
            require(not route["logits"]["rows_changed"], f"L{i} unequal gate inputs")
            require(route["text"]["first_position"] is None, f"L{i} changed text routes")
            if i < start:
                require(route["image"]["first_position"] is None, f"L{i} changed image routes")
                require(not data["streams"]["rows_changed"], f"L{i} stream drift")
            else:
                require(route["image"]["ordered_rows"] > 0, f"L{i} bias change undetected")
    eg = row["engram_l1"]
    require(bool(eg["hashes"]["rows_changed"]) == history, "unexpected history behavior")
    require(bool(eg["image_rows_modified"]) == gate, "incorrect Engram image gate")
    if not (bias and layer == 0):
        require(not eg["input"]["rows_changed"], "Engram inputs diverged")
        require(bool(eg["text_rows_changed"]) == history, "unexpected Engram text change")
        require(bool(eg["image_rows_changed"]) == gate, "unexpected Engram image change")
    if history:
        post = eg["post_image"]
        require(post and all(p["changed_hashes"] for p in post), "post-image history undetected")
        require(eg["output"]["first_position"] == post[0]["position"], "wrong history onset")
        require(
            eg["text_rows_changed"] == sum(p["changed_gate_cells"] > 0 for p in post),
            "Engram changed text outside the post-image window",
        )
    if strict:
        require(row["first_stream"] is None and not row["hidden"]["rows_changed"], "hidden drift")
        lp = row["logp"]
        require(
            lp["rows"] > 0 and lp["mismatch"] == lp["mean_abs"] == lp["max_abs"] == 0,
            "selected logprob drift",
        )
    else:
        first_stream = row["first_stream"]
        require(
            first_stream is not None and first_stream["layer"] == start,
            "undetected or mislocalized intervention",
        )
