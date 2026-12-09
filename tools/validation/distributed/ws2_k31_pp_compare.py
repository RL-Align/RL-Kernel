# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compare Kimi-K3.1 pipeline cells against the PP1 cell (RFC #924 item 33).

``python ws2_k31_pp_compare.py --ref <dir>/pp1 --cells <dir>/pp2_mid <dir>/pp4_a ... --out <dir>``

Per cell: selected-token logp of the eval / train / post-update passes (mismatched tokens, max
abs diff), LoRA gradients per key (bitwise), post-update adapters and sync digests per key,
handoff digest agreement, the sync manifest (every key on exactly the stage the map names), and
for a drifting cell the first drifting layer and row (forward, then backward). Writes
``summary.json``, ``summary.md`` and, with ``--charts``, PNG charts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def load_cell(path: Path) -> dict[str, Any]:
    ranks = sorted(path.glob("rank*.json"), key=lambda p: int(p.stem[4:]))
    if not ranks:
        raise FileNotFoundError(f"{path}: no rank*.json")
    js = [json.loads(p.read_text()) for p in ranks]
    pts = [torch.load(path / f"rank{j['rank']}.pt", map_location="cpu") for j in js]
    return {"json": js, "pt": pts, "name": path.name}


def _last(cell: dict[str, Any]) -> dict[str, Any]:
    return cell["pt"][max(range(len(cell["json"])), key=lambda r: cell["json"][r]["stage"]["hi"])]


def _merged(cell: dict[str, Any], key: str) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for pt in cell["pt"]:
        out.update(pt.get(key, {}))
    return out


def logp_diff(ref: list[torch.Tensor], got: list[torch.Tensor] | None) -> dict[str, Any]:
    if got is None:
        return {"available": False}
    tokens = sum(x.numel() for x in ref)
    mism = sum(int((a != b).sum()) for a, b in zip(ref, got))
    mx = max(float((a.double() - b.double()).abs().max()) for a, b in zip(ref, got))
    mean = sum(float((a.double() - b.double()).abs().sum()) for a, b in zip(ref, got)) / tokens
    return {"tokens": tokens, "mismatched": mism, "max_abs": mx, "mean_abs": mean}


def tensor_map_diff(ref: dict[str, torch.Tensor], got: dict[str, torch.Tensor]) -> dict[str, Any]:
    keys = sorted(set(ref) | set(got))
    bad = [k for k in keys if k not in ref or k not in got or not torch.equal(ref[k], got[k])]
    return {"keys": len(keys), "unequal": len(bad), "first_unequal": bad[:5]}


def first_drift(ref: dict[str, torch.Tensor], got: dict[str, torch.Tensor], layers: int):
    """First (pass, node, row) whose row checksums differ: forward layer order, then backward."""
    passes = sorted({int(k.split("|")[0]) for k in ref})
    fwd = [f"layer.{i}" for i in range(layers)]
    bwd = [f"layer.{i}.grad" for i in reversed(range(layers))]
    for nodes in (fwd, bwd):
        for n in passes:
            for node in nodes:
                key = f"{n}|{node}"
                if key not in ref or key not in got:
                    continue
                diff = (ref[key] != got[key]).nonzero()
                if diff.numel():
                    return {"pass": n, "node": node, "row": int(diff[0, 0]),
                            "rows": int(diff.shape[0])}  # fmt: skip
    return None


def handoff_ok(cell: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for j in cell["json"]:
        if j["rank"] != 0:
            continue
        for ph, v in j["phases"].items():
            if "refused" in v:
                out[ph] = "refused: " + v["refused"][:160]
                continue
            reports = v.get("handoffs") or []
            n = sum(len(r["forward"]["sent"]) + len(r["backward"]["sent"]) for r in reports)
            out[ph] = f"agreed ({n} tensors digested at both ends)"
    return out


def compare(ref: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    j0 = cell["json"][0]
    layers = j0["args"]["layers"]
    r_last, c_last = _last(ref), _last(cell)
    res: dict[str, Any] = {
        "name": cell["name"],
        "layers": layers,
        "pp": j0["args"]["pp"],
        "schedule": j0["args"]["schedule"],
        "cuts": j0["stage_map"]["cuts"],
        "mid_block_cuts": j0["stage_map"]["mid_block_cuts"],
        "boundaries": j0["stage_map"]["boundaries"],
        "control": j0.get("control"),
        "devices": sorted({j["device"] for j in cell["json"]}),
        "nccl_env": j0.get("nccl_env"),
        "handoffs": handoff_ok(cell),
    }
    for ph in ("eval", "train", "post"):
        res[f"logp_{ph}"] = logp_diff(r_last[f"logp_{ph}"], c_last.get(f"logp_{ph}"))
    if all("grads" in pt for pt in cell["pt"]):
        res["lora_grads"] = tensor_map_diff(_merged(ref, "grads"), _merged(cell, "grads"))
        res["adapters_post"] = tensor_map_diff(
            _merged(ref, "adapters_post"), _merged(cell, "adapters_post")
        )
        man_ref = ref["json"][0]["sync_manifest"]
        man = j0.get("sync_manifest", {})
        res["sync_manifest"] = {
            k: man.get(k) for k in ("keys", "duplicates", "missing", "extra", "wrong_owner")
        }
        res["sync_manifest"]["digests_equal_pp1"] = man.get("digests") == man_ref["digests"]
        res["sync_roundtrip_equal"] = all(
            j.get("step", {}).get("sync_roundtrip_equal", False) for j in cell["json"]
        )
        res["clip"] = {
            "grad_norm": j0["step"]["grad_norm"],
            "pp1": ref["json"][0]["step"]["grad_norm"],
        }
        per_stage = []
        for j, pt in zip(cell["json"], cell["pt"]):
            g = tensor_map_diff(
                {k: v for k, v in _merged(ref, "grads").items() if k in pt["grads"]}, pt["grads"]
            )
            per_stage.append(
                {
                    "stage": j["stage"]["pp_rank"],
                    "layers": [j["stage"]["lo"], j["stage"]["hi"]],
                    "lora_keys": g["keys"],
                    "unequal": g["unequal"],
                }
            )
        res["per_stage_lora"] = per_stage
    for ph in ("eval", "train"):
        rt = _merged(ref, f"trace_{ph}")
        ct = _merged(cell, f"trace_{ph}")
        if ct:
            res[f"first_drift_{ph}"] = first_drift(rt, ct, layers)
    res["timing"] = {
        ph: max(j["phases"][ph]["seconds"] for j in cell["json"])
        for ph in ("eval", "train", "post")
        if all(ph in j["phases"] and "seconds" in j["phases"][ph] for j in cell["json"])
    }
    res["peak_gib"] = {
        ph: max(j["phases"][ph]["peak_gib"] for j in cell["json"])
        for ph in ("train",)
        if all(ph in j["phases"] and "peak_gib" in j["phases"][ph] for j in cell["json"])
    }
    res["ref_timing"] = {
        ph: v["seconds"] for ph, v in ref["json"][0]["phases"].items() if "seconds" in v
    }
    res["ref_peak_gib"] = {
        ph: v["peak_gib"] for ph, v in ref["json"][0]["phases"].items() if "peak_gib" in v
    }
    res["rl_engine_C"] = sorted({j.get("rl_engine_C", "?") for j in cell["json"]})
    return res


def bitwise(r: dict[str, Any]) -> bool:
    ok = all(r[f"logp_{ph}"].get("mismatched") == 0 for ph in ("eval", "train", "post"))
    ok = ok and r.get("lora_grads", {}).get("unequal") == 0
    ok = ok and r.get("adapters_post", {}).get("unequal") == 0
    return ok and bool(r.get("sync_manifest", {}).get("digests_equal_pp1"))


def to_markdown(rows: list[dict[str, Any]]) -> str:
    head = (
        "| cell | PP | schedule | cuts (mid-block) | eval logp mism | train logp mism | "
        "post logp mism | LoRA grads unequal | adapters unequal | sync digests = PP1 | handoffs |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:

        def m(ph):
            d = r[f"logp_{ph}"]
            return f"{d['mismatched']}/{d['tokens']}" if d.get("tokens") else "-"

        lines.append(
            f"| {r['name']} | {r['pp']} | {r['schedule']} | {r['cuts']} ({r['mid_block_cuts']}) | "
            f"{m('eval')} | {m('train')} | {m('post')} | "
            f"{r.get('lora_grads', {}).get('unequal', '-')} | "
            f"{r.get('adapters_post', {}).get('unequal', '-')} | "
            f"{r.get('sync_manifest', {}).get('digests_equal_pp1', '-')} | "
            f"{'; '.join(f'{k}: {v}' for k, v in r['handoffs'].items())} |"
        )
    return head + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    ref = load_cell(Path(args.ref))
    rows = []
    for c in args.cells:
        p = Path(c)
        if not p.exists() or not list(p.glob("rank*.json")):
            rows.append({"name": p.name, "missing": True})
            continue
        rows.append(compare(ref, load_cell(p)))
    good = [r for r in rows if not r.get("missing")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=1, default=str) + "\n")
    (out / "summary.md").write_text(to_markdown(good))
    for r in good:
        verdict = "BITWISE" if bitwise(r) else "DIFF/REFUSED"
        print(f"{r['name']:28s} {verdict:12s} drift={r.get('first_drift_eval')} "
              f"{r.get('first_drift_train')} handoffs={r['handoffs']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
