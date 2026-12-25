# SPDX-License-Identifier: Apache-2.0
"""The launcher's run directory in the M2 referee's layout (rehearsal-L16 finding 5, REVIEW R5).

``python -m rl_engine.integrations.orchestrators.miles.muse_glimmer.m2_layout bridge <RUN>`` writes, next to the
launcher's own evidence (``gate/``, ``readback/``, ``dump/``, ``bundle_gate.jsonl``):

* ``<RUN>/events`` -> ``dump/events``, ``<RUN>/rollout`` -> ``dump/rollout_data``, ``<RUN>/rollout_engine.log`` ->
  ``train.log`` (the SGLang server log lines, ``#running-req``), the names ``probes/m2/m2_controls.sh`` passes;
* ``<RUN>/m2/metrics.jsonl``: one flat line per rollout step (``rollout/step`` = Miles' 0-based rollout id, so
  ``--step-offset 1`` as for Miles' own events) with the ``rlk/*`` keys ``probes/m2/nc_gate.py`` reads
  (``KEYS``): ``rlk/gate/{mismatch_count,k3,compared_tokens,mismatch_positions,selftest_k,selftest_positions,
  compared_lengths}``, ``rlk/adapter_sha256`` (trainer export after the step, L1 ``adapter_sha256``),
  ``rlk/rollout_adapter_sha256`` (the adapter SGLang's slots held while the step was generated, from the in-loop
  ack) and ``rlk/strict_marker``;
* ``<RUN>/m2/bundle_gate.jsonl``: the bundle gate's own per-check records in nc_gate's schema
  (``{"step": k, "check": sync|bitwise|marker|digest, "ok": bool}``, 1-based), evaluated from the in-loop gate
  records, the rollout markers and the trainer exports (never from the referee's recomputation);
* ``<RUN>/m2/initial_digest`` (export 0), ``<RUN>/m2/judged_steps`` and ``<RUN>/m2/events`` (Miles' events cut to
  the judged steps: the trainer export after the final trained step does not exist at the pin, so a run of J+1
  trained steps is judged on its first J).

``offline-ncc <RUN> --k K``: NC-C offline on the saved per-step FP32 logprob tensors (Miles
``dump/train_data/<rollout>_0.pt``: the trainer's no-grad ``log_probs`` and the rollout's ``rollout_log_probs``
per sample, loss masks): an independent recount (int32 views, nonfinite = mismatch, FP64 k3) and the gate's
self-test flips (``gate.selftest_positions``, never response position 0) applied to the same tensors: every sample
must then show exactly its flips, k3 != 0, no position 0.

Fail closed: a step without gate records, a missing export, an unreadable record -> raise.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any


class LayoutError(RuntimeError):
    pass


def _jsonl(pattern: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _link(run: Path, name: str, target: str) -> None:
    p = run / name
    if p.is_symlink() or p.exists():
        if p.is_symlink() and os.readlink(p) == target:
            return
        raise LayoutError(f"{p} exists and is not the link to {target}")
    p.symlink_to(target)


def _marker(run: Path) -> str:
    rows = [r for r in _jsonl(str(run / "readback" / "sglang-gpu*.jsonl"))
            if r.get("kind") != "lora_install" and "model_module" in r]
    if not rows:
        return "native:no-rollout-forward-record"
    strict = {bool(r.get("strict_marker")) for r in rows}
    mods = sorted({str(r["model_module"]) for r in rows})
    if strict == {True}:
        return "strict:" + ",".join(mods)
    return "native:" + ",".join(mods)


def bridge(run: Path) -> dict[str, Any]:
    run = run.resolve()
    for name, target in (("events", "dump/events"), ("rollout", "dump/rollout_data"), ("rollout_engine.log", "train.log")):
        if (run / target).exists():
            _link(run, name, target)
    gate = _jsonl(str(run / "gate" / "gate-rank*.jsonl"))
    if not gate:
        raise LayoutError(f"{run}/gate: no gate records")
    exports = _jsonl(str(run / "readback" / "adapter-trainer-rank0.jsonl"))
    by_index = {int(e["export_index"]): e for e in exports}
    if 0 not in by_index:
        raise LayoutError("no initial adapter export (export_index 0)")
    grad = {}
    for row in _jsonl(str(run / "dump" / "events" / "*.jsonl")):
        m = row.get("metrics") if isinstance(row.get("metrics"), dict) else None
        if m and "train/grad_norm" in m and "rollout/step" in m:
            grad[int(m["rollout/step"])] = float(m["train/grad_norm"])
    marker = _marker(run)
    steps: dict[int, list[dict[str, Any]]] = {}
    for g in gate:
        steps.setdefault(int(g["rollout_id"]), []).append(g)
    # Miles syncs weights before each rollout only (train.py:156: no update after the last rollout unless an eval
    # is due), so the trainer export after the LAST trained step does not exist: the referee judges the steps
    # 1..J whose export exists (J = trained steps - 1 with the launcher's --steps J+1); the trailing step is
    # still gated by the launcher's own verdict
    judge = 0
    while judge in steps and (judge + 1) in by_index and by_index[judge + 1].get("rollout_id") == judge:
        judge += 1
    if judge == 0:
        raise LayoutError("no rollout step with a trainer export after it (run --steps >= 2)")
    if sorted(steps) != list(range(len(steps))):
        raise LayoutError(f"gate records cover rollout ids {sorted(steps)} (gap)")
    trailing = [rid for rid in sorted(steps) if rid >= judge]
    if trailing != list(range(judge, len(steps))) or len(trailing) > 1:
        raise LayoutError(f"rollouts {trailing} lack the export after them (only the final one may)")
    ev_out = run / "m2" / "events"
    ev_out.mkdir(parents=True, exist_ok=True)
    for path in sorted(glob.glob(str(run / "dump" / "events" / "*.jsonl"))):
        with open(ev_out / Path(path).name, "w") as fh:
            for line in open(path):
                if not line.strip():
                    continue
                o = json.loads(line)
                m = o.get("metrics") if isinstance(o.get("metrics"), dict) else o
                st = next((m[key] for key in ("rollout/step", "train/step", "step") if key in m), None)
                if st is None or int(st) < judge:
                    fh.write(line if line.endswith("\n") else line + "\n")
    ro_out = run / "m2" / "rollout"
    ro_out.mkdir(exist_ok=True)
    for rid in range(judge):
        src = run / "dump" / "rollout_data" / f"{rid}.pt"
        if src.exists() and not (ro_out / src.name).exists():
            (ro_out / src.name).symlink_to(src)
    lines, brecs = [], []
    for rid in [r for r in sorted(steps) if r < judge]:
        # the gate numbers microbatches per (rollout, DP rank) (gate.py _COUNTER): under FSDP2 DP-N every rank
        # writes microbatch 0..m_r-1 to gate-rank<r>.jsonl, so order rank-major and check each rank's numbering
        # (a global 0..n-1 check fails every DP > 1 run: the 8x DP4 smoke would never reach a verdict)
        mbs = sorted(steps[rid], key=lambda g: (int(g.get("rank", 0)), int(g["microbatch"])))
        per_rank: dict[int, list[int]] = {}
        for g in mbs:
            per_rank.setdefault(int(g.get("rank", 0)), []).append(int(g["microbatch"]))
        if sorted(per_rank) != list(range(len(per_rank))):
            raise LayoutError(f"rollout {rid}: gate records from DP ranks {sorted(per_rank)} (gap)")
        for r, nums in per_rank.items():
            if nums != list(range(len(nums))):
                raise LayoutError(f"rollout {rid} rank {r}: microbatch numbering {nums} has gaps/duplicates")
        lens, mpos, spos, seq = [], [], [], 0
        for g in mbs:
            sl = [int(x) for x in g.get("sample_lengths") or []]
            if "mismatch_positions" not in g or len(sl) != int(g["samples"]):
                raise LayoutError(f"rollout {rid} mb {g['microbatch']}: record lacks mismatch_positions/sample_lengths "
                                  "(gate before M2 layout)")

            def pair(i: int, sl: list[int] = sl, base: int = seq) -> list[int]:
                for s, n in enumerate(sl):
                    if i < n:
                        return [base + s, i]
                    i -= n
                raise LayoutError(f"rollout {rid}: position {i} outside the microbatch")

            mpos += [pair(int(i)) for i in g["mismatch_positions"]]
            spos += [pair(int(i)) for i in g.get("selftest_positions") or []]
            lens += sl
            seq += len(sl)
        mism = sum(int(g["mismatches"]) for g in mbs)
        if len(mpos) != mism and mism <= 256:
            raise LayoutError(f"rollout {rid}: {len(mpos)} logged positions for {mism} mismatches")
        slots = sorted({str(g.get("rollout_slot_sha256")) for g in mbs})
        export = by_index.get(rid + 1)
        if export is None or export.get("rollout_id") != rid:
            raise LayoutError(f"rollout {rid}: no trainer export after the step (export_index {rid + 1})")
        k3 = sum(float(g["k3_sum"]) for g in mbs)
        ks = sorted({int(g.get("selftest_k") or 0) for g in mbs})
        line = {
            "rollout/step": rid,
            "rlk/gate/mismatch_count": mism,
            "rlk/gate/nonfinite": sum(int(g["nonfinite"]) for g in mbs),
            "rlk/gate/k3": k3,
            "rlk/gate/compared_tokens": sum(int(g["tokens"]) for g in mbs),
            "rlk/gate/microbatches": len(mbs),
            "rlk/gate/mismatch_positions": mpos if mism <= 256 * len(mbs) else None,
            "rlk/gate/compared_lengths": lens,
            "rlk/adapter_sha256": export["sha256"],
            "rlk/rollout_adapter_sha256": slots[0] if len(slots) == 1 else "mixed:" + ",".join(slots),
            "rlk/strict_marker": marker,
        }
        if ks != [0]:
            # the gate flips k positions per MICROBATCH; nc_gate's k is the step's flip count (its signature: exactly
            # k mismatches per step, at exactly the flipped positions)
            line["rlk/gate/selftest_k"] = len(spos)
            line["rlk/gate/selftest_k_per_microbatch"] = ks[0] if len(ks) == 1 else ks
            line["rlk/gate/selftest_positions"] = spos
        lines.append(line)
        k = rid + 1
        prev = by_index.get(rid)
        # the bundle gate's own checks (its in-loop records / markers / exports), 1-based
        bitwise_ok = all(int(g["mismatches"]) == 0 and int(g["nonfinite"]) == 0 and float(g["k3_sum"]) == 0.0
                         for g in mbs)
        sync_ok = all(g.get("adapter_ack") is True for g in mbs) and len(slots) == 1 and prev is not None \
            and slots[0] == prev["sha256"]
        gn = grad.get(rid)
        changed = prev is not None and export["sha256"] != prev["sha256"]
        digest_ok = None if gn is None else (changed if gn > 0 else True)
        brecs += [
            {"step": k, "check": "bitwise", "ok": bitwise_ok, "detail": {"mismatches": mism, "k3": k3}},
            {"step": k, "check": "sync", "ok": sync_ok,
             "detail": {"slots": slots, "expected": None if prev is None else prev["sha256"]}},
            {"step": k, "check": "marker", "ok": marker.startswith("strict:"), "detail": {"marker": marker}},
            {"step": k, "check": "digest", "ok": digest_ok,
             "detail": {"grad_norm": gn, "export": export["sha256"], "prev": None if prev is None else prev["sha256"]}},
        ]
    out = run / "m2"
    out.mkdir(exist_ok=True)
    with open(out / "metrics.jsonl", "w") as fh:
        for line in lines:
            fh.write(json.dumps(line) + "\n")
    with open(out / "bundle_gate.jsonl", "w") as fh:
        for r in brecs:
            fh.write(json.dumps(r) + "\n")
    (out / "initial_digest").write_text(by_index[0]["sha256"] + "\n")
    (out / "judged_steps").write_text(f"{judge}\n")
    # the observe-mode gate's exit code as nc_gate means it (non-zero iff one of its own checks failed); the
    # launcher's bundle_gate.rc is the run verdict instead (0 for PASS-AS-CONTROL)
    bad = [r for r in brecs if r["ok"] is not True]
    (out / "bundle_gate.rc").write_text("1\n" if bad else "0\n")
    return {"steps": len(lines), "judged": judge, "trailing_unjudged_rollouts": trailing, "marker": marker,
            "initial": by_index[0]["sha256"],
            "bundle_fail": [(r["step"], r["check"]) for r in brecs if r["ok"] is False]}


def offline_ncc(run: Path, k: int) -> dict[str, Any]:
    import torch

    from rl_engine.integrations.common.logprob_gate import compare_logprobs
    from rl_engine.integrations.orchestrators.miles.gate import _flip_lsb, selftest_positions

    # Miles writes one file per DP rank, <rollout_id>_<rank>.pt (save_debug_train_data_for_rank): under FSDP2 DP-N
    # each rank holds only its slice, so every rank's file is checked (rank 0 alone covers 1/N of the samples)
    by_rid: dict[int, dict[int, str]] = {}
    for path in glob.glob(str(run / "dump" / "train_data" / "*_*.pt")):
        rid_s, _, rank_s = Path(path).stem.partition("_")
        if rid_s.isdigit() and rank_s.isdigit():
            by_rid.setdefault(int(rid_s), {})[int(rank_s)] = path
    if not by_rid:
        raise LayoutError(f"{run}/dump/train_data: no saved per-step tensors")
    ranks = sorted(by_rid[min(by_rid)])
    if ranks != list(range(len(ranks))) or any(sorted(v) != ranks for v in by_rid.values()):
        seen = {rid: sorted(v) for rid, v in sorted(by_rid.items())}
        raise LayoutError(f"{run}/dump/train_data: rank files per rollout step differ or have gaps: {seen}")
    out: dict[str, Any] = {"k": k, "steps": {}, "ranks": len(ranks)}
    for rid in sorted(by_rid):
        tr, ro, masks = [], [], []
        for rank in ranks:
            path = by_rid[rid][rank]
            d = torch.load(path, weights_only=False)["rollout_data"]
            if not (len(d["log_probs"]) == len(d["rollout_log_probs"]) == len(d["loss_masks"])):
                raise LayoutError(f"{path}: sample counts differ")
            tr += list(d["log_probs"])
            ro += list(d["rollout_log_probs"])
            masks += list(d["loss_masks"])
        path = f"{run}/dump/train_data/{rid}_*.pt"
        base_mm = base_tok = flip_mm = pos0 = exact = nflips = short = 0
        k3_base = k3_flip = 0.0
        for i, (t, r, m) in enumerate(zip(tr, ro, masks)):
            if t.dtype != torch.float32 or r.dtype != torch.float32:
                raise LayoutError(f"{path} sample {i}: dtypes {t.dtype}/{r.dtype} (FP32 required)")
            t, r, m = t.reshape(-1).cpu(), r.reshape(-1).cpu(), m.reshape(-1).cpu()
            if not (t.numel() == r.numel() == m.numel()):
                raise LayoutError(f"{path} sample {i}: lengths differ")
            res = compare_logprobs(t, r, m)
            base_mm += res.mismatches
            base_tok += res.tokens
            k3_base += res.k3_sum
            flips = selftest_positions([t.numel()], [m], k, f"offline:{rid}:{i}")
            tf = _flip_lsb(t, flips)
            fres = compare_logprobs(tf, r, m)
            flip_mm += fres.mismatches
            k3_flip += fres.k3_sum
            pos0 += int(0 in flips)
            # a response with fewer than k + 1 compared positions flips every candidate it has (as the gate does)
            cand = int((m != 0).sum()) - int(m[0] != 0)
            short += int(len(flips) < k)
            nflips += len(flips)
            exact += int(len(flips) == min(k, cand) and fres.mismatches == res.mismatches + len(flips))
        out["steps"][rid] = dict(samples=len(tr), tokens=base_tok, recount_mismatches=base_mm, recount_k3=k3_base,
                                 flips=nflips, short_samples=short, flipped_mismatches=flip_mm, flipped_k3=k3_flip,
                                 flips_at_pos0=pos0, samples_exact=exact)
    out["pass"] = all(s["recount_mismatches"] == 0 and s["recount_k3"] == 0.0 and s["flipped_mismatches"] == s["flips"]
                      and s["flipped_k3"] > 0.0 and s["flips_at_pos0"] == 0 and s["samples_exact"] == s["samples"]
                      for s in out["steps"].values())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bridge")
    b.add_argument("run")
    o = sub.add_parser("offline-ncc")
    o.add_argument("run")
    o.add_argument("--k", type=int, default=8)
    o.add_argument("--json")
    a = ap.parse_args(argv)
    if a.cmd == "bridge":
        print(json.dumps(bridge(Path(a.run))))
        return 0
    res = offline_ncc(Path(a.run), a.k)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"pass": res["pass"], "steps": res["steps"]})[:3000])
    print("OFFLINE-NCC " + ("PASS-AS-CONTROL" if res["pass"] else "FAIL"))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
