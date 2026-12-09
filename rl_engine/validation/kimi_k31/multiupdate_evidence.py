# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 row 54: turn one observed Miles run into multi-update evidence.

Reads the files row 54's observer wrote during a Miles run
(:mod:`rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.multiupdate_observer`)
and writes, under ``<run>/row54/``:

* ``steps.json`` plus ``step-<k>-trainer.jsonl`` / ``step-<k>-rollout.jsonl``: the
  ``kimi-k31.multiupdate.v1`` manifest and token captures of row 54's checker
  (``tools/validation/kimi_k31_multiupdate.py``, #993), one row per retained response
  token with the raw FP32 logprob bits; ``policy_digest`` is the SHA-256 of the adapter
  each side actually held (trainer: what it streamed at that sync; rollout: what every
  SGLang rank received and installed for the version that generated the sample);
* ``checker.json``: that checker's verdict on them (an error string when it refuses);
* ``report.json``: per rollout step, the policy version the trainer recomputed with and
  the one the rollout served, the version lag, whether the adapter digests agree on every
  rank, and the selected-logprob mismatch; per update, grad norm, the per-shard adapter
  checksums that changed, and the frozen-base digest. Kernel mismatch (same version on
  both sides) and lag (rollout behind the trainer) are reported in separate fields.

A run "passes" row 54's update gates when every update is valid (finite nonzero grad
norm, a changed adapter, unchanged frozen base) and every rollout ran the adapter the
trainer streamed (digests equal on every rank, version lag 0). Token-level bitwise
equality between trainer and rollout is reported, not assumed: it needs every operator
on both sides bound to the same arithmetic.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
import struct
from pathlib import Path
from typing import Any

from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import multiupdate_observer as OBS

SCHEMA = "kimi-k31.multiupdate.v1"
REPORT_SCHEMA = "kimi-k31.multiupdate-run-report.v1"


def _lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _f32(bits: str) -> float:
    return float(struct.unpack(">f", bytes.fromhex(bits))[0])


def load_run(run: Path) -> dict[str, Any]:
    ev = run / "evidence"
    syncs: dict[int, list[dict]] = {}
    steps: dict[int, list[dict]] = {}
    logp: list[dict] = []
    for f in sorted(ev.glob("trainer-syncs-r*.jsonl")):
        rank = int(f.stem.rsplit("-r", 1)[1])
        syncs[rank] = [x for x in _lines(f) if x.get("event") == "weight_sync"]
    for f in sorted(ev.glob("trainer-steps-r*.jsonl")):
        rank = int(f.stem.rsplit("-r", 1)[1])
        steps[rank] = [x for x in _lines(f) if x.get("event") == "optimizer_step"]
    for f in sorted(ev.glob("trainer-logp-r*.jsonl")):
        logp += [x for x in _lines(f) if x.get("event") == "rollout" and not x.get("missing")]
    acks: dict[str, list[dict]] = {}
    for f in sorted(ev.glob("rollout-acks-*.jsonl")):
        acks[f.stem] = [x for x in _lines(f) if x.get("event") == "lora_applied"]
    errors = []
    for f in sorted(ev.glob("*.jsonl")):
        errors += [{"file": f.name, **x} for x in _lines(f) if x.get("event") == "observer_error"]
    launch = json.loads((run / "launch.json").read_text()) if (run / "launch.json").exists() else {}
    return {
        "syncs": syncs,
        "steps": steps,
        "logp": logp,
        "acks": acks,
        "errors": errors,
        "launch": launch,
    }


def _sender_syncs(syncs: dict[int, list[dict]]) -> list[dict]:
    """One record per sync: the trainer-streamed adapter digests merged over the senders."""
    n = max((len(v) for v in syncs.values()), default=0)
    out = []
    for i in range(n):
        recs = [v[i] for v in syncs.values() if i < len(v)]
        sent: dict[str, str] = {}
        for r in recs:
            for k, h in (r.get("adapter_sha256") or {}).items():
                if sent.setdefault(k, h) != h:
                    raise ValueError(f"sync {i}: senders disagree on {k}")
        out.append(
            {
                "sync_index": i,
                "weight_version": recs[0]["weight_version"],
                "skipped": any(r.get("skipped") for r in recs),
                "stale_injected": any(r.get("stale_injected") for r in recs),
                "adapter_tensors": len(sent),
                "policy_digest": OBS.policy_digest(sent) if sent else None,
                "lora_changed_elements": sum(r.get("lora_changed_elements", 0) for r in recs),
                "lora_shards": sum(len(r.get("lora_shards", [])) for r in recs),
                "lora_elements": sum(
                    math.prod(x.get("shape") or [0]) for r in recs for x in r.get("lora_shards", [])
                ),
                "lora_shard_digests": {
                    str(r.get("rank_key", j)): r.get("lora_shard_digest")
                    for j, r in enumerate(recs)
                },
                "base_shard_digests": [r.get("base_shard_digest") for r in recs],
                "base_non_finite": sum(r.get("base_non_finite", 0) for r in recs),
                "shard_errors": [r["shard_error"] for r in recs if "shard_error" in r],
                "seconds": max(r.get("seconds", 0.0) for r in recs),
            }
        )
    return out


def _rollout_acks(acks: dict[str, list[dict]]) -> list[dict]:
    """Ack ``i`` = the ``i``-th adapter install on every SGLang rank; digests per rank."""
    n = max((len(v) for v in acks.values()), default=0)
    out = []
    for i in range(n):
        per_rank = {}
        ok = True
        for name, v in sorted(acks.items()):
            if i < len(v):
                pd = v[i].get("adapter_policy_digest") or {}
                per_rank[name] = next(iter(pd.values()), None) if len(pd) == 1 else pd
                ok = ok and v[i].get("success") is not False
        digests = set(map(str, per_rank.values()))
        out.append(
            {
                "ack_index": i,
                "ranks": len(per_rank),
                "policy_digest": next(iter(per_rank.values())) if len(digests) == 1 else None,
                "ranks_agree": len(digests) == 1,
                "success": ok,
            }
        )
    return out


def _rollouts(logp: list[dict]) -> dict[int, list[dict]]:
    by: dict[int, dict[int, dict]] = {}
    for rec in logp:
        for s in rec["samples"]:
            by.setdefault(rec["rollout_id"], {})[s["sample_index"]] = s
    return {rid: [v[k] for k in sorted(v)] for rid, v in sorted(by.items())}


def _token_rows(
    samples: list[dict], rid: int, source: str, digest: str, backend: str
) -> list[dict]:
    rows = []
    for s in samples:
        bits = s["trainer_logp_bits"] if source == "trainer" else s["rollout_logp_bits"]
        mask = s.get("loss_mask") or [1] * len(bits)
        for pos, (tok, b, m) in enumerate(zip(s["response_tokens"], bits, mask)):
            if not m:
                continue
            row = {
                "source": source,
                "sample_id": f"r{rid:04d}-s{s['sample_index']:06d}",
                "position": pos,
                "token_id": int(tok),
                "policy_digest": digest,
                "backend_id": backend,
                "fallback": False,
                "logp_bits": b,
            }
            if source == "trainer":
                row["independent_recompute"] = True
            rows.append(row)
    return rows


OUTLIER_FACTOR = 3.0


def _diff_stats(samples: list[dict]) -> dict[str, Any]:
    n = mism = 0
    total = mx = 0.0
    first = None
    per_sample: list[tuple[int, float]] = []
    for s in samples:
        mask = s.get("loss_mask") or [1] * len(s["trainer_logp_bits"])
        sn, st = 0, 0.0
        for pos, (a, b, m) in enumerate(zip(s["trainer_logp_bits"], s["rollout_logp_bits"], mask)):
            if not m:
                continue
            d = abs(_f32(a) - _f32(b))
            n += 1
            sn += 1
            total += d
            st += d
            mx = max(mx, d)
            if a != b:
                mism += 1
                if first is None:
                    first = [s["sample_index"], pos]
        if sn:
            per_sample.append((s["sample_index"], st / sn))
    means = sorted(m for _, m in per_sample)
    median = means[len(means) // 2] if means else None
    return {
        "tokens": n,
        "mismatched_tokens": mism,
        "mean_abs_diff": total / n if n else None,
        "max_abs_diff": mx,
        "first_mismatch": first,
        "sample_mean_abs_diff_median": median,
        "sample_mean_abs_diff_max": means[-1] if means else None,
        # a sample whose mean gap is far above its step's median diverged on its own (e.g. a
        # decode-state bug after the batch shrank), which a whole-step mean hides
        "outlier_samples": [
            [i, m] for i, m in per_sample if median and m > OUTLIER_FACTOR * median
        ],
    }


def served_versions_of(value: Any) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(v, str) and v.isdigit() for v in value):
        return value
    return OBS.served_versions(value)


def build(run: Path, backend_trainer: str, backend_rollout: str) -> dict[str, Any]:
    data = load_run(run)
    syncs = _sender_syncs(data["syncs"])
    acks = _rollout_acks(data["acks"])
    rollouts = _rollouts(data["logp"])
    steps0 = data["steps"].get(min(data["steps"]) if data["steps"] else 0, [])
    version_to_sync = {s["weight_version"]: s["sync_index"] for s in syncs if not s["skipped"]}
    # ack i belongs to the i-th sync that was not skipped
    live = [s for s in syncs if not s["skipped"]]
    ack_of_sync = {
        s["sync_index"]: (acks[i] if i < len(acks) else None) for i, s in enumerate(live)
    }
    # which trainer sync streamed a given adapter (content identity, independent of labels)
    sync_of_digest: dict[str, int] = {}
    for s in syncs:
        if s["policy_digest"]:
            sync_of_digest.setdefault(s["policy_digest"], s["sync_index"])

    out_dir = run / "row54"
    out_dir.mkdir(exist_ok=True)
    manifest_rollouts = []
    step_reports = []
    for k, (rid, samples) in enumerate(rollouts.items()):
        served_versions = sorted(
            {v for s in samples for v in (served_versions_of(s.get("weight_version")) or ["?"])},
            key=lambda v: (len(v), v),
        )
        # the oldest version any token of the step was generated under (lag is about the oldest)
        served_sync = min((version_to_sync.get(v, -1) for v in served_versions), default=-1)
        trainer_sync = syncs[k] if k < len(syncs) else None
        trainer_digest = trainer_sync["policy_digest"] if trainer_sync else None
        ack = ack_of_sync.get(served_sync)
        rollout_digest = ack["policy_digest"] if ack else None
        lag = (k - served_sync) if served_sync >= 0 else None
        held = sync_of_digest.get(rollout_digest) if rollout_digest else None
        adapter_lag = (k - held) if held is not None else None
        stats = _diff_stats(samples)
        same_policy = trainer_digest is not None and trainer_digest == rollout_digest
        step_reports.append(
            {
                "step": k,
                "rollout_id": rid,
                "samples": len(samples),
                "trainer_sync_index": k,
                "served_weight_versions": served_versions,
                "served_sync_index": served_sync,
                "version_lag": lag,
                "adapter_lag": adapter_lag,
                "trainer_policy_digest": trainer_digest,
                "rollout_policy_digest": rollout_digest,
                "rollout_ranks_agree": None if ack is None else ack["ranks_agree"],
                "rollout_ranks": None if ack is None else ack["ranks"],
                "same_policy": same_policy,
                **stats,
                # kernel mismatch is only meaningful when both sides held the same adapter
                "kernel_mismatch": stats if same_policy and lag == 0 else None,
                "lag_or_stale": not (same_policy and lag == 0),
            }
        )
        tfile, rfile = f"step-{k}-trainer.jsonl", f"step-{k}-rollout.jsonl"
        for name, src, dig, be in (
            (tfile, "trainer", trainer_digest, backend_trainer),
            (rfile, "rollout", rollout_digest, backend_rollout),
        ):
            rows = _token_rows(samples, rid, src, dig or "0" * 64, be)
            rows.sort(key=lambda r: (r["sample_id"], r["position"]))
            (out_dir / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest_rollouts.append(
            {
                "step": k,
                "policy_digest": trainer_digest,
                "trainer_file": tfile,
                "rollout_file": rfile,
            }
        )

    updates = []
    for k in range(len(manifest_rollouts) - 1):
        gn = steps0[k]["grad_norm"] if k < len(steps0) else None
        before, after = syncs[k], syncs[k + 1] if k + 1 < len(syncs) else None
        ack = ack_of_sync.get(k + 1)
        upd = {
            "grad_norm": gn,
            "before_digest": before["policy_digest"],
            "after_digest": after["policy_digest"] if after else None,
            "rollout_ack_digest": ack["policy_digest"] if ack else None,
            "base_before_digest": _base(before),
            "base_after_digest": _base(after) if after else None,
        }
        manifest_rollouts[k]["update"] = upd
        # a skipped sync streams nothing and gets no ack: two missing digests are not an ack
        acked = (
            upd["rollout_ack_digest"] is not None
            and upd["rollout_ack_digest"] == upd["after_digest"]
        )
        valid = (
            isinstance(gn, (int, float))
            and math.isfinite(gn)
            and gn > 0
            and after is not None
            and after["lora_changed_elements"] > 0
            and upd["after_digest"] != upd["before_digest"]
            and upd["base_before_digest"] == upd["base_after_digest"]
            and acked
        )
        updates.append(
            {
                "update": k,
                "grad_norm": gn,
                "lora_shards": after["lora_shards"] if after else None,
                "lora_changed_elements": after["lora_changed_elements"] if after else None,
                "lora_elements": after["lora_elements"] if after else None,
                "adapter_digest_changed": upd["after_digest"] != upd["before_digest"],
                "base_unchanged": upd["base_before_digest"] == upd["base_after_digest"],
                "rollout_acked_new_adapter": acked,
                "valid": bool(valid),
            }
        )
    manifest = {"schema": SCHEMA, "run_id": run.name, "rollouts": manifest_rollouts}
    (out_dir / "steps.json").write_text(json.dumps(manifest, indent=2) + "\n")

    checker: dict[str, Any]
    try:
        from tools.validation.kimi_k31_multiupdate import check_run

        n_upd = len(manifest_rollouts) - 1
        res = check_run(out_dir, manifest, n_upd)
        checker = {"accepted": True, "pass": res["pass"], "report": res}
    except Exception as exc:  # the checker refuses evidence by raising
        checker = {"accepted": False, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
    (out_dir / "checker.json").write_text(json.dumps(checker, indent=2) + "\n")

    kernel = [s["kernel_mismatch"] for s in step_reports if s["kernel_mismatch"]]
    report = {
        "schema": REPORT_SCHEMA,
        "run": run.name,
        "launch": data["launch"],
        "syncs": syncs,
        "acks": acks,
        "steps": step_reports,
        "updates": updates,
        "observer_errors": data["errors"],
        "summary": {
            "rollouts": len(step_reports),
            "updates": len(updates),
            "valid_updates": sum(u["valid"] for u in updates),
            "all_updates_valid": bool(updates) and all(u["valid"] for u in updates),
            "every_rollout_on_trainer_policy": bool(step_reports)
            and all(s["same_policy"] and s["version_lag"] == 0 for s in step_reports),
            "stale_or_lagged_steps": [s["step"] for s in step_reports if s["lag_or_stale"]],
            "max_version_lag": (
                max((s["version_lag"] or 0) for s in step_reports) if step_reports else None
            ),
            "max_adapter_lag": (
                max((s["adapter_lag"] or 0) for s in step_reports) if step_reports else None
            ),
            "kernel_mismatch_tokens": sum(x["mismatched_tokens"] for x in kernel),
            "kernel_compared_tokens": sum(x["tokens"] for x in kernel),
            "kernel_mean_abs_diff_median": (
                statistics.median(x["mean_abs_diff"] for x in kernel) if kernel else None
            ),
            "step0_mean_abs_diff": step_reports[0]["mean_abs_diff"] if step_reports else None,
            "outlier_samples": {
                str(x["step"]): x["outlier_samples"]
                for x in step_reports
                if x["kernel_mismatch"] and x["outlier_samples"]
            },
            "checker_accepted": checker["accepted"],
            "checker_pass": checker["pass"],
            "checker_error": checker.get("error"),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _base(sync: dict | None) -> str | None:
    if sync is None:
        return None
    import hashlib

    return hashlib.sha256(
        "".join(sorted(map(str, sync["base_shard_digests"]))).encode()
    ).hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--trainer-backend", default="miles-megatron")
    p.add_argument("--rollout-backend", default="sglang")
    a = p.parse_args(argv)
    for pattern in a.runs:
        for run in sorted(Path(x) for x in glob.glob(str(pattern))):
            rep = build(run, a.trainer_backend, a.rollout_backend)
            print(json.dumps({"run": run.name, **rep["summary"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
