"""Check raw token-level strict parity and a sequence of effective policy updates."""

import argparse
import itertools
import json
import math
import re
import struct
from pathlib import Path

SHA = re.compile(r"[0-9a-f]{64}")
BITS = re.compile(r"[0-9a-f]{8}")


def require_sha(value):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("Missing SHA-256 policy digest")
    return value


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                raise ValueError(f"Blank JSONL line: {path}")
            yield json.loads(line)


def float_from_bits(bits):
    if not isinstance(bits, str) or not BITS.fullmatch(bits):
        raise ValueError("Expected eight lowercase hex digits of raw FP32 bits")
    value = struct.unpack(">f", bytes.fromhex(bits))[0]
    if not math.isfinite(value):
        raise ValueError("Nonfinite logprob")
    return value


def identity(row, digest, source):
    if (
        not isinstance(row, dict)
        or row.get("source") != source
        or row.get("policy_digest") != digest
    ):
        raise ValueError("Unexpected source or stale policy")
    backend = row.get("backend_id")
    if row.get("fallback") is not False or not isinstance(backend, str) or not backend.strip():
        raise ValueError("Missing strict backend or fallback detected")
    if source == "trainer" and row.get("independent_recompute") is not True:
        raise ValueError("Trainer must independently recompute logprob")
    sample, pos, token = row.get("sample_id"), row.get("position"), row.get("token_id")
    if not isinstance(sample, str) or not sample or type(pos) is not int or pos < 0:
        raise ValueError("Invalid token identity")
    if type(token) is not int or not 0 <= token < 163840:
        raise ValueError("Invalid token ID")
    return sample, pos, token


def compare_tokens(train, rollout, digest):
    count = mismatch = 0
    total = maximum = 0.0
    first = previous = None
    for t, r in itertools.zip_longest(train, rollout):
        if t is None or r is None:
            raise ValueError("Missing or extra token rows")
        key = identity(t, digest, "trainer")
        if key != identity(r, digest, "rollout"):
            raise ValueError("Token identities differ")
        if previous is not None and key[:2] <= previous:
            raise ValueError("Rows must be unique and sorted by sample_id, position")
        previous = key[:2]
        a, b = float_from_bits(t.get("logp_bits")), float_from_bits(r.get("logp_bits"))
        diff = abs(a - b)
        if t.get("logp_bits") != r.get("logp_bits"):
            mismatch += 1
            if first is None:
                first = list(key)
        count += 1
        total += diff
        maximum = max(maximum, diff)
    if count == 0:
        raise ValueError("No compared response tokens")
    return {
        "tokens": count,
        "mismatched_tokens": mismatch,
        "mean_abs_diff": total / count,
        "max_abs_diff": maximum,
        "first_mismatch": first,
    }


def child(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Evidence paths must be relative")
    p = (root / name).resolve()
    if root.resolve() not in p.parents or not p.is_file():
        raise ValueError(f"Invalid evidence file: {name}")
    return p


def check_run(root, manifest, minimum_updates):
    if not isinstance(manifest, dict) or manifest.get("schema") != "kimi-k31.multiupdate.v1":
        raise ValueError("Unknown evidence schema")
    if not isinstance(manifest.get("run_id"), str) or not manifest["run_id"]:
        raise ValueError("Missing run identity")
    steps = manifest.get("rollouts")
    if (type(minimum_updates) is not int or minimum_updates < 3
            or not isinstance(steps, list) or len(steps) != minimum_updates + 1):
        raise ValueError("Need N effective updates and N+1 rollouts")
    summaries = []
    seen = set()
    expected = None
    frozen_base = None
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or type(step.get("step")) is not int or step["step"] != index:
            raise ValueError("Rollouts must be contiguous from zero")
        policy = require_sha(step.get("policy_digest"))
        if expected is not None and policy != expected:
            raise ValueError("Post-update rollout uses stale policy")
        if policy in seen:
            raise ValueError("Policy digest repeated")
        seen.add(policy)
        tpath = child(root, step.get("trainer_file"))
        rpath = child(root, step.get("rollout_file"))
        if tpath.samefile(rpath):
            raise ValueError("Trainer and rollout captures must be independent files")
        summary = compare_tokens(read_jsonl(tpath), read_jsonl(rpath), policy)
        summary.update(step=index, policy_digest=policy)
        summaries.append(summary)
        if index < minimum_updates:
            update = step.get("update")
            if not isinstance(update, dict):
                raise ValueError("Missing optimizer update")
            grad = update.get("grad_norm")
            if (
                not isinstance(grad, (int, float))
                or isinstance(grad, bool)
                or not math.isfinite(grad)
                or grad <= 0
            ):
                raise ValueError("Non-effective or nonfinite gradient")
            expected = require_sha(update.get("after_digest"))
            if update.get("before_digest") != policy or expected == policy:
                raise ValueError("Optimizer update did not change policy")
            if update.get("rollout_ack_digest") != expected:
                raise ValueError("Rollout did not acknowledge the new adapter")
            base = require_sha(update.get("base_before_digest"))
            if base != update.get("base_after_digest") or (
                frozen_base is not None and base != frozen_base
            ):
                raise ValueError("Frozen base changed")
            frozen_base = base
        elif step.get("update") is not None:
            raise ValueError("Final rollout must verify the last update without another update")
    mismatch = sum(s["mismatched_tokens"] for s in summaries)
    return {
        "schema": "kimi-k31.multiupdate-report.v1",
        "run_id": manifest["run_id"],
        "updates": minimum_updates,
        "rollouts": summaries,
        "tokens": sum(s["tokens"] for s in summaries),
        "mismatched_tokens": mismatch,
        "pass": mismatch == 0,
        "scope": "provided token captures and policy-update evidence",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--updates", type=int, choices=(3, 10, 100), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        report = check_run(
            args.manifest.parent,
            json.loads(args.manifest.read_text(encoding="utf-8")),
            args.updates,
        )
    except ValueError as exc:
        report = {
            "schema": "kimi-k31.multiupdate-report.v1",
            "pass": False,
            "error": str(exc),
            "scope": "rejected evidence; no numerical acceptance claim",
        }
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
