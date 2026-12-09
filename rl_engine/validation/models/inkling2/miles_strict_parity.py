# SPDX-License-Identifier: Apache-2.0
"""INK-56: trainer ``old_log_probs`` from a Miles dump vs the strict model's ``forward_full``.

Reads a ``--dump-details`` directory of a Miles GRPO step (``policy_loss_debug``
for the trainer's per-sample old logprobs, ``rollout_data/<id>.pt`` for the
tokens) and rescores the same tokens with
``rl_engine.models.inkling2.strict.StrictInkling2Model.forward_full`` on one GPU
from the same BF16 checkpoint. The trainer arm must have run with the weights
of that checkpoint (the first step's old logprobs are computed before any
update). Reports selected-token bit mismatches (+0.0 vs -0.0 counts, as in
``miles_run_report``) and the value gap.

Samples are scored ``--pack`` at a time in one packed ``forward_full`` call
(positions restart at 0 per sample, as in Miles), so the comparison also
exercises packing.
"""

import argparse
import glob
import json
import os
import time

import torch


def _key(rollout_log_probs, response_length: int) -> tuple[int, bytes]:
    """A sample's identity across the dump files: its response length and FP32 rollout logprobs.

    ``policy_loss_debug`` samples carry no rollout index (their ``index`` counts within a
    micro-batch), but both files keep the rollout's own logprobs of the response.
    """
    lp = torch.as_tensor(rollout_log_probs, dtype=torch.float32).flatten()[:response_length]
    return response_length, lp.contiguous().numpy().tobytes()


def load_trainer_rows(dump: str, rollout_id: int):
    """{rollout sample index: (old_log_probs [R] fp32, R)} and {index: tokens}.

    Trainer rows are matched to rollout samples by :func:`_key`; an unmatched or
    ambiguous trainer row is an error.
    """
    samples = torch.load(
        os.path.join(dump, "rollout_data", f"{rollout_id}.pt"),
        weights_only=False,
        map_location="cpu",
    )["samples"]
    tokens = {i: torch.tensor(s["tokens"], dtype=torch.long) for i, s in enumerate(samples)}
    by_key: dict[tuple[int, bytes], list[int]] = {}
    for i, s in enumerate(samples):
        by_key.setdefault(_key(s["rollout_log_probs"], int(s["response_length"])), []).append(i)
    rows: dict[int, tuple[torch.Tensor, int]] = {}
    for path in sorted(glob.glob(os.path.join(dump, "policy_loss_debug", "rank_*_call_*.pt"))):
        data = torch.load(path, weights_only=False, map_location="cpu")
        for sample in data["samples"]:
            r = int(sample["response_length"])
            match = by_key.get(_key(sample["rollout_log_probs"], r), [])
            if len(match) != 1:
                raise ValueError(f"{path}: trainer row matches {len(match)} rollout samples")
            rows.setdefault(match[0], (sample["old_log_probs"][:r].float(), r))
    return rows, tokens


def compare(trainer: torch.Tensor, strict: torch.Tensor) -> dict:
    bits = int((trainer.view(torch.int32) != strict.view(torch.int32)).sum())
    diff = (trainer - strict).abs()
    return {
        "tokens": trainer.numel(),
        "bit_mismatches": bits,
        "value_mismatches": int((trainer != strict).sum()),
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "mean_abs": float(diff.mean()) if diff.numel() else 0.0,
        "nonfinite_strict": int((~torch.isfinite(strict)).sum()),
    }


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dump", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--rollout-id", type=int, default=0)
    p.add_argument("--samples", type=int, default=8, help="how many dumped samples to rescore")
    p.add_argument("--pack", type=int, default=2, help="samples per forward_full call")
    # None follows RL_KERNEL_INKLING2_ARITH (the trainer's contract); a name pins that backend,
    # which the strict model records as an override (a diagnostic, not a gate run)
    p.add_argument("--attention-backend", default=None)
    p.add_argument("--moe-backend", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    from rl_engine.integrations.common.inkling2_strict_env import pin_ptxas, ptxas_record

    pin_ptxas()  # recompute with the ptxas the SGLang engine assembled its kernels with
    from rl_engine.models.inkling2.strict import StrictInkling2Model, load_hf_weights
    from rl_engine.models.inkling2.strict.arith import backend_names

    rows, tokens = load_trainer_rows(a.dump, a.rollout_id)
    chosen = sorted(rows)[: a.samples]
    model = StrictInkling2Model(
        load_hf_weights(a.checkpoint, device="cuda"),
        attention_backend=a.attention_backend,
        moe_backend=a.moe_backend,
    )
    per_sample, evidence = [], None
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(chosen), a.pack):
            group = chosen[start : start + a.pack]
            seqs = [tokens[i] for i in group]
            flat = torch.cat(seqs)
            positions = torch.cat([torch.arange(len(s)) for s in seqs])
            targets = torch.full_like(flat, -100)
            offset = 0
            for s in seqs:
                targets[offset : offset + len(s) - 1] = s[1:]
                offset += len(s)
            out = model.forward_full(flat.cuda(), positions.cuda(), targets=targets.cuda())
            logprob = out.logprob.float().cpu()
            evidence = out.evidence
            offset = 0
            for index, s in zip(group, seqs, strict=True):
                old, r = rows[index]
                first = offset + len(s) - r - 1  # row predicting the first response token
                per_sample.append({"index": index, **compare(old, logprob[first : first + r])})
                offset += len(s)
    total = {
        k: sum(x[k] for x in per_sample)
        for k in ("tokens", "bit_mismatches", "value_mismatches", "nonfinite_strict")
    }
    total["max_abs"] = max(x["max_abs"] for x in per_sample)
    report = {
        "dump": a.dump,
        "checkpoint": a.checkpoint,
        "samples": len(per_sample),
        "pack": a.pack,
        "attention_backend": a.attention_backend,
        "moe_backend": a.moe_backend,
        "contract": backend_names(),
        "ptxas": ptxas_record(),
        "seconds": time.time() - t0,
        "total": total,
        "per_sample": per_sample,
        "strict_evidence": {
            k: evidence[k]
            for k in ("complete", "fallback_free", "logical_visits", "kernel_id")
            if k in evidence
        },
    }
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({"total": total, "seconds": report["seconds"]}))


if __name__ == "__main__":
    main()
