#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""INK-34 / INK-71 / INK-23 sequence checks on the real strict Inkling 2 Mini model.

``--check ink34``: drives the ``sequence_contracts`` helpers through the
model. Chunked prefill (``chunked_prefill_ranges``) and cached decode
(``decode_position_ids``) against ``forward_full``; ``pack_rows`` packing vs
one document per call; ``validate_unrelated_row_invariance`` when one packed
document (and one decode row of a batch) changes.

``--check long --length L``: INK-71 at one ``LongContextPlan`` length. One
``forward_full`` of an ``L``-token document (time, peak memory), then the same
document as chunked prefill plus a few decode steps, compared bitwise.

``--check recompute``: INK-23 per-visit activation-checkpoint order and
bitwise recompute on the real model (``model_probes.run_recompute_check``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import torch

from rl_engine.models.inkling2.sequence_contracts import (
    LongContextPlan,
    chunked_prefill_ranges,
    decode_position_ids,
    pack_rows,
    unpack_rows,
    validate_unrelated_row_invariance,
)
from rl_engine.models.inkling2.strict import (
    StrictInkling2Model,
    StrictKVPool,
    load_hf_weights,
    random_weights,
)
from rl_engine.models.inkling2.strict.cache import PagedSequenceCache
from rl_engine.validation.ablation.inkling2.model_probes import (
    ProbeInput,
    ProbeMutation,
    SiteFault,
    run_recompute_check,
)


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float().contiguous().view(torch.int32)


def _mismatch(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((_bits(a) != _bits(b)).sum())


def _targets(doc: torch.Tensor) -> torch.Tensor:
    return torch.cat((doc[1:], doc.new_full((1,), -100)))


def _sample_tokens(path: str | None, vocab: int, seed: int = 0) -> list[list[int]]:
    if path is None:
        g = torch.Generator().manual_seed(seed)
        return [torch.randint(0, vocab, (n,), generator=g).tolist() for n in (90, 70, 60, 50)]
    samples = json.load(open(path))["samples"]
    return sorted((s["tokens"] for s in samples), key=len, reverse=True)


def _long_doc(tokens: list[list[int]], length: int) -> torch.Tensor:
    """Concatenate the recorded rollouts (in order, repeated) into one document."""
    out: list[int] = []
    while len(out) < length:
        for t in tokens:
            out.extend(t)
    return torch.tensor(out[:length], dtype=torch.long)


def full_logprob(model, docs: list[torch.Tensor]) -> list[torch.Tensor]:
    data = ProbeInput.pack(docs, model.device)
    with torch.no_grad():
        out = model.forward_full(data.tokens, data.positions, targets=data.targets)
    return list(out.logprob.split([len(d) for d in docs]))


def cached_logprob(model, doc, chunks, decode: int, page_size: int = 128):
    """Prefill along ``chunks`` (ChunkRange), then ``decode`` single-token steps."""
    doc = doc.to(model.device)
    targets = _targets(doc)
    pool = StrictKVPool(model.config, num_pages=-(-len(doc) // page_size) + 1, page_size=page_size)
    state = model.new_sequence(pool)
    rows, times = [], []
    for c in chunks:
        t = time.time()
        rows.append(
            model.prefill_chunk(
                [state], [doc[c.start : c.end]], targets=[targets[c.start : c.end]]
            ).logprob
        )
        torch.cuda.synchronize()
        times.append(time.time() - t)
    start = chunks[-1].end
    decode_s = []
    for j in range(start, min(start + decode, len(doc))):
        cache = PagedSequenceCache([state], [1])
        positions = decode_position_ids(torch.tensor([state.length], device=model.device))
        t = time.time()
        out = model.forward_cached(
            doc[j : j + 1], positions.reshape(-1), cache, targets=targets[j : j + 1]
        )
        torch.cuda.synchronize()
        decode_s.append(time.time() - t)
        cache.commit()
        rows.append(out.logprob)
    return torch.cat(rows), times, decode_s


def check_ink34(model, tokens) -> dict:
    res: dict = {}
    docs = [torch.tensor(t, dtype=torch.long) for t in tokens[:4]]
    lengths = [len(d) for d in docs]
    res["documents"] = lengths
    alone = [full_logprob(model, [d])[0] for d in docs]

    # Chunked prefill + cached decode vs forward_full (longest document).
    doc, ref = docs[0], alone[0]
    L = len(doc)
    decode = min(32, L // 4)
    chunked = {}
    for chunk in (L - decode, 512, 128, 37):
        ranges = chunked_prefill_ranges(L - decode, chunk)
        lp, _, _ = cached_logprob(model, doc, ranges, decode)
        chunked[str(chunk)] = {
            "chunks": len(ranges),
            "decode_steps": decode,
            "mismatches": _mismatch(lp, ref[: lp.numel()]),
        }
    res["chunked_prefill_and_decode_vs_full"] = chunked

    # Packing: pack_rows / unpack_rows round trip and packed vs alone.
    packed = pack_rows([d.to(model.device) for d in docs])
    assert all(
        torch.equal(a, b.to(a.device)) for a, b in zip(unpack_rows(packed), docs, strict=True)
    )
    targets = torch.cat([_targets(d.to(model.device)) for d in docs])
    with torch.no_grad():
        out = model.forward_full(packed.values, packed.position_ids, targets=targets)
    packed_lp = out.logprob.split(lengths)
    res["packed_vs_alone_mismatches"] = [
        _mismatch(a, b) for a, b in zip(packed_lp, alone, strict=True)
    ]
    reverse = full_logprob(model, docs[::-1])[::-1]
    res["packed_reversed_vs_alone_mismatches"] = [
        _mismatch(a, b) for a, b in zip(reverse, alone, strict=True)
    ]

    # Unrelated-row invariance: change document 1, the others must not move.
    changed_docs = list(docs)
    g = torch.Generator().manual_seed(1)
    changed_docs[1] = torch.randint(0, model.config.valid_vocab, (lengths[1],), generator=g)
    changed = full_logprob(model, changed_docs)
    width = max(lengths)

    def pad(rows):
        return torch.stack([torch.nn.functional.pad(r, (0, width - r.numel())) for r in rows])

    try:
        validate_unrelated_row_invariance(pad(packed_lp), pad(changed), row=1)
        res["packed_unrelated_row_invariance"] = "pass"
    except AssertionError as exc:
        res["packed_unrelated_row_invariance"] = f"FAIL: {exc}"
    res["packed_changed_row_mismatches"] = _mismatch(packed_lp[1], changed[1])

    # Batched decode: 4 sequences decode together; change one row's tokens.
    prefill = min(lengths) - 8

    def batch_decode(seqs):
        pool = StrictKVPool(
            model.config, num_pages=4 * (-(-max(lengths) // 128) + 1), page_size=128
        )
        states = [model.new_sequence(pool) for _ in seqs]
        seqs = [s.to(model.device) for s in seqs]
        tg = [_targets(s) for s in seqs]
        model.prefill_chunk(states, [s[:prefill] for s in seqs], targets=[t[:prefill] for t in tg])
        steps = []
        for j in range(prefill, prefill + 8):
            tok = torch.stack([s[j] for s in seqs])
            steps.append(
                model.decode_step(states, tok, targets=torch.stack([t[j] for t in tg])).logprob
            )
        return torch.stack(steps, dim=1)  # [rows, steps]

    base = batch_decode(docs)
    other = batch_decode(changed_docs)
    try:
        validate_unrelated_row_invariance(base, other, row=1)
        res["decode_unrelated_row_invariance"] = "pass"
    except AssertionError as exc:
        res["decode_unrelated_row_invariance"] = f"FAIL: {exc}"
    res["decode_batch_vs_alone_mismatches"] = [
        _mismatch(base[i], alone[i][prefill : prefill + 8]) for i in range(len(docs))
    ]
    return res


def check_long(
    model, tokens, length: int, chunk: int, decode: int, log_scaling_probe: bool = False
) -> dict:
    LongContextPlan().validate(length)
    doc = _long_doc(tokens, length)
    res: dict = {"length": length, "prefill_chunk": chunk, "decode_steps": decode}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    ref = full_logprob(model, [doc])[0]
    torch.cuda.synchronize()
    res["forward_full_seconds"] = round(time.time() - t, 1)
    res["forward_full_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["forward_full_finite"] = bool(torch.isfinite(ref[:-1]).all())
    torch.cuda.reset_peak_memory_stats()
    ranges = chunked_prefill_ranges(length - decode, chunk)
    t = time.time()
    lp, chunk_s, decode_s = cached_logprob(model, doc, ranges, decode)
    res["cached_seconds"] = round(time.time() - t, 1)
    res["prefill_chunk_seconds"] = [round(x, 1) for x in chunk_s]
    res["decode_step_seconds"] = [round(x, 2) for x in decode_s]
    res["cached_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    res["cached_vs_full_mismatches"] = _mismatch(lp, ref[: lp.numel()])
    res["prefill_vs_full_mismatches"] = _mismatch(lp[: length - decode], ref[: length - decode])
    res["decode_vs_full_mismatches"] = _mismatch(
        lp[length - decode :], ref[length - decode : lp.numel()]
    )
    tau_rows = int((torch.arange(length) + 1 > model.config.log_n_floor).sum())
    res["rows_with_log_scaling_tau_gt_1"] = tau_rows
    scored = ref[:-1]
    res["mean_logprob"] = float(scored.float().mean())
    if log_scaling_probe:
        res["no_log_scaling_probe"] = _no_log_scaling(model, doc, ref)
    return res


def _no_log_scaling(model, doc: torch.Tensor, ref: torch.Tensor) -> dict:
    """INK-49 A1 at long context: drop tau on every full-attention visit.

    tau = 1 + alpha * log(max((pos + 1) / n_floor, 1)) is 1 below position
    ``n_floor`` (8192), so the fault must leave every earlier row bitwise
    unchanged and show up only from ``n_floor`` on.
    """
    cfg = model.config
    full = frozenset(v.logical for v in cfg.visits() if not cfg.is_local(v.physical))

    def no_tau(fn, args, kwargs, visit):
        return fn(*args, **{**kwargs, "output_scale": None})

    mutation = ProbeMutation(
        [SiteFault("l2_clip.q", full, no_tau), SiteFault("l2_clip.r", full, no_tau)]
    )
    data = ProbeInput.pack([doc], model.device)
    t = time.time()
    with torch.no_grad():
        out = model.forward_full(
            data.tokens, data.positions, targets=data.targets, mutation=mutation
        )
    seconds = time.time() - t
    differ = (_bits(out.logprob[:-1]) != _bits(ref[:-1])).nonzero().flatten()
    floor = cfg.log_n_floor
    diff = (out.logprob[:-1].float() - ref[:-1].float()).abs()
    return {
        "full_attention_visits": sorted(full),
        "mismatches": int(differ.numel()),
        "first_mismatch_position": None if differ.numel() == 0 else int(differ[0]),
        "mismatches_below_n_floor": int((differ < floor).sum()),
        "mismatches_from_n_floor": int((differ >= floor).sum()),
        "rows_from_n_floor": max(0, int(ref.numel()) - 1 - floor),
        "max_abs": float(diff.max()),
        "mean_abs_from_n_floor": float(diff[floor:].mean()) if diff.numel() > floor else None,
        "seconds": round(seconds, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint")
    p.add_argument("--samples")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--check", required=True, choices=("ink34", "long", "recompute"))
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--decode", type=int, default=8)
    p.add_argument(
        "--log-scaling-probe", action="store_true", help="also run INK-49 A1 without tau"
    )
    p.add_argument("--recompute-docs", default="192,128")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.check}" + (f"-{a.length}" if a.check == "long" else "")
    path = os.path.join(a.out, f"{name}.json")
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    t0 = time.time()
    if a.tiny:
        from rl_engine.models.inkling2.strict import StrictInkling2Config

        cfg = StrictInkling2Config(
            hidden=256,
            vocab_size=512,
            valid_vocab=500,
            n_heads=4,
            n_kv_heads=2,
            head_dim=128,  # real head geometry: the ARITH v2 / v3 Triton kernels pin it
            d_rel=16,
            rel_extent=1024,
            sliding_window=40,
            num_experts=16,
            moe_hidden=128,
            gate_rank=64,
            log_n_floor=64,
        )
        model = StrictInkling2Model(random_weights(cfg, device="cuda", seed=3))
    else:
        model = StrictInkling2Model(load_hf_weights(a.checkpoint, device="cuda"))
    tokens = _sample_tokens(None if a.tiny else a.samples, model.config.valid_vocab)
    if a.check == "ink34":
        res = check_ink34(model, tokens)
    elif a.check == "long":
        res = check_long(model, tokens, a.length, a.chunk, a.decode, a.log_scaling_probe)
    else:
        lengths = [int(x) for x in a.recompute_docs.split(",")]
        docs = [torch.tensor(t[:n]) for t, n in zip(tokens[: len(lengths)], lengths, strict=True)]
        res = run_recompute_check(model, ProbeInput.pack(docs, model.device))
    report = {
        "schema": "inkling2-sequence-model-checks/v1",
        "check": a.check,
        "model": "tiny-random" if a.tiny else "Inkling-2-Mini-bf16",
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "kernel_id": model.kernel_id,
        **res,
        "peak_gib_total": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "seconds_total": round(time.time() - t0, 1),
    }
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "recompute_order"}, indent=1))


if __name__ == "__main__":
    main()
