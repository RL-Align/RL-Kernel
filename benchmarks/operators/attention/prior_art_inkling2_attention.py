# SPDX-License-Identifier: Apache-2.0
"""Prior-art check for the Inkling 2 relative attention: batch invariance, modes, accuracy.

Candidates, on Inkling 2 Mini shapes (Hq 24, Hkv 8, D 128, relative extent 1024):

* ``ours``: the INK-56 Triton kernel (``rl_engine.models.inkling2.strict_attention``).
* ``flex``: Miles TorchTitan ``relative_attention`` semantics, ``torch.compile(flex_attention)``
  with the document block mask (the trainer's implementation; copy in
  ``benchmarks/inkling2_strict_attention_bench.py``).
* ``fa4`` / ``fa4_auto``: SGLang's FA4 ``rel_bias`` path (``flash_attention_v4``), the
  serving kernel, with ``num_splits=1, pack_gqa=False`` and with the library defaults.
  Forward only (no backward); skipped with the reason recorded when it does not import.
* ``ink14``: this repo's RFC #736 INK-14 ``local_attention`` (eager, local layers only).
* ``ink15``: this repo's INK-15 ``full_attention`` PyTorch contract (full layers only, dense
  ``[H, Q, K]`` bias, context without LSE; layouts above 8192 tokens skipped for memory).
  The native ``full_attention_cuda`` needs the ``_C`` extension, which the Miles image
  does not build; it is covered by source reading only.

Checks, local (window 1023) and full layers:

* **Packing invariance**: one probe document is computed alone, then packed after and
  before other documents (prefixes of 1, 63-65, 127-129, 1000, 4097 tokens; 3, 8 and 17
  documents of random length; the reversed order).  The probe rows' output and LSE, and
  for the trainers the probe rows' gradients (q, k, v, rel) for a fixed upstream gradient,
  must be bitwise equal to the alone run.
* **Decode == prefill**: the probe document's last rows decoded one token at a time over
  a paged KV cache (page 128, shuffled pages) in batches of 1, 2, 7 and 32 sequences,
  against the prefill rows.  Ours and FA4.
* **Train == serve**: fraction of probe-row outputs where the serving kernel (FA4) has the
  same bits as the trainer's (flex), and where ours has the same bits as each.
* **Accuracy**: relative L2 error of out / LSE / gradients against a float64 dense
  reference of the probe document.
* **Repeat**: the alone run repeated, bitwise (backward determinism for the trainers).
* **Time**: median ms of forward and forward + backward on the probe document alone.

Prints one JSON line per check and writes them all to ``--out``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
import statistics

import torch

from benchmarks.inkling2_strict_attention_bench import (
    _fa4,
    flex_block_mask,
    flex_relative_attention,
)
from rl_engine.models.inkling2 import strict_attention as sa

DEV = "cuda"
HQ, HKV, D, E = 24, 8, 128, 1024
GROUP = HQ // HKV
SCALE = D**-0.5
PROBE_LEN = 2500
PREFIXES = (1, 63, 64, 65, 127, 128, 129, 1000, 4097)
DECODE_BATCHES = (1, 2, 7, 32)
DECODE_ROWS = 4
PAGE = 128


def make_doc(seed: int, n: int) -> dict:
    gen = torch.Generator().manual_seed(seed)

    def rnd(*shape, scale=1.0):
        return torch.randn(*shape, generator=gen) * scale

    return {
        "q": (rnd(n, HQ, D, scale=2.0)).bfloat16(),
        "k": (rnd(n, HKV, D, scale=2.0)).bfloat16(),
        "v": rnd(n, HKV, D).bfloat16(),
        "rel": (rnd(n, HQ, E, scale=0.5)).bfloat16(),
        "g": rnd(n, HQ, D),
    }


def pack(docs: list[dict]) -> tuple[dict, torch.Tensor]:
    out = {k: torch.cat([d[k] for d in docs]).to(DEV) for k in docs[0]}
    lengths = [d["q"].shape[0] for d in docs]
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
    return out, cu.to(DEV)


def layouts(probe: dict) -> list[tuple[str, list[dict], int]]:
    """(name, documents, index of the probe document)."""
    rng = random.Random(7)
    seed = iter(range(1000, 100000))
    res = [("alone", [probe], 0)]
    for p in PREFIXES:
        res.append((f"after {p}", [make_doc(next(seed), p), probe], 1))
    res.append(("before 3000", [probe, make_doc(next(seed), 3000)], 0))
    for n in (3, 8, 17):
        docs = [make_doc(next(seed), rng.randint(1, 1500)) for _ in range(n - 1)]
        at = rng.randint(0, n - 1)
        docs.insert(at, probe)
        res.append((f"{n} docs, probe {at}", docs, at))
        res.append((f"{n} docs reversed", docs[::-1], n - 1 - at))
    return res


# ---- candidates: fn(batch, cu, window, grad) -> (out fp32, lse fp32, grads or None) ----


def run_ours(b, cu, window, grad):
    leaves = [b[k].detach().clone().requires_grad_(grad) for k in ("q", "k", "v", "rel")]
    out, lse = sa.strict_relative_attention(*leaves, cu, is_local=window is not None)
    grads = None
    if grad:
        torch.autograd.backward(out, b["g"])
        grads = [t.grad for t in leaves]
    return out.detach().float(), lse.detach().float(), grads


def run_flex(b, cu, window, grad):
    leaves = [b[k].detach().clone().requires_grad_(grad) for k in ("q", "k", "v", "rel")]
    mask = flex_block_mask(cu, window)
    out, lse = flex_relative_attention(*leaves, mask, SCALE)
    grads = None
    if grad:
        torch.autograd.backward(out, b["g"])
        grads = [t.grad for t in leaves]
    return out.detach().float(), lse.detach().float(), grads


def run_ink14(b, cu, window, grad):
    from rl_engine.models.inkling2.local_attention import local_attention

    leaves = [b[k].detach().clone().requires_grad_(grad) for k in ("q", "k", "v", "rel")]
    n = leaves[0].shape[0]
    lengths = (cu[1:] - cu[:-1]).long()
    docs = torch.repeat_interleave(torch.arange(len(lengths), device=DEV), lengths)
    idx = torch.arange(n, device=DEV)
    out, lse = local_attention(*leaves, idx, docs, window=window + 1)
    grads = None
    if grad:
        torch.autograd.backward(out, b["g"].to(out.dtype))
        grads = [t.grad for t in leaves]
    return out.detach().float(), lse.detach().float(), grads


def run_ink15(b, cu, window, grad):
    from rl_engine.models.inkling2.full_attention import full_attention

    leaves = [b[k].detach().clone().requires_grad_(grad) for k in ("q", "k", "v", "rel")]
    q, k, v, rel = leaves
    n = q.shape[0]
    lengths = (cu[1:] - cu[:-1]).long()
    docs = torch.repeat_interleave(torch.arange(len(lengths), device=DEV), lengths)
    # dense [H, Q, K] bias from the per-token relative logits (positions inside each doc)
    pos = torch.arange(n, device=DEV) - torch.repeat_interleave(cu[:-1].long(), lengths)
    dist = pos[:, None] - pos[None, :]
    bias = torch.gather(rel.permute(1, 0, 2), 2, dist.clamp(0, E - 1).expand(HQ, n, n))
    bias = torch.where((dist >= 0) & (dist < E), bias, torch.zeros_like(bias))
    out = full_attention(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        relative_bias=bias,
        query_documents=docs.unsqueeze(0),
        key_documents=docs.unsqueeze(0),
        scale=SCALE,
    )[0]
    grads = None
    if grad:
        torch.autograd.backward(out, b["g"].to(out.dtype))
        grads = [t.grad for t in leaves]
    return out.detach().float(), None, grads


def make_fa4(fa4, auto: bool):
    def run(b, cu, window, grad):
        lengths = (cu[1:] - cu[:-1]).tolist()
        kw = {} if auto else {"num_splits": 1, "pack_gqa": False}
        out_buf = torch.empty(b["q"].shape, dtype=torch.float32, device=DEV)
        res = fa4.flash_attn_varlen_func(
            b["q"],
            b["k"],
            b["v"],
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max(lengths),
            max_seqlen_k=max(lengths),
            softmax_scale=SCALE,
            causal=True,
            window_size=(window, 0) if window is not None else (-1, -1),
            rel_bias=b["rel"],
            return_softmax_lse=True,
            out=out_buf,
            **kw,
        )
        out, lse = res if isinstance(res, tuple) else (res, None)
        if lse is not None and lse.shape[0] != out.shape[0]:
            lse = lse.transpose(0, 1)
        return out.float(), (lse.float() if lse is not None else None), None

    return run


# ---- decode over a paged cache: the probe's last DECODE_ROWS positions -----------------


def decode_rows(kind, fa4, probe, others, window, auto=False):
    """Decode the probe's last rows one at a time in a batch with ``others`` sequences.

    Returns (out, lse) rows [DECODE_ROWS, Hq, D] / [DECODE_ROWS, Hq] for the probe.
    """
    seqs = [probe] + others
    lens = [s["q"].shape[0] for s in seqs]
    pages = [(n + PAGE - 1) // PAGE for n in lens]
    total = sum(pages)
    perm = torch.randperm(total, generator=torch.Generator().manual_seed(len(seqs)))
    table = torch.zeros(len(seqs), max(pages), dtype=torch.int32)
    kc = torch.zeros(total * PAGE, HKV, D, dtype=torch.bfloat16)
    vc = torch.zeros_like(kc)
    at = 0
    for i, s in enumerate(seqs):
        for p in range(pages[i]):
            slot = int(perm[at])
            at += 1
            table[i, p] = slot
            rows = slice(p * PAGE, min((p + 1) * PAGE, lens[i]))
            n = rows.stop - rows.start
            kc[slot * PAGE : slot * PAGE + n] = s["k"][rows]
            vc[slot * PAGE : slot * PAGE + n] = s["v"][rows]
    kc, vc, table = kc.to(DEV), vc.to(DEV), table.to(DEV)
    outs, lses = [], []
    for r in range(DECODE_ROWS):
        # step r: every sequence decodes its row (len - DECODE_ROWS + r)
        pos = torch.tensor([n - DECODE_ROWS + r for n in lens], dtype=torch.int32)
        q = torch.stack([s["q"][int(p)] for s, p in zip(seqs, pos)]).to(DEV)
        rel = torch.stack([s["rel"][int(p)] for s, p in zip(seqs, pos)]).to(DEV)
        cu_q = torch.arange(len(seqs) + 1, dtype=torch.int32, device=DEV)
        if kind == "ours":
            o, lse = sa.strict_relative_attention_paged(
                q, kc, vc, rel, cu_q, pos.to(DEV), table, is_local=window is not None
            )
        else:
            kw = {} if auto else {"num_splits": 1, "pack_gqa": False}
            res = fa4.flash_attn_with_kvcache(
                q,
                kc.view(-1, PAGE, HKV, D),
                vc.view(-1, PAGE, HKV, D),
                cache_seqlens=(pos + 1).to(DEV),
                page_table=table,
                cu_seqlens_q=cu_q,
                max_seqlen_q=1,
                softmax_scale=SCALE,
                causal=True,
                window_size=(window, 0) if window is not None else (-1, -1),
                rel_bias=rel,
                return_softmax_lse=True,
                **kw,
            )
            o, lse = res if isinstance(res, tuple) else (res, None)
            if lse is not None and lse.shape[0] != o.shape[0]:
                lse = lse.transpose(0, 1)
        outs.append(o[0].float())
        lses.append(lse[0].float() if lse is not None else None)
    return torch.stack(outs), (torch.stack(lses) if lses[0] is not None else None)


# ---- float64 dense reference of one document --------------------------------------------


def golden(doc, window):
    q, k, v, rel = (doc[x].to(DEV).double().requires_grad_(True) for x in ("q", "k", "v", "rel"))
    n = q.shape[0]
    kk = k.repeat_interleave(GROUP, 1)
    vv = v.repeat_interleave(GROUP, 1)
    s = torch.einsum("qhd,khd->hqk", q, kk) * SCALE
    dist = torch.arange(n, device=DEV)[:, None] - torch.arange(n, device=DEV)[None, :]
    bias = torch.gather(rel.permute(1, 0, 2), 2, dist.clamp(0, E - 1).expand(HQ, n, n))
    s = s + torch.where((dist >= 0) & (dist < E), bias, torch.zeros_like(bias))
    keep = dist >= 0
    if window is not None:
        keep &= dist <= window
    s = s.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(s, -1)
    out = torch.einsum("hqk,khd->qhd", torch.exp(s - lse[..., None]), vv)
    torch.autograd.backward(out, doc["g"].to(DEV).double())
    return out.detach(), lse.t().detach(), [t.grad for t in (q, k, v, rel)]


def median_ms(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop))
    return statistics.median(times)


def rel_l2(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()


def main(out_path: str) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    fa4 = _fa4()
    env = {
        "gpu": torch.cuda.get_device_name(),
        "capability": ".".join(map(str, torch.cuda.get_device_capability())),
        "torch": torch.__version__,
        "triton": importlib.metadata.version("triton"),
        "fa4": fa4 is not None,
    }
    try:
        env["sglang"] = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        env["sglang"] = None
    rows = [{"check": "env", **env}]

    def emit(row):
        rows.append(row)
        print(json.dumps(row), flush=True)

    # name -> (fn, has backward, layers, max packed tokens)
    cands = {
        "ours": (run_ours, True, ("local", "full"), None),
        "flex": (run_flex, True, ("local", "full"), None),
        "ink14": (run_ink14, True, ("local",), None),
        "ink15": (run_ink15, True, ("full",), 8192),
    }
    if fa4 is not None:
        cands["fa4"] = (make_fa4(fa4, auto=False), False, ("local", "full"), None)
        cands["fa4_auto"] = (make_fa4(fa4, auto=True), False, ("local", "full"), None)
    probe = make_doc(12345, PROBE_LEN)
    lay = layouts(probe)
    for window in (1023, None):
        layer = "local" if window is not None else "full"
        gold_out, gold_lse, gold_grads = golden(probe, window)
        prefill_rows = {}
        for name, (fn, grad, layers, max_tokens) in cands.items():
            if layer not in layers:
                continue
            ref = None
            fails: dict[str, list[str]] = {"out": [], "lse": [], "grad": []}
            error = None
            run_layouts = [
                x
                for x in lay
                if max_tokens is None or sum(d["q"].shape[0] for d in x[1]) <= max_tokens
            ]
            try:
                for lname, docs, at in run_layouts:
                    b, cu = pack(docs)
                    sl = slice(int(cu[at]), int(cu[at + 1]))
                    out, lse, grads = fn(b, cu, window, grad)
                    got = {
                        "out": out[sl],
                        "lse": lse[sl] if lse is not None else None,
                        "grad": [g[sl] for g in grads] if grads else None,
                    }
                    if ref is None:
                        ref = got
                        acc = {
                            "out": rel_l2(got["out"], gold_out),
                            "lse": rel_l2(got["lse"], gold_lse) if lse is not None else None,
                        }
                        if grads:
                            acc.update(
                                {
                                    f"d{x}": rel_l2(g, gg)
                                    for x, g, gg in zip(
                                        ("q", "k", "v", "rel"), got["grad"], gold_grads
                                    )
                                }
                            )
                        emit({"check": "accuracy_vs_fp64", "impl": name, "layer": layer, **acc})
                        prefill_rows[name] = got
                        continue
                    if not torch.equal(got["out"], ref["out"]):
                        fails["out"].append(lname)
                    if got["lse"] is not None and not torch.equal(got["lse"], ref["lse"]):
                        fails["lse"].append(lname)
                    if got["grad"] and not all(
                        torch.equal(a, c) for a, c in zip(got["grad"], ref["grad"])
                    ):
                        fails["grad"].append(lname)
                # repeat the alone run; then time it
                assert ref is not None
                b, cu = pack([probe])
                out, lse, grads = fn(b, cu, window, grad)
                repeat = {
                    "out": torch.equal(out, ref["out"]),
                    "lse": None if lse is None else torch.equal(lse, ref["lse"]),
                    "grad": (
                        None
                        if not grads
                        else all(torch.equal(a, c) for a, c in zip(grads, ref["grad"]))
                    ),
                }
                timing = {
                    "fwd_ms": median_ms(lambda: fn(b, cu, window, False)),
                    "fwd_bwd_ms": median_ms(lambda: fn(b, cu, window, True)) if grad else None,
                }
                emit(
                    {
                        "check": "repeat_and_time",
                        "impl": name,
                        "layer": layer,
                        "repeat_bitwise": repeat,
                        "tokens": PROBE_LEN,
                        **timing,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - a failing candidate is a result
                error = repr(exc)[:300]
            emit(
                {
                    "check": "packing_invariance",
                    "impl": name,
                    "layer": layer,
                    "layouts": len(run_layouts) - 1,
                    "fwd_invariant": error is None and not fails["out"] and not fails["lse"],
                    "bwd_invariant": (error is None and not fails["grad"]) if grad else None,
                    "fails": fails,
                    "error": error,
                }
            )
        # decode == prefill
        for kind, auto in (("ours", False), ("fa4", False), ("fa4_auto", True)):
            if kind != "ours" and fa4 is None:
                continue
            want = prefill_rows.get("ours" if kind == "ours" else kind)
            if want is None:
                continue
            want_out = want["out"][-DECODE_ROWS:]
            want_lse = want["lse"][-DECODE_ROWS:] if want["lse"] is not None else None
            res = {}
            try:
                for nb in DECODE_BATCHES:
                    gen = random.Random(nb)
                    others = [
                        make_doc(5000 + nb * 100 + i, gen.randint(DECODE_ROWS, 3000))
                        for i in range(nb - 1)
                    ]
                    o, lse = decode_rows(
                        "ours" if kind == "ours" else "fa4", fa4, probe, others, window, auto
                    )
                    # FA4's decode writes a bf16 output: compare bf16-rounded rows there
                    a, c = (o, want_out) if kind == "ours" else (o.bfloat16(), want_out.bfloat16())
                    res[f"B{nb}"] = bool(
                        torch.equal(a, c)
                        and (lse is None or want_lse is None or torch.equal(lse, want_lse))
                    )
                    if nb == 1:
                        res["B1_out_rel_l2_vs_prefill"] = rel_l2(o, want_out)
                error = None
            except Exception as exc:  # noqa: BLE001
                error = repr(exc)[:300]
            emit(
                {
                    "check": "decode_equals_prefill",
                    "impl": kind,
                    "layer": layer,
                    **res,
                    "error": error,
                }
            )
        # train == serve (bits of probe rows)
        pairs = [("flex", "fa4"), ("ours", "flex"), ("ours", "fa4")]
        for a, c in pairs:
            if a in prefill_rows and c in prefill_rows:
                x, y = prefill_rows[a]["out"], prefill_rows[c]["out"]
                la, lc = prefill_rows[a]["lse"], prefill_rows[c]["lse"]
                emit(
                    {
                        "check": "same_bits",
                        "pair": f"{a} vs {c}",
                        "layer": layer,
                        # flex returns a bf16 output: compare the bf16-rounded context
                        "out_bf16_equal_fraction": (x.bfloat16() == y.bfloat16())
                        .float()
                        .mean()
                        .item(),
                        "lse_equal_fraction": (la == lc).float().mean().item(),
                        "out_rel_l2": rel_l2(x, y),
                    }
                )
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    main(ap.parse_args().out)
